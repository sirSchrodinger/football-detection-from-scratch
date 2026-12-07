// Batch norm fused with what follows it: an optional second normalised (or raw) input added before the
// activation, and the activation itself. (course/engine/bn.py launches these kernels; its docstring has
// the derivation.) Tensors are NCHW; every kernel runs on a grid (chunks of the H*W plane, N*C planes), so a
// block knows its channel without dividing.
//
//   pre = a1 x1 + c1 [+ a2 x2 + c2  (mode2 = 2) | + x2  (mode2 = 1)],   a = gamma inv, c = beta - gamma mean inv
//   y   = act(pre)            act: 0 identity, 1 SiLU, 2 ReLU
// Training-mode backward with m = N H W elements per channel, xhat = (x - mean) inv, dpre = dy act'(pre):
//   S1 = sum dpre,  S2k = sum dpre xhatk           (bn_act_reduce, per channel, double accumulators)
//   dxk = gammak invk (dpre - S1 / m - xhatk S2k / m),  dgammak = S2k,  dbetak = S1   (bn_act_apply)
//   dx2 = dpre for a raw second input (mode2 = 1)
// Eval mode (running statistics are constants): dxk = gammak invk dpre.
// T is the storage type (__half, float, double); P the type of the per-channel values (float, or double for
// double); every sum and product is formed in P.

#include <cuda_fp16.h>

namespace eng {

template <typename T> __device__ __forceinline__ float ldf(const T* p, size_t i) { return (float)p[i]; }
template <> __device__ __forceinline__ float ldf<__half>(const __half* p, size_t i) { return __half2float(p[i]); }
__device__ __forceinline__ double ldf(const double* p, size_t i) { return p[i]; }

// conversion to the storage type: float/double keep the arithmetic type's value, __half rounds to nearest
template <typename T> struct Cvt { template <typename V> __device__ static __forceinline__ T f(V v) { return (T)v; } };
template <> struct Cvt<__half> {
    template <typename V> __device__ static __forceinline__ __half f(V v) { return __float2half_rn((float)v); }
};

template <typename P> __device__ __forceinline__ P sigm(P v) { return (P)1 / ((P)1 + exp(-v)); }
template <> __device__ __forceinline__ float sigm<float>(float v) { return 1.0f / (1.0f + __expf(-v)); }

template <typename P> __device__ __forceinline__ P act_f(P v, int act) {
    if (act == 1) return v * sigm<P>(v);
    if (act == 2) return v > (P)0 ? v : (P)0;
    return v;
}
template <typename P> __device__ __forceinline__ P act_d(P v, int act) {   // d act / d pre
    if (act == 1) { P s = sigm<P>(v); return s * ((P)1 + v * ((P)1 - s)); }
    if (act == 2) return v > (P)0 ? (P)1 : (P)0;
    return (P)1;
}

// block-wide sum of NV values per thread into red[0..NV) (thread 0 holds the result)
template <typename P, int NV>
__device__ __forceinline__ void block_sum(P (&v)[NV]) {
    __shared__ P sh[NV][32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int k = 0; k < NV; ++k) {
        P s = v[k];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh[k][w] = s;
    }
    __syncthreads();
    if (w == 0) {
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            P s = lane < nw ? sh[k][lane] : (P)0;
            for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            v[k] = s;
        }
    }
}

// stats[c] += sum x, stats[C + c] += sum x^2 over the plane chunk of this block
template <typename T, typename P>
__global__ void bn_stats(const T* __restrict__ x, double* __restrict__ stats, int C, int HW) {
    const int plane = blockIdx.y, c = plane % C;
    const T* xp = x + (size_t)plane * HW;
    P v[2] = {(P)0, (P)0};
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < HW; p += gridDim.x * blockDim.x) {
        const P a = (P)ldf(xp, p);
        v[0] += a;
        v[1] += a * a;
    }
    block_sum<P, 2>(v);
    if (threadIdx.x == 0) {
        atomicAdd(&stats[c], (double)v[0]);
        atomicAdd(&stats[C + c], (double)v[1]);
    }
}

// mean, inv from the sums of bn_stats (m elements per channel); with update = 1 the running statistics move by
// `mom` in place (the unbiased variance, as course/nn/layers.BatchNorm): one launch instead of a dozen small ones
template <typename P>
__global__ void bn_finalize(const double* __restrict__ st, P* __restrict__ mean, P* __restrict__ inv,
                            P* __restrict__ rmean, P* __restrict__ rvar, int C, double m, double eps, double mom,
                            int update) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const double mu = st[c] / m;
    double var = st[C + c] / m - mu * mu;
    if (var < 0) var = 0;
    mean[c] = (P)mu;
    inv[c] = (P)(1.0 / sqrt(var + eps));
    if (update) {
        rmean[c] = (P)((1.0 - mom) * (double)rmean[c] + mom * mu);
        rvar[c] = (P)((1.0 - mom) * (double)rvar[c] + mom * var * (m / (m > 1.0 ? m - 1.0 : 1.0)));
    }
}

template <typename T, typename P>
__device__ __forceinline__ P pre_of(const T* x1, const T* x2, size_t i, P a1, P c1, P a2, P c2, int mode2) {
    P pre = a1 * (P)ldf(x1, i) + c1;
    if (mode2 == 2) pre += a2 * (P)ldf(x2, i) + c2;
    else if (mode2 == 1) pre += (P)ldf(x2, i);
    return pre;
}

template <typename T, typename P>
__global__ void bn_act_fwd(const T* __restrict__ x1, const P* __restrict__ mean1, const P* __restrict__ inv1,
                           const P* __restrict__ g1, const P* __restrict__ b1,
                           const T* __restrict__ x2, const P* __restrict__ mean2, const P* __restrict__ inv2,
                           const P* __restrict__ g2, const P* __restrict__ b2,
                           T* __restrict__ y, int C, int HW, int mode2, int act) {
    const int plane = blockIdx.y, c = plane % C;
    const P a1 = g1[c] * inv1[c], c1 = b1[c] - mean1[c] * a1;
    P a2 = 0, c2 = 0;
    if (mode2 == 2) { a2 = g2[c] * inv2[c]; c2 = b2[c] - mean2[c] * a2; }
    const size_t base = (size_t)plane * HW;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < HW; p += gridDim.x * blockDim.x) {
        const size_t i = base + p;
        y[i] = Cvt<T>::f(act_f<P>(pre_of<T, P>(x1, x2, i, a1, c1, a2, c2, mode2), act));
    }
}

// red[c] += S1, red[C + c] += S21, red[2C + c] += S22 (mode2 = 2)
template <typename T, typename P>
__global__ void bn_act_reduce(const T* __restrict__ dy, const T* __restrict__ x1, const P* __restrict__ mean1,
                              const P* __restrict__ inv1, const P* __restrict__ g1, const P* __restrict__ b1,
                              const T* __restrict__ x2, const P* __restrict__ mean2, const P* __restrict__ inv2,
                              const P* __restrict__ g2, const P* __restrict__ b2,
                              double* __restrict__ red, int C, int HW, int mode2, int act) {
    const int plane = blockIdx.y, c = plane % C;
    const P a1 = g1[c] * inv1[c], c1 = b1[c] - mean1[c] * a1;
    P a2 = 0, c2 = 0;
    if (mode2 == 2) { a2 = g2[c] * inv2[c]; c2 = b2[c] - mean2[c] * a2; }
    const P m1 = mean1[c], i1 = inv1[c];
    const P m2 = mode2 == 2 ? mean2[c] : (P)0, i2 = mode2 == 2 ? inv2[c] : (P)0;
    const size_t base = (size_t)plane * HW;
    P v[3] = {(P)0, (P)0, (P)0};
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < HW; p += gridDim.x * blockDim.x) {
        const size_t i = base + p;
        const P pre = pre_of<T, P>(x1, x2, i, a1, c1, a2, c2, mode2);
        const P dp = (P)ldf(dy, i) * act_d<P>(pre, act);
        v[0] += dp;
        v[1] += dp * ((P)ldf(x1, i) - m1) * i1;
        if (mode2 == 2) v[2] += dp * ((P)ldf(x2, i) - m2) * i2;
    }
    block_sum<P, 3>(v);
    if (threadIdx.x == 0) {
        atomicAdd(&red[c], (double)v[0]);
        atomicAdd(&red[C + c], (double)v[1]);
        if (mode2 == 2) atomicAdd(&red[2 * C + c], (double)v[2]);
    }
}

// dx1 (and dx2) from dy and the sums of bn_act_reduce; inv_m = 1 / (N H W); train = 0: eval-mode derivative
template <typename T, typename P>
__global__ void bn_act_apply(const T* __restrict__ dy, const T* __restrict__ x1, const P* __restrict__ mean1,
                             const P* __restrict__ inv1, const P* __restrict__ g1, const P* __restrict__ b1,
                             const T* __restrict__ x2, const P* __restrict__ mean2, const P* __restrict__ inv2,
                             const P* __restrict__ g2, const P* __restrict__ b2,
                             const double* __restrict__ red, T* __restrict__ dx1, T* __restrict__ dx2,
                             int C, int HW, int mode2, int act, double inv_m, int train,
                             P* __restrict__ dg1, P* __restrict__ db1, P* __restrict__ dg2, P* __restrict__ db2,
                             int acc_grads) {
    const int plane = blockIdx.y, c = plane % C;
    // dgamma += S2, dbeta += S1: one thread per channel (image 0's plane, first chunk)
    if (acc_grads && blockIdx.x == 0 && plane < C && threadIdx.x == 0) {
        dg1[c] += (P)red[C + c];
        db1[c] += (P)red[c];
        if (mode2 == 2) {
            dg2[c] += (P)red[2 * C + c];
            db2[c] += (P)red[c];
        }
    }
    const P a1 = g1[c] * inv1[c], c1 = b1[c] - mean1[c] * a1;
    P a2 = 0, c2 = 0;
    if (mode2 == 2) { a2 = g2[c] * inv2[c]; c2 = b2[c] - mean2[c] * a2; }
    const P m1 = mean1[c], i1 = inv1[c];
    const P m2 = mode2 == 2 ? mean2[c] : (P)0, i2 = mode2 == 2 ? inv2[c] : (P)0;
    const P s1 = train ? (P)(red[c] * inv_m) : (P)0;
    const P s21 = train ? (P)(red[C + c] * inv_m) : (P)0;
    const P s22 = (train && mode2 == 2) ? (P)(red[2 * C + c] * inv_m) : (P)0;
    const size_t base = (size_t)plane * HW;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < HW; p += gridDim.x * blockDim.x) {
        const size_t i = base + p;
        const P pre = pre_of<T, P>(x1, x2, i, a1, c1, a2, c2, mode2);
        const P dp = (P)ldf(dy, i) * act_d<P>(pre, act);
        const P xh1 = ((P)ldf(x1, i) - m1) * i1;
        dx1[i] = Cvt<T>::f(a1 * (dp - s1 - xh1 * s21));
        if (mode2 == 2) {
            const P xh2 = ((P)ldf(x2, i) - m2) * i2;
            dx2[i] = Cvt<T>::f(a2 * (dp - s1 - xh2 * s22));
        } else if (mode2 == 1) {
            dx2[i] = Cvt<T>::f(dp);
        }
    }
}

// y = act(x) and dx = dy act'(x) for an activation that follows no batch norm (P: the arithmetic type)
template <typename T, typename P>
__global__ void act_fwd(const T* __restrict__ x, T* __restrict__ y, size_t n, int act) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        y[i] = Cvt<T>::f(act_f<P>((P)ldf(x, i), act));
}

template <typename T, typename P>
__global__ void act_bwd(const T* __restrict__ dy, const T* __restrict__ x, T* __restrict__ dx, size_t n, int act) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        dx[i] = Cvt<T>::f((P)ldf(dy, i) * act_d<P>((P)ldf(x, i), act));
}

}  // namespace eng
