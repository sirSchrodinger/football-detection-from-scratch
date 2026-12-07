// The pitch-line role loss (class-weighted cross-entropy with an ignore label + dice_w x mean soft Dice over the
// classes 1..K-1; course/pitchlines/loss.py has the definition and the derivatives) in two passes over the
// logits z (N, K, H, W), with no intermediate tensor:
//   role_loss_sums: per pixel the softmax p, then the global sums (double atomics)
//       acc[0] = S = sum_n w_n,  acc[1] = sum_n w_n log p_{n,y_n},
//       acc[2 + c] = I_c = sum_n v_n p_{n,c} t_{n,c},  acc[2 + K + c] = D_c = sum_n v_n (p_{n,c} + t_{n,c})
//   role_loss_grad: the softmax again and
//       dL/dz_{n,k} = scale [ w_n (p_k - t_k) / S + p_k (g_k - sum_c g_c p_c) ],
//       g_c = -(dice_w / (K-1)) v_n [2 t_c / (D_c + 1) - (2 I_c + 1) / (D_c + 1)^2]  (c >= 1),  g_0 = 0
// `scale` is the loss scale of mixed-precision training (1 for the plain loss). T is float or double.

namespace eng {

template <typename P> __device__ __forceinline__ P ex(P v) { return exp(v); }
template <> __device__ __forceinline__ float ex<float>(float v) { return __expf(v); }
template <typename P> __device__ __forceinline__ P lg(P v) { return log(v); }
template <> __device__ __forceinline__ float lg<float>(float v) { return __logf(v); }

template <typename T, int K>
__device__ __forceinline__ void softmax_at(const T* __restrict__ z, size_t base, int HW, T (&p)[K], T& lse_shift) {
    T m = z[base];
#pragma unroll
    for (int k = 1; k < K; ++k) m = max(m, z[base + (size_t)k * HW]);
    T s = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        p[k] = ex<T>(z[base + (size_t)k * HW] - m);
        s += p[k];
    }
    const T inv = (T)1 / s;
#pragma unroll
    for (int k = 0; k < K; ++k) p[k] *= inv;
    lse_shift = m + lg<T>(s);   // log sum exp z
}

template <typename T, int K>
__global__ void role_loss_sums(const T* __restrict__ z, const int* __restrict__ y, const T* __restrict__ weight,
                               double* __restrict__ acc, int HW, int ignore) {
    constexpr int NV = 2 + 2 * K;
    __shared__ T sh[NV][32];
    const int n = blockIdx.y;
    T v[NV];
#pragma unroll
    for (int k = 0; k < NV; ++k) v[k] = 0;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < HW; q += gridDim.x * blockDim.x) {
        const int lab = y[(size_t)n * HW + q];
        if (lab == ignore) continue;
        const size_t base = (size_t)n * K * HW + q;
        T p[K], lse;
        softmax_at<T, K>(z, base, HW, p, lse);
        const T w = weight[lab];
        v[0] += w;
        v[1] += w * (z[base + (size_t)lab * HW] - lse);
#pragma unroll
        for (int k = 0; k < K; ++k) {
            if (k == lab) v[2 + k] += p[k];
            v[2 + K + k] += p[k] + (k == lab ? (T)1 : (T)0);
        }
    }
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int k = 0; k < NV; ++k) {
        T s = v[k];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh[k][wp] = s;
    }
    __syncthreads();
    if (wp == 0) {
        for (int k = 0; k < NV; ++k) {
            T s = lane < nw ? sh[k][lane] : (T)0;
            for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            if (lane == 0) atomicAdd(&acc[k], (double)s);
        }
    }
}

template <typename T, int K>
__global__ void role_loss_grad(const T* __restrict__ z, const int* __restrict__ y, const T* __restrict__ weight,
                               const double* __restrict__ acc, T* __restrict__ grad, T scale, T dice_w, int HW,
                               int ignore) {
    const int n = blockIdx.y;
    const T S = (T)acc[0];
    T a[K], b[K];
#pragma unroll
    for (int c = 0; c < K; ++c) {
        const T D1 = (T)acc[2 + K + c] + (T)1;
        a[c] = (T)2 / D1;
        b[c] = ((T)2 * (T)acc[2 + c] + (T)1) / (D1 * D1);
    }
    const T gk = -dice_w / (T)(K - 1);
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < HW; q += gridDim.x * blockDim.x) {
        const int lab = y[(size_t)n * HW + q];
        const size_t base = (size_t)n * K * HW + q;
        if (lab == ignore) {
#pragma unroll
            for (int k = 0; k < K; ++k) grad[base + (size_t)k * HW] = 0;
            continue;
        }
        T p[K], lse;
        softmax_at<T, K>(z, base, HW, p, lse);
        const T wS = weight[lab] / S;
        T g[K], gp = 0;
        g[0] = 0;
#pragma unroll
        for (int c = 1; c < K; ++c) {
            g[c] = gk * (a[c] * (c == lab ? (T)1 : (T)0) - b[c]);
            gp += g[c] * p[c];
        }
#pragma unroll
        for (int k = 0; k < K; ++k)
            grad[base + (size_t)k * HW] = scale * (wS * (p[k] - (k == lab ? (T)1 : (T)0)) + p[k] * (g[k] - gp));
    }
}

}  // namespace eng
