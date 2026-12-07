// Nearest upsampling by an integer factor F, fused with the addition that follows it in a top-down neck
// (course/engine/upsample.py launches these kernels; course/nn/layers.Upsample plus an addition is the reference):
//
//   y[n, c, i, j] = a[n, c, i, j] + s[n, c, i / F, j / F]          (a, y: H x W; s: H/F x W/F)
//   ds[n, c, u, v] = sum over i, j < F of dy[n, c, u F + i, v F + j]  (the adjoint of the copy),  da = dy
//
// a may be absent (has_a = 0): plain upsampling. T is the storage type; the F x F sums are formed in P
// (float, double for double).

#include <cuda_fp16.h>

namespace eng {

template <typename T> __device__ __forceinline__ float ldu(const T* p, long long i) { return (float)p[i]; }
template <> __device__ __forceinline__ float ldu<__half>(const __half* p, long long i) { return __half2float(p[i]); }
__device__ __forceinline__ double ldu(const double* p, long long i) { return p[i]; }

template <typename T> struct Cu { template <typename V> __device__ static __forceinline__ T f(V v) { return (T)v; } };
template <> struct Cu<__half> {
    template <typename V> __device__ static __forceinline__ __half f(V v) { return __float2half_rn((float)v); }
};

template <typename T, typename P>
__global__ void up_add_fwd(const T* __restrict__ s, const T* __restrict__ a, int has_a, T* __restrict__ y, int h,
                           int w, int F, long long total) {
    const int H = h * F, W = w * F;
    for (long long q = blockIdx.x * (long long)blockDim.x + threadIdx.x; q < total;
         q += (long long)gridDim.x * blockDim.x) {
        const int j = (int)(q % W);
        const long long t = q / W;
        const int i = (int)(t % H);
        const long long plane = t / H;
        const long long si = (plane * h + i / F) * (long long)w + j / F;
        if (has_a) y[q] = Cu<T>::f((P)ldu(a, q) + (P)ldu(s, si));
        else y[q] = s[si];
    }
}

template <typename T, typename P>
__global__ void up_sum_bwd(const T* __restrict__ dy, T* __restrict__ ds, int h, int w, int F, long long total) {
    const int W = w * F;
    for (long long q = blockIdx.x * (long long)blockDim.x + threadIdx.x; q < total;
         q += (long long)gridDim.x * blockDim.x) {
        const int v = (int)(q % w);
        const long long t = q / w;
        const int u = (int)(t % h);
        const long long plane = t / h;
        const long long b = (plane * h * F + (long long)u * F) * W + (long long)v * F;
        P acc = (P)0;
        for (int i = 0; i < F; ++i)
            for (int j = 0; j < F; ++j) acc += (P)ldu(dy, b + (long long)i * W + j);
        ds[q] = Cu<T>::f(acc);
    }
}

}  // namespace eng
