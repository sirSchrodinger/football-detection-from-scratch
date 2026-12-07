// Bilinear resize (PyTorch's align_corners=False with a given output size) and its adjoint, one pass each.
// (course/engine/resize.py builds the index/weight tables on the host with the same float64 code as the
// reference course/pitchlines/layers.bilinear_matrix, so both use identical weights.)
//
// Forward, per output pixel (yo, xo) of each (n, c) plane:
//   y = wh0[yo] (ww0[xo] x[h0, w0] + ww1[xo] x[h0, w1]) + wh1[yo] (ww0[xo] x[h1, w0] + ww1[xo] x[h1, w1])
// i.e. y = A_h x A_w^T with A's rows holding (w0 at column i0, w1 at column i1).
// Backward is the gather form of dx = A_h^T dy A_w: for each input pixel (h, w), the outputs that read it
// are listed per axis in CSR form (rowptr, out index, weight; built from the same tables), and
//   dx[h, w] = sum_{(yo, a) in rows_h[h]} sum_{(xo, b) in rows_w[w]} a b dy[yo, xo].
// No atomics: every dx element is written once, so the result is deterministic.

#include <cuda_fp16.h>

namespace eng {

template <typename T> __device__ __forceinline__ float rd(const T* p, size_t i) { return (float)p[i]; }
template <> __device__ __forceinline__ float rd<__half>(const __half* p, size_t i) { return __half2float(p[i]); }
__device__ __forceinline__ double rd(const double* p, size_t i) { return p[i]; }

template <typename T> struct Cvt { template <typename V> __device__ static __forceinline__ T f(V v) { return (T)v; } };
template <> struct Cvt<__half> {
    template <typename V> __device__ static __forceinline__ __half f(V v) { return __float2half_rn((float)v); }
};

template <typename T, typename TO, typename P>
__global__ void bilinear_fwd(const T* __restrict__ x, TO* __restrict__ y, const int* __restrict__ h0,
                             const int* __restrict__ h1, const P* __restrict__ wh0, const P* __restrict__ wh1,
                             const int* __restrict__ w0, const int* __restrict__ w1, const P* __restrict__ ww0,
                             const P* __restrict__ ww1, int H, int W, int Ho, int Wo) {
    const int plane = blockIdx.y;
    const T* xp = x + (size_t)plane * H * W;
    TO* yp = y + (size_t)plane * Ho * Wo;
    const int n = Ho * Wo;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += gridDim.x * blockDim.x) {
        const int yo = p / Wo, xo = p - yo * Wo;
        const int a = h0[yo], b = h1[yo], c = w0[xo], d = w1[xo];
        const P top = ww0[xo] * (P)rd(xp, (size_t)a * W + c) + ww1[xo] * (P)rd(xp, (size_t)a * W + d);
        const P bot = ww0[xo] * (P)rd(xp, (size_t)b * W + c) + ww1[xo] * (P)rd(xp, (size_t)b * W + d);
        yp[p] = Cvt<TO>::f(wh0[yo] * top + wh1[yo] * bot);
    }
}

template <typename T, typename TO, typename P>
__global__ void bilinear_bwd(const T* __restrict__ dy, TO* __restrict__ dx, const int* __restrict__ rph,
                             const int* __restrict__ oh, const P* __restrict__ ah, const int* __restrict__ rpw,
                             const int* __restrict__ ow, const P* __restrict__ aw, int H, int W, int Ho, int Wo) {
    const int plane = blockIdx.y;
    const T* dp = dy + (size_t)plane * Ho * Wo;
    TO* xp = dx + (size_t)plane * H * W;
    const int n = H * W;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += gridDim.x * blockDim.x) {
        const int h = p / W, w = p - h * W;
        P acc = 0;
        for (int u = rph[h]; u < rph[h + 1]; ++u) {
            P row = 0;
            const size_t r = (size_t)oh[u] * Wo;
            for (int v = rpw[w]; v < rpw[w + 1]; ++v) row += aw[v] * (P)rd(dp, r + ow[v]);
            acc += ah[u] * row;
        }
        xp[p] = Cvt<TO>::f(acc);
    }
}

}  // namespace eng
