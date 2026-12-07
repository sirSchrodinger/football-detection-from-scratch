// Max pooling with zero-cost padding, as PyTorch's max_pool2d (ceil_mode off, dilation 1): positions outside the
// image take no part in a window (implicit -inf), and the first maximum in scan order (rows, then columns) wins;
// a NaN wins over anything. (course/engine/pool.py launches these kernels; course/nn/layers.MaxPool2d with pad > 0
// is the reference.)
//
//   y[n, c, oy, ox] = max over i, j < K, inside the image, of x[n, c, oy S - P + i, ox S - P + j]
//   arg[n, c, oy, ox] = i K + j of that maximum (uint8: K <= 15)
// Backward, as a gather (each input pixel collects from the windows that chose it, so no atomics and a fixed
// summation order):
//   dx[n, c, iy, ix] = sum over the outputs (oy, ox) whose window holds (iy, ix) and whose arg points at it of dy
// T is the storage type (__half, float, double); P the accumulation type (float, double for double).

#include <cuda_fp16.h>

namespace eng {

template <typename T> __device__ __forceinline__ float ldv(const T* p, long long i) { return (float)p[i]; }
template <> __device__ __forceinline__ float ldv<__half>(const __half* p, long long i) { return __half2float(p[i]); }
__device__ __forceinline__ double ldv(const double* p, long long i) { return p[i]; }

template <typename T> struct Cv { template <typename V> __device__ static __forceinline__ T f(V v) { return (T)v; } };
template <> struct Cv<__half> {
    template <typename V> __device__ static __forceinline__ __half f(V v) { return __float2half_rn((float)v); }
};

template <typename T> struct Acc { typedef float type; };
template <> struct Acc<double> { typedef double type; };

// -inf without the math headers (NVRTC compiles this file on its own)
template <typename A> __device__ __forceinline__ A neg_inf();
template <> __device__ __forceinline__ float neg_inf<float>() { return __int_as_float(0xff800000); }
template <> __device__ __forceinline__ double neg_inf<double>() { return __longlong_as_double(0xfff0000000000000ULL); }

template <typename T>
__global__ void maxpool_fwd(const T* __restrict__ x, T* __restrict__ y, unsigned char* __restrict__ arg, int H,
                            int W, int Ho, int Wo, int K, int S, int P, long long total) {
    typedef typename Acc<T>::type A;
    for (long long o = blockIdx.x * (long long)blockDim.x + threadIdx.x; o < total;
         o += (long long)gridDim.x * blockDim.x) {
        const int ox = (int)(o % Wo);
        const long long t = o / Wo;
        const int oy = (int)(t % Ho);
        const long long plane = t / Ho;
        const long long base = plane * (long long)H * W;
        const int y0 = oy * S - P, x0 = ox * S - P;
        const int ys = y0 < 0 ? 0 : y0, xs = x0 < 0 ? 0 : x0;
        const int ye = (y0 + K < H) ? y0 + K : H, xe = (x0 + K < W) ? x0 + K : W;
        long long bi = base + (long long)ys * W + xs;     // PyTorch: the first position inside the image
        int ba = (ys - y0) * K + (xs - x0);
        A best = neg_inf<A>();
        for (int yy = ys; yy < ye; ++yy) {
            for (int xx = xs; xx < xe; ++xx) {
                const long long i = base + (long long)yy * W + xx;
                const A v = (A)ldv(x, i);
                if (v > best || v != v) {  // v != v: NaN
                    best = v;
                    bi = i;
                    ba = (yy - y0) * K + (xx - x0);
                }
            }
        }
        y[o] = x[bi];
        arg[o] = (unsigned char)ba;
    }
}

template <typename T>
__global__ void maxpool_bwd(const T* __restrict__ dy, const unsigned char* __restrict__ arg, T* __restrict__ dx,
                            int H, int W, int Ho, int Wo, int K, int S, int P, long long total) {
    typedef typename Acc<T>::type A;
    for (long long q = blockIdx.x * (long long)blockDim.x + threadIdx.x; q < total;
         q += (long long)gridDim.x * blockDim.x) {
        const int ix = (int)(q % W);
        const long long t = q / W;
        const int iy = (int)(t % H);
        const long long plane = t / H;
        // windows holding iy: oy S - P <= iy <= oy S - P + K - 1
        const int ty = iy + P - K + 1, tx = ix + P - K + 1;
        const int oy0 = ty <= 0 ? 0 : (ty + S - 1) / S, ox0 = tx <= 0 ? 0 : (tx + S - 1) / S;
        int oy1 = (iy + P) / S, ox1 = (ix + P) / S;
        if (oy1 > Ho - 1) oy1 = Ho - 1;
        if (ox1 > Wo - 1) ox1 = Wo - 1;
        const long long ob = plane * (long long)Ho * Wo;
        A acc = (A)0;
        for (int oy = oy0; oy <= oy1; ++oy) {
            for (int ox = ox0; ox <= ox1; ++ox) {
                const long long o = ob + (long long)oy * Wo + ox;
                if ((int)arg[o] == (iy - (oy * S - P)) * K + (ix - (ox * S - P))) acc += (A)ldv(dy, o);
            }
        }
        dx[q] = Cv<T>::f(acc);
    }
}

}  // namespace eng
