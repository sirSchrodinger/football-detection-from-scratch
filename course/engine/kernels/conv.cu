// Convolution as an implicit GEMM: the im2col matrix is never stored, each tile of it is built in shared
// memory straight from the input tensor and multiplied there. Tensors are NCHW. (course/engine/conv.py
// launches these kernels; its docstring states the maps and their derivatives.)
//
// The GEMM view of a convolution with weight W (Cout, Cin, KH, KW), stride S, zero padding P:
//   out[n, f, y, x] = sum_k  A[m, k] * WK[k, f]          m = (n, y, x) an output pixel of the batch,
//                                                         k = (c, i, j) a tap of the kernel
//   A[m, k]  = in[n, c, y*S + i - P, x*S + j - P]        (0 outside the image)   ... "direct" mode
//   WK[k, f] = W[f, c, i, j]                              (the weight as a K x Cout matrix, made by the host)
// Backward-data is a convolution of dY in "transposed" mode (TR = true), with the weight flipped and its
// channel axes swapped by the host, WK[(f, i, j), c] = W[f, c, KH-1-i, KW-1-j], and Q = KH-1-P:
//   A[m, k]  = dY[n, f, (y + i - Q) / S, (x + j - Q) / S]   when both divisions are exact and in range, else 0
// (for S = 1 this is the ordinary convolution of dY with padding Q; for S = 2 three quarters of the taps
// are zeros, the price of one code path).
// Backward-weight is the GEMM dW[f, k] = sum_m dY[m, f] A[m, k] with A of the direct mode: a reduction over
// every output pixel of the batch, split over blocks that add their partial sums atomically.
//
// Precision: T is the storage type of the tensors read (__half, float or double); every product is
// accumulated in float (double for double). __half runs on the tensor cores (WMMA 16x16x16, float
// accumulators); float and double run the same tiles on the CUDA cores: the float64 instantiation is the
// one the gradient checks use, the float32 one is checked against the reference im2col code.

#include <cuda_fp16.h>
#include <mma.h>

namespace eng {

struct Geom {
    int N, Cin, Hin, Win;     // the tensor read (in): x for direct mode, dY for transposed mode
    int Cout, Hout, Wout;     // the tensor written (out)
    int S, P;                 // stride and padding of the forward convolution
    int M, K;                 // M = N * Hout * Wout output pixels, K = Cin * KH * KW
};

template <typename T> __device__ __forceinline__ T zero_v() { return T(0); }
template <> __device__ __forceinline__ __half zero_v<__half>() { return __float2half_rn(0.0f); }

template <typename T> __device__ __forceinline__ T from_f(float v) { return (T)v; }
template <> __device__ __forceinline__ __half from_f<__half>(float v) { return __float2half_rn(v); }

__device__ __forceinline__ Geom make_geom(int N, int Cin, int Hin, int Win, int Cout, int Hout, int Wout, int S, int P,
                                          int KHW) {
    Geom g;
    g.N = N; g.Cin = Cin; g.Hin = Hin; g.Win = Win; g.Cout = Cout; g.Hout = Hout; g.Wout = Wout; g.S = S; g.P = P;
    g.M = N * Hout * Wout;
    g.K = Cin * KHW;
    return g;
}

template <typename T> struct Acc { typedef float type; };
template <> struct Acc<double> { typedef double type; };

// Element A[m, k] of the virtual im2col matrix for the output pixel (n, y, x) and k = (c, i, j).
template <typename T, int KH, int KW, bool TR>
__device__ __forceinline__ T load_a(const T* __restrict__ in, const Geom& g, int n, int y, int x, int k) {
    const int c = k / (KH * KW);
    const int r = k - c * (KH * KW);
    const int i = r / KW;
    const int j = r - i * KW;
    int yy, xx;
    if (!TR) {
        yy = y * g.S + i - g.P;
        xx = x * g.S + j - g.P;
    } else {
        int qy = y + i - (KH - 1 - g.P);
        int qx = x + j - (KW - 1 - g.P);
        if (qy < 0 || qx < 0) return zero_v<T>();
        if (g.S != 1) {
            if (qy % g.S || qx % g.S) return zero_v<T>();
            qy /= g.S;
            qx /= g.S;
        }
        yy = qy;
        xx = qx;
    }
    if (yy < 0 || yy >= g.Hin || xx < 0 || xx >= g.Win) return zero_v<T>();
    return in[((size_t)(n * g.Cin + c) * g.Hin + yy) * g.Win + xx];
}

// Tiles of the forward kernel: BM output pixels x BN output channels, K in steps of BK; NT threads (4 warps).
constexpr int BM = 64, BK = 32, NT = 128;   // NT threads = 4 warps

// Tap table of a K-tile (use_tab = 1): for column k0 + t, off = c Hin Win + i Win + j and the shifts (i, j), filled
// once per tile so the loads below skip the per-element decoding of k. With the pixel's first-tap row and column
// (ys, xs) and base pb = image base + ys Win + xs, A[m, k] = in[pb + off] when (ys + i, xs + j) is inside the image.
// Valid for the direct mode and for the transposed mode at stride 1 (both are linear in the tap); the transposed
// mode at stride 2 keeps load_a.
template <int KH, int KW>
__device__ __forceinline__ void tap_fill(int* off, int* ti, int* tj, int k0, int width, const Geom& g, int tid) {
    for (int t = tid; t < width; t += NT) {
        const int k = k0 + t;
        int c = 0, i = 0, j = 0;
        if (k < g.K) {
            c = k / (KH * KW);
            const int r = k - c * (KH * KW);
            i = r / KW;
            j = r - i * KW;
        }
        off[t] = c * g.Hin * g.Win + i * g.Win + j;
        ti[t] = i;
        tj[t] = j;
    }
}

template <typename T>
__device__ __forceinline__ T load_tab(const T* __restrict__ in, const Geom& g, long long pb, int ys, int xs, int off,
                                      int i, int j) {
    const int yy = ys + i, xx = xs + j;
    if (yy < 0 || yy >= g.Hin || xx < 0 || xx >= g.Win) return zero_v<T>();
    return in[pb + off];
}

// --------------------------------------------------------------------------------------------- forward
// One block computes a BM x BN tile of the output (BM pixels x BN output channels), K in steps of BK.
// Shared memory: As[k][m] (the A tile, column-major for WMMA), Bs[k][n] (the WK tile, row-major).
constexpr int APAD = 8, BPAD = 8, CPAD = 4;

template <typename T, typename TO, int KH, int KW, bool TR, int BN>
__global__ void __launch_bounds__(NT) conv_fwd(const T* __restrict__ in, const T* __restrict__ wk,
                                                const typename Acc<T>::type* __restrict__ bias, int has_bias,
                                                TO* __restrict__ out, int N, int Cin, int Hin, int Win, int Cout,
                                                int Hout, int Wout, int S, int P, int use_tab) {
    typedef typename Acc<T>::type A_t;
    const Geom g = make_geom(N, Cin, Hin, Win, Cout, Hout, Wout, S, P, KH * KW);
    __shared__ __align__(32) T As[BK][BM + APAD];
    __shared__ __align__(32) T Bs[BK][BN + BPAD];
    __shared__ int t_off[BK], t_i[BK], t_j[BK];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int HWo = g.Hout * g.Wout;
    // this thread's pixel for loading A: m = m0 + (tid % BM); rows kk = tid / BM + (NT / BM) * r
    const int am = tid % BM, ak0 = tid / BM;
    const int mg = m0 + am;
    int an = 0, ay = 0, ax = 0;
    const bool mvalid = mg < g.M;
    if (mvalid) {
        an = mg / HWo;
        const int p = mg - an * HWo;
        ay = p / g.Wout;
        ax = p - ay * g.Wout;
    }
    // loading B: column nn = tid % BN, rows kk = tid / BN + (NT / BN) * r
    const int bn_ = tid % BN, bk0 = tid / BN;
    const bool tab = use_tab && (!TR || g.S == 1);
    const int ys = TR ? ay - (KH - 1 - g.P) : ay * g.S - g.P;
    const int xs = TR ? ax - (KW - 1 - g.P) : ax * g.S - g.P;
    const long long pb = (long long)an * g.Cin * g.Hin * g.Win + (long long)ys * g.Win + xs;

#if __CUDA_ARCH__ >= 700
    if constexpr (sizeof(T) == 2) {
        using namespace nvcuda;
        constexpr int WARPS_N = (BN == 64) ? 2 : 1;
        constexpr int WARPS_M = 4 / WARPS_N;
        constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
        constexpr int FM = WM / 16, FN = WN / 16;
        const int warp = tid / 32;
        const int wm = (warp % WARPS_M) * WM, wn = (warp / WARPS_M) * WN;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN];
#pragma unroll
        for (int a = 0; a < FM; ++a)
#pragma unroll
            for (int b = 0; b < FN; ++b) wmma::fill_fragment(acc[a][b], 0.0f);
        for (int k0 = 0; k0 < g.K; k0 += BK) {
            if (tab) {
                tap_fill<KH, KW>(t_off, t_i, t_j, k0, BK, g, tid);
                __syncthreads();
#pragma unroll 4
                for (int kk = ak0; kk < BK; kk += NT / BM)
                    As[kk][am] = (mvalid && k0 + kk < g.K) ? load_tab<T>(in, g, pb, ys, xs, t_off[kk], t_i[kk], t_j[kk])
                                                           : zero_v<T>();
            } else {
#pragma unroll 4
                for (int kk = ak0; kk < BK; kk += NT / BM) {
                    const int k = k0 + kk;
                    As[kk][am] = (mvalid && k < g.K) ? load_a<T, KH, KW, TR>(in, g, an, ay, ax, k) : zero_v<T>();
                }
            }
#pragma unroll 4
            for (int kk = bk0; kk < BK; kk += NT / BN) {
                const int k = k0 + kk, f = n0 + bn_;
                Bs[kk][bn_] = (k < g.K && f < g.Cout) ? wk[(size_t)k * g.Cout + f] : zero_v<T>();
            }
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fa[FM];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[FN];
#pragma unroll
                for (int a = 0; a < FM; ++a)
                    wmma::load_matrix_sync(fa[a], reinterpret_cast<const __half*>(&As[ks][wm + 16 * a]), BM + APAD);
#pragma unroll
                for (int b = 0; b < FN; ++b)
                    wmma::load_matrix_sync(fb[b], reinterpret_cast<const __half*>(&Bs[ks][wn + 16 * b]), BN + BPAD);
#pragma unroll
                for (int a = 0; a < FM; ++a)
#pragma unroll
                    for (int b = 0; b < FN; ++b) wmma::mma_sync(acc[a][b], fa[a], fb[b], acc[a][b]);
            }
            __syncthreads();
        }
        // epilogue through shared memory: Cs[n][m] (column-major), then coalesced writes along pixels
        __shared__ __align__(32) float Cs[BN][BM + CPAD];
#pragma unroll
        for (int a = 0; a < FM; ++a)
#pragma unroll
            for (int b = 0; b < FN; ++b)
                wmma::store_matrix_sync(&Cs[wn + 16 * b][wm + 16 * a], acc[a][b], BM + CPAD, wmma::mem_col_major);
        __syncthreads();
        for (int e = tid; e < BM * BN; e += NT) {
            const int nn = e / BM, mm = e - nn * BM;
            const int m = m0 + mm, f = n0 + nn;
            if (m < g.M && f < g.Cout) {
                const int n = m / HWo, p = m - n * HWo;
                float v = Cs[nn][mm];
                if (has_bias) v += bias[f];
                out[((size_t)n * g.Cout + f) * HWo + p] = from_f<TO>(v);
            }
        }
        return;
    }
#endif
    if constexpr (sizeof(T) != 2) {
        // CUDA-core path (float / double): thread (tx, ty) owns pixels tx + 16 a and channels ty + 8 b
        constexpr int RA = BM / 16, RB = BN / 8;
        const int tx = tid % 16, ty = tid / 16;
        A_t acc[RA][RB];
#pragma unroll
        for (int a = 0; a < RA; ++a)
#pragma unroll
            for (int b = 0; b < RB; ++b) acc[a][b] = 0;
        for (int k0 = 0; k0 < g.K; k0 += BK) {
            if (tab) {
                tap_fill<KH, KW>(t_off, t_i, t_j, k0, BK, g, tid);
                __syncthreads();
                for (int kk = ak0; kk < BK; kk += NT / BM)
                    As[kk][am] = (mvalid && k0 + kk < g.K) ? load_tab<T>(in, g, pb, ys, xs, t_off[kk], t_i[kk], t_j[kk])
                                                           : zero_v<T>();
            } else {
                for (int kk = ak0; kk < BK; kk += NT / BM) {
                    const int k = k0 + kk;
                    As[kk][am] = (mvalid && k < g.K) ? load_a<T, KH, KW, TR>(in, g, an, ay, ax, k) : zero_v<T>();
                }
            }
            for (int kk = bk0; kk < BK; kk += NT / BN) {
                const int k = k0 + kk, f = n0 + bn_;
                Bs[kk][bn_] = (k < g.K && f < g.Cout) ? wk[(size_t)k * g.Cout + f] : zero_v<T>();
            }
            __syncthreads();
            for (int kk = 0; kk < BK; ++kk) {
                A_t av[RA], bv[RB];
#pragma unroll
                for (int a = 0; a < RA; ++a) av[a] = (A_t)As[kk][tx + 16 * a];
#pragma unroll
                for (int b = 0; b < RB; ++b) bv[b] = (A_t)Bs[kk][ty + 8 * b];
#pragma unroll
                for (int a = 0; a < RA; ++a)
#pragma unroll
                    for (int b = 0; b < RB; ++b) acc[a][b] += av[a] * bv[b];
            }
            __syncthreads();
        }
#pragma unroll
        for (int a = 0; a < RA; ++a)
#pragma unroll
            for (int b = 0; b < RB; ++b) {
                const int m = m0 + tx + 16 * a, f = n0 + ty + 8 * b;
                if (m < g.M && f < g.Cout) {
                    const int n = m / HWo, p = m - n * HWo;
                    A_t v = acc[a][b];
                    if (has_bias) v += bias[f];
                    out[((size_t)n * g.Cout + f) * HWo + p] = (TO)v;
                }
            }
    }
}

// --------------------------------------------------------------------------------------- weight grad
// dW[f, k] += sum_m dY[m, f] A[m, k]. Block (bx, by, bz): k-tile bx (BKK wide), f-tile by (BF high), and the
// pixel chunks bz, bz + gridDim.z, ... of BP pixels each. dY tile Ds[f][p] (row-major matrix_a), A tile
// Xs[k][p] (column-major matrix_b, element (p, k)); the partial tile goes to dW with atomicAdd.
constexpr int BKK = 64, BP = 32;

template <typename T, int KH, int KW, int BF>
__global__ void __launch_bounds__(NT) conv_wgrad(const T* __restrict__ x, const T* __restrict__ dy,
                                                  typename Acc<T>::type* __restrict__ dw, int N, int Cin, int Hin,
                                                  int Win, int Cout, int Hout, int Wout, int S, int P, int use_tab) {
    typedef typename Acc<T>::type A_t;
    const Geom g = make_geom(N, Cin, Hin, Win, Cout, Hout, Wout, S, P, KH * KW);
    __shared__ __align__(32) T Ds[BF][BP + 8];
    __shared__ __align__(32) T Xs[BKK][BP + 8];
    __shared__ int t_off[BKK], t_i[BKK], t_j[BKK];
    const int tid = threadIdx.x;
    const int k0 = blockIdx.x * BKK, f0 = blockIdx.y * BF;
    if (use_tab) {  // this block's k columns never change: one table for all its pixel chunks
        tap_fill<KH, KW>(t_off, t_i, t_j, k0, BKK, g, tid);
        __syncthreads();
    }
    const int HWo = g.Hout * g.Wout;
    const int pp = tid % BP, q0 = tid / BP;   // this thread loads pixel pp of each chunk
    const int nchunks = (g.M + BP - 1) / BP;

#if __CUDA_ARCH__ >= 700
    if constexpr (sizeof(T) == 2) {
        using namespace nvcuda;
        constexpr int WF = BF / 2, WK = BKK / 2;   // 2 x 2 warps
        constexpr int FF = WF / 16, FK = WK / 16;
        const int warp = tid / 32;
        const int wf = (warp % 2) * WF, wk_ = (warp / 2) * WK;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FF][FK];
#pragma unroll
        for (int a = 0; a < FF; ++a)
#pragma unroll
            for (int b = 0; b < FK; ++b) wmma::fill_fragment(acc[a][b], 0.0f);
        for (int ch = blockIdx.z; ch < nchunks; ch += gridDim.z) {
            const int m = ch * BP + pp;
            const bool mv = m < g.M;
            int n = 0, y = 0, xq = 0, p = 0;
            if (mv) {
                n = m / HWo;
                p = m - n * HWo;
                y = p / g.Wout;
                xq = p - y * g.Wout;
            }
            for (int ff = q0; ff < BF; ff += NT / BP) {
                const int f = f0 + ff;
                Ds[ff][pp] = (mv && f < g.Cout) ? dy[((size_t)n * g.Cout + f) * HWo + p] : zero_v<T>();
            }
            if (use_tab) {
                const int ys = y * g.S - g.P, xs = xq * g.S - g.P;
                const long long pb = (long long)n * g.Cin * g.Hin * g.Win + (long long)ys * g.Win + xs;
                for (int kk = q0; kk < BKK; kk += NT / BP)
                    Xs[kk][pp] = (mv && k0 + kk < g.K) ? load_tab<T>(x, g, pb, ys, xs, t_off[kk], t_i[kk], t_j[kk])
                                                       : zero_v<T>();
            } else {
                for (int kk = q0; kk < BKK; kk += NT / BP) {
                    const int k = k0 + kk;
                    Xs[kk][pp] = (mv && k < g.K) ? load_a<T, KH, KW, false>(x, g, n, y, xq, k) : zero_v<T>();
                }
            }
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < BP; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[FF];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[FK];
#pragma unroll
                for (int a = 0; a < FF; ++a)
                    wmma::load_matrix_sync(fa[a], reinterpret_cast<const __half*>(&Ds[wf + 16 * a][ks]), BP + 8);
#pragma unroll
                for (int b = 0; b < FK; ++b)
                    wmma::load_matrix_sync(fb[b], reinterpret_cast<const __half*>(&Xs[wk_ + 16 * b][ks]), BP + 8);
#pragma unroll
                for (int a = 0; a < FF; ++a)
#pragma unroll
                    for (int b = 0; b < FK; ++b) wmma::mma_sync(acc[a][b], fa[a], fb[b], acc[a][b]);
            }
            __syncthreads();
        }
        __shared__ __align__(32) float Cs[BF][BKK + 4];
#pragma unroll
        for (int a = 0; a < FF; ++a)
#pragma unroll
            for (int b = 0; b < FK; ++b)
                wmma::store_matrix_sync(&Cs[wf + 16 * a][wk_ + 16 * b], acc[a][b], BKK + 4, wmma::mem_row_major);
        __syncthreads();
        for (int e = tid; e < BF * BKK; e += NT) {
            const int ff = e / BKK, kk = e - ff * BKK;
            const int f = f0 + ff, k = k0 + kk;
            if (f < g.Cout && k < g.K) atomicAdd(&dw[(size_t)f * g.K + k], (A_t)Cs[ff][kk]);
        }
        return;
    }
#endif
    if constexpr (sizeof(T) != 2) {
        constexpr int RF = BF / 8, RK = BKK / 16;
        const int tk = tid % 16, tf = tid / 16;
        A_t acc[RF][RK];
#pragma unroll
        for (int a = 0; a < RF; ++a)
#pragma unroll
            for (int b = 0; b < RK; ++b) acc[a][b] = 0;
        for (int ch = blockIdx.z; ch < nchunks; ch += gridDim.z) {
            const int m = ch * BP + pp;
            const bool mv = m < g.M;
            int n = 0, y = 0, xq = 0, p = 0;
            if (mv) {
                n = m / HWo;
                p = m - n * HWo;
                y = p / g.Wout;
                xq = p - y * g.Wout;
            }
            for (int ff = q0; ff < BF; ff += NT / BP) {
                const int f = f0 + ff;
                Ds[ff][pp] = (mv && f < g.Cout) ? dy[((size_t)n * g.Cout + f) * HWo + p] : zero_v<T>();
            }
            if (use_tab) {
                const int ys = y * g.S - g.P, xs = xq * g.S - g.P;
                const long long pb = (long long)n * g.Cin * g.Hin * g.Win + (long long)ys * g.Win + xs;
                for (int kk = q0; kk < BKK; kk += NT / BP)
                    Xs[kk][pp] = (mv && k0 + kk < g.K) ? load_tab<T>(x, g, pb, ys, xs, t_off[kk], t_i[kk], t_j[kk])
                                                       : zero_v<T>();
            } else {
                for (int kk = q0; kk < BKK; kk += NT / BP) {
                    const int k = k0 + kk;
                    Xs[kk][pp] = (mv && k < g.K) ? load_a<T, KH, KW, false>(x, g, n, y, xq, k) : zero_v<T>();
                }
            }
            __syncthreads();
            for (int q = 0; q < BP; ++q) {
#pragma unroll
                for (int a = 0; a < RF; ++a)
#pragma unroll
                    for (int b = 0; b < RK; ++b)
                        acc[a][b] += (A_t)Ds[tf + 8 * a][q] * (A_t)Xs[tk + 16 * b][q];
            }
            __syncthreads();
        }
#pragma unroll
        for (int a = 0; a < RF; ++a)
#pragma unroll
            for (int b = 0; b < RK; ++b) {
                const int f = f0 + tf + 8 * a, k = k0 + tk + 16 * b;
                if (f < g.Cout && k < g.K) atomicAdd(&dw[(size_t)f * g.K + k], acc[a][b]);
            }
    }
}

// ------------------------------------------------------------------------------------ pipelined variants
// The same two GEMMs with the next tile's global loads issued into registers before the current tile's
// multiply-accumulate and written to the other half of a double-buffered shared tile after it (one barrier per
// step instead of two, and the loads' latency hidden behind the tensor-core work). conv.PIPE / HALISAHA_ENGINE_PIPE=1.
// Same index arithmetic (load_a; the weight-gradient kernel also its per-block tap table), same tiles; the K step
// (forward) and the pixel chunk (weight gradient) are halved for double so the double-buffered tiles stay within
// 48 KB of static shared memory.
template <typename T, typename TO, int KH, int KW, bool TR, int BN>
__global__ void __launch_bounds__(NT) conv_fwd_pipe(const T* __restrict__ in, const T* __restrict__ wk,
                                                     const typename Acc<T>::type* __restrict__ bias, int has_bias,
                                                     TO* __restrict__ out, int N, int Cin, int Hin, int Win, int Cout,
                                                     int Hout, int Wout, int S, int P, int use_tab) {
    typedef typename Acc<T>::type A_t;
    constexpr int BKP = sizeof(T) == 8 ? 16 : BK;
    constexpr int NA = BKP * BM / NT, NB = BKP * BN / NT;
    const Geom g = make_geom(N, Cin, Hin, Win, Cout, Hout, Wout, S, P, KH * KW);
    __shared__ __align__(32) T As[2][BKP][BM + APAD];
    __shared__ __align__(32) T Bs[2][BKP][BN + BPAD];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int HWo = g.Hout * g.Wout;
    const int am = tid % BM, ak0 = tid / BM;
    const int mg = m0 + am;
    int an = 0, ay = 0, ax = 0;
    const bool mvalid = mg < g.M;
    if (mvalid) {
        an = mg / HWo;
        const int p = mg - an * HWo;
        ay = p / g.Wout;
        ax = p - ay * g.Wout;
    }
    const int bn_ = tid % BN, bk0 = tid / BN;
    T ra[NA], rb[NB];
    auto load_tile = [&](int k0) {
#pragma unroll
        for (int r = 0; r < NA; ++r) {
            const int k = k0 + ak0 + r * (NT / BM);
            ra[r] = (mvalid && k < g.K) ? load_a<T, KH, KW, TR>(in, g, an, ay, ax, k) : zero_v<T>();
        }
#pragma unroll
        for (int r = 0; r < NB; ++r) {
            const int k = k0 + bk0 + r * (NT / BN), f = n0 + bn_;
            rb[r] = (k < g.K && f < g.Cout) ? wk[(size_t)k * g.Cout + f] : zero_v<T>();
        }
    };
    auto store_tile = [&](int b) {
#pragma unroll
        for (int r = 0; r < NA; ++r) As[b][ak0 + r * (NT / BM)][am] = ra[r];
#pragma unroll
        for (int r = 0; r < NB; ++r) Bs[b][bk0 + r * (NT / BN)][bn_] = rb[r];
    };
    load_tile(0);
    store_tile(0);
    __syncthreads();
#if __CUDA_ARCH__ >= 700
    if constexpr (sizeof(T) == 2) {
        using namespace nvcuda;
        constexpr int WARPS_N = (BN == 64) ? 2 : 1;
        constexpr int WARPS_M = 4 / WARPS_N;
        constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
        constexpr int FM = WM / 16, FN = WN / 16;
        const int warp = tid / 32;
        const int wm = (warp % WARPS_M) * WM, wn = (warp / WARPS_M) * WN;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN];
#pragma unroll
        for (int a = 0; a < FM; ++a)
#pragma unroll
            for (int b = 0; b < FN; ++b) wmma::fill_fragment(acc[a][b], 0.0f);
        int buf = 0;
        for (int k0 = 0; k0 < g.K; k0 += BKP) {
            const bool more = k0 + BKP < g.K;
            if (more) load_tile(k0 + BKP);
#pragma unroll
            for (int ks = 0; ks < BKP; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fa[FM];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[FN];
#pragma unroll
                for (int a = 0; a < FM; ++a)
                    wmma::load_matrix_sync(fa[a], reinterpret_cast<const __half*>(&As[buf][ks][wm + 16 * a]), BM + APAD);
#pragma unroll
                for (int b = 0; b < FN; ++b)
                    wmma::load_matrix_sync(fb[b], reinterpret_cast<const __half*>(&Bs[buf][ks][wn + 16 * b]), BN + BPAD);
#pragma unroll
                for (int a = 0; a < FM; ++a)
#pragma unroll
                    for (int b = 0; b < FN; ++b) wmma::mma_sync(acc[a][b], fa[a], fb[b], acc[a][b]);
            }
            if (more) store_tile(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
        __shared__ __align__(32) float Cs[BN][BM + CPAD];
#pragma unroll
        for (int a = 0; a < FM; ++a)
#pragma unroll
            for (int b = 0; b < FN; ++b)
                wmma::store_matrix_sync(&Cs[wn + 16 * b][wm + 16 * a], acc[a][b], BM + CPAD, wmma::mem_col_major);
        __syncthreads();
        for (int e = tid; e < BM * BN; e += NT) {
            const int nn = e / BM, mm = e - nn * BM;
            const int m = m0 + mm, f = n0 + nn;
            if (m < g.M && f < g.Cout) {
                const int n = m / HWo, p = m - n * HWo;
                float v = Cs[nn][mm];
                if (has_bias) v += bias[f];
                out[((size_t)n * g.Cout + f) * HWo + p] = from_f<TO>(v);
            }
        }
        return;
    }
#endif
    if constexpr (sizeof(T) != 2) {
        constexpr int RA = BM / 16, RB = BN / 8;
        const int tx = tid % 16, ty = tid / 16;
        A_t acc[RA][RB];
#pragma unroll
        for (int a = 0; a < RA; ++a)
#pragma unroll
            for (int b = 0; b < RB; ++b) acc[a][b] = 0;
        int buf = 0;
        for (int k0 = 0; k0 < g.K; k0 += BKP) {
            const bool more = k0 + BKP < g.K;
            if (more) load_tile(k0 + BKP);
            for (int kk = 0; kk < BKP; ++kk) {
                A_t av[RA], bv[RB];
#pragma unroll
                for (int a = 0; a < RA; ++a) av[a] = (A_t)As[buf][kk][tx + 16 * a];
#pragma unroll
                for (int b = 0; b < RB; ++b) bv[b] = (A_t)Bs[buf][kk][ty + 8 * b];
#pragma unroll
                for (int a = 0; a < RA; ++a)
#pragma unroll
                    for (int b = 0; b < RB; ++b) acc[a][b] += av[a] * bv[b];
            }
            if (more) store_tile(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
#pragma unroll
        for (int a = 0; a < RA; ++a)
#pragma unroll
            for (int b = 0; b < RB; ++b) {
                const int m = m0 + tx + 16 * a, f = n0 + ty + 8 * b;
                if (m < g.M && f < g.Cout) {
                    const int n = m / HWo, p = m - n * HWo;
                    A_t v = acc[a][b];
                    if (has_bias) v += bias[f];
                    out[((size_t)n * g.Cout + f) * HWo + p] = (TO)v;
                }
            }
    }
}

template <typename T, int KH, int KW, int BF>
__global__ void __launch_bounds__(NT) conv_wgrad_pipe(const T* __restrict__ x, const T* __restrict__ dy,
                                                       typename Acc<T>::type* __restrict__ dw, int N, int Cin, int Hin,
                                                       int Win, int Cout, int Hout, int Wout, int S, int P,
                                                       int use_tab) {
    typedef typename Acc<T>::type A_t;
    constexpr int BPP = sizeof(T) == 8 ? 16 : BP;
    constexpr int QS = NT / BPP;                     // rows a thread steps over when loading
    constexpr int ND = BF / QS, NX = BKK / QS;       // dY and A elements per thread per chunk
    const Geom g = make_geom(N, Cin, Hin, Win, Cout, Hout, Wout, S, P, KH * KW);
    __shared__ __align__(32) T Ds[2][BF][BPP + 8];
    __shared__ __align__(32) T Xs[2][BKK][BPP + 8];
    __shared__ int t_off[BKK], t_i[BKK], t_j[BKK];
    const int tid = threadIdx.x;
    const int k0 = blockIdx.x * BKK, f0 = blockIdx.y * BF;
    if (use_tab) {
        tap_fill<KH, KW>(t_off, t_i, t_j, k0, BKK, g, tid);
        __syncthreads();
    }
    const int HWo = g.Hout * g.Wout;
    const int pp = tid % BPP, q0 = tid / BPP;
    const int nchunks = (g.M + BPP - 1) / BPP;
    T rd[ND], rx[NX];
    auto load_chunk = [&](int ch) {
        const int m = ch * BPP + pp;
        const bool mv = m < g.M;
        int n = 0, y = 0, xq = 0, p = 0;
        if (mv) {
            n = m / HWo;
            p = m - n * HWo;
            y = p / g.Wout;
            xq = p - y * g.Wout;
        }
#pragma unroll
        for (int r = 0; r < ND; ++r) {
            const int f = f0 + q0 + r * QS;
            rd[r] = (mv && f < g.Cout) ? dy[((size_t)n * g.Cout + f) * HWo + p] : zero_v<T>();
        }
        if (use_tab) {
            const int ys = y * g.S - g.P, xs = xq * g.S - g.P;
            const long long pb = (long long)n * g.Cin * g.Hin * g.Win + (long long)ys * g.Win + xs;
#pragma unroll
            for (int r = 0; r < NX; ++r) {
                const int kk = q0 + r * QS;
                rx[r] = (mv && k0 + kk < g.K) ? load_tab<T>(x, g, pb, ys, xs, t_off[kk], t_i[kk], t_j[kk]) : zero_v<T>();
            }
        } else {
#pragma unroll
            for (int r = 0; r < NX; ++r) {
                const int k = k0 + q0 + r * QS;
                rx[r] = (mv && k < g.K) ? load_a<T, KH, KW, false>(x, g, n, y, xq, k) : zero_v<T>();
            }
        }
    };
    auto store_chunk = [&](int b) {
#pragma unroll
        for (int r = 0; r < ND; ++r) Ds[b][q0 + r * QS][pp] = rd[r];
#pragma unroll
        for (int r = 0; r < NX; ++r) Xs[b][q0 + r * QS][pp] = rx[r];
    };
    int ch = blockIdx.z;
    if (ch < nchunks) {
        load_chunk(ch);
        store_chunk(0);
    }
    __syncthreads();
#if __CUDA_ARCH__ >= 700
    if constexpr (sizeof(T) == 2) {
        using namespace nvcuda;
        constexpr int WF = BF / 2, WK = BKK / 2;
        constexpr int FF = WF / 16, FK = WK / 16;
        const int warp = tid / 32;
        const int wf = (warp % 2) * WF, wk_ = (warp / 2) * WK;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FF][FK];
#pragma unroll
        for (int a = 0; a < FF; ++a)
#pragma unroll
            for (int b = 0; b < FK; ++b) wmma::fill_fragment(acc[a][b], 0.0f);
        int buf = 0;
        for (; ch < nchunks; ch += gridDim.z) {
            const bool more = ch + gridDim.z < nchunks;
            if (more) load_chunk(ch + gridDim.z);
#pragma unroll
            for (int ks = 0; ks < BPP; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[FF];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[FK];
#pragma unroll
                for (int a = 0; a < FF; ++a)
                    wmma::load_matrix_sync(fa[a], reinterpret_cast<const __half*>(&Ds[buf][wf + 16 * a][ks]), BPP + 8);
#pragma unroll
                for (int b = 0; b < FK; ++b)
                    wmma::load_matrix_sync(fb[b], reinterpret_cast<const __half*>(&Xs[buf][wk_ + 16 * b][ks]), BPP + 8);
#pragma unroll
                for (int a = 0; a < FF; ++a)
#pragma unroll
                    for (int b = 0; b < FK; ++b) wmma::mma_sync(acc[a][b], fa[a], fb[b], acc[a][b]);
            }
            if (more) store_chunk(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
        __shared__ __align__(32) float Cs[BF][BKK + 4];
#pragma unroll
        for (int a = 0; a < FF; ++a)
#pragma unroll
            for (int b = 0; b < FK; ++b)
                wmma::store_matrix_sync(&Cs[wf + 16 * a][wk_ + 16 * b], acc[a][b], BKK + 4, wmma::mem_row_major);
        __syncthreads();
        for (int e = tid; e < BF * BKK; e += NT) {
            const int ff = e / BKK, kk = e - ff * BKK;
            const int f = f0 + ff, k = k0 + kk;
            if (f < g.Cout && k < g.K) atomicAdd(&dw[(size_t)f * g.K + k], (A_t)Cs[ff][kk]);
        }
        return;
    }
#endif
    if constexpr (sizeof(T) != 2) {
        constexpr int RF = BF / 8, RK = BKK / 16;
        const int tk = tid % 16, tf = tid / 16;
        A_t acc[RF][RK];
#pragma unroll
        for (int a = 0; a < RF; ++a)
#pragma unroll
            for (int b = 0; b < RK; ++b) acc[a][b] = 0;
        int buf = 0;
        for (; ch < nchunks; ch += gridDim.z) {
            const bool more = ch + gridDim.z < nchunks;
            if (more) load_chunk(ch + gridDim.z);
            for (int q = 0; q < BPP; ++q) {
#pragma unroll
                for (int a = 0; a < RF; ++a)
#pragma unroll
                    for (int b = 0; b < RK; ++b)
                        acc[a][b] += (A_t)Ds[buf][tf + 8 * a][q] * (A_t)Xs[buf][tk + 16 * b][q];
            }
            if (more) store_chunk(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
#pragma unroll
        for (int a = 0; a < RF; ++a)
#pragma unroll
            for (int b = 0; b < RK; ++b) {
                const int f = f0 + tf + 8 * a, k = k0 + tk + 16 * b;
                if (f < g.Cout && k < g.K) atomicAdd(&dw[(size_t)f * g.K + k], acc[a][b]);
            }
    }
}

}  // namespace eng
