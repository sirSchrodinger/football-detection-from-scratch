// Inference kernels: networks with batch norm folded into their convolutions, activations NHWC in float16,
// every product accumulated in float32 on the tensor cores. (course/engine/infer.py launches them; its docstring
// states the maps and the layouts. A plan, course/engine/plan.py, records the launches for runtime/'s replay.)
//
// Why NHWC here when training is NCHW (course/engine/__init__.py): an inference convolution reads its input as
// 16-byte runs of 8 consecutive channels of one pixel, which cp.async copies straight into shared memory with
// zero-fill for the padding (no per-element index decoding, no register staging); in NCHW the same run is 8
// pixels of one channel shifted by the tap, unaligned for every tap but one. The kernels below only run forward.
//
// No header is included: float16 values are their 16-bit patterns (h16), converted with the PTX cvt
// instructions cuda_fp16.h itself uses (cvt.rn.f16.f32 rounds to nearest even); the tensor-core GEMM,
// ldmatrix and cp.async are written in PTX. So NVRTC compiles this file the same way on any toolkit.
//
//   conv_nhwc   y[n, oy, ox, f] = act(sum_{i, j, c} W[f, i, j, c] x[n, oy S - P + i, ox S - P + j, c]
//                                     + b[f] + r[n, oy >> rs, ox >> rs, f])
//               x zero outside the image; r optional (rs = 0: a residual of the output's size, rs = 1: the
//               nearest x2 upsampling of a map half the size, the top-down step of a neck); act 0 none,
//               1 SiLU, 2 ReLU. Implicit GEMM: rows m = (n, oy, ox), columns f, k = (i KW + j) C + c, the
//               weight a row-major F x Kp matrix (Kp = K rounded up to 32, zero-padded).
//   heads_nhwc  the detector's five heads in one pass: hidden = ReLU(conv3x3(x) + b1) for one head's 128
//               channels per block (blockIdx.y = head), rounded to float16 as the training path stores it, then
//               that head's 1 x 1 convolution (+ b2) on the tensor cores from shared memory; float32 out,
//               NHWC with the heads' channels side by side. The 640-channel hidden map never reaches memory.
//   maxpool3s2_nhwc   max-pool 3 x 3, stride 2, padding 1 (positions outside the image take no part)
//   yuv_norm_nhwc4    a batch of YUV 4:2:0 pictures -> the network's input: swscale's yuv420p -> rgb
//               conversion bit for bit (course/io/yuv.yuv_to_rgb_swscale), then (v / 255 - mean) / std in
//               float32 as detector_decode.normalise computes it, rounded to float16, padded with zeros to
//               Hp x Wp, channels R, G, B, 0
//   cand_hm / topk_nms     decoding on the device: halisaha/nets/detector_decode.decode followed by
//               clip_to_frame, the same float32 operations in the same order (this file is compiled with
//               -ftz=true like CuPy's elementwise kernels, and decode's operations need --fmad=false, which
//               infer.py passes for the module holding them)

namespace eng {

typedef unsigned short h16;

__device__ __forceinline__ float h2f(h16 v) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
    return f;
}
__device__ __forceinline__ h16 f2h(float f) {
    h16 v;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(v) : "f"(f));
    return v;
}
__device__ __forceinline__ unsigned pack2(float a, float b) {
    return (unsigned)f2h(a) | ((unsigned)f2h(b) << 16);
}

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    unsigned long long a;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
    return (unsigned)a;
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async8(unsigned dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}
// D = A B + D, A 16 x 16 (row-major fragments), B 16 x 8 (column-major), float32 accumulators
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float act_f(float v, int act) {
    if (act == 1) return v * (1.0f / (1.0f + __expf(-v)));   // SiLU as kernels/bn.cu computes it
    if (act == 2) return v > 0.0f ? v : 0.0f;
    return v;
}

// ------------------------------------------------------------------------------------------------- the GEMM
// Shared tiles per stage: A [BM][32] and B [BN][32] float16, k contiguous (64-byte rows), each 16-byte unit u of
// row r stored at unit u ^ ((r >> 1) & 3): ldmatrix's eight row addresses then fall in eight different bank groups
// and cp.async's 16-byte stores of two consecutive rows fill 128 contiguous bytes.
struct Geo {
    int N, H, W, C, cshift;      // input (C = 1 << cshift)
    int F, Ho, Wo, S, P;         // output channels and size, stride, padding
    int K, Kp, M;                // K = KH KW C, Kp = K rounded up to 32, M = N Ho Wo
};

template <int KH, int KW, int BM, int BN, int WARPS_M, int WARPS_N, int STAGES, int VEC>
struct Tile {
    static constexpr int NT = WARPS_M * WARPS_N * 32;
    static constexpr int BK = 32;
    static constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
    static constexpr int MT = WM / 16, NT8 = WN / 8;
    static constexpr int CPR = BK / VEC;              // A chunks per row (VEC float16 values each)
    static constexpr int A_RPP = NT / CPR;            // A rows per pass of the block
    static constexpr int A_PASSES = BM / A_RPP;
    static constexpr int B_RPP = NT / 4;              // B rows per pass (16-byte chunks, 4 per row)
    static constexpr int B_PASSES = (BN + B_RPP - 1) / B_RPP;
    static constexpr int STAGE = (BM + BN) * BK;      // float16 values per stage
    static constexpr int SMEM = STAGES * STAGE * 2;   // bytes
    static_assert(WM % 16 == 0 && WN % 16 == 0, "warp tile");
    static_assert(NT % CPR == 0 && BM % A_RPP == 0, "A loader");
    static_assert(VEC == 8 || VEC == 4, "VEC");
};

template <int KH, int KW, int BM, int BN, int WARPS_M, int WARPS_N, int STAGES, int VEC>
__device__ __forceinline__ void conv_mainloop(const h16* __restrict__ in, const h16* __restrict__ wk, const Geo& g,
                                              int m0, int n0, h16* smem,
                                              float (&acc)[BM / WARPS_M / 16][BN / WARPS_N / 8][4]) {
    typedef Tile<KH, KW, BM, BN, WARPS_M, WARPS_N, STAGES, VEC> T;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp % WARPS_M) * T::WM, wn = (warp / WARPS_M) * T::WN;
#pragma unroll
    for (int a = 0; a < T::MT; ++a)
#pragma unroll
        for (int b = 0; b < T::NT8; ++b)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[a][b][e] = 0.0f;

    // this thread's A rows: pixel decomposition once
    const int aq = tid % T::CPR, ar0 = tid / T::CPR;
    const int HWo = g.Ho * g.Wo;
    int a_iy[T::A_PASSES], a_ix[T::A_PASSES], a_base[T::A_PASSES];
    bool a_ok[T::A_PASSES];
#pragma unroll
    for (int p = 0; p < T::A_PASSES; ++p) {
        const int m = m0 + ar0 + p * T::A_RPP;
        a_ok[p] = m < g.M;
        const int mm = a_ok[p] ? m : 0;
        const int n = mm / HWo, r = mm - n * HWo;
        const int oy = r / g.Wo, ox = r - oy * g.Wo;
        a_iy[p] = oy * g.S - g.P;
        a_ix[p] = ox * g.S - g.P;
        a_base[p] = n * g.H * g.W;
    }
    const int bq = tid & 3, br0 = tid >> 2;
    const int KT = g.Kp / T::BK;

    auto load_stage = [&](int stage, int kt) {
        h16* As = smem + stage * T::STAGE;
        h16* Bs = As + BM * T::BK;
        const int k0 = kt * T::BK;
        const int k = k0 + aq * VEC;
        const int tap = k >> g.cshift, c = k & (g.C - 1);
        const int i = tap / KW, j = tap - i * KW;
        const bool kin = k < g.K;
        const int unit = (aq * VEC) >> 3, sub = (aq * VEC) & 7;
#pragma unroll
        for (int p = 0; p < T::A_PASSES; ++p) {
            const int row = ar0 + p * T::A_RPP;
            const int iy = a_iy[p] + i, ix = a_ix[p] + j;
            const bool ok = kin && a_ok[p] && (unsigned)iy < (unsigned)g.H && (unsigned)ix < (unsigned)g.W;
            const h16* src = ok ? in + ((size_t)(a_base[p] + iy * g.W + ix) << g.cshift) + c : in;
            const unsigned dst = smem_u32(As + row * T::BK + ((unit ^ ((row >> 1) & 3)) << 3) + sub);
            if (VEC == 8) cp_async16(dst, src, ok ? 16 : 0);
            else cp_async8(dst, src, ok ? 8 : 0);
        }
#pragma unroll
        for (int p = 0; p < T::B_PASSES; ++p) {
            const int row = br0 + p * T::B_RPP;
            if (T::B_PASSES * T::B_RPP == BN || row < BN) {
                const int f = n0 + row;
                const bool ok = f < g.F;
                const h16* src = ok ? wk + (size_t)f * g.Kp + k0 + bq * 8 : wk;
                cp_async16(smem_u32(Bs + row * T::BK + ((bq ^ ((row >> 1) & 3)) << 3)), src, ok ? 16 : 0);
            }
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load_stage(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < KT; ++kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
            const int nk = kt + STAGES - 1;
            if (nk < KT) load_stage(nk % STAGES, nk);
            cp_commit();
        }
        const h16* As = smem + (kt % STAGES) * T::STAGE;
        const h16* Bs = As + BM * T::BK;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned af[T::MT][4], bf[T::NT8][2];
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt) {
                const int row = wm + mt * 16 + (lane & 15);
                const int u = kk * 2 + (lane >> 4);
                ldsm_x4(af[mt], smem_u32(As + row * T::BK + ((u ^ ((row >> 1) & 3)) << 3)));
            }
#pragma unroll
            for (int np = 0; np < T::NT8 / 2; ++np) {
                const int row = wn + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int u = kk * 2 + ((lane >> 3) & 1);
                unsigned r[4];
                ldsm_x4(r, smem_u32(Bs + row * T::BK + ((u ^ ((row >> 1) & 3)) << 3)));
                bf[2 * np][0] = r[0];
                bf[2 * np][1] = r[1];
                bf[2 * np + 1][0] = r[2];
                bf[2 * np + 1][1] = r[3];
            }
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < T::NT8; ++nt) mma16816(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1]);
        }
    }
    cp_wait<0>();
    __syncthreads();
}

__device__ __forceinline__ Geo make_geo(int N, int H, int W, int cshift, int F, int Ho, int Wo, int S, int P, int K,
                                        int Kp) {
    Geo g;
    g.N = N; g.H = H; g.W = W; g.cshift = cshift; g.C = 1 << cshift;
    g.F = F; g.Ho = Ho; g.Wo = Wo; g.S = S; g.P = P; g.K = K; g.Kp = Kp;
    g.M = N * Ho * Wo;
    return g;
}

// ------------------------------------------------------------------------------------------- convolution
// OUT32 = 0: float16 out, 1: float32 out. F must be even (pairs of channels are stored together).
template <int KH, int KW, int BM, int BN, int WARPS_M, int WARPS_N, int STAGES, int VEC, int OUT32>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32)
conv_nhwc(const h16* __restrict__ in, const h16* __restrict__ wk, const float* __restrict__ bias,
          const h16* __restrict__ res, void* __restrict__ out, int N, int H, int W, int cshift, int F, int Ho, int Wo,
          int S, int P, int K, int Kp, int has_bias, int has_res, int rs, int act) {
    typedef Tile<KH, KW, BM, BN, WARPS_M, WARPS_N, STAGES, VEC> T;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    h16* smem = reinterpret_cast<h16*>(smem_raw);
    const Geo g = make_geo(N, H, W, cshift, F, Ho, Wo, S, P, K, Kp);
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    float acc[T::MT][T::NT8][4];
    conv_mainloop<KH, KW, BM, BN, WARPS_M, WARPS_N, STAGES, VEC>(in, wk, g, m0, n0, smem, acc);

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wm = (warp % WARPS_M) * T::WM, wn = (warp / WARPS_M) * T::WN;
    const int HWo = Ho * Wo;
    const int Hr = Ho >> rs, Wr = Wo >> rs;
    if ((F & 7) == 0) {
        // Epilogue through shared memory, one 16-row slice of the warp's tile at a time: the accumulators are
        // staged as float32, then each lane finishes runs of 8 channels of one pixel (bias, residual, activation in
        // the same order as below) and stores them with one 16-byte (float16) or two (float32) stores.
        constexpr int SW = T::WN + 4;
        constexpr int RUNS = T::WN / 8;
        float* st = reinterpret_cast<float*>(smem_raw) + warp * 16 * SW;
#pragma unroll
        for (int mt = 0; mt < T::MT; ++mt) {
#pragma unroll
            for (int nt = 0; nt < T::NT8; ++nt) {
                const int c = nt * 8 + (lane & 3) * 2, r = lane >> 2;
                *reinterpret_cast<float2*>(st + r * SW + c) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                *reinterpret_cast<float2*>(st + (r + 8) * SW + c) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
            }
            __syncwarp();
#pragma unroll
            for (int e = lane; e < 16 * RUNS; e += 32) {
                const int r = e / RUNS, c8 = (e - r * RUNS) * 8;
                const int m = m0 + wm + mt * 16 + r, f = n0 + wn + c8;
                if (m < g.M && f < F) {
                    const float4 a0 = *reinterpret_cast<const float4*>(st + r * SW + c8);
                    const float4 a1 = *reinterpret_cast<const float4*>(st + r * SW + c8 + 4);
                    float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    if (has_bias) {
                        const float4 b0 = *reinterpret_cast<const float4*>(bias + f);
                        const float4 b1 = *reinterpret_cast<const float4*>(bias + f + 4);
                        v[0] += b0.x; v[1] += b0.y; v[2] += b0.z; v[3] += b0.w;
                        v[4] += b1.x; v[5] += b1.y; v[6] += b1.z; v[7] += b1.w;
                    }
                    if (has_res) {
                        size_t rp = (size_t)m;
                        if (rs) {
                            const int n = m / HWo, q = m - n * HWo;
                            const int oy = q / Wo, ox = q - oy * Wo;
                            rp = (size_t)(n * Hr + (oy >> rs)) * Wr + (ox >> rs);
                        }
                        const uint4 rv = *reinterpret_cast<const uint4*>(res + rp * F + f);
                        const unsigned w[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
                        for (int q = 0; q < 8; ++q) v[q] += h2f((h16)((w[q >> 1] >> ((q & 1) * 16)) & 0xffffu));
                    }
#pragma unroll
                    for (int q = 0; q < 8; ++q) v[q] = act_f(v[q], act);
                    if (OUT32) {
                        float4* o = reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + (size_t)m * F + f);
                        o[0] = make_float4(v[0], v[1], v[2], v[3]);
                        o[1] = make_float4(v[4], v[5], v[6], v[7]);
                    } else {
                        uint4 o;
                        o.x = pack2(v[0], v[1]);
                        o.y = pack2(v[2], v[3]);
                        o.z = pack2(v[4], v[5]);
                        o.w = pack2(v[6], v[7]);
                        *reinterpret_cast<uint4*>(reinterpret_cast<h16*>(out) + (size_t)m * F + f) = o;
                    }
                }
            }
            __syncwarp();
        }
        return;
    }
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = m0 + wm + mt * 16 + (lane >> 2) + h * 8;
            if (m >= g.M) continue;
            size_t rbase = 0;
            if (has_res) {
                const int n = m / HWo, r = m - n * HWo;
                const int oy = r / Wo, ox = r - oy * Wo;
                rbase = ((size_t)(n * Hr + (oy >> rs)) * Wr + (ox >> rs)) * F;
            }
#pragma unroll
            for (int nt = 0; nt < T::NT8; ++nt) {
                const int f = n0 + wn + nt * 8 + (lane & 3) * 2;
                if (f >= F) continue;
                float v0 = acc[mt][nt][2 * h], v1 = acc[mt][nt][2 * h + 1];
                if (has_bias) {
                    v0 += bias[f];
                    v1 += bias[f + 1];
                }
                if (has_res) {
                    const unsigned rv = *reinterpret_cast<const unsigned*>(res + rbase + f);
                    v0 += h2f((h16)(rv & 0xffffu));
                    v1 += h2f((h16)(rv >> 16));
                }
                v0 = act_f(v0, act);
                v1 = act_f(v1, act);
                if (OUT32) {
                    float* o = reinterpret_cast<float*>(out) + (size_t)m * F + f;
                    o[0] = v0;
                    o[1] = v1;
                } else {
                    *reinterpret_cast<unsigned*>(reinterpret_cast<h16*>(out) + (size_t)m * F + f) = pack2(v0, v1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- the heads
// Block (bx, head): pixels bx BM .. + BM, the head's 128 hidden channels. ho[h], hn[h]: first output channel and
// count of head h (n <= 8); w2 (sum hn) x 128 float16, b2 float32; out (M, CO) float32.
constexpr int HHID = 128, HPAD = HHID + 8;

template <int BM, int WARPS_M, int WARPS_N, int STAGES>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32)
heads_nhwc(const h16* __restrict__ in, const h16* __restrict__ wk, const float* __restrict__ b1,
           const h16* __restrict__ w2, const float* __restrict__ b2, float* __restrict__ out, int N, int H, int W,
           int cshift, int Kp, int CO, int ho0, int ho1, int ho2, int ho3, int ho4, int hn0, int hn1, int hn2,
           int hn3, int hn4) {
    typedef Tile<3, 3, BM, HHID, WARPS_M, WARPS_N, STAGES, 8> T;
    constexpr int NW = WARPS_M * WARPS_N;
    static_assert(BM % (16 * NW) == 0, "the hidden tile's 16-row slices shared evenly by the warps");
    extern __shared__ __align__(128) unsigned char smem_raw[];
    h16* smem = reinterpret_cast<h16*>(smem_raw);
    const int head = blockIdx.y;
    const int hoff = head == 0 ? ho0 : head == 1 ? ho1 : head == 2 ? ho2 : head == 3 ? ho3 : ho4;
    const int hcnt = head == 0 ? hn0 : head == 1 ? hn1 : head == 2 ? hn2 : head == 3 ? hn3 : hn4;
    const Geo g = make_geo(N, H, W, cshift, 5 * HHID, H, W, 1, 1, 9 << cshift, Kp);
    const int m0 = blockIdx.x * BM, n0 = head * HHID;
    float acc[T::MT][T::NT8][4];
    conv_mainloop<3, 3, BM, HHID, WARPS_M, WARPS_N, STAGES, 8>(in, wk, g, m0, n0, smem, acc);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp % WARPS_M) * T::WM, wn = (warp / WARPS_M) * T::WN;
    h16* hid = smem;                       // [BM][HPAD]
    h16* w2s = smem + BM * HPAD;           // [8][HPAD]
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = wm + mt * 16 + (lane >> 2) + h * 8;
#pragma unroll
            for (int nt = 0; nt < T::NT8; ++nt) {
                const int col = wn + nt * 8 + (lane & 3) * 2;
                float v0 = acc[mt][nt][2 * h] + b1[n0 + col], v1 = acc[mt][nt][2 * h + 1] + b1[n0 + col + 1];
                v0 = v0 > 0.0f ? v0 : 0.0f;
                v1 = v1 > 0.0f ? v1 : 0.0f;
                *reinterpret_cast<unsigned*>(hid + row * HPAD + col) = pack2(v0, v1);
            }
        }
    for (int e = tid; e < 8 * HHID; e += T::NT) {
        const int o = e / HHID, k = e - o * HHID;
        w2s[o * HPAD + k] = o < hcnt ? w2[(size_t)(hoff + o) * HHID + k] : (h16)0;
    }
    __syncthreads();
    const int M = N * H * W;
    for (int r0 = warp * 16; r0 < BM; r0 += NW * 16) {
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < HHID / 16; ++kk) {
            unsigned a[4], bb0, bb1;
            ldsm_x4(a, smem_u32(hid + (r0 + (lane & 15)) * HPAD + kk * 16 + (lane >> 4) * 8));
            ldsm_x2(bb0, bb1, smem_u32(w2s + (lane & 7) * HPAD + kk * 16 + ((lane >> 3) & 1) * 8));
            mma16816(c, a, bb0, bb1);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = m0 + r0 + (lane >> 2) + h * 8;
            if (m >= M) continue;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int o = (lane & 3) * 2 + q;
                if (o < hcnt) out[(size_t)m * CO + hoff + o] = c[2 * h + q] + b2[hoff + o];
            }
        }
    }
}

// --------------------------------------------------------------------------------------------- max-pool
// One thread per (output pixel, 8 channels); C a multiple of 8. A NaN wins (as kernels/pool.cu).
__global__ void maxpool3s2_nhwc(const h16* __restrict__ in, h16* __restrict__ out, int N, int H, int W, int C,
                                int Ho, int Wo) {
    const int C8 = C >> 3;
    const long long total = (long long)N * Ho * Wo * C8;
    for (long long q = blockIdx.x * (long long)blockDim.x + threadIdx.x; q < total;
         q += (long long)gridDim.x * blockDim.x) {
        const int c8 = (int)(q % C8);
        const long long pix = q / C8;
        const int ox = (int)(pix % Wo);
        const long long t = pix / Wo;
        const int oy = (int)(t % Ho);
        const int n = (int)(t / Ho);
        float best[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) best[e] = __int_as_float(0xff800000);
        for (int i = 0; i < 3; ++i) {
            const int iy = 2 * oy - 1 + i;
            if (iy < 0 || iy >= H) continue;
            for (int j = 0; j < 3; ++j) {
                const int ix = 2 * ox - 1 + j;
                if (ix < 0 || ix >= W) continue;
                const uint4 v = *reinterpret_cast<const uint4*>(in + ((size_t)(n * H + iy) * W + ix) * C + c8 * 8);
                const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float f = h2f((h16)((w[e >> 1] >> ((e & 1) * 16)) & 0xffffu));
                    if (f > best[e] || f != f) best[e] = f;
                }
            }
        }
        uint4 o;
        o.x = pack2(best[0], best[1]);
        o.y = pack2(best[2], best[3]);
        o.z = pack2(best[4], best[5]);
        o.w = pack2(best[6], best[7]);
        *reinterpret_cast<uint4*>(out + ((size_t)(n * Ho + oy) * Wo + ox) * C + c8 * 8) = o;
    }
}

// --------------------------------------------------------------------------------------------- colour
// yuv: picture b at yuv + b pic_stride: Y (W x H), U, V ((W/2) x (H/2)), packed. coef: 6 int32 per picture,
// course/io/yuv.swscale_coefficients' (yc, yoff, vr, ub, ug, vg). ms: mean r, g, b, std r, g, b (float32).
// out (B, Hp, Wp, 4) float16. W and H even.
__global__ void yuv_norm_nhwc4(const unsigned char* __restrict__ yuv, long long pic_stride,
                               const int* __restrict__ coef, const float* __restrict__ ms, h16* __restrict__ out,
                               int B, int H, int W, int Hp, int Wp) {
    const long long total = (long long)B * Hp * Wp;
    for (long long q = blockIdx.x * (long long)blockDim.x + threadIdx.x; q < total;
         q += (long long)gridDim.x * blockDim.x) {
        const int x = (int)(q % Wp);
        const long long t = q / Wp;
        const int y = (int)(t % Hp);
        const int b = (int)(t / Hp);
        uint2 o;
        o.x = 0u;
        o.y = 0u;
        if (y < H && x < W) {
            const unsigned char* Y = yuv + b * pic_stride;
            const unsigned char* U = Y + (size_t)W * H;
            const unsigned char* V = U + (size_t)(W >> 1) * (H >> 1);
            const int* c = coef + 6 * b;
            const int yv = Y[(size_t)y * W + x];
            const size_t ci = (size_t)(y >> 1) * (W >> 1) + (x >> 1);
            const int u = (int)U[ci] * 8 - 1024, v = (int)V[ci] * 8 - 1024;
            const int ty = ((yv * 8 - c[1]) * c[0]) >> 16;
            int R = ty + ((v * c[2]) >> 16);
            int G = ty + ((u * c[4]) >> 16) + ((v * c[5]) >> 16);
            int Bc = ty + ((u * c[3]) >> 16);
            R = R < 0 ? 0 : (R > 255 ? 255 : R);
            G = G < 0 ? 0 : (G > 255 ? 255 : G);
            Bc = Bc < 0 ? 0 : (Bc > 255 ? 255 : Bc);
            const float r = __fdiv_rn(__fsub_rn(__fdiv_rn((float)R, 255.0f), ms[0]), ms[3]);
            const float gg = __fdiv_rn(__fsub_rn(__fdiv_rn((float)G, 255.0f), ms[1]), ms[4]);
            const float bb = __fdiv_rn(__fsub_rn(__fdiv_rn((float)Bc, 255.0f), ms[2]), ms[5]);
            o.x = pack2(r, gg);
            o.y = pack2(bb, 0.0f);
        }
        *reinterpret_cast<uint2*>(out + q * 4) = o;
    }
}

// ---------------------------------------------------------------------------------------------- utility
__global__ void fill_u32(unsigned* __restrict__ p, unsigned v, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = v;
}

}  // namespace eng
