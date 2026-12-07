// Ragged convolutions: the inference convolution of kernels/infer.cu (conv_nhwc) computed on a list of output blocks
// of many pictures at once, in float16, INT8 or FP8 (e4m3) on the tensor cores (course/engine/ragged.py launches
// them; it states the layouts, the quantisation and the NumPy references). No header is included: conversions,
// the tensor-core GEMMs, ldmatrix and cp.async are PTX, so the cubin depends only on this source, the options and
// NVRTC (the plan rule of course/engine/plan.py).
//
// A launch serves "slots": pictures with their own sizes and weights (one record of SLOT_N int32 each, offsets in
// elements of the launch's buffers), and a device-side list of blocks: uint32 (slot << 20) | (by << 10) | bx, the
// output pixels [by BH, by BH + BH) x [bx BW, bx BW + BW). Block x of the grid takes list entries blockIdx.x,
// + gridDim.x, ... below *count. Every output element is computed by one block of threads in a fixed order: K tiles
// in order, two tensor-core steps each (float16: k16 m16n8k16; 8-bit: k32 m16n8k32), so a pixel's value does not
// depend on which other pixels share its block. In float16 this is conv_nhwc's exact arithmetic (the same bits).
// Blocks of threads take list entries from a counter (*next, zero before the launch; integer atomics decide only
// which block of threads computes an entry, never a value), so a grid of any size is balanced.
//
//   rconv<..., KIND, OUT>   KIND 0 float16 (accumulate float32), 1 u8 x s8, 2 s8 x s8 (int32), 3 e4m3 x e4m3 (float32)
//                           OUT  0 float16, 1 float32, 2 u8, 3 s8, 4 e4m3
//   epilogue, float16:  v = act(acc + b[f] + r)                                       (conv_nhwc's order)
//   epilogue, 8-bit:    v = act(((float) acc * m[f] + b[f]) + (float) r * s_res)      (each step rounded once)
//                       q = clamp(round_even(v * inv_out)) for u8 / s8; e4m3 of (v * inv_out): to nearest even,
//                       saturating
//   residual formats (res_fmt): 0 float16, 2 u8, 3 s8, 4 e4m3 (an 8-bit residual is dequantised with s_res)
namespace eng {

typedef unsigned short h16;
typedef unsigned char u8;

__device__ __forceinline__ float rc_h2f(h16 v) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
    return f;
}
__device__ __forceinline__ h16 rc_f2h(float f) {
    h16 v;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(v) : "f"(f));
    return v;
}
__device__ __forceinline__ unsigned rc_pack2(float a, float b) {
    return (unsigned)rc_f2h(a) | ((unsigned)rc_f2h(b) << 16);
}
// e4m3 (S.EEEE.MMM, bias 7, no infinities, S.1111.111 NaN) in integer arithmetic: ptxas refuses the cvt forms with
// .e4m3x2 below sm_90, and these give the NumPy codec's bits (ragged.e4m3_encode / e4m3_decode).
// float -> e4m3: round to nearest, ties to the even code, |x| saturated at 448, the sign kept, NaN -> 0x7f
__device__ __forceinline__ unsigned rc_e4m3(float x) {
    const unsigned u = __float_as_uint(x);
    const unsigned sign = (u >> 24) & 0x80u;
    const unsigned ua = u & 0x7fffffffu;
    if (ua > 0x7f800000u) return 0x7fu;                     // NaN
    const float a = __uint_as_float(ua);
    if (a >= 448.0f) return sign | 0x7eu;
    if (a < 0.015625f) {                                     // below 2^-6: steps of 2^-9 (code 8 is 2^-6 itself)
        const int m = __float2int_rn(a * 512.0f);            // exact scaling, then round half to even
        return sign | (unsigned)m;
    }
    int e = (int)(ua >> 23) - 127;                           // -6 .. 8
    unsigned keep = (ua >> 20) & 7u, rest = ua & 0xfffffu;
    if (rest > 0x80000u || (rest == 0x80000u && (keep & 1u))) {
        if (++keep == 8u) {
            keep = 0u;
            ++e;
        }
    }
    if (e > 8 || (e == 8 && keep == 7u)) return sign | 0x7eu;
    return sign | ((unsigned)(e + 7) << 3) | keep;
}
// two e4m3 bytes: a in the high byte, b in the low one
__device__ __forceinline__ unsigned rc_e4m3x2(float a, float b) { return (rc_e4m3(a) << 8) | rc_e4m3(b); }
// one e4m3 byte -> float (exact)
__device__ __forceinline__ float rc_e4m3f(unsigned byte) {
    const unsigned s = byte & 0x80u, e = (byte >> 3) & 15u, m = byte & 7u;
    float v;
    if (e == 0u) v = (float)m * 0.001953125f;
    else if (e == 15u && m == 7u) v = __uint_as_float(0x7fc00000u);
    else v = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return s ? -v : v;
}
__device__ __forceinline__ unsigned rc_smem(const void* p) {
    unsigned long long a;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
    return (unsigned)a;
}
template <int BYTES>
__device__ __forceinline__ void rc_cp_async(unsigned dst, const void* src, bool ok) {
    if (BYTES == 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
    else if (BYTES == 8)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 8 : 0));
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void rc_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void rc_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void rc_ldsm_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void rc_ldsm_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}

template <int KIND> struct RAcc { typedef float T; };
template <> struct RAcc<1> { typedef int T; };
template <> struct RAcc<2> { typedef int T; };

// D += A B: KIND 0 m16n8k16 f16 (float accumulators), 1 m16n8k32 u8 x s8, 2 s8 x s8 (int32), 3 e4m3 (float)
template <int KIND> __device__ __forceinline__ void rc_mma(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                                           unsigned b1);
template <> __device__ __forceinline__ void rc_mma<0>(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <> __device__ __forceinline__ void rc_mma<3>(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int KIND> __device__ __forceinline__ void rc_mmai(int (&c)[4], const unsigned (&a)[4], unsigned b0,
                                                            unsigned b1);
template <> __device__ __forceinline__ void rc_mmai<1>(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <> __device__ __forceinline__ void rc_mmai<2>(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float rc_act(float v, int act) {
    if (act == 1) return v * (1.0f / (1.0f + __expf(-v)));   // SiLU as kernels/infer.cu
    if (act == 2) return v > 0.0f ? v : 0.0f;
    return v;
}

constexpr int RSLOT_N = 12;
enum { RS_IN = 0, RS_OUT = 1, RS_RES = 2, RS_W = 3, RS_B = 4, RS_H = 5, RS_WD = 6, RS_HO = 7, RS_WO = 8, RS_M = 9,
       RS_QOUT = 10, RS_QRES = 11 };

// Shared tiles per stage: A [BM][64 bytes] and B [BN][64 bytes] (32 float16 or 64 8-bit values of k), 16-byte unit u
// of row r stored at u ^ ((r >> 1) & 3), as infer.cu.
template <int BH, int BW, int BN, int WARPS_M, int WARPS_N, int STAGES, int VECB, int ES>
struct RT {
    static constexpr int BM = BH * BW;
    static constexpr int NT = WARPS_M * WARPS_N * 32;
    static constexpr int ROWB = 64;                         // bytes of k a row holds per stage
    static constexpr int BKE = ROWB / ES;                   // elements of k per stage
    static constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
    static constexpr int MT = WM / 16, NT8 = WN / 8;
    static constexpr int CPR = ROWB / VECB;
    static constexpr int A_RPP = NT / CPR;
    static constexpr int A_PASSES = BM / A_RPP;
    static constexpr int B_RPP = NT / 4;
    static constexpr int B_PASSES = (BN + B_RPP - 1) / B_RPP;
    static constexpr int STAGE = (BM + BN) * ROWB;          // bytes per stage
    static constexpr int SMEM = STAGES * STAGE;
    static_assert(WM % 16 == 0 && WN % 8 == 0 && (NT8 == 1 || NT8 % 2 == 0), "warp tile");
    static_assert(NT % CPR == 0 && BM % A_RPP == 0, "A loader");
    static_assert(VECB == 16 || VECB == 8 || VECB == 4, "VECB");
};

template <int KH, int KW, int BH, int BW, int BN, int WARPS_M, int WARPS_N, int STAGES, int VECB, int KIND>
__device__ __forceinline__ void rc_mainloop(const u8* __restrict__ in, const u8* __restrict__ wk, int H, int W,
                                            int cshift, int F, int Ho, int Wo, int S, int P, int K, int Kp, int by,
                                            int bx, int n0, u8* smem,
                                            typename RAcc<KIND>::T (&acc)[BH * BW / WARPS_M / 16]
                                                                        [BN / WARPS_N / 8][4]) {
    constexpr int ES = KIND == 0 ? 2 : 1;
    typedef RT<BH, BW, BN, WARPS_M, WARPS_N, STAGES, VECB, ES> T;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp % WARPS_M) * T::WM, wn = (warp / WARPS_M) * T::WN;
    const int C = 1 << cshift;
#pragma unroll
    for (int a = 0; a < T::MT; ++a)
#pragma unroll
        for (int b = 0; b < T::NT8; ++b)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[a][b][e] = 0;
    const int aq = tid % T::CPR, ar0 = tid / T::CPR;
    int a_iy[T::A_PASSES], a_ix[T::A_PASSES];
    bool a_ok[T::A_PASSES];
#pragma unroll
    for (int p = 0; p < T::A_PASSES; ++p) {
        const int r = ar0 + p * T::A_RPP;
        const int oy = by * BH + r / BW, ox = bx * BW + r % BW;
        a_ok[p] = oy < Ho && ox < Wo;
        a_iy[p] = oy * S - P;
        a_ix[p] = ox * S - P;
    }
    const int bq = tid & 3, br0 = tid >> 2;
    const int KT = Kp / T::BKE;
    auto load_stage = [&](int stage, int kt) {
        u8* As = smem + stage * T::STAGE;
        u8* Bs = As + T::BM * T::ROWB;
        const int k0 = kt * T::BKE;
        const int k = k0 + aq * (VECB / ES);
        const int tap = k >> cshift, c = k & (C - 1);
        const int i = tap / KW, j = tap - i * KW;
        const bool kin = k < K;
        const int unit = (aq * VECB) >> 4, sub = (aq * VECB) & 15;
#pragma unroll
        for (int p = 0; p < T::A_PASSES; ++p) {
            const int row = ar0 + p * T::A_RPP;
            const int iy = a_iy[p] + i, ix = a_ix[p] + j;
            const bool ok = kin && a_ok[p] && (unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W;
            const u8* src = ok ? in + (((size_t)(iy * W + ix) << cshift) + c) * ES : in;
            rc_cp_async<VECB>(rc_smem(As + row * T::ROWB + ((unit ^ ((row >> 1) & 3)) << 4) + sub), src, ok);
        }
#pragma unroll
        for (int p = 0; p < T::B_PASSES; ++p) {
            const int row = br0 + p * T::B_RPP;
            if (T::B_PASSES * T::B_RPP == BN || row < BN) {
                const int f = n0 + row;
                const bool ok = f < F;
                const u8* src = ok ? wk + ((size_t)f * Kp + k0) * ES + bq * 16 : wk;
                rc_cp_async<16>(rc_smem(Bs + row * T::ROWB + ((bq ^ ((row >> 1) & 3)) << 4)), src, ok);
            }
        }
    };
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load_stage(s, s);
        rc_commit();
    }
    for (int kt = 0; kt < KT; ++kt) {
        rc_wait<STAGES - 2>();
        __syncthreads();
        {
            const int nk = kt + STAGES - 1;
            if (nk < KT) load_stage(nk % STAGES, nk);
            rc_commit();
        }
        const u8* As = smem + (kt % STAGES) * T::STAGE;
        const u8* Bs = As + T::BM * T::ROWB;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned af[T::MT][4], bf[T::NT8][2];
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt) {
                const int row = wm + mt * 16 + (lane & 15);
                const int u = kk * 2 + (lane >> 4);
                rc_ldsm_x4(af[mt], rc_smem(As + row * T::ROWB + ((u ^ ((row >> 1) & 3)) << 4)));
            }
            if (T::NT8 == 1) {
                const int row = wn + (lane & 7);
                const int u = kk * 2 + ((lane >> 3) & 1);
                rc_ldsm_x2(bf[0][0], bf[0][1], rc_smem(Bs + row * T::ROWB + ((u ^ ((row >> 1) & 3)) << 4)));
            } else {
#pragma unroll
                for (int np = 0; np < T::NT8 / 2; ++np) {
                    const int row = wn + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int u = kk * 2 + ((lane >> 3) & 1);
                    unsigned r[4];
                    rc_ldsm_x4(r, rc_smem(Bs + row * T::ROWB + ((u ^ ((row >> 1) & 3)) << 4)));
                    bf[2 * np][0] = r[0];
                    bf[2 * np][1] = r[1];
                    bf[2 * np + 1][0] = r[2];
                    bf[2 * np + 1][1] = r[3];
                }
            }
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < T::NT8; ++nt) {
                    if constexpr (KIND == 0) rc_mma<0>(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1]);
                    else if constexpr (KIND == 3) rc_mma<3>(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1]);
                    else rc_mmai<KIND>(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1]);
                }
        }
    }
    rc_wait<0>();
    __syncthreads();
}

// the residual value of channel f at element index i of the residual map, dequantised
__device__ __forceinline__ float rc_res(const u8* __restrict__ res, size_t i, int fmt, float s_res) {
    if (fmt == 0) return rc_h2f(reinterpret_cast<const h16*>(res)[i]);
    if (fmt == 2) return __fmul_rn((float)res[i], s_res);
    if (fmt == 3) return __fmul_rn((float)(signed char)res[i], s_res);
    return __fmul_rn(rc_e4m3f(res[i]), s_res);
}

// the epilogue of one output element before the store: float16 kernels as conv_nhwc, 8-bit ones scaled
template <int KIND>
__device__ __forceinline__ float rc_value(typename RAcc<KIND>::T a, float m, float b, bool has_bias, bool has_res,
                                          float r, int act) {
    float v;
    if (KIND == 0) {
        v = (float)a;
        if (has_bias) v += b;
        if (has_res) v += r;
    } else {
        v = __fadd_rn(__fmul_rn((float)a, m), b);
        if (has_res) v = __fadd_rn(v, r);
    }
    return rc_act(v, act);
}

__device__ __forceinline__ unsigned rc_q8(float v, float inv, int sgn) {
    int q = __float2int_rn(__fmul_rn(v, inv));
    if (sgn) q = q < -127 ? -127 : (q > 127 ? 127 : q);
    else q = q < 0 ? 0 : (q > 255 ? 255 : q);
    return (unsigned)q & 0xffu;
}

template <int KH, int KW, int BH, int BW, int BN, int WARPS_M, int WARPS_N, int STAGES, int VECB, int KIND, int OUT>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32)
rconv(const u8* __restrict__ in, const u8* __restrict__ wk, const float* __restrict__ bias,
      const float* __restrict__ scale, const u8* __restrict__ res, u8* __restrict__ out, const int* __restrict__ slots,
      const unsigned* __restrict__ blocks, const int* __restrict__ count, int* __restrict__ next, int cshift, int F,
      int S, int P, int K, int Kp, int has_bias, int has_res, int res_fmt, int rs, int act) {
    constexpr int ES = KIND == 0 ? 2 : 1;
    typedef RT<BH, BW, BN, WARPS_M, WARPS_N, STAGES, VECB, ES> T;
    typedef typename RAcc<KIND>::T AT;
    constexpr int OB = OUT == 0 ? 2 : (OUT == 1 ? 4 : 1);    // output bytes per element
    constexpr int RB_F16 = 2;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    const int n = *count;
    const int n0 = blockIdx.y * BN;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wm = (warp % WARPS_M) * T::WM, wn = (warp / WARPS_M) * T::WN;
    const int RES_B = res_fmt == 0 ? RB_F16 : 1;
    __shared__ int s_t;
    for (;;) {
        if (threadIdx.x == 0) s_t = atomicAdd(next + blockIdx.y, 1);
        __syncthreads();
        const int t = s_t;
        __syncthreads();
        if (t >= n) break;
        const unsigned e = blocks[t];
        const int slot = (int)(e >> 20), by = (int)((e >> 10) & 1023u), bx = (int)(e & 1023u);
        const int* sr = slots + slot * RSLOT_N;
        const int H = sr[RS_H], W = sr[RS_WD], Ho = sr[RS_HO], Wo = sr[RS_WO];
        AT acc[T::MT][T::NT8][4];
        rc_mainloop<KH, KW, BH, BW, BN, WARPS_M, WARPS_N, STAGES, VECB, KIND>(
            in + (size_t)sr[RS_IN] * ES, wk + (size_t)sr[RS_W] * ES, H, W, cshift, F, Ho, Wo, S, P, K, Kp, by, bx, n0,
            smem_raw, acc);
        const float* sb = bias + sr[RS_B];
        const float* sm = scale + sr[RS_M];
        const float inv_out = __int_as_float(sr[RS_QOUT]), s_res = __int_as_float(sr[RS_QRES]);
        const u8* srs = res + (size_t)sr[RS_RES] * RES_B;
        u8* so = out + (size_t)sr[RS_OUT] * OB;
        const int Wr = Wo >> rs;
        if ((F & 7) == 0) {
            // staged through shared memory, as infer.cu: each lane finishes runs of 8 channels of one pixel
            constexpr int SW = T::WN + 4;
            constexpr int RUNS = T::WN / 8;
            AT* st = reinterpret_cast<AT*>(smem_raw) + warp * 16 * SW;
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt) {
#pragma unroll
                for (int nt = 0; nt < T::NT8; ++nt) {
                    const int c = nt * 8 + (lane & 3) * 2, r = lane >> 2;
                    st[r * SW + c] = acc[mt][nt][0];
                    st[r * SW + c + 1] = acc[mt][nt][1];
                    st[(r + 8) * SW + c] = acc[mt][nt][2];
                    st[(r + 8) * SW + c + 1] = acc[mt][nt][3];
                }
                __syncwarp();
#pragma unroll
                for (int ee = lane; ee < 16 * RUNS; ee += 32) {
                    const int r = ee / RUNS, c8 = (ee - r * RUNS) * 8;
                    const int row = wm + mt * 16 + r;
                    const int oy = by * BH + row / BW, ox = bx * BW + row % BW;
                    const int f = n0 + wn + c8;
                    if (oy < Ho && ox < Wo && f < F) {
                        const size_t rp = ((size_t)(oy >> rs) * Wr + (ox >> rs)) * F + f;
                        float rv[8];
                        if (has_res) {      // one vector load of the 8 residual values, then their format
                            if (res_fmt == 0) {
                                const uint4 w4 = *reinterpret_cast<const uint4*>(srs + rp * 2);
                                const unsigned w[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
                                for (int q = 0; q < 8; ++q)
                                    rv[q] = rc_h2f((h16)((w[q >> 1] >> ((q & 1) * 16)) & 0xffffu));
                            } else {
                                const uint2 w2 = *reinterpret_cast<const uint2*>(srs + rp);
#pragma unroll
                                for (int q = 0; q < 8; ++q) {
                                    const unsigned b = ((q < 4 ? w2.x : w2.y) >> ((q & 3) * 8)) & 0xffu;
                                    const float raw = res_fmt == 2 ? (float)b : res_fmt == 3 ? (float)(signed char)b
                                                                                               : rc_e4m3f(b);
                                    rv[q] = __fmul_rn(raw, s_res);
                                }
                            }
                        }
                        float v[8];
#pragma unroll
                        for (int q = 0; q < 8; ++q)
                            v[q] = rc_value<KIND>(st[r * SW + c8 + q], KIND ? sm[f + q] : 0.0f, has_bias ? sb[f + q]
                                                  : 0.0f, has_bias != 0, has_res != 0, has_res ? rv[q] : 0.0f, act);
                        const size_t op = ((size_t)oy * Wo + ox) * F + f;
                        if (OUT == 0) {
                            uint4 o;
                            o.x = rc_pack2(v[0], v[1]);
                            o.y = rc_pack2(v[2], v[3]);
                            o.z = rc_pack2(v[4], v[5]);
                            o.w = rc_pack2(v[6], v[7]);
                            *reinterpret_cast<uint4*>(so + op * 2) = o;
                        } else if (OUT == 1) {
                            float4* o = reinterpret_cast<float4*>(so + op * 4);
                            o[0] = make_float4(v[0], v[1], v[2], v[3]);
                            o[1] = make_float4(v[4], v[5], v[6], v[7]);
                        } else if (OUT == 4) {
                            uint2 o;
                            o.x = (rc_e4m3x2(__fmul_rn(v[1], inv_out), __fmul_rn(v[0], inv_out))) |
                                  (rc_e4m3x2(__fmul_rn(v[3], inv_out), __fmul_rn(v[2], inv_out)) << 16);
                            o.y = (rc_e4m3x2(__fmul_rn(v[5], inv_out), __fmul_rn(v[4], inv_out))) |
                                  (rc_e4m3x2(__fmul_rn(v[7], inv_out), __fmul_rn(v[6], inv_out)) << 16);
                            *reinterpret_cast<uint2*>(so + op) = o;
                        } else {
                            const int sg = OUT == 3;
                            uint2 o;
                            o.x = rc_q8(v[0], inv_out, sg) | (rc_q8(v[1], inv_out, sg) << 8) |
                                  (rc_q8(v[2], inv_out, sg) << 16) | (rc_q8(v[3], inv_out, sg) << 24);
                            o.y = rc_q8(v[4], inv_out, sg) | (rc_q8(v[5], inv_out, sg) << 8) |
                                  (rc_q8(v[6], inv_out, sg) << 16) | (rc_q8(v[7], inv_out, sg) << 24);
                            *reinterpret_cast<uint2*>(so + op) = o;
                        }
                    }
                }
                __syncwarp();
            }
        } else {
            // pairs of channels straight from the accumulators (an output width that is not a multiple of 8)
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = wm + mt * 16 + (lane >> 2) + h * 8;
                    const int oy = by * BH + row / BW, ox = bx * BW + row % BW;
                    if (oy >= Ho || ox >= Wo) continue;
                    const size_t rb = ((size_t)(oy >> rs) * Wr + (ox >> rs)) * F;
#pragma unroll
                    for (int nt = 0; nt < T::NT8; ++nt) {
                        const int f = n0 + wn + nt * 8 + (lane & 3) * 2;
                        if (f >= F) continue;
                        float v[2];
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            const float rv = has_res ? rc_res(srs, rb + f + q, res_fmt, s_res) : 0.0f;
                            v[q] = rc_value<KIND>(acc[mt][nt][2 * h + q], KIND ? sm[f + q] : 0.0f,
                                                  has_bias ? sb[f + q] : 0.0f, has_bias != 0, has_res != 0, rv, act);
                        }
                        const size_t op = ((size_t)oy * Wo + ox) * F + f;
                        if (OUT == 0) {
                            *reinterpret_cast<unsigned*>(so + op * 2) = rc_pack2(v[0], v[1]);
                        } else if (OUT == 1) {
                            float* o = reinterpret_cast<float*>(so + op * 4);
                            o[0] = v[0];
                            o[1] = v[1];
                        } else if (OUT == 4) {
                            *reinterpret_cast<unsigned short*>(so + op) =
                                (unsigned short)rc_e4m3x2(__fmul_rn(v[1], inv_out), __fmul_rn(v[0], inv_out));
                        } else {
                            const int sg = OUT == 3;
                            *reinterpret_cast<unsigned short*>(so + op) =
                                (unsigned short)(rc_q8(v[0], inv_out, sg) | (rc_q8(v[1], inv_out, sg) << 8));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------- 2:4 sparse
// The float16 convolution with 2:4 structured-sparse weights on the sparse tensor cores (mma.sp m16n8k32): the GEMM
// is transposed so the weights are the sparse operand: D (16 output channels x 8 pixels) += W (16 x 32 k, compressed
// to 16 x 16 with 2-bit indices) * X (32 k x 8 pixels). The host packs every layer's weights in the lanes' register
// order (ragged.sparse_pack): per block of 16 output channels rb and step of 32 k ks, 32 lanes x (uint4 of compressed
// values, uint32 metadata); the kernel loads them straight into registers, so the fragment and metadata layouts live
// in one place (the packer, checked by a probe of the instruction on our card). The
// pixels' im2col tile in shared memory is the dense kernel's (64 x 32 float16 a stage, the same swizzle), read with
// ldmatrix as the B operand. Blocks of threads take list entries from a counter as rconv. SEL: the sparsity selector.
// Sums: 16 products per instruction in the hardware's order, so the bits differ from the dense kernel on the same
// (zero-filled) weights; the quality gate is the network's (train/efficiency/sparse.py).
template <int KH, int KW, int BH, int BW, int NRB, int STAGES, int VECB, int OUT, int SEL>
__global__ void __launch_bounds__(128)
rconv_sp(const u8* __restrict__ in, const u8* __restrict__ wk, const float* __restrict__ bias,
         const h16* __restrict__ res, u8* __restrict__ out, const int* __restrict__ slots,
         const unsigned* __restrict__ blocks, const int* __restrict__ count, int* __restrict__ next, int cshift,
         int F, int S, int P, int K, int Kp, int has_bias, int has_res, int rs, int act) {
    constexpr int BM = BH * BW;
    static_assert(BM == 64, "four warps of 16 pixels");
    constexpr int ROWB = 64, CPR = ROWB / VECB, NT = 128;
    constexpr int A_RPP = NT / CPR, A_PASSES = BM / A_RPP;
    constexpr int STAGE = BM * ROWB;
    constexpr int SW = NRB * 16 + 4;                       // staging row: the block's channels as float32
    extern __shared__ __align__(128) unsigned char smem_raw[];
    const int n = *count;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int C = 1 << cshift;
    const int KS = Kp / 32;
    __shared__ int s_t;
    for (;;) {
        if (tid == 0) s_t = atomicAdd(next, 1);
        __syncthreads();
        const int t = s_t;
        __syncthreads();
        if (t >= n) break;
        const unsigned e = blocks[t];
        const int slot = (int)(e >> 20), by = (int)((e >> 10) & 1023u), bx = (int)(e & 1023u);
        const int* sr = slots + slot * RSLOT_N;
        const int H = sr[RS_H], W = sr[RS_WD], Ho = sr[RS_HO], Wo = sr[RS_WO];
        const u8* sin = in + (size_t)sr[RS_IN] * 2;
        const uint4* wp = reinterpret_cast<const uint4*>(wk) + sr[RS_W];
        const unsigned* mp = reinterpret_cast<const unsigned*>(wp + (size_t)NRB * KS * 32);
        // the pixels' rows of the im2col tile
        const int aq = tid % CPR, ar0 = tid / CPR;
        int a_iy[A_PASSES], a_ix[A_PASSES];
        bool a_ok[A_PASSES];
#pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int r = ar0 + p * A_RPP;
            const int oy = by * BH + r / BW, ox = bx * BW + r % BW;
            a_ok[p] = oy < Ho && ox < Wo;
            a_iy[p] = oy * S - P;
            a_ix[p] = ox * S - P;
        }
        auto load_stage = [&](int stage, int ks) {
            u8* Bs = smem_raw + stage * STAGE;
            const int k = ks * 32 + aq * (VECB / 2);
            const int tap = k >> cshift, c = k & (C - 1);
            const int i = tap / KW, j = tap - i * KW;
            const bool kin = k < K;
            const int unit = (aq * VECB) >> 4, sub = (aq * VECB) & 15;
#pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                const int row = ar0 + p * A_RPP;
                const int iy = a_iy[p] + i, ix = a_ix[p] + j;
                const bool ok = kin && a_ok[p] && (unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W;
                const u8* src = ok ? sin + (((size_t)(iy * W + ix) << cshift) + c) * 2 : sin;
                rc_cp_async<VECB>(rc_smem(Bs + row * ROWB + ((unit ^ ((row >> 1) & 3)) << 4) + sub), src, ok);
            }
        };
        float acc[NRB][2][4];
#pragma unroll
        for (int rb = 0; rb < NRB; ++rb)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[rb][j][q] = 0.0f;
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < KS) load_stage(s, s);
            rc_commit();
        }
        for (int ks = 0; ks < KS; ++ks) {
            rc_wait<STAGES - 2>();
            __syncthreads();
            {
                const int nk = ks + STAGES - 1;
                if (nk < KS) load_stage(nk % STAGES, nk);
                rc_commit();
            }
            const u8* Bs = smem_raw + (ks % STAGES) * STAGE;
            unsigned bf[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = warp * 16 + j * 8 + (lane & 7);
                const int u = lane >> 3;
                rc_ldsm_x4(bf[j], rc_smem(Bs + row * ROWB + ((u ^ ((row >> 1) & 3)) << 4)));
            }
#pragma unroll
            for (int rb = 0; rb < NRB; ++rb) {
                const uint4 av = wp[((size_t)rb * KS + ks) * 32 + lane];
                const unsigned ev = mp[((size_t)rb * KS + ks) * 32 + lane];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float(&c)[4] = acc[rb][j];
                    asm volatile(
                        "mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                        "{%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, %13;\n"
                        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                        : "r"(av.x), "r"(av.y), "r"(av.z), "r"(av.w), "r"(bf[j][0]), "r"(bf[j][1]), "r"(bf[j][2]),
                          "r"(bf[j][3]), "r"(ev), "n"(SEL));
                }
            }
        }
        rc_wait<0>();
        __syncthreads();
        // epilogue: D rows are channels, columns pixels; staged as [pixel][channel] per warp, then runs of 8 channels
        float* st = reinterpret_cast<float*>(smem_raw) + warp * 16 * SW;
        const int g = lane >> 2, tq = lane & 3;
#pragma unroll
        for (int rb = 0; rb < NRB; ++rb)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int px = j * 8 + 2 * tq, ch = rb * 16 + g;
                st[px * SW + ch] = acc[rb][j][0];
                st[(px + 1) * SW + ch] = acc[rb][j][1];
                st[px * SW + ch + 8] = acc[rb][j][2];
                st[(px + 1) * SW + ch + 8] = acc[rb][j][3];
            }
        __syncwarp();
        const float* sb = bias + sr[RS_B];
        const h16* srs = res + sr[RS_RES];
        u8* so = out + (size_t)sr[RS_OUT] * (OUT == 1 ? 4 : 2);
        const int Wr = Wo >> rs;
        const int RUNS = (F + 7) >> 3;
        for (int ee = lane; ee < 16 * RUNS; ee += 32) {
            const int r = ee / RUNS, c8 = (ee - r * RUNS) * 8;
            const int row = warp * 16 + r;
            const int oy = by * BH + row / BW, ox = bx * BW + row % BW;
            if (oy >= Ho || ox >= Wo) continue;
            const size_t rp = ((size_t)(oy >> rs) * Wr + (ox >> rs)) * F + c8;
            const size_t op = ((size_t)oy * Wo + ox) * F + c8;
            const int nc = F - c8 < 8 ? F - c8 : 8;
            float v[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (q >= nc) {
                    v[q] = 0.0f;
                    continue;
                }
                float x = st[r * SW + c8 + q];
                if (has_bias) x += sb[c8 + q];
                if (has_res) x += rc_h2f(srs[rp + q]);
                v[q] = rc_act(x, act);
            }
            if (OUT == 1) {
                float* o = reinterpret_cast<float*>(so) + op;
                for (int q = 0; q < nc; ++q) o[q] = v[q];
            } else if (nc == 8) {
                uint4 o;
                o.x = rc_pack2(v[0], v[1]);
                o.y = rc_pack2(v[2], v[3]);
                o.z = rc_pack2(v[4], v[5]);
                o.w = rc_pack2(v[6], v[7]);
                *reinterpret_cast<uint4*>(so + op * 2) = o;
            } else {
                h16* o = reinterpret_cast<h16*>(so) + op;
                for (int q = 0; q < nc; ++q) o[q] = rc_f2h(v[q]);
            }
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------ direct (CUDA cores)
// Narrow layers on the CUDA cores: one thread per output pixel holds all F channels in registers and adds the
// products in k order (taps row-major, then channels) with one float32 FMA each; the products of float16 values are
// exact in float32, so ref_direct (NumPy, float32 in the same order) gives the same bits. The weights (the folded
// float16 matrix widened to float32, [k][F]) of each group's network sit in shared memory, reloaded only when the
// group's entry belongs to another network. 256 threads: four 8 x 8 blocks of the list at a time (a counter).
// Epilogue: v = act(acc + b[f] + r) as conv_nhwc.
template <int KH, int KW, int F, int CIN, int OUT32>
__global__ void __launch_bounds__(256)
rconv_d(const h16* __restrict__ in, const float* __restrict__ wf, const float* __restrict__ bias,
        const h16* __restrict__ res, void* __restrict__ out, const int* __restrict__ slots,
        const unsigned* __restrict__ blocks, const int* __restrict__ count, int* __restrict__ next, int S, int P,
        int has_bias, int has_res, int rs, int act) {
    constexpr int K = KH * KW * CIN;
    constexpr int FV = (F + 3) / 4;                       // float4 rows of the [k][F] weights (padded to 4)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float4* wsm = reinterpret_cast<float4*>(smem_raw);    // 4 groups x K x FV float4
    __shared__ int s_t, s_w[4];
    const int n = *count;
    const int grp = threadIdx.x >> 6, px = threadIdx.x & 63;
    float4* wg = wsm + grp * K * FV;
    if (px == 0) s_w[grp] = -1;
    for (;;) {
        if (threadIdx.x == 0) s_t = atomicAdd(next, 4);
        __syncthreads();
        const int t0 = s_t;
        __syncthreads();
        if (t0 >= n) break;
        const int t = t0 + grp;
        if (t >= n) continue;
        const unsigned e = blocks[t];
        const int slot = (int)(e >> 20), by = (int)((e >> 10) & 1023u), bx = (int)(e & 1023u);
        const int* sr = slots + slot * RSLOT_N;
        const int H = sr[RS_H], W = sr[RS_WD], Ho = sr[RS_HO], Wo = sr[RS_WO];
        const int woff = sr[RS_W];
        if (s_w[grp] != woff) {                           // this group's network: its weights into shared memory
            const float4* src = reinterpret_cast<const float4*>(wf + woff);
            for (int q = px; q < K * FV; q += 64) wg[q] = src[q];
            __syncwarp(0xffffffffu);
            if (px == 0) s_w[grp] = woff;
        }
        // all 64 threads of the group must see the weights: the group's two warps synchronise through a named barrier
        asm volatile("bar.sync %0, 64;" ::"r"(grp + 1));
        const int oy = by * 8 + (px >> 3), ox = bx * 8 + (px & 7);
        if (oy < Ho && ox < Wo) {
            float acc[FV * 4];
#pragma unroll
            for (int f = 0; f < FV * 4; ++f) acc[f] = 0.0f;
            const h16* sin = in + sr[RS_IN];
#pragma unroll
            for (int i = 0; i < KH; ++i) {
                const int iy = oy * S - P + i;
                if ((unsigned)iy >= (unsigned)H) continue;
#pragma unroll
                for (int j = 0; j < KW; ++j) {
                    const int ix = ox * S - P + j;
                    if ((unsigned)ix >= (unsigned)W) continue;
                    const h16* xp = sin + ((size_t)iy * W + ix) * CIN;
                    float x[CIN];
                    if (CIN % 8 == 0) {
#pragma unroll
                        for (int c8 = 0; c8 < CIN; c8 += 8) {
                            const uint4 v = *reinterpret_cast<const uint4*>(xp + c8);
                            const unsigned w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                            for (int q = 0; q < 8; ++q)
                                x[c8 + q] = rc_h2f((h16)((w4[q >> 1] >> ((q & 1) * 16)) & 0xffffu));
                        }
                    } else {
                        const uint2 v = *reinterpret_cast<const uint2*>(xp);
                        const unsigned w2[2] = {v.x, v.y};
#pragma unroll
                        for (int q = 0; q < CIN; ++q) x[q] = rc_h2f((h16)((w2[q >> 1] >> ((q & 1) * 16)) & 0xffffu));
                    }
                    const float4* wk = wg + ((i * KW + j) * CIN) * FV;
#pragma unroll
                    for (int c = 0; c < CIN; ++c) {
#pragma unroll
                        for (int fv = 0; fv < FV; ++fv) {
                            const float4 w = wk[c * FV + fv];
                            acc[4 * fv] = fmaf(w.x, x[c], acc[4 * fv]);
                            acc[4 * fv + 1] = fmaf(w.y, x[c], acc[4 * fv + 1]);
                            acc[4 * fv + 2] = fmaf(w.z, x[c], acc[4 * fv + 2]);
                            acc[4 * fv + 3] = fmaf(w.w, x[c], acc[4 * fv + 3]);
                        }
                    }
                }
            }
            const float* sb = bias + sr[RS_B];
            const size_t rp = ((size_t)(oy >> rs) * (Wo >> rs) + (ox >> rs)) * F;
            const size_t op = ((size_t)oy * Wo + ox) * F;
            float v[FV * 4];
#pragma unroll
            for (int f = 0; f < F; ++f) {
                float a = acc[f];
                if (has_bias) a += sb[f];
                if (has_res) a += rc_h2f(res[sr[RS_RES] + rp + f]);
                v[f] = rc_act(a, act);
            }
            if (OUT32) {
                float* o = reinterpret_cast<float*>(out) + sr[RS_OUT] + op;
#pragma unroll
                for (int f = 0; f < F; ++f) o[f] = v[f];
            } else if (F % 8 == 0) {
                uint4* o = reinterpret_cast<uint4*>(reinterpret_cast<h16*>(out) + sr[RS_OUT] + op);
#pragma unroll
                for (int f8 = 0; f8 < F / 8; ++f8) {
                    uint4 q;
                    q.x = rc_pack2(v[8 * f8], v[8 * f8 + 1]);
                    q.y = rc_pack2(v[8 * f8 + 2], v[8 * f8 + 3]);
                    q.z = rc_pack2(v[8 * f8 + 4], v[8 * f8 + 5]);
                    q.w = rc_pack2(v[8 * f8 + 6], v[8 * f8 + 7]);
                    o[f8] = q;
                }
            } else {
                h16* o = reinterpret_cast<h16*>(out) + sr[RS_OUT] + op;
#pragma unroll
                for (int f = 0; f < F; ++f) o[f] = rc_f2h(v[f]);
            }
        }
    }
}

// INT8 on the CUDA cores (dp4a: four byte products added to an int32 a cycle): u8 or s8 activations, s8 weights as
// words [tap][4 channels][F], int32 sums (exact, so ref_conv8 gives the same bits), then rconv's 8-bit epilogue.
template <int SA>
__device__ __forceinline__ int rc_dp4a(unsigned a, unsigned b, int c) {
    int d;
    if (SA) asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    else asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

template <int KH, int KW, int F, int CIN, int SA, int OUT>
__global__ void __launch_bounds__(256)
rconv_dq(const u8* __restrict__ in, const unsigned* __restrict__ wq, const float* __restrict__ bias,
         const float* __restrict__ scale, const u8* __restrict__ res, u8* __restrict__ out,
         const int* __restrict__ slots, const unsigned* __restrict__ blocks, const int* __restrict__ count,
         int* __restrict__ next, int S, int P, int has_res, int res_fmt, int rs, int act) {
    constexpr int C4 = CIN / 4;
    constexpr int KW4 = KH * KW * C4;                    // words of k per output channel
    extern __shared__ __align__(16) unsigned char smem_raw[];
    unsigned* wsm = reinterpret_cast<unsigned*>(smem_raw);   // 4 groups x KW4 x F words
    __shared__ int s_t, s_w[4];
    const int n = *count;
    const int grp = threadIdx.x >> 6, px = threadIdx.x & 63;
    unsigned* wg = wsm + grp * KW4 * F;
    if (px == 0) s_w[grp] = -1;
    for (;;) {
        if (threadIdx.x == 0) s_t = atomicAdd(next, 4);
        __syncthreads();
        const int t0 = s_t;
        __syncthreads();
        if (t0 >= n) break;
        const int t = t0 + grp;
        if (t >= n) continue;
        const unsigned e = blocks[t];
        const int slot = (int)(e >> 20), by = (int)((e >> 10) & 1023u), bx = (int)(e & 1023u);
        const int* sr = slots + slot * RSLOT_N;
        const int H = sr[RS_H], W = sr[RS_WD], Ho = sr[RS_HO], Wo = sr[RS_WO];
        const int woff = sr[RS_W];
        if (s_w[grp] != woff) {
            const unsigned* src = wq + woff;
            for (int q = px; q < KW4 * F; q += 64) wg[q] = src[q];
            if (px == 0) s_w[grp] = woff;
        }
        asm volatile("bar.sync %0, 64;" ::"r"(grp + 1));
        const int oy = by * 8 + (px >> 3), ox = bx * 8 + (px & 7);
        if (oy < Ho && ox < Wo) {
            int acc[F];
#pragma unroll
            for (int f = 0; f < F; ++f) acc[f] = 0;
            const u8* sin = in + sr[RS_IN];
#pragma unroll
            for (int i = 0; i < KH; ++i) {
                const int iy = oy * S - P + i;
                if ((unsigned)iy >= (unsigned)H) continue;
#pragma unroll
                for (int j = 0; j < KW; ++j) {
                    const int ix = ox * S - P + j;
                    if ((unsigned)ix >= (unsigned)W) continue;
                    const u8* xp = sin + ((size_t)iy * W + ix) * CIN;
                    unsigned x[C4];
                    if (C4 == 1) {
                        x[0] = *reinterpret_cast<const unsigned*>(xp);
                    } else if (C4 == 2) {
                        const uint2 v = *reinterpret_cast<const uint2*>(xp);
                        x[0] = v.x;
                        x[C4 > 1 ? 1 : 0] = v.y;
                    } else {
#pragma unroll
                        for (int q = 0; q < C4; q += 4) {
                            const uint4 v = *reinterpret_cast<const uint4*>(xp + 4 * q);
                            x[q] = v.x;
                            x[q + 1] = v.y;
                            x[q + 2] = v.z;
                            x[q + 3] = v.w;
                        }
                    }
                    const unsigned* wk = wg + ((i * KW + j) * C4) * F;
#pragma unroll
                    for (int c = 0; c < C4; ++c)
#pragma unroll
                        for (int f = 0; f < F; ++f) acc[f] = rc_dp4a<SA>(x[c], wk[c * F + f], acc[f]);
                }
            }
            const float* sb = bias + sr[RS_B];
            const float* sm = scale + sr[RS_M];
            const float inv_out = __int_as_float(sr[RS_QOUT]), s_res = __int_as_float(sr[RS_QRES]);
            const size_t rp = ((size_t)(oy >> rs) * (Wo >> rs) + (ox >> rs)) * F;
            const size_t op = ((size_t)oy * Wo + ox) * F;
            float v[F];
#pragma unroll
            for (int f = 0; f < F; ++f) {
                float a = __fadd_rn(__fmul_rn((float)acc[f], sm[f]), sb[f]);
                if (has_res) {
                    const unsigned b = res[sr[RS_RES] + rp + f];
                    const float raw = res_fmt == 2 ? (float)b : (float)(signed char)b;
                    a = __fadd_rn(a, __fmul_rn(raw, s_res));
                }
                v[f] = rc_act(a, act);
            }
            if (OUT == 1) {
                float* o = reinterpret_cast<float*>(out) + sr[RS_OUT] + op;
#pragma unroll
                for (int f = 0; f < F; ++f) o[f] = v[f];
            } else {
                u8* o = out + sr[RS_OUT] + op;
#pragma unroll
                for (int f = 0; f < F; ++f) o[f] = (u8)rc_q8(v[f], inv_out, OUT == 3);
            }
        }
    }
}

// e4m3 bytes of float values (a test of the conversion's byte order and rounding): out[i] = e4m3(x[i])
__global__ void rc_to_e4m3(const float* __restrict__ x, u8* __restrict__ out, int n) {
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2; i < n; i += gridDim.x * blockDim.x * 2) {
        const float a = x[i], b = i + 1 < n ? x[i + 1] : 0.0f;
        const unsigned v = rc_e4m3x2(b, a);
        out[i] = (u8)(v & 0xffu);
        if (i + 1 < n) out[i + 1] = (u8)(v >> 8);
    }
}
__global__ void rc_from_e4m3(const u8* __restrict__ x, float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = rc_e4m3f(x[i]);
}

}  // namespace eng
