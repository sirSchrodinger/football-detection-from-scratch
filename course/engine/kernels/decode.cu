// Detector decoding on the device: halisaha/nets/detector_decode.decode followed by clip_to_frame, picture by
// picture, with the same float32 operations in the same order. (course/engine/infer.py launches these kernels;
// the reference is the Python decode on CuPy, whose elementwise kernels CuPy compiles with -ftz=true and each of
// which rounds once: this module is compiled with -ftz=true and --fmad=false, so a + b * c below is a rounded
// product and a rounded sum there too, and expf, sqrtf and / are the same correctly rounded operations.)
//
// Head outputs: (B, Ho, Wo, CO) float32, channels hm 0, wh 1-2, off 3-4, kp 5-10, ori 11-12 (HEADS order).
//   p = 1 / (1 + exp(-hm))                                                   (torch.sigmoid's formula)
//   candidate: (p equals the maximum of its 3 x 3 neighbourhood inside the map and p >= peak) or p >= hi
//   the min(n, max_cand) best candidates by p, ties by cell index (CuPy's stable argsort of -p)
//   cx = (x + off0) s, cy = (y + off1) s, w = exp(wh0) s, h = exp(wh1) s, box = cx -+ w / 2, cy -+ h / 2,
//   keypoints kp h + (cx, cy), ori / max(|ori|, 1e-12); greedy NMS at nms_thr (kernels/nms.cu's arithmetic, bit
//   for bit); the first max_det kept; boxes clipped to the frame and kept if wider and taller than 1 px.
// Candidates are appended with an atomic counter (any order) and then put in a total order by the 64-bit key
// (p's bits << 32) | (2^32 - 1 - cell): p > 0, so its bits order as the values; keys are distinct.

namespace eng {

constexpr int DEC_MAXC = 400;   // decode's MAX_CAND
constexpr int DEC_SORT = 512;   // power of two >= DEC_MAXC
constexpr int DEC_REC = 13;     // x1 y1 x2 y2 score kp(6) ori(2)

__device__ __forceinline__ float sigm_ref(float x) { return 1.0f / (1.0f + expf(-x)); }

// keys (B, cap): appended candidates of picture b; count (B): zero before the launch
__global__ void cand_hm(const float* __restrict__ logits, int CO, int Ho, int Wo, float peak_thr, float hi_thr,
                        unsigned long long* __restrict__ keys, unsigned* __restrict__ count, int cap) {
    const int b = blockIdx.y;
    const int HW = Ho * Wo;
    const float* L = logits + (size_t)b * HW * CO;
    for (int cell = blockIdx.x * blockDim.x + threadIdx.x; cell < HW; cell += gridDim.x * blockDim.x) {
        const int y = cell / Wo, x = cell - y * Wo;
        const float p = sigm_ref(L[(size_t)cell * CO]);
        bool cand = p >= hi_thr;
        if (!cand && p >= peak_thr) {
            bool peak = true;
            for (int dy = -1; dy <= 1 && peak; ++dy) {
                const int yy = y + dy;
                if (yy < 0 || yy >= Ho) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = x + dx;
                    if ((dy == 0 && dx == 0) || xx < 0 || xx >= Wo) continue;
                    const float q = sigm_ref(L[(size_t)(yy * Wo + xx) * CO]);
                    if (!(q <= p)) {   // a larger (or NaN) neighbour: max-pool != p
                        peak = false;
                        break;
                    }
                }
            }
            cand = peak;
        }
        if (cand) {
            const unsigned slot = atomicAdd(&count[b], 1u);
            if (slot < (unsigned)cap)
                keys[(size_t)b * cap + slot] =
                    ((unsigned long long)__float_as_uint(p) << 32) | (unsigned long long)(0xffffffffu - (unsigned)cell);
        }
    }
}

// One block (1024 threads) per picture. out_n (B) int32, out (B, max_det, 13) float32.
__global__ void __launch_bounds__(1024)
topk_nms(const float* __restrict__ logits, int CO, int Ho, int Wo, const unsigned long long* __restrict__ keys,
         const unsigned* __restrict__ count, int cap, int max_cand, int max_det, float nms_thr, float stride,
         float frame_w, float frame_h, int* __restrict__ out_n, float* __restrict__ out) {
    __shared__ unsigned long long sk[DEC_SORT];
    __shared__ float rec[DEC_MAXC][DEC_REC];
    __shared__ float area[DEC_MAXC];
    __shared__ unsigned char alive[DEC_MAXC];
    __shared__ unsigned hist[256];
    __shared__ unsigned long long s_prefix, s_mask;
    __shared__ unsigned s_rank, s_cnt;
    const int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const unsigned long long* K = keys + (size_t)b * cap;
    unsigned n = count[b];
    if (n > (unsigned)cap) n = (unsigned)cap;
    const int mc = max_cand < DEC_MAXC ? max_cand : DEC_MAXC;
    const int kk = (int)(n < (unsigned)mc ? n : (unsigned)mc);
    for (int i = tid; i < DEC_SORT; i += nt) sk[i] = 0ull;
    __syncthreads();
    if (n <= (unsigned)DEC_SORT) {
        for (int i = tid; i < (int)n; i += nt) sk[i] = K[i];
    } else {
        // radix select of the kk-th largest key, 8 bits at a time from the top
        if (tid == 0) {
            s_prefix = 0ull;
            s_mask = 0ull;
            s_rank = (unsigned)kk;
            s_cnt = 0u;
        }
        __syncthreads();
        for (int shift = 56; shift >= 0; shift -= 8) {
            for (int d = tid; d < 256; d += nt) hist[d] = 0u;
            __syncthreads();
            const unsigned long long pre = s_prefix, msk = s_mask;
            for (unsigned i = tid; i < n; i += nt) {
                const unsigned long long key = K[i];
                if ((key & msk) == pre) atomicAdd(&hist[(unsigned)(key >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                unsigned rank = s_rank, cum = 0u;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= rank) break;
                    cum += hist[d];
                }
                s_rank = rank - cum;
                s_prefix = pre | ((unsigned long long)d << shift);
                s_mask = msk | (255ull << shift);
            }
            __syncthreads();
        }
        const unsigned long long thr = s_prefix;   // the kk-th largest key itself
        for (unsigned i = tid; i < n; i += nt) {
            const unsigned long long key = K[i];
            if (key >= thr) sk[atomicAdd(&s_cnt, 1u)] = key;
        }
    }
    __syncthreads();
    // bitonic sort, descending
    for (int k = 2; k <= DEC_SORT; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < DEC_SORT; i += nt) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const unsigned long long a = sk[i], c = sk[ixj];
                    const bool first = (i & k) == 0;
                    if (first ? (a < c) : (a > c)) {
                        sk[i] = c;
                        sk[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    // boxes, keypoints, directions
    for (int i = tid; i < kk; i += nt) {
        const unsigned long long key = sk[i];
        const float s = __uint_as_float((unsigned)(key >> 32));
        const unsigned cell = 0xffffffffu - (unsigned)(key & 0xffffffffull);
        const float ys = (float)(cell / (unsigned)Wo), xs = (float)(cell % (unsigned)Wo);
        const float* L = logits + ((size_t)b * Ho * Wo + cell) * CO;
        const float cx = (xs + L[3]) * stride, cy = (ys + L[4]) * stride;
        const float w = expf(L[1]) * stride, h = expf(L[2]) * stride;
        float* r = rec[i];
        r[0] = cx - w / 2.0f;
        r[1] = cy - h / 2.0f;
        r[2] = cx + w / 2.0f;
        r[3] = cy + h / 2.0f;
        r[4] = s;
#pragma unroll
        for (int q = 0; q < 3; ++q) {
            r[5 + 2 * q] = L[5 + 2 * q] * h + cx;
            r[6 + 2 * q] = L[6 + 2 * q] * h + cy;
        }
        const float o0 = L[11], o1 = L[12];
        const float nrm = sqrtf(o0 * o0 + o1 * o1);
        const float den = fmaxf(nrm, 1e-12f);
        r[11] = o0 / den;
        r[12] = o1 / den;
        const float bw = fmaxf(__fsub_rn(r[2], r[0]), 0.0f), bh = fmaxf(__fsub_rn(r[3], r[1]), 0.0f);
        area[i] = __fmul_rn(bw, bh);
        alive[i] = 1;
    }
    __syncthreads();
    // greedy NMS (kernels/nms.cu's arithmetic)
    for (int i = 0; i < kk; ++i) {
        if (alive[i]) {
            const float* a = rec[i];
            for (int j = i + 1 + tid; j < kk; j += nt) {
                if (!alive[j]) continue;
                const float* c = rec[j];
                const float ix = fmaxf(__fsub_rn(fminf(a[2], c[2]), fmaxf(a[0], c[0])), 0.0f);
                const float iy = fmaxf(__fsub_rn(fminf(a[3], c[3]), fmaxf(a[1], c[1])), 0.0f);
                const float inter = __fmul_rn(ix, iy);
                const float uni = fmaxf(__fsub_rn(__fadd_rn(area[i], area[j]), inter), 1e-9f);
                const float ov = __fdiv_rn(inter, uni);
                if (!(ov <= nms_thr)) alive[j] = 0;
            }
        }
        __syncthreads();
    }
    // the first max_det survivors, clipped to the frame (clip_to_frame); the records after them zeroed, so the
    // whole output is a function of the input
    float* o = out + (size_t)b * max_det * DEC_REC;
    if (tid == 0) {
        int kept = 0, outc = 0;
        for (int i = 0; i < kk && kept < max_det; ++i) {
            if (!alive[i]) continue;
            ++kept;
            const float* r = rec[i];
            const float x1 = fminf(fmaxf(r[0], 0.0f), frame_w), x2 = fminf(fmaxf(r[2], 0.0f), frame_w);
            const float y1 = fminf(fmaxf(r[1], 0.0f), frame_h), y2 = fminf(fmaxf(r[3], 0.0f), frame_h);
            if (!(x2 - x1 > 1.0f && y2 - y1 > 1.0f)) continue;
            float* d = o + (size_t)outc * DEC_REC;
            d[0] = x1;
            d[1] = y1;
            d[2] = x2;
            d[3] = y2;
            for (int q = 4; q < DEC_REC; ++q) d[q] = r[q];
            ++outc;
        }
        out_n[b] = outc;
        s_cnt = (unsigned)outc;
    }
    __syncthreads();
    for (int e = (int)s_cnt * DEC_REC + tid; e < max_det * DEC_REC; e += nt) o[e] = 0.0f;
}

}  // namespace eng
