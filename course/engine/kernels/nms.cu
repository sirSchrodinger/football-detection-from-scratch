// Greedy non-maximum suppression of up to MAXN boxes already in descending score order, in one block
// (course/engine/nms.py launches it; course/eval/boxes.nms and the product's train/biz/decode.nms are the
// references). Box i, if still alive, removes every later box j whose IoU with it exceeds thr:
//   ix = max(min(x2_i, x2_j) - max(x1_i, x1_j), 0), iy likewise, inter = ix iy,
//   area = max(x2 - x1, 0) max(y2 - y1, 0),  ov = inter / max(area_i + area_j - inter, 1e-9),  j dies unless ov <= thr
// in float32 with every operation rounded on its own (__f*_rn: no fused multiply-add), so the decisions are those of
// the same arithmetic in NumPy float32, bit for bit. The loop over i is sequential (each step depends on the last);
// the comparisons of one step run in parallel over j.

namespace eng {

constexpr int MAXN = 1024;

__global__ void nms_sorted(const float* __restrict__ boxes, int n, float thr, unsigned char* __restrict__ keep) {
    __shared__ unsigned char alive[MAXN];
    __shared__ float area[MAXN];
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        alive[j] = 1;
        const float* b = boxes + 4 * j;
        const float w = fmaxf(__fsub_rn(b[2], b[0]), 0.0f), h = fmaxf(__fsub_rn(b[3], b[1]), 0.0f);
        area[j] = __fmul_rn(w, h);
    }
    __syncthreads();
    for (int i = 0; i < n; ++i) {
        if (alive[i]) {
            const float* a = boxes + 4 * i;
            for (int j = i + 1 + threadIdx.x; j < n; j += blockDim.x) {
                if (!alive[j]) continue;
                const float* b = boxes + 4 * j;
                const float ix = fmaxf(__fsub_rn(fminf(a[2], b[2]), fmaxf(a[0], b[0])), 0.0f);
                const float iy = fmaxf(__fsub_rn(fminf(a[3], b[3]), fmaxf(a[1], b[1])), 0.0f);
                const float inter = __fmul_rn(ix, iy);
                const float uni = fmaxf(__fsub_rn(__fadd_rn(area[i], area[j]), inter), 1e-9f);
                const float ov = __fdiv_rn(inter, uni);
                if (!(ov <= thr)) alive[j] = 0;
            }
        }
        __syncthreads();
    }
    for (int j = threadIdx.x; j < n; j += blockDim.x) keep[j] = alive[j];
}

}  // namespace eng
