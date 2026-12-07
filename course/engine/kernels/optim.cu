// AdamW over every parameter at once (course/engine/optim.py keeps all parameters, gradients and moments in
// one flat float32 buffer each, the layers' arrays being views into them), with mixed precision's loss scale
// and the global gradient-norm clipping folded in. Two launches per step:
//   sumsq:      out[0] += sum_i g_i^2                      (g: the loss-scaled gradients; double atomics)
//   adamw_step: total = sqrt(out[0]) / scale  (the true gradient norm), coef = max_norm / (total + 1e-12) when
//               total > max_norm else 1 (course/optim.clip_grad_norm), and with g = grad coef / scale:
//               w <- w (1 - lr wd)  for the first n_decay entries (decoupled decay, course/optim.AdamW)
//               m <- b1 m + (1 - b1) g,  v <- b2 v + (1 - b2) g^2
//               w <- w - lr (m / c1) / (sqrt(v / c2) + eps),  c1 = 1 - b1^t, c2 = 1 - b2^t
// The host reads out[0] before launching adamw_step: a non-finite norm (an overflow of the scaled fp16
// gradients) skips the step and halves the scale, as PyTorch's GradScaler does.

namespace eng {

__global__ void sumsq(const float* __restrict__ g, double* __restrict__ out, long long n) {
    __shared__ double sh[32];
    double s = 0;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const double v = g[i];
        s += v * v;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) sh[w] = s;
    __syncthreads();
    if (w == 0) {
        s = lane < nw ? sh[lane] : 0.0;
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) atomicAdd(out, s);
    }
}

__global__ void adamw_step(float* __restrict__ w, const float* __restrict__ grad, float* __restrict__ m,
                           float* __restrict__ v, long long n, long long n_decay, float lr, float wd, float b1,
                           float b2, float eps, float c1, float c2, const double* __restrict__ norm2, float scale,
                           float max_norm) {
    const double total = sqrt(norm2[0]) / (double)scale;
    const float coef = (max_norm > 0.0f && total > (double)max_norm) ? (float)((double)max_norm / (total + 1e-12)) : 1.0f;
    const float gs = coef / scale;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const float g = grad[i] * gs;
        float wi = w[i];
        if (i < n_decay) wi -= lr * wd * wi;
        const float mi = b1 * m[i] + (1.0f - b1) * g;
        const float vi = b2 * v[i] + (1.0f - b2) * g * g;
        m[i] = mi;
        v[i] = vi;
        w[i] = wi - lr * (mi / c1) / (sqrtf(vi / c2) + eps);
    }
}

}  // namespace eng
