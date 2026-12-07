"""AdamW on one flat buffer, with gradient clipping and mixed precision's dynamic loss scale (kernels/optim.cu).

FlatAdamW(params) copies every parameter, its gradient and its two moments into four contiguous float32 buffers
and points the Parameters' data/grad at views of them, so the model code is unchanged (layers keep doing
`p.grad += ...`) while zero_grad, the gradient norm and the update are one launch each instead of several per
parameter. Parameters with p.decay come first; the kernel decays the first n_decay entries.

The update is course/optim.AdamW's after course/optim.clip_grad_norm (same formulas, same order):
    total = ||g|| over all parameters, g *= max_norm / (total + 1e-12) if total > max_norm,
    w *= 1 - lr wd (decayed parameters),  m, v moments,  w -= lr (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps)
with g = (scaled gradient) / scale. Loss scaling (PyTorch GradScaler's rule): the loss gradient is multiplied by
`scale` before backward; a step whose gradient norm is not finite (float16 overflowed) is skipped and the scale
halved; after `growth_interval` finite steps in a row it doubles. With scale = 1 and no float16 anywhere this
is exactly the reference optimiser (tests/test_engine.py).

step() returns the (unscaled) gradient norm as a float: the one host synchronisation of a training step
(course/pitchlines/train.py logs it, as before).
"""
import math

import numpy as np

from course import backend as B
from course.engine import cuda as EC

VERSION = 0   # increments at every update: the conv layers' float16 weight copies (engine.conv.WeightCache)


class FlatAdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, max_norm=0.0,
                 loss_scale=2.0 ** 15, dynamic=True, growth_interval=2000, min_scale=1.0):
        xp = B.xp
        params = list(params)
        order = [p for p in params if p.decay] + [p for p in params if not p.decay]
        self.params = order
        self.n_decay = int(sum(p.data.size for p in order if p.decay))
        n = int(sum(p.data.size for p in order))
        self.w = xp.zeros(n, dtype=np.float32)
        self.g = xp.zeros(n, dtype=np.float32)
        self.m = xp.zeros(n, dtype=np.float32)
        self.v = xp.zeros(n, dtype=np.float32)
        off = 0
        for p in order:
            k = p.data.size
            self.w[off:off + k] = p.data.ravel().astype(np.float32)
            self.g[off:off + k] = p.grad.ravel().astype(np.float32)
            p.data = self.w[off:off + k].reshape(p.data.shape)
            p.grad = self.g[off:off + k].reshape(p.data.shape)
            off += k
        self.lr, self.b1, self.b2, self.eps, self.wd, self.max_norm = lr, betas[0], betas[1], eps, weight_decay, max_norm
        self.scale, self.dynamic, self.growth_interval, self.min_scale = float(loss_scale), dynamic, growth_interval, min_scale
        self.t, self.good, self.skipped = 0, 0, 0
        self._norm2 = xp.zeros(1, dtype=np.float64)

    def zero_grad(self):
        self.g.fill(0)

    def step(self):
        """Clip, unscale and update; returns the gradient norm (inf or nan when the step was skipped)."""
        global VERSION
        n = self.g.size
        self._norm2.fill(0)
        EC.kernel("optim.cu", "eng::sumsq")(EC.flat_grid(n, 8, 1024), (EC.THREADS,), (self.g, self._norm2, np.int64(n)))
        total = math.sqrt(float(self._norm2[0])) / self.scale if math.isfinite(float(self._norm2[0])) else float("inf")
        if not math.isfinite(total):
            self.skipped += 1
            self.good = 0
            if self.dynamic:
                self.scale = max(self.min_scale, self.scale / 2)
            return total
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        EC.kernel("optim.cu", "eng::adamw_step")(
            EC.flat_grid(n, 4), (EC.THREADS,),
            (self.w, self.g, self.m, self.v, np.int64(n), np.int64(self.n_decay), np.float32(self.lr),
             np.float32(self.wd), np.float32(self.b1), np.float32(self.b2), np.float32(self.eps), np.float32(c1),
             np.float32(c2), self._norm2, np.float32(self.scale), np.float32(self.max_norm)))
        VERSION += 1
        self.good += 1
        if self.dynamic and self.good >= self.growth_interval:
            self.scale *= 2
            self.good = 0
        return total
