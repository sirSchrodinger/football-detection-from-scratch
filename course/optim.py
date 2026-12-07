"""Optimizers and learning-rate schedules, written out by hand.

All optimizers read p.grad (filled by the model's backward) and update p.data
in place. Weight decay is skipped for parameters with p.decay == False
(biases, BatchNorm affine), following common practice.
"""
import math

from course import backend as B


class Optimizer:
    def __init__(self, params, lr):
        self.params = list(params)
        self.lr = lr
        self.t = 0  # number of steps taken

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    """g = grad + wd * w (L2);  v <- mu v + g;
    update = g + mu v (Nesterov) or v (heavy ball);  w <- w - lr update."""

    def __init__(self, params, lr, momentum=0.0, nesterov=False, weight_decay=0.0):
        super().__init__(params, lr)
        self.momentum, self.nesterov, self.wd = momentum, nesterov, weight_decay
        self.v = [None] * len(self.params)

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad + self.wd * p.data if (self.wd and p.decay) else p.grad
            if self.momentum:
                if self.v[i] is None:
                    self.v[i] = B.xp_of(g).zeros_like(g)
                self.v[i] = self.momentum * self.v[i] + g
                g = g + self.momentum * self.v[i] if self.nesterov else self.v[i]
            p.data -= self.lr * g


class Adam(Optimizer):
    """Kingma & Ba (2015).  m <- b1 m + (1-b1) g,  v <- b2 v + (1-b2) g^2,
    w <- w - lr * (m / (1-b1^t)) / (sqrt(v / (1-b2^t)) + eps).
    weight_decay adds wd*w to g (L2, coupled); use AdamW for decoupled decay."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps, self.wd = eps, weight_decay
        self.m = [B.xp_of(p.data).zeros_like(p.data) for p in self.params]
        self.v = [B.xp_of(p.data).zeros_like(p.data) for p in self.params]

    def _grad(self, p):
        return p.grad + self.wd * p.data if (self.wd and p.decay) else p.grad

    def step(self):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for i, p in enumerate(self.params):
            g = self._grad(p)
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            xp = B.xp_of(p.data)
            p.data -= self.lr * (self.m[i] / c1) / (xp.sqrt(self.v[i] / c2) + self.eps)


class AdamW(Adam):
    """Loshchilov & Hutter (2019): decoupled decay w <- w - lr*wd*w, then Adam."""

    def _grad(self, p):
        return p.grad

    def step(self):
        if self.wd:
            for p in self.params:
                if p.decay:
                    p.data -= self.lr * self.wd * p.data
        super().step()


def clip_grad_norm(params, max_norm):
    """Scale all grads so their global L2 norm is <= max_norm; returns the
    norm before clipping (log it: exploding gradients show up here first)."""
    xp = B.xp_of(params[0].grad)
    total = float(xp.sqrt(sum((p.grad * p.grad).sum() for p in params)))
    if total > max_norm:
        scale = max_norm / (total + 1e-12)
        for p in params:
            p.grad *= scale
    return total


class CosineSchedule:
    """Linear warmup to base_lr over `warmup` steps, then cosine to min_lr."""

    def __init__(self, opt, total, base_lr, warmup=0, min_lr=0.0):
        self.opt, self.total, self.base, self.warmup, self.min = opt, total, base_lr, warmup, min_lr

    def lr_at(self, step):
        if self.warmup and step < self.warmup:
            return self.base * (step + 1) / self.warmup
        prog = min(1.0, (step - self.warmup) / max(1, self.total - self.warmup))
        return self.min + 0.5 * (self.base - self.min) * (1 + math.cos(math.pi * prog))

    def apply(self, step):
        self.opt.lr = self.lr_at(step)
        return self.opt.lr


class StepSchedule:
    """lr = base * gamma^(number of milestones passed)."""

    def __init__(self, opt, base_lr, milestones, gamma=0.1):
        self.opt, self.base, self.ms, self.gamma = opt, base_lr, sorted(milestones), gamma

    def lr_at(self, step):
        return self.base * self.gamma ** sum(step >= m for m in self.ms)

    def apply(self, step):
        self.opt.lr = self.lr_at(step)
        return self.opt.lr
