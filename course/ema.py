"""Exponential moving average (EMA) of the weights, and batch-norm statistics re-estimated for those weights
(docs/methods/ema_last_step.md).

EMA. After every optimiser step that changed the weights w, a shadow copy e is moved towards them:
    e <- beta_n e + (1 - beta_n) w,     beta_n = beta                                  (constant, the default)
                                        beta_n = min(beta, (1 + n) / (10 + n))         (warm-up variant)
n = 0, 1, ... counting the updates, e starting as the weights the run starts from. Unrolled, e after N updates is
    e_N = (prod_{k<N} beta_k) w_0 + sum_{k<N} (1 - beta_k) (prod_{k<j<N} beta_j) w_{k+1},
a weighted mean of the start and every later w (the weights sum to 1). With a constant beta the update k steps
before the end weighs (1 - beta) beta^k: the last ~1 / (1 - beta) steps carry most of it (beta = 0.999: ~1000
steps, an eighth of an 8000-step run), the start keeps beta^N (0.999^8000 = 3e-4, 0.999^4000 = 0.018). The
warm-up variant starts small (beta_0 = 0.1) so that a random start fades at once, and grows to its cap (0.9998).
Nothing is differentiated and training never reads e: a run with EMAs takes exactly the steps of a run without.
The update is three elementwise passes in e's dtype (scale, scale, add; no fused multiply-add), so NumPy and CuPy
give the same bits; beta = 0 gives e = w, beta = 1 leaves e as it was (tests/test_ema.py).

On the fast engine (course/engine/optim.FlatAdamW) the source is the optimiser's flat float32 master buffer: one
EMA buffer of the same size, one update over it, never the float16 copies the convolutions use. On the reference
path it is every parameter's data.

Batch norm. The running mean and variance a model carries were collected along the training trajectory, mostly
over the last ~10 steps (momentum 0.1), for those steps' weights; for the averaged weights they are wrong, since
every layer's input distribution depends on the weights before it. recalibrate_bn resets them and runs K training
batches through the model in training mode (each batch normalised by its own statistics, as in training) with
the momentum of pass k (k = 0..K-1) set to 1 / (k + 1):
    r_k = (1 - 1/(k+1)) r_{k-1} + 1/(k+1) s_k   =>   r_{K-1} = (s_0 + ... + s_{K-1}) / K,
the plain mean of the K batches' statistics (mean, and unbiased variance as in training). Only the running
statistics change; no gradient is computed.
"""
import sys

from course import backend as B

WARMUP_CAP = 0.9998   # the warm-up variant's beta (docs/prereg/E2-L6-ema-yeni-taban.md)


def ema_beta(beta, n, warmup=False):
    """The decay of update n (n = 0, 1, ...)."""
    return min(beta, (1.0 + n) / (10.0 + n)) if warmup else beta


def axpby(e, w, beta):
    """e <- beta e + (1 - beta) w in place, in e's dtype."""
    if e.shape != w.shape or e.dtype != w.dtype:
        raise ValueError(f"EMA buffer {e.shape} {e.dtype} vs source {w.shape} {w.dtype}")
    xp = B.xp_of(e)
    t = e.dtype.type
    b, c = t(beta), t(1.0 - beta)
    xp.multiply(e, b, out=e)
    e += xp.multiply(w, c)
    return e


def sources_of(opt, params):
    """A callable giving the arrays an EMA follows: the flat float32 master buffer of FlatAdamW, else every
    parameter's data (looked up at each call: the reference optimisers update p.data in place)."""
    if hasattr(opt, "w"):
        return lambda: [opt.w]
    params = list(params)
    return lambda: [p.data for p in params]


def _weights_changed():
    """The engine's float16 weight copies are rebuilt when engine.optim.VERSION moves (engine/conv.WeightCache)."""
    eo = sys.modules.get("course.engine.optim")
    if eo is not None:
        eo.VERSION += 1


class EMA:
    def __init__(self, sources, beta=0.999, warmup=False):
        self.sources, self.beta, self.warmup, self.n = sources, float(beta), bool(warmup), 0
        self.shadow = [a.copy() for a in sources()]

    @property
    def tag(self):
        """ema_0.999 (constant decay), ema_0.9998w (warm-up variant): the checkpoint's file name."""
        return f"ema_{self.beta:g}" + ("w" if self.warmup else "")

    def update(self):
        """One average step; returns the decay used."""
        b = ema_beta(self.beta, self.n, self.warmup)
        for e, w in zip(self.shadow, self.sources()):
            axpby(e, w, b)
        self.n += 1
        return b

    def swap(self):
        """Exchange the live weights and the averages in place (twice = back as before, bit for bit)."""
        for e, w in zip(self.shadow, self.sources()):
            t = w.copy()
            w[...] = e
            e[...] = t
        _weights_changed()


def bn_layers(model):
    from course.nn.layers import BatchNorm
    out = []

    def walk(m):
        if isinstance(m, BatchNorm):
            out.append(m)
        for _, c in m.named_children():
            walk(c)
    walk(model)
    return out


def bn_state(model):
    """The running statistics of every batch norm (copies), for bn_restore."""
    return [(bn, bn.running_mean.copy(), bn.running_var.copy()) for bn in bn_layers(model)]


def bn_restore(state):
    for bn, m, v in state:
        bn.running_mean, bn.running_var = m.copy(), v.copy()


def recalibrate_bn(model, batches):
    """Running statistics = the mean of the batches' statistics with the current weights, whatever they were
    before; returns the number of batches. `batches`: input arrays (N, C, H, W) for model.forward."""
    bns = bn_layers(model)
    moms = [bn.momentum for bn in bns]
    for bn in bns:   # pass 0 overwrites them (momentum 1); the reset keeps an inf or nan from surviving as 0 * inf
        xp = B.xp_of(bn.running_mean)
        bn.running_mean = xp.zeros_like(bn.running_mean)
        bn.running_var = xp.ones_like(bn.running_var)
    was = model.training
    model.train(True)
    k = 0
    try:
        for x in batches:
            for bn in bns:
                bn.momentum = 1.0 / (k + 1)
            model.forward(x)
            k += 1
    finally:
        for bn, m in zip(bns, moms):
            bn.momentum = m
        model.train(was)
    return k


class Averaged:
    """with Averaged(model, ema, batches): the model holds the EMA weights and running statistics re-estimated
    for them (recalibrate_bn on batches()); on exit the trained weights and their running statistics come back
    bit for bit. ema None: the trained weights with re-estimated statistics."""

    def __init__(self, model, ema, batches):
        self.model, self.ema, self.batches = model, ema, batches

    def __enter__(self):
        self.state = bn_state(self.model)
        if self.ema is not None:
            self.ema.swap()
        self.n_batches = recalibrate_bn(self.model, self.batches())
        return self

    def __exit__(self, *exc):
        if self.ema is not None:
            self.ema.swap()
        bn_restore(self.state)
        return False


def parse_specs(text):
    """'0.999,0.9998w' -> [(0.999, False), (0.9998, True)]: a trailing w is the warm-up variant; '' -> []."""
    out = []
    for v in text.split(","):
        v = v.strip()
        if not v:
            continue
        warm = v.endswith("w")
        b = float(v[:-1] if warm else v)
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"EMA decay {b} is not in [0, 1]")
        out.append((b, warm))
    return out
