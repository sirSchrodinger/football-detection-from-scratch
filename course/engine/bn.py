"""Batch norm fused with a residual / second branch and the activation (kernels/bn.cu).

    y = act( BN1(x1) [+ BN2(x2) | + x2] ),   BNk(x) = gammak (x - meank) invk + betak,  invk = 1/sqrt(vark + eps)

in one pass over the inputs, after one pass for the batch statistics (training mode). The second input covers the
residual blocks: SiLU(BN_b(conv_b) + x) with an identity skip, SiLU(BN_b(conv_b) + BN_s(conv_s)) with a projected
one. Backward (training mode; m = N H W per channel, xhatk = (xk - meank) invk, dpre = dy act'(pre)):
    S1 = sum dpre,  S2k = sum dpre xhatk                              (one pass, per-channel sums)
    dxk = gammak invk (dpre - S1/m - xhatk S2k/m),  dgammak += S2k,  dbetak += S1,  dx2 = dpre (raw skip)
The single-BN case is course/nn/layers.BatchNorm's derivative (dx = gamma inv (dy - mean(dy) - xhat
mean(dy xhat))) with dy replaced by dpre; the residual sum passes dpre to both branches. Eval mode uses the
running statistics as constants: dxk = gammak invk dpre.

Statistics: sums of x and x^2 per channel, float per thread, double across blocks; var = E[x^2] - mean^2
(population variance, as the reference), the running variance with the unbiased factor m / (m - 1).
"""
import numpy as np

from course import backend as B
from course.engine import acc_dtype
from course.engine import cuda as EC

ACTS = {None: 0, "identity": 0, "silu": 1, "relu": 2}


def _p(a, dt):
    return B.xp_of(a).ascontiguousarray(a, dtype=dt)


def batch_stats(x, eps):
    """(mean, var, inv) per channel of x (N, C, H, W) in x's accumulation type (var in float64)."""
    xp = B.xp_of(x)
    N, C = x.shape[:2]
    HW = int(np.prod(x.shape[2:]))
    st = xp.zeros(2 * C, dtype=np.float64)
    k = EC.kernel("bn.cu", f"eng::bn_stats<{EC.ctype(x.dtype)},{EC.ctype(acc_dtype(x.dtype))}>")
    k(EC.plane_grid(HW, N * C), (EC.THREADS,), (x, st) + EC.i32(C, HW))
    m = N * HW
    mean = st[:C] / m
    var = xp.maximum(st[C:] / m - mean * mean, 0.0)
    inv = 1.0 / xp.sqrt(var + eps)
    dt = acc_dtype(x.dtype)
    return mean.astype(dt), var, inv.astype(dt), m


def _fits(a, dt):
    """An array the kernels may update in place: contiguous, of the per-channel type."""
    return a.dtype == dt and a.flags.c_contiguous


def train_stats(bn, x):
    """Batch statistics of x for a BatchNorm in training mode and its running statistics moved: two launches
    (bn_stats, bn_finalize) when the buffers are of the per-channel type, else batch_stats + array arithmetic."""
    xp = B.xp_of(x)
    dt = acc_dtype(x.dtype)
    N, C = x.shape[:2]
    HW = int(np.prod(x.shape[2:]))
    m = N * HW
    rm, rv = bn.running_mean, bn.running_var
    if _fits(rm, dt) and _fits(rv, dt):
        st = xp.zeros(2 * C, dtype=np.float64)
        T, P = EC.ctype(x.dtype), EC.ctype(dt)
        EC.kernel("bn.cu", f"eng::bn_stats<{T},{P}>")(EC.plane_grid(HW, N * C), (EC.THREADS,), (x, st) + EC.i32(C, HW))
        mean, inv = xp.empty(C, dtype=dt), xp.empty(C, dtype=dt)
        EC.kernel("bn.cu", f"eng::bn_finalize<{P}>")(
            (-(-C // 128),), (128,), (st, mean, inv, rm, rv, np.int32(C), np.float64(m), np.float64(bn.eps),
                                      np.float64(bn.momentum), np.int32(1)))
        return mean, inv
    mean, var, inv, m = batch_stats(x, bn.eps)
    a = bn.momentum
    bn.running_mean = (1 - a) * rm + a * mean.astype(rm.dtype)
    bn.running_var = (1 - a) * rv + a * (var * (m / max(m - 1, 1))).astype(rv.dtype)
    return mean, inv


class Branch:
    """One normalised input: the BatchNorm module (gamma, beta, running stats, eps, momentum, training) and the
    statistics used in this forward pass."""
    __slots__ = ("bn", "x", "mean", "inv", "g", "b")

    def __init__(self, bn, x):
        dt = acc_dtype(x.dtype)
        self.bn, self.x = bn, B.xp_of(x).ascontiguousarray(x)
        if bn.training:
            mean, inv = train_stats(bn, self.x)
        else:
            mean = _p(bn.running_mean, dt)
            inv = (1.0 / B.xp_of(x).sqrt(bn.running_var.astype(np.float64) + bn.eps)).astype(dt)
        self.mean, self.inv = mean, inv
        self.g, self.b = _p(bn.gamma.data, dt), _p(bn.beta.data, dt)

    def args(self):
        return (self.x, self.mean, self.inv, self.g, self.b)


def forward(bn1, x1, act="silu", x2=None, bn2=None):
    """y = act(BN1(x1) + [BN2(x2) | x2 | 0]) in x1's dtype; returns (y, cache for backward)."""
    xp = B.xp_of(x1)
    br1 = Branch(bn1, x1)
    br2 = Branch(bn2, x2) if bn2 is not None else None
    mode2 = 2 if br2 is not None else (1 if x2 is not None else 0)
    raw2 = xp.ascontiguousarray(x2, dtype=x1.dtype) if mode2 == 1 else None
    a2 = br2.args() if br2 is not None else ((raw2 if raw2 is not None else br1.x),) + br1.args()[1:]
    N, C = x1.shape[:2]
    HW = int(np.prod(x1.shape[2:]))
    y = xp.empty(x1.shape, dtype=x1.dtype)
    k = EC.kernel("bn.cu", f"eng::bn_act_fwd<{EC.ctype(x1.dtype)},{EC.ctype(acc_dtype(x1.dtype))}>")
    k(EC.plane_grid(HW, N * C), (EC.THREADS,), br1.args() + a2 + (y,) + EC.i32(C, HW, mode2, ACTS[act]))
    return y, (br1, br2, raw2, mode2, ACTS[act], bn1.training)


def backward(dy, cache):
    """(dx1, dx2) from dy; dgamma and dbeta added into the BatchNorm parameters' grads. dx2 is None without a
    second input."""
    br1, br2, raw2, mode2, act, train = cache
    xp = B.xp_of(dy)
    x1 = br1.x
    dy = xp.ascontiguousarray(dy, dtype=x1.dtype)
    N, C = x1.shape[:2]
    HW = int(np.prod(x1.shape[2:]))
    T, P = EC.ctype(x1.dtype), EC.ctype(acc_dtype(x1.dtype))
    a2 = br2.args() if br2 is not None else ((raw2 if raw2 is not None else x1),) + br1.args()[1:]
    red = xp.zeros(3 * C, dtype=np.float64)
    grid = EC.plane_grid(HW, N * C)
    EC.kernel("bn.cu", f"eng::bn_act_reduce<{T},{P}>")(
        grid, (EC.THREADS,), (dy,) + br1.args() + a2 + (red,) + EC.i32(C, HW, mode2, act))
    dx1 = xp.empty(x1.shape, dtype=x1.dtype)
    dx2 = xp.empty(x1.shape, dtype=x1.dtype) if mode2 else dx1
    bn1 = br1.bn
    pdt = acc_dtype(x1.dtype)
    grads = [bn1.gamma.grad, bn1.beta.grad] + ([br2.bn.gamma.grad, br2.bn.beta.grad] if br2 is not None
                                               else [bn1.gamma.grad, bn1.beta.grad])
    in_kernel = all(_fits(g, pdt) for g in grads)  # dgamma, dbeta added by the apply kernel itself
    EC.kernel("bn.cu", f"eng::bn_act_apply<{T},{P}>")(
        grid, (EC.THREADS,), (dy,) + br1.args() + a2 + (red, dx1, dx2) + EC.i32(C, HW, mode2, act) +
        (np.float64(1.0 / (N * HW)), np.int32(1 if train else 0)) + tuple(grads) + (np.int32(in_kernel),))
    if not in_kernel:
        s1 = red[:C]
        bn1.gamma.grad += red[C:2 * C].astype(bn1.gamma.grad.dtype)
        bn1.beta.grad += s1.astype(bn1.beta.grad.dtype)
        if br2 is not None:
            br2.bn.gamma.grad += red[2 * C:].astype(br2.bn.gamma.grad.dtype)
            br2.bn.beta.grad += s1.astype(br2.bn.beta.grad.dtype)
    return dx1, (dx2 if mode2 else None)


def act_forward(x, act):
    """y = act(x) elementwise (an activation after no batch norm)."""
    xp = B.xp_of(x)
    x = xp.ascontiguousarray(x)
    y = xp.empty_like(x)
    EC.kernel("bn.cu", f"eng::act_fwd<{EC.ctype(x.dtype)},{EC.ctype(acc_dtype(x.dtype))}>")(
        EC.flat_grid(x.size), (EC.THREADS,), (x, y, np.uint64(x.size), np.int32(ACTS[act])))
    return y


def act_backward(dy, x, act):
    """dx = dy act'(x)."""
    xp = B.xp_of(x)
    dy = xp.ascontiguousarray(dy, dtype=x.dtype)
    dx = xp.empty_like(x)
    EC.kernel("bn.cu", f"eng::act_bwd<{EC.ctype(x.dtype)},{EC.ctype(acc_dtype(x.dtype))}>")(
        EC.flat_grid(x.size), (EC.THREADS,), (dy, x, dx, np.uint64(x.size), np.int32(ACTS[act])))
    return dx
