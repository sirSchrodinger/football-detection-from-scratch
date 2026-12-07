"""Central finite-difference gradient check used by every script in this folder.

Self-contained on purpose (NumPy only, nothing imported from course/), so the
derivations in docs/methods/gradients.md can be checked on their own. The logic
mirrors course/gradcheck.py:

    num_i = (L(x + eps e_i) - L(x - eps e_i)) / (2 eps)       float64, eps = 1e-6
    rel_i = |ana_i - num_i| / max(|ana_i| + |num_i|, 1e-300)

An entry passes when rel_i < 1e-6, or when |ana_i - num_i| is below the
round-off floor of the difference quotient, 20 * eps_mach * |L| / eps (|L| + 1
for whole-loss checks). Entries whose derivative is below that floor are true
zeros up to round-off; their relative error is undefined, so the table counts
them apart ("zero entries") and reports the max relative error over the rest.
Losses that are sums of independent terms are checked term by term
(check_terms), which keeps the floor proportional to each term.
"""
import numpy as np

EPS = 1e-6
REL_TOL = 1e-6
_MACH = float(np.finfo(np.float64).eps)


def check(loss_fn, x, grad, eps=EPS, n_max=400, seed=0):
    """loss_fn(x) -> float; grad = analytic dL/dx (same shape as x).
    x is perturbed in place and restored. Returns the worst errors."""
    assert x.dtype == np.float64 and x.shape == np.shape(grad), (x.dtype, x.shape, np.shape(grad))
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    flat = x.reshape(-1)                       # a view: x must be contiguous
    assert np.shares_memory(flat, x)
    rng = np.random.default_rng(seed)
    idx = np.arange(x.size) if x.size <= n_max else rng.choice(x.size, n_max, replace=False)
    floor = 20 * _MACH * (abs(float(loss_fn(x))) + 1.0) / eps
    rel, ab, mag = [], [], []
    for i in idx:
        old = flat[i]
        flat[i] = old + eps
        lp = float(loss_fn(x))
        flat[i] = old - eps
        lm = float(loss_fn(x))
        flat[i] = old
        num = (lp - lm) / (2 * eps)
        d = abs(g[i] - num)
        ab.append(d)
        rel.append(d / max(abs(g[i]) + abs(num), 1e-300))
        mag.append(max(abs(g[i]), abs(num)))
    return _summary(np.array(rel), np.array(ab), np.full(len(idx), floor), np.array(mag))


def check_terms(terms_fn, x, grad, grouped=False, eps=EPS, n_max=400, seed=0):
    """Term-by-term version for losses that are sums of independent terms,
    L = sum_j l_j, where term j depends only on element j of x (grouped=False)
    or only on row j of x (grouped=True, e.g. the 4 coordinates of box j).
    Then dL/dx_i = dl_j(i)/dx_i, so each entry is checked against its own term:
    the round-off floor scales with |l_j| instead of |L|, which keeps the
    relative error meaningful for entries whose derivative is tiny (confident
    negatives, far-apart boxes). terms_fn(x) returns the array of l_j."""
    assert x.dtype == np.float64 and x.shape == np.shape(grad)
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    flat = x.reshape(-1)
    assert np.shares_memory(flat, x)
    width = x.shape[-1] if grouped else 1
    rng = np.random.default_rng(seed)
    idx = np.arange(x.size) if x.size <= n_max else rng.choice(x.size, n_max, replace=False)
    terms0 = np.asarray(terms_fn(x)).reshape(-1)
    rel, ab, fl, mag = [], [], [], []
    for i in idx:
        j = i // width
        old = flat[i]
        flat[i] = old + eps
        lp = float(np.asarray(terms_fn(x)).reshape(-1)[j])
        flat[i] = old - eps
        lm = float(np.asarray(terms_fn(x)).reshape(-1)[j])
        flat[i] = old
        num = (lp - lm) / (2 * eps)
        d = abs(g[i] - num)
        ab.append(d)
        rel.append(d / max(abs(g[i]) + abs(num), 1e-300))
        fl.append(20 * _MACH * (abs(terms0[j]) + 1e-300) / eps)
        mag.append(max(abs(g[i]), abs(num)))
    return _summary(np.array(rel), np.array(ab), np.array(fl), np.array(mag))


def _summary(rel, ab, fl, mag):
    """Entries whose derivative (analytic and numerical) is below the round-off floor are
    true zeros up to round-off (e.g. translating a box that contains the ground truth
    leaves GIoU unchanged): their relative error is undefined, so they are counted
    apart ("zero entries") and pass when |ana - num| < floor. max_rel is taken over
    the other entries. An entry passes when rel < 1e-6 or |ana - num| < floor."""
    zero = mag < fl
    nz = ~zero
    return dict(n=len(rel), max_rel=float(rel[nz].max()) if nz.any() else 0.0, max_abs=float(ab.max()),
                floor=float(fl.max()), n_zero=int(zero.sum()),
                ok=bool(((rel < REL_TOL) | (ab < fl)).all()))


HEADER = ("| loss | w.r.t. | entries | max rel. err (non-zero entries) | max abs. err | round-off floor | "
          "zero entries | pass |\n|---|---|---|---|---|---|---|---|")


def row(name, wrt, res):
    return (f"| {name} | {wrt} | {res['n']} | {res['max_rel']:.1e} | {res['max_abs']:.1e} | "
            f"{res['floor']:.1e} | {res['n_zero']} | {'yes' if res['ok'] else 'NO'} |")


def away_from(x, kinks, margin):
    """Push entries of x that lie within `margin` of a kink value outwards, so a
    central difference with step eps << margin never straddles the kink."""
    x = np.array(x, dtype=np.float64)
    for k in kinks:
        d = x - k
        close = np.abs(d) < margin
        x[close] = k + np.where(d[close] >= 0, margin, -margin)
    return x


def softplus(z):
    return np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))


def sigmoid(z):
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))
