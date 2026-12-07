"""Central finite-difference gradient checking (float64).

For a module f with parameters theta, draw a fixed random tensor R shaped like
the output and check the scalar
    L(x, theta) = sum( f(x; theta) * R ).
Its analytic gradient is exactly what backward returns when fed dout = R, so
one backward call gives dL/dx and dL/dtheta. Sampled entries e of the input
and of every parameter are then perturbed by +-eps and compared with
    num = (L(e + eps) - L(e - eps)) / (2 eps)
through the relative error |a - n| / (|a| + |n|).

Relative error is meaningless for entries whose true derivative is ~0 (BN
input gradients sum to zero per channel, so some entries are tiny): there
the finite difference is dominated by floating-point roundoff in L itself,
    noise ~ eps_mach * sum|terms of L| / eps.
An entry therefore also passes when |a - n| is below NOISE_FACTOR times that
roundoff floor. Real bugs produce errors of the gradient's own magnitude
(1e-3..1), far above the floor (~1e-9 here), so this does not hide them.

Layers with kinks (ReLU, max-pool, hinge, the min/max inside IoU) are
checked on inputs kept at least 1e3*eps away from the kink; the tests build
such inputs explicitly.
"""
import numpy as np

from course import backend as B

REL_TOL = 1e-6
ABS_TOL = 1e-12
EPS = 1e-5
NOISE_FACTOR = 20.0
_MACH = float(np.finfo(np.float64).eps)


def noise_floor(term_abs_sum, eps):
    return NOISE_FACTOR * _MACH * (term_abs_sum + 1.0) / eps


def _indices(shape, n, rng):
    size = int(np.prod(shape))
    flat = np.arange(size) if size <= n else rng.choice(size, n, replace=False)
    return [tuple(int(v) for v in np.unravel_index(i, shape)) for i in flat]


def _compare(arr, grad, loss_fn, eps, n_samples, rng):
    worst_rel, worst_abs = 0.0, 0.0
    idxs = _indices(arr.shape, n_samples, rng)
    for idx in idxs:
        old = float(arr[idx])
        arr[idx] = old + eps
        lp = loss_fn()
        arr[idx] = old - eps
        lm = loss_fn()
        arr[idx] = old
        num = (lp - lm) / (2 * eps)
        ana = float(grad[idx])
        worst_abs = max(worst_abs, abs(ana - num))
        worst_rel = max(worst_rel, abs(ana - num) / max(abs(ana) + abs(num), 1e-300))
    return len(idxs), worst_rel, worst_abs


def _row(name, arr, n, rel, ab, rel_tol, abs_tol):
    return dict(name=name, shape=tuple(arr.shape), checked=n, max_rel=rel, max_abs=ab,
                abs_tol=abs_tol, ok=bool(rel < rel_tol or ab < abs_tol))


def check_module(module, x, eps=EPS, n_samples=40, seed=0, check_input=True,
                 rel_tol=REL_TOL):
    """Returns one result row per checked tensor (input first, then params).
    The module is cast to float64 in place."""
    rng = np.random.default_rng(seed)
    xp = B.xp_of(x)
    module.astype(np.float64)
    x = x.astype(np.float64)
    y = module.forward(x)
    R = xp.asarray(rng.standard_normal(y.shape))
    abs_tol = max(ABS_TOL, noise_floor(float(xp.abs(y * R).sum()), eps))
    module.zero_grad()
    dx = module.backward(R)

    def loss():
        return float((module.forward(x) * R).sum())

    rows = []
    if check_input:
        rows.append(_row("input", x, *_compare(x, dx, loss, eps, n_samples, rng), rel_tol, abs_tol))
    for name, p in module.named_parameters():
        grad = p.grad.copy()
        rows.append(_row(name, p.data, *_compare(p.data, grad, loss, eps, n_samples, rng),
                         rel_tol, abs_tol))
    return rows


def check_loss(fn, z, *args, eps=EPS, n_samples=60, seed=0, rel_tol=REL_TOL, **kw):
    """fn(z, *args, **kw) -> (loss, dloss/dz). Checks the gradient w.r.t. z."""
    rng = np.random.default_rng(seed)
    z = z.astype(np.float64)
    value, g = fn(z, *args, **kw)
    g = g.copy()
    abs_tol = max(ABS_TOL, noise_floor(abs(float(value)), eps))

    def loss():
        return float(fn(z, *args, **kw)[0])

    return [_row("input", z, *_compare(z, g, loss, eps, n_samples, rng), rel_tol, abs_tol)]


def all_ok(rows):
    return all(r["ok"] for r in rows)


def markdown(results):
    """results: list of (label, rows) -> markdown table for the report."""
    out = ["| layer / loss | tensor | shape | checked | max rel. err | max abs. err | roundoff floor | pass |",
           "|---|---|---|---|---|---|---|---|"]
    for label, rows in results:
        for r in rows:
            out.append(f"| {label} | {r['name']} | {'x'.join(map(str, r['shape']))} | {r['checked']} | "
                       f"{r['max_rel']:.1e} | {r['max_abs']:.1e} | {r['abs_tol']:.1e} | "
                       f"{'yes' if r['ok'] else 'NO'} |")
    return "\n".join(out)
