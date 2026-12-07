"""The per-camera size prior (docs/methods/geometry_regression.md §a.4-a.5): the height of an upright
player whose feet are at (x, y),
    log h_p(x, y) = g . phi(x, y),   phi = (1, y~, x~, y~^2, x~ y~, x~^2),   x~ = (x - W/2)/W, y~ = (y - H/2)/H.

Fit (IRLS on the Huber loss of the log residual r = log h - g.phi, k = 1.345 s, s = 1.4826 MAD(r)
re-estimated every step; weights min(1, k/|r|), each step a weighted least-squares solve):
  - MIN_BOXES or more boxes: the plain robust fit;
  - fewer: the empirical-Bayes MAP fit, a Gaussian prior N(mu, P^-1) on g learned from the cameras
    that have enough boxes (mu their mean, P = diag(1/variance), no prior on the intercept), with the
    residual scale sigma fixed at their median s: g = (Phi^T W Phi / sigma^2 + P)^-1 (Phi^T W log h /
    sigma^2 + P mu);
  - none: no prior, and the scan falls back to the image pyramid (m2 §6.1).
The design's default family is the h-quadratic (fitted by Gauss-Newton); the log family is used here
for every camera because it is linear in g, so every IRLS step is one solve, and the empirical-Bayes
prior lives in it. The design measured the two families at median held-out spreads 0.130 and 0.132
(geometry §a.3). A camera is a (match, camera index) pair: the frame id up to "_t".
"""
import numpy as np

MIN_BOXES = 20
HUBER = 1.345
MAD = 1.4826


def camera_of(frame_id):
    return str(frame_id).split("_t")[0]


def features(x, y, W, H):
    xt = (np.asarray(x, np.float64) - W / 2) / W
    yt = (np.asarray(y, np.float64) - H / 2) / H
    return np.stack([np.ones_like(xt), yt, xt, yt * yt, xt * yt, xt * xt], -1)


def robust_scale(r):
    return max(MAD * float(np.median(np.abs(r - np.median(r)))), 1e-3)


def fit(x, y, h, W, H, mu=None, prec=None, sigma=None, iters=100, k=HUBER):
    """(g, s): the robust fit, or the MAP fit when mu/prec/sigma are given. k: the Huber threshold in units of
    the robust scale (k = inf: every weight 1, i.e. least squares; the L2 control of
    docs/methods/zero_label_prior.md)."""
    Phi = features(x, y, W, H)
    t = np.log(np.asarray(h, np.float64))
    if mu is None:
        g = np.linalg.lstsq(Phi, t, rcond=None)[0]
    else:
        g = np.asarray(mu, np.float64).copy()
        g[0] = float(np.mean(t - Phi[:, 1:] @ g[1:]))
    for _ in range(iters):
        r = t - Phi @ g
        s = robust_scale(r)
        w = np.minimum(1.0, k * s / np.maximum(np.abs(r), 1e-12))
        A = Phi.T @ (w[:, None] * Phi)
        rhs = Phi.T @ (w * t)
        if mu is not None:
            A = A / sigma ** 2 + np.diag(prec)
            rhs = rhs / sigma ** 2 + prec * mu
        g_new = np.linalg.solve(A + 1e-9 * np.eye(6), rhs)
        done = np.abs(g_new - g).max() < 1e-10
        g = g_new
        if done:
            break
    return g, robust_scale(t - Phi @ g)


# ------------------------------------------------------------------ the objective fit() minimises, written out
# (docs/methods/zero_label_prior.md §3): with the threshold kt (absolute, log units) held fixed,
#     J(g) = sum_i rho(r_i) / sigma^2 + 1/2 (g - mu)^T diag(prec) (g - mu),   r = t - Phi g,
# the prior term only when mu is given (sigma = 1 without it). fit() re-estimates kt = k s every step; these
# functions are what the gradient checks and the IRLS step test see.
def huber_rho(r, kt):
    a = np.abs(r)
    return np.where(a <= kt, 0.5 * r * r, kt * a - 0.5 * kt * kt)


def huber_psi(r, kt):
    """rho'(r) = clip(r, -kt, kt)."""
    return np.clip(r, -kt, kt)


def objective(g, Phi, t, kt, mu=None, prec=None, sigma=1.0):
    r = t - Phi @ g
    J = float(huber_rho(r, kt).sum()) / sigma ** 2
    if mu is not None:
        d = g - mu
        J += 0.5 * float(d @ (prec * d))
    return J


def gradient(g, Phi, t, kt, mu=None, prec=None, sigma=1.0):
    """dJ/dg = -Phi^T psi(r) / sigma^2 + diag(prec) (g - mu)   (6,)."""
    r = t - Phi @ g
    grad = -(Phi.T @ huber_psi(r, kt)) / sigma ** 2
    if mu is not None:
        grad = grad + prec * (g - mu)
    return grad


def irls_weights(r, kt):
    """w = psi(r) / r: 1 inside the threshold, kt / |r| outside."""
    return np.minimum(1.0, kt / np.maximum(np.abs(r), 1e-12))


def surrogate(g, g0, Phi, t, kt, mu=None, prec=None, sigma=1.0):
    """Q(g; g0): the quadratic IRLS minimises at g0, sum_i [w_i(g0) r_i(g)^2 / 2 + c_i] / sigma^2 + prior term,
    c_i = rho(r_i(g0)) - w_i(g0) r_i(g0)^2 / 2, so that Q(g0; g0) = J(g0) and Q >= J everywhere (Huber's rho is
    majorised by the quadratic through r0 with weight psi(r0)/r0)."""
    r0 = t - Phi @ g0
    w = irls_weights(r0, kt)
    c = huber_rho(r0, kt) - 0.5 * w * r0 * r0
    r = t - Phi @ g
    Q = float((0.5 * w * r * r + c).sum()) / sigma ** 2
    if mu is not None:
        d = g - mu
        Q += 0.5 * float(d @ (prec * d))
    return Q


def irls_step(g0, Phi, t, kt, mu=None, prec=None, sigma=1.0):
    """The minimiser of surrogate(.; g0): (Phi^T W Phi / sigma^2 + P) g = Phi^T W t / sigma^2 + P mu. For this
    model (linear in g) it is the Gauss-Newton step on the reweighted least-squares problem, exactly."""
    w = irls_weights(t - Phi @ g0, kt)
    A = Phi.T @ (w[:, None] * Phi) / sigma ** 2
    rhs = Phi.T @ (w * t) / sigma ** 2
    if mu is not None:
        A = A + np.diag(prec)
        rhs = rhs + prec * mu
    return np.linalg.solve(A, rhs)


class CameraPrior:
    """h_p(x, y) of one camera (frame size W x H)."""

    def __init__(self, g, W, H, s=None, kind="robust", n=0):
        self.g, self.W, self.H, self.s, self.kind, self.n = np.asarray(g, np.float64), W, H, s, kind, n

    def log_h(self, x, y):
        return features(x, y, self.W, self.H) @ self.g

    def h(self, x, y):
        return np.exp(self.log_h(x, y))

    def to_json(self):
        return {"g": self.g.tolist(), "W": self.W, "H": self.H, "s": self.s, "kind": self.kind, "n": self.n}

    @classmethod
    def from_json(cls, d):
        return cls(d["g"], d["W"], d["H"], d.get("s"), d.get("kind", "robust"), d.get("n", 0))


def fit_cameras(samples):
    """samples: {camera: (x_foot, y_foot, h, W, H)} of labelled players -> ({camera: CameraPrior},
    population summary). Cameras with >= MIN_BOXES boxes are fitted alone and define the empirical-Bayes
    prior of the others; cameras without boxes get none."""
    priors, full = {}, {}
    for cam, (x, y, h, W, H) in samples.items():
        if len(h) >= MIN_BOXES:
            g, s = fit(x, y, h, W, H)
            priors[cam] = CameraPrior(g, W, H, s, "robust", len(h))
            full[cam] = (g, s)
    pop = None
    if len(full) >= 2:
        G = np.stack([g for g, _ in full.values()])
        var = G.var(axis=0, ddof=1)
        prec = np.where(np.arange(6) == 0, 0.0, 1.0 / np.maximum(var, 1e-6))
        sigma = float(np.median([s for _, s in full.values()]))
        pop = {"mu": G.mean(0), "prec": prec, "sigma": sigma, "cameras": len(full)}
        for cam, (x, y, h, W, H) in samples.items():
            if 0 < len(h) < MIN_BOXES:
                g, s = fit(x, y, h, W, H, pop["mu"], pop["prec"], sigma)
                priors[cam] = CameraPrior(g, W, H, s, "empirical_bayes", len(h))
    summary = None if pop is None else {"mu": pop["mu"].tolist(), "prec": pop["prec"].tolist(),
                                        "sigma": pop["sigma"], "cameras": pop["cameras"]}
    return priors, summary


def camera_samples(items):
    """{camera: (x_foot, y_foot, h, W, H)} from index items: the non-ignored occ 0/1 boxes."""
    acc = {}
    for it in items:
        b = np.asarray(it["boxes"], np.float64).reshape(-1, 4)
        occ = np.asarray(it.get("occ") or [0] * len(b))
        ign = np.asarray(it.get("ignore") or [False] * len(b), bool)
        keep = (occ < 2) & ~ign & (b[:, 3] > b[:, 1])
        cam = camera_of(it.get("frame_id") or it["id"])
        xs, ys, hs, W, H = acc.get(cam, ([], [], [], it["width"], it["height"]))
        xs += list((b[keep, 0] + b[keep, 2]) / 2)
        ys += list(b[keep, 3])
        hs += list(b[keep, 3] - b[keep, 1])
        acc[cam] = (xs, ys, hs, W, H)
    return {c: (np.asarray(x), np.asarray(y), np.asarray(h), W, H) for c, (x, y, h, W, H) in acc.items()}
