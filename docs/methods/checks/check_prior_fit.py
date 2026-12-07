"""The per-camera height prior fit (geometry_regression.md, section a):
robust MAP regression of log h on quadratic features of the foot point,

    J(g) = sum_i rho_k(r_i) / sigma^2 + 1/2 (g - mu)^T P (g - mu),   r_i = log h_i - phi_i^T g,
    rho_k(r) = r^2/2 (|r| <= k),  k |r| - k^2/2 (|r| > k),      k = 1.345 sigma,
    dJ/dg = -sum_i psi_k(r_i) phi_i / sigma^2 + P (g - mu),   psi_k(r) = clip(r, -k, k).

and the same for the h-linear family m = X b used for the main prior,
    J(b) = sum_i rho_k(log h_i - log m_i) / sigma^2,   dJ/db = -sum_i psi_k(r_i) x_i / (m_i sigma^2).
Checks (1) both gradients against central differences and (2) that the IRLS /
Gauss-Newton iterations (weights psi(r)/r; for the h-linear family the design
X / m) stop where the gradient vanishes. Synthetic data, 15 % gross outliers. Run:
python docs/methods/checks/check_prior_fit.py
"""
import numpy as np

from fd import HEADER, check, row

SIGMA = 0.12


def features(x, y):
    return np.c_[np.ones_like(x), y, x, y * y, x * y, x * x]


def J(g, Phi, logh, mu, P):
    r = logh - Phi @ g
    k = 1.345 * SIGMA
    a = np.abs(r)
    rho = np.where(a <= k, 0.5 * r * r, k * a - 0.5 * k * k)
    return rho.sum() / SIGMA ** 2 + 0.5 * (g - mu) @ P @ (g - mu)


def dJ(g, Phi, logh, mu, P):
    r = logh - Phi @ g
    k = 1.345 * SIGMA
    return -Phi.T @ np.clip(r, -k, k) / SIGMA ** 2 + P @ (g - mu)


def J_lin(b, X, h):
    """h-linear family m = X b:  J = sum rho_k(log h - log m) / sigma^2,
    dJ/db = -sum psi_k(r) x / (m sigma^2)."""
    r = np.log(h) - np.log(X @ b)
    k = 1.345 * SIGMA
    a = np.abs(r)
    return np.where(a <= k, 0.5 * r * r, k * a - 0.5 * k * k).sum() / SIGMA ** 2


def dJ_lin(b, X, h):
    m = X @ b
    r = np.log(h) - np.log(m)
    k = 1.345 * SIGMA
    return -X.T @ (np.clip(r, -k, k) / m) / SIGMA ** 2


def gauss_newton(X, h, iters=60):
    """The IRLS step of geometry_fit_proposals.fit with the scale fixed at SIGMA."""
    b = np.linalg.lstsq(X, h, rcond=None)[0]
    k = 1.345 * SIGMA
    for _ in range(iters):
        m = X @ b
        r = np.log(h / m)
        w = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-12))
        Xt = X / m[:, None]
        b = b + np.linalg.lstsq(Xt * np.sqrt(w)[:, None], r * np.sqrt(w), rcond=None)[0]
    return b


def irls(Phi, logh, mu, P, iters=50):
    g = mu.copy()
    k = 1.345 * SIGMA
    for _ in range(iters):
        r = logh - Phi @ g
        w = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-12))
        A = (Phi * w[:, None]).T @ Phi / SIGMA ** 2 + P
        g = np.linalg.solve(A, (Phi * w[:, None]).T @ logh / SIGMA ** 2 + P @ mu)
    return g


def run():
    rng = np.random.default_rng(11)
    n = 120
    x, y = rng.uniform(-0.5, 0.5, n), rng.uniform(-0.4, 0.5, n)
    Phi = features(x, y)
    g_true = np.array([4.3, 1.6, 0.2, -0.5, 0.3, -0.4])
    logh = Phi @ g_true + rng.normal(0, SIGMA, n)
    out_idx = rng.choice(n, 18, replace=False)             # occlusion / crouching / false positives
    logh[out_idx] += rng.choice([-1, 1], 18) * rng.uniform(0.4, 1.0, 18)
    mu = g_true + rng.normal(0, 0.2, 6)                    # prior from other cameras
    P = np.diag([1e-6, 25.0, 25.0, 25.0, 25.0, 25.0])
    out = []
    g0 = mu + rng.normal(0, 0.3, 6)
    out.append(("robust MAP prior objective J(g)", "coefficients g",
                check(lambda v: J(v, Phi, logh, mu, P), g0, dJ(g0, Phi, logh, mu, P))))
    g_hat = irls(Phi, logh, mu, P)
    gn = float(np.abs(dJ(g_hat, Phi, logh, mu, P)).max())
    out.append(("  (IRLS fixed point: max abs dJ/dg at the solution)", "-",
                dict(n=6, max_rel=0.0, max_abs=gn, floor=0.0, n_zero=0, ok=bool(gn < 1e-8))))

    # h-linear family: h = X b (quadratic in the foot point), Huber on log(h / m)
    h = np.exp(logh)
    b_true = np.linalg.lstsq(Phi, np.exp(Phi @ g_true), rcond=None)[0]
    b0 = b_true * (1 + rng.normal(0, 0.05, 6))
    out.append(("robust h-linear prior objective J(b)", "coefficients b",
                check(lambda v: J_lin(v, Phi, h), b0, dJ_lin(b0, Phi, h))))
    b_hat = gauss_newton(Phi, h)
    gn = float(np.abs(dJ_lin(b_hat, Phi, h)).max() / np.abs(dJ_lin(b0, Phi, h)).max())
    out.append(("  (Gauss-Newton IRLS fixed point: max abs dJ/db, relative to the start)", "-",
                dict(n=6, max_rel=0.0, max_abs=gn, floor=0.0, n_zero=0, ok=bool(gn < 1e-8))))
    return out


if __name__ == "__main__":
    print(HEADER)
    for name, wrt, res in run():
        print(row(name, wrt, res))
