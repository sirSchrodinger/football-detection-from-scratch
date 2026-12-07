"""Box-size / offset regression losses, gradients w.r.t. the network outputs.

Derivations: docs/methods/gradients.md sections 7-8 and
docs/methods/geometry_regression.md (log-ratio targets relative to the
per-camera height prior). L1 is not differentiable at a zero residual, so
residuals are kept at least 1e-3 away from 0 (step 1e-6). Run:
python docs/methods/checks/check_regression.py
"""
import numpy as np

from fd import HEADER, away_from, check_terms, row


def smooth_l1(p, t, beta=1.0):
    """Fast R-CNN eq. 3 generalised to beta: l = 0.5 d^2/beta (|d| < beta), |d| - beta/2 otherwise.
    dl/dp = d/beta inside, sign(d) outside."""
    d = p - t
    a = np.abs(d)
    inside = a < beta
    loss = np.where(inside, 0.5 * d * d / beta, a - 0.5 * beta)
    grad = np.where(inside, d / beta, np.sign(d))
    return loss / p.size, grad / p.size


def l1_logratio(s_hat, h_true, h_prior):
    """Size head predicts s_hat; decoded height h = h_prior exp(s_hat).
    Target s* = log(h_true / h_prior).  l = |s_hat - s*| = |log(h / h_true)|.
    dl/ds_hat = sign(s_hat - s*)."""
    r = s_hat - np.log(h_true / h_prior)
    return np.abs(r) / r.size, np.sign(r) / r.size


def l1_log_of_pixels(h_hat, h_true):
    """If the head outputs pixels h_hat (> 0) and the loss is taken in log space:
    l = |log h_hat - log h_true|,  dl/dh_hat = sign(log h_hat - log h_true) / h_hat."""
    r = np.log(h_hat) - np.log(h_true)
    return np.abs(r) / r.size, np.sign(r) / h_hat / r.size


def laplace_nll(s_hat, u, target):
    """Heteroscedastic Laplace NLL with u = log b predicted per box:
    l = |r| exp(-u) + u  (+ log 2),  r = s_hat - target.
    dl/ds_hat = sign(r) exp(-u),   dl/du = 1 - |r| exp(-u)   (zero at b = |r|)."""
    r = s_hat - target
    e = np.exp(-u)
    loss = np.abs(r) * e + u
    return loss / r.size, np.sign(r) * e / r.size, (1 - np.abs(r) * e) / r.size


def gauss_nll(s_hat, u, target):
    """Kendall & Gal (2017) eq. 8 form with u = log sigma^2:
    l = 0.5 exp(-u) r^2 + 0.5 u,  dl/ds_hat = exp(-u) r,  dl/du = 0.5 - 0.5 exp(-u) r^2."""
    r = s_hat - target
    e = np.exp(-u)
    loss = 0.5 * e * r * r + 0.5 * u
    return loss / r.size, e * r / r.size, (0.5 - 0.5 * e * r * r) / r.size


def run():
    rng = np.random.default_rng(2026)
    out = []
    for beta in (1.0, 0.1):
        t = rng.standard_normal(60) * 0.5
        d = away_from(rng.standard_normal(60) * 1.5 * beta, [-beta, beta], 1e-3)
        p = t + d
        L, g = smooth_l1(p, t, beta)
        out.append((f"smooth L1, beta={beta}", "prediction p", check_terms(lambda x: smooth_l1(x, t, beta)[0], p, g)))

    h_prior = rng.uniform(20, 300, 50)                    # prior height at the anchor row (px)
    h_true = h_prior * np.exp(rng.standard_normal(50) * 0.12)
    s_star = np.log(h_true / h_prior)
    s_hat = s_star + away_from(rng.standard_normal(50) * 0.1, [0.0], 1e-3)
    L, g = l1_logratio(s_hat, h_true, h_prior)
    out.append(("L1 on log(h / h_prior)", "size output s_hat",
                check_terms(lambda x: l1_logratio(x, h_true, h_prior)[0], s_hat, g)))

    h_hat = h_true * np.exp(away_from(rng.standard_normal(50) * 0.1, [0.0], 1e-3))
    L, g = l1_log_of_pixels(h_hat, h_true)
    out.append(("L1 on log h, head outputs pixels", "h_hat (px)", check_terms(lambda x: l1_log_of_pixels(x, h_true)[0],
                                                                       h_hat, g)))

    u = rng.standard_normal(50) * 0.5 - 2.0
    L, gs, gu = laplace_nll(s_hat, u, s_star)
    out.append(("Laplace NLL abs(r) e^-u + u", "s_hat", check_terms(lambda x: laplace_nll(x, u, s_star)[0], s_hat, gs)))
    out.append(("Laplace NLL abs(r) e^-u + u", "u = log b", check_terms(lambda x: laplace_nll(s_hat, x, s_star)[0], u, gu)))
    L, gs, gu = gauss_nll(s_hat, u, s_star)
    out.append(("Gaussian NLL (Kendall & Gal eq. 8)", "s_hat", check_terms(lambda x: gauss_nll(x, u, s_star)[0], s_hat, gs)))
    out.append(("Gaussian NLL (Kendall & Gal eq. 8)", "u = log sigma^2",
                check_terms(lambda x: gauss_nll(s_hat, x, s_star)[0], u, gu)))
    return out


if __name__ == "__main__":
    print(HEADER)
    for name, wrt, res in run():
        print(row(name, wrt, res))
