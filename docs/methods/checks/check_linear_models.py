"""Method 2 objectives: L2-regularised logistic regression and linear SVMs
(hinge and squared hinge), gradients w.r.t. the parameters (w, b).

Derivations: docs/methods/gradients.md sections 5-6. The hinge is not
differentiable at y z = 1, so the data are built with every margin at least
0.05 away from 1 (the finite-difference step is 1e-6). Run:
python docs/methods/checks/check_linear_models.py
"""
import numpy as np

from fd import HEADER, check, check_terms, row, sigmoid, softplus


def unpack(theta):
    return theta[:-1], theta[-1]


# logistic regression, t in {0,1}, optional per-sample weights c_i
def logreg(theta, X, t, lam, c=None):
    """L = (1/n) sum c_i [softplus(z_i) - t_i z_i] + lam/2 ||w||^2,  z = X w + b
    dL/dw = (1/n) X^T (c (s - t)) + lam w,   dL/db = (1/n) sum c (s - t)."""
    w, b = unpack(theta)
    n = len(t)
    c = np.ones(n) if c is None else c
    z = X @ w + b
    L = (c * (softplus(z) - t * z)).sum() / n + 0.5 * lam * w @ w
    r = c * (sigmoid(z) - t) / n
    return L, np.append(X.T @ r + lam * w, r.sum())


def logreg_hessian(theta, X, t, lam, c=None):
    """H = (1/n) Xa^T diag(c s (1-s)) Xa + lam diag(1,...,1,0),  Xa = [X, 1]."""
    w, b = unpack(theta)
    n = len(t)
    c = np.ones(n) if c is None else c
    s = sigmoid(X @ w + b)
    Xa = np.hstack([X, np.ones((n, 1))])
    H = Xa.T @ (Xa * (c * s * (1 - s))[:, None]) / n
    H[:-1, :-1] += lam * np.eye(X.shape[1])
    return H


# linear SVM primal with the hinge, y in {-1,+1}
def svm_hinge(theta, X, y, lam):
    """F = lam/2 ||w||^2 + (1/n) sum max(0, 1 - y z)
    subgradient: dF/dw = lam w - (1/n) sum_{y z < 1} y x,  dF/db = -(1/n) sum_{y z < 1} y."""
    w, b = unpack(theta)
    n = len(y)
    m = y * (X @ w + b)
    act = (m < 1).astype(float)
    F = 0.5 * lam * w @ w + np.maximum(0, 1 - m).sum() / n
    r = -y * act / n
    return F, np.append(X.T @ r + lam * w, r.sum())


# squared hinge (L2-SVM)
def svm_sqhinge(theta, X, y, lam):
    """F = lam/2 ||w||^2 + (1/n) sum max(0, 1 - y z)^2
    dF/dw = lam w - (2/n) sum y max(0, 1 - y z) x,  dF/db = -(2/n) sum y max(0, 1 - y z)."""
    w, b = unpack(theta)
    n = len(y)
    m = y * (X @ w + b)
    slack = np.maximum(0, 1 - m)
    F = 0.5 * lam * w @ w + (slack ** 2).sum() / n
    r = -2 * y * slack / n
    return F, np.append(X.T @ r + lam * w, r.sum())


def margins_away_from_one(X, y, theta, delta=0.05):
    """Shift rows of X along w so that no margin y z lies within delta of 1."""
    w, b = unpack(theta)
    X = X.copy()
    m = y * (X @ w + b)
    for i in np.nonzero(np.abs(m - 1) < delta)[0]:
        target = 1 + (2 * delta if m[i] >= 1 else -2 * delta)
        X[i] += (target - m[i]) * y[i] * w / (w @ w)    # z_i moves by (target - m_i) y_i
    return X


def run():
    rng = np.random.default_rng(22202043 % 2 ** 32)
    out = []
    n, d = 60, 9
    X = rng.standard_normal((n, d))
    t = (rng.uniform(size=n) < 0.3).astype(float)
    c = np.where(t > 0.5, 3.0, 1.0)                 # class weights (positives up-weighted)
    theta = rng.standard_normal(d + 1) * 0.5
    lam = 1e-2
    L, g = logreg(theta, X, t, lam, c)
    out.append(("logistic regression + L2 (class-weighted)", "(w, b)",
                check(lambda th: logreg(th, X, t, lam, c)[0], theta, g)))
    H = logreg_hessian(theta, X, t, lam, c)
    worst = None
    for j in range(d + 1):                          # row j of H = gradient of dL/dtheta_j
        res = check(lambda th: logreg(th, X, t, lam, c)[1][j], theta, H[j], seed=j)
        if worst is None or res["max_rel"] > worst["max_rel"]:
            worst = res
    worst = dict(worst, n=(d + 1) ** 2)
    out.append(("logistic regression Hessian (Newton/IRLS)", "rows of H", worst))

    y = np.where(rng.uniform(size=n) < 0.3, 1.0, -1.0)
    X2 = rng.standard_normal((n, d))
    theta = rng.standard_normal(d + 1) * 0.7
    X2 = margins_away_from_one(X2, y, theta)
    F, g = svm_hinge(theta, X2, y, lam)
    m = y * (X2 @ theta[:-1] + theta[-1])
    res = check(lambda th: svm_hinge(th, X2, y, lam)[0], theta, g)
    out.append((f"linear SVM, hinge ({int((m < 1).sum())}/{n} active)", "(w, b)", res))
    F, g = svm_sqhinge(theta, X2, y, lam)
    out.append(("linear SVM, squared hinge", "(w, b)", check(lambda th: svm_sqhinge(th, X2, y, lam)[0], theta, g)))

    # per-score forms used inside the CNNs (dl/ds), away from the kink for the hinge
    s = rng.standard_normal(80) * 2
    yy = np.where(rng.uniform(size=80) < 0.5, 1.0, -1.0)
    mm = yy * s
    mm = np.where(np.abs(mm - 1) < 0.05, mm + np.sign(mm - 1 + 1e-12) * 0.1, mm)
    s = mm * yy

    def hinge(sv):
        return np.maximum(0, 1 - yy * sv) / sv.size

    def sqhinge(sv):
        return np.maximum(0, 1 - yy * sv) ** 2 / sv.size
    out.append(("hinge max(0, 1 - y s)", "score s", check_terms(hinge, s, -yy * (yy * s < 1) / s.size)))
    out.append(("squared hinge max(0, 1 - y s)^2", "score s",
                check_terms(sqhinge, s, -2 * yy * np.maximum(0, 1 - yy * s) / s.size)))
    return out


if __name__ == "__main__":
    print(HEADER)
    for name, wrt, res in run():
        print(row(name, wrt, res))
