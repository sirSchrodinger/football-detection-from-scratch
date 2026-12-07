"""Method 2 classifiers: the logistic-regression gradient and the SVM subgradient against central finite
differences (course/gradcheck.py, float64), each with deliberately wrong versions that must fail;
Pegasos' update against the paper's formula and its convergence on separable data to the known
max-margin solution; gradient descent for logistic regression against Newton's method; the exact
bias refit against a grid."""
import numpy as np

from course.gradcheck import all_ok, check_loss
from course.hog.classifiers import (logreg_loss_grad, pegasos, refit_bias, hinge_mean, svm_dual_bound,
                                    svm_objective, train_logreg)
from course.nn.functional import sigmoid

LAM = 0.03


def logreg_data(n=60, d=9, seed=0):
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, d))
    t = (r.uniform(size=n) < 0.4).astype(float)
    c = np.where(t > 0, 3.0, 1.0)                    # positives up-weighted
    theta = r.standard_normal(d + 1) * 0.5
    return X, t, c, theta


def test_logreg_gradient():
    X, t, c, theta = logreg_data()
    rows = check_loss(logreg_loss_grad, theta, X, t, LAM, c)
    assert all_ok(rows), rows
    rows = check_loss(logreg_loss_grad, theta, X, t, LAM)
    assert all_ok(rows), rows


def wrong_logreg(kind):
    def fn(theta, X, t, lam, c=None):
        loss, g = logreg_loss_grad(theta, X, t, lam, c)
        g = g.copy()
        if kind == "lam_w_missing":
            g[:-1] -= lam * theta[:-1]
        elif kind == "bias_penalised":                 # the gradient of a penalty the loss does not have
            g[-1] += lam * theta[-1]
        elif kind == "t_not_subtracted":               # d/dz softplus only, the -t z term forgotten
            z = X @ theta[:-1] + theta[-1]
            r = (np.ones(len(t)) if c is None else c) * sigmoid(z) / len(t)
            g = np.r_[X.T @ r + lam * theta[:-1], r.sum()]
        elif kind == "scale_0.1pct":
            g *= 1.001
        return loss, g
    return fn


def test_logreg_negative_controls():
    X, t, c, theta = logreg_data()
    for kind in ("lam_w_missing", "bias_penalised", "t_not_subtracted", "scale_0.1pct"):
        assert not all_ok(check_loss(wrong_logreg(kind), theta, X, t, LAM, c)), kind


def svm_data(n=60, d=9, seed=1, gap=1e-2):
    """Data and a parameter point with every margin y z at least `gap` from the kink y z = 1 (the
    finite differences move z by ~1e-5), and both sides of it populated."""
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, d))
    y = np.where(r.uniform(size=n) < 0.5, 1.0, -1.0)
    theta = r.standard_normal(d + 1) * 0.8
    z = X @ theta[:-1] + theta[-1]
    keep = np.abs(1 - y * z) > gap                   # drop the few examples too close to the kink
    X, y, z = X[keep], y[keep], z[keep]
    active = (y * z < 1).sum()
    assert 10 < active < len(y) - 10, active
    return X, y, theta


def test_svm_subgradient_where_differentiable():
    X, y, theta = svm_data()
    assert all_ok(check_loss(svm_objective, theta, X, y, LAM)), check_loss(svm_objective, theta, X, y, LAM)
    assert all_ok(check_loss(svm_objective, theta, X, y, LAM, bias=3.0))


def wrong_svm(kind):
    def fn(theta, X, y, lam, bias=1.0):
        F, g = svm_objective(theta, X, y, lam, bias)
        z = X @ theta[:-1] + bias * theta[-1]
        Xb = np.c_[X, np.full(len(y), bias)]
        if kind == "all_examples":                     # every example pushes, not only the violators
            g = lam * theta - (y / len(y)) @ Xb
        elif kind == "divided_by_violators":           # a classic Pegasos slip: 1/|A+| instead of 1/k
            act = y * z < 1
            g = lam * theta - (y * act) @ Xb / act.sum()
        elif kind == "lam_theta_missing":
            g = g - lam * theta
        return F, g
    return fn


def test_svm_negative_controls():
    X, y, theta = svm_data()
    for kind in ("all_examples", "divided_by_violators", "lam_theta_missing"):
        assert not all_ok(check_loss(wrong_svm(kind), theta, X, y, LAM)), kind


def test_pegasos_first_step_is_the_paper_formula():
    """At theta_1 = 0 every margin is violated, eta_1 = 1/lam, so theta_2 = (1/(lam k)) sum y x~."""
    X, y, _ = svm_data()
    w, b, _ = pegasos(X, y, LAM, epochs=1, k=len(y), project=False, bias=2.0, average=0)
    want = (y @ np.c_[X, np.full(len(y), 2.0)]) / (LAM * len(y))
    np.testing.assert_allclose(np.r_[w, b / 2.0], want, rtol=1e-12)


def separable(n_side=100, seed=2):
    """Two symmetric clouds; the closest points of each class are at x1 = +-2, so the max-margin
    separator is w = (1/2, 0), b = 0, and for lam <= 8/n it is also the soft-margin SVM optimum, with
    objective lam/8 (the bias feature has weight 0 by the symmetry (x, y) -> (-x, -y))."""
    r = np.random.default_rng(seed)
    P = np.c_[r.uniform(2.3, 4.0, n_side), r.uniform(-3, 3, n_side)]
    P[0], P[1] = (2.0, 1.0), (2.0, -1.5)
    X = np.r_[P, -P]
    y = np.r_[np.ones(n_side), -np.ones(n_side)]
    return X, y


def test_pegasos_converges_on_separable_data():
    X, y = separable()
    lam = 1.0 / len(y)
    w, b, info = pegasos(X, y, lam, epochs=3000, k=len(y), seed=0)          # full batch: deterministic
    assert np.abs(np.r_[w, b] - [0.5, 0.0, 0.0]).max() < 0.01, (w, b)
    F, _ = svm_objective(np.r_[w, b], X, y, lam)
    assert F - lam / 8 < 1e-3 * lam, (F, lam / 8)
    assert (np.sign(X @ w + b) == y).all()
    w, b, info = pegasos(X, y, lam, epochs=300, k=16, seed=0, average=0)    # mini-batches of 16, last iterate
    assert (np.sign(X @ w + b) == y).all() and abs(w[0] - 0.5) < 0.1 and abs(w[1]) < 0.1, (w, b)
    obj = info["objective_per_epoch"]
    assert obj[-1] < obj[0] and obj[-1] - lam / 8 < 0.05 * lam, obj[-1]
    w, b, info = pegasos(X, y, lam, epochs=300, k=16, seed=0)               # averaged second half
    assert np.abs(np.r_[w, b] - [0.5, 0.0, 0.0]).max() < 0.02 and info["objective"] - lam / 8 < 0.01 * lam, \
        (w, b, info["objective"])


def test_dual_bound_certifies_pegasos():
    """Weak duality both ways: the dual bound lies below the objective of any point (Pegasos' included)
    and meets the optimum, which is lam/8 on the separable data; on noisy data the bound and the
    primal point of the dual iterates close the gap, and averaged Pegasos lands inside it."""
    X, y = separable()
    lam = 1.0 / len(y)
    lb, th = svm_dual_bound(X, y, lam, epochs=200)
    assert abs(lb - lam / 8) < 1e-6 * lam and abs(svm_objective(th, X, y, lam)[0] - lam / 8) < 1e-6 * lam
    r = np.random.default_rng(6)
    X = r.standard_normal((300, 6))
    y = np.where(X[:, 0] + 0.8 * r.standard_normal(300) > 0, 1.0, -1.0)      # overlapping classes
    lam = 0.01
    lb, th = svm_dual_bound(X, y, lam, epochs=300)
    ub = svm_objective(th, X, y, lam)[0]
    assert 0 <= ub - lb < 2e-5 * ub, (lb, ub)                                # the gap closes
    w, b, info = pegasos(X, y, lam, epochs=400, k=32, seed=1)
    assert lb <= info["objective"] < lb + 0.01 * lb, (lb, info["objective"])
    assert svm_objective(np.zeros(7), X, y, lam)[0] > lb + 0.1                # the certificate can fail


def newton_logreg(X, t, lam, iters=30):
    th = np.zeros(X.shape[1] + 1)
    Xb = np.c_[X, np.ones(len(t))]
    reg = np.diag(np.r_[np.full(X.shape[1], lam), 0.0])
    for _ in range(iters):
        _, g = logreg_loss_grad(th, X, t, lam)
        s = sigmoid(Xb @ th)
        Hs = Xb.T @ (Xb * (s * (1 - s))[:, None]) / len(t) + reg
        th = th - np.linalg.solve(Hs, g)
    return th


def test_logreg_gradient_descent_reaches_the_newton_solution():
    r = np.random.default_rng(4)
    X = np.abs(r.standard_normal((400, 12))) + 1.0     # all-positive features with a large mean, as HOG
    t = (X[:, 0] - X[:, 1] + 0.5 * r.standard_normal(400) > 0).astype(float)
    lam = 1e-3
    w, b, info = train_logreg(X, t, lam, iters=20000, tol=1e-8)
    ref = newton_logreg(X, t, lam)
    assert info["grad_rel"] <= 1e-8, info
    np.testing.assert_allclose(np.r_[w, b], ref, atol=1e-5)
    _, g = logreg_loss_grad(np.r_[w, b], X, t, lam)
    assert np.linalg.norm(g) < 1e-6


def test_refit_bias_is_the_exact_minimiser():
    r = np.random.default_rng(5)
    s = r.standard_normal(300)
    y = np.where(s + 0.3 * r.standard_normal(300) > 0.4, 1.0, -1.0)
    b = refit_bias(s, y)
    grid = np.linspace(-4, 4, 80001)
    best = min(hinge_mean(s, y, g) for g in grid)
    assert hinge_mean(s, y, b) <= best + 1e-12
