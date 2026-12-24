"""The two linear classifiers of method 2 on HOG windows (design m2 §3; derivatives: gradients.md §6-7).

Both score a window as z = w.x + b; only the loss differs.

Logistic regression (gradients.md §6):
    L(w, b) = 1/n sum_i c_i [softplus(z_i) - t_i z_i] + lam/2 |w|^2          (b is not penalised)
    grad_w = 1/n X^T (c (sigmoid(z) - t)) + lam w,    dL/db = 1/n sum_i c_i (sigmoid(z_i) - t_i).
Trained by full-batch gradient descent with Nesterov momentum: step 1/Lip, Lip = lam + |[Xc, 1]|_2^2 / 4n
the Lipschitz constant of the gradient (the spectral norm by power iteration), momentum restarted
whenever it points uphill (the gradient scheme of O'Donoghue & Candes 2015). The solver works on the
centred features Xc = X - mean without copying X: b is not penalised, so this is an exact change of
variables (b = b_c - w.mean), and it removes the large eigenvalue that the all-positive HOG vectors put
on the mean direction.
It stops when |grad| <= tol |grad at w = 0, b = 0|; L is convex, so a small gradient certifies the
optimum.

Linear SVM (gradients.md §7):
    F(theta) = lam/2 |theta|^2 + 1/n sum_i max(0, 1 - y_i theta.x~_i),    x~ = (x, BIAS),
the bias as a constant feature, penalised like the rest (Pegasos' analysis has no bias; a free bias
loses the strong convexity). Subgradient lam theta - 1/n sum_{y z < 1} y x~ (the value at a kink,
y z = 1, is taken as 0). Pegasos (Shalev-Shwartz et al. 2011, Fig. 2): at step t a mini-batch A_t of k
windows, eta_t = 1/(lam t), theta <- theta - eta_t (the subgradient on A_t, i.e. svm_objective on the
batch), then the projection onto |theta| <= 1/sqrt(lam). The batches run through a fresh permutation
every epoch instead of being drawn with replacement, and the result is the average of the iterates of
the second half of the steps (pegasos(average)). refit_bias() then optionally replaces b by the exact
minimiser of the hinge term with w fixed (a free bias, as SVMLight's).
"""
import numpy as np

from course.nn.functional import sigmoid, softplus

BIAS = 1.0


def logreg_loss_grad(theta, X, t, lam, c=None):
    """theta = (w, b) -> (L, dL/dtheta), the objective above."""
    w, b = theta[:-1], theta[-1]
    z = X @ w.astype(X.dtype, copy=False) + b
    z = z.astype(np.float64, copy=False)
    n = len(t)
    cw = np.ones(n) if c is None else np.asarray(c, np.float64)
    loss = float((cw * (softplus(z) - t * z)).sum() / n + 0.5 * lam * float(w @ w))
    r = cw * (sigmoid(z) - t) / n
    g = np.empty(len(theta), np.float64)
    g[:-1] = X.T @ r.astype(X.dtype, copy=False) + lam * w
    g[-1] = r.sum()
    return loss, g


def _lipschitz(X, mu, lam, c_max, iters=30, seed=0):
    """lam + c_max |[X - mu, 1]|_2^2 / (4 n): the columns of X - mu are centred, hence orthogonal to the
    ones column, so the squared norm is max(|X - mu|_2^2, n)."""
    n = X.shape[0]
    v = np.random.default_rng(seed).standard_normal(X.shape[1])
    s = 0.0
    for _ in range(iters):
        v /= np.linalg.norm(v)
        u = X @ v.astype(X.dtype) - float(mu @ v)
        v = (X.T @ u.astype(X.dtype)).astype(np.float64) - mu * u.sum()
        s = float(np.linalg.norm(v))
    return lam + c_max * max(1.01 * s, n) / (4 * n)


def train_logreg(X, t, lam, iters=3000, tol=1e-4, c=None, log=None):
    """(w, b, info) minimising the logistic objective by accelerated gradient descent (module docstring)."""
    X = np.asarray(X)
    t = np.asarray(t, np.float64)
    n, d = X.shape
    mu = X.mean(axis=0, dtype=np.float64)
    cw = np.ones(n) if c is None else np.asarray(c, np.float64)
    step = 1.0 / _lipschitz(X, mu, lam, float(cw.max()))

    def f(th):                      # objective and gradient in the centred variables (w, b_c)
        w, bc = th[:-1], th[-1]
        return logreg_loss_grad(np.r_[w, bc - mu @ w], X, t, lam, cw)

    def grad_c(th, g):              # d/d(w, b_c) from d/d(w, b): dw_c = dw - mu db, db_c = db
        return np.r_[g[:-1] - mu * g[-1], g[-1]]

    th = np.zeros(d + 1)
    y, k, restarts, hist, g0 = th.copy(), 0, 0, [], None
    for it in range(1, iters + 1):
        ly, gy = f(y)
        gy = grad_c(y, gy)
        gn = float(np.linalg.norm(gy))
        g0 = gn if g0 is None else g0
        if it % 50 == 1:
            hist.append(ly)
            if log:
                log(f"  logreg it {it}: loss {ly:.6f} |grad|/|grad0| {gn / g0:.2e}")
        if gn <= tol * g0:
            th = y
            break
        th_new = y - step * gy
        if gy @ (th_new - th) > 0:   # the momentum points uphill: restart it (gradient scheme)
            restarts += 1
            k = 0
        k += 1
        y = th_new + (k - 1) / (k + 2) * (th_new - th)
        th = th_new
    loss, g = f(th)
    w = th[:-1]
    b = th[-1] - float(mu @ w)
    info = {"iters": it, "loss": loss, "grad_rel": float(np.linalg.norm(grad_c(th, g)) / g0),
            "restarts": restarts, "step": step, "loss_every_50": [round(v, 6) for v in hist]}
    return w, b, info


def svm_objective(theta, X, y, lam, bias=BIAS):
    """theta = (w, w_b) on x~ = (x, bias) -> (F, a subgradient of F)."""
    w, wb = theta[:-1], theta[-1]
    z = (X @ w.astype(X.dtype, copy=False)).astype(np.float64) + bias * wb
    n = len(y)
    margin = 1 - y * z
    active = margin > 0
    F = float(0.5 * lam * float(theta @ theta) + np.maximum(margin, 0).sum() / n)
    ya = (y * active) / n
    g = lam * np.asarray(theta, np.float64).copy()
    g[:-1] -= X.T @ ya.astype(X.dtype, copy=False)
    g[-1] -= bias * ya.sum()
    return F, g


def pegasos(X, y, lam, epochs=100, k=16, seed=0, project=True, bias=BIAS, average=0.5, log=None):
    """(w, b, info): the Pegasos iterations of the module docstring; b = bias * w_b.
    With average > 0 the result is the mean of the iterates of the last `average` share of the steps
    (suffix averaging, Rakhlin, Shamir & Sridharan 2012): Pegasos' convergence theorem is stated for an
    averaged iterate, and at small lam the last iterate of mini-batch steps fluctuates (on our HOG
    windows, with batches of 256 at lam = 2e-4, its objective moved by up to a factor of 2 between
    epochs). average = 0: the last iterate. Pegasos' bound is O~(R^2 / (lam T)) in the number of steps T,
    so for a given number of passes small batches converge further (measured on our windows: batches of 16
    end within 0.2 % of the certified optimum at lam = 1.2e-3 and within 5 % at lam = 1.2e-4)."""
    X = np.asarray(X)
    y = np.asarray(y, np.float64)
    n, d = X.shape
    theta = np.zeros(d + 1)
    rng = np.random.default_rng(seed)
    radius = 1.0 / np.sqrt(lam)
    total = epochs * (-(-n // k))
    first_avg = int(total * (1 - average)) if average > 0 else total
    mean, n_mean = np.zeros(d + 1), 0
    t, hist = 0, []
    for ep in range(epochs):
        order = rng.permutation(n)
        for a in range(0, n, k):
            idx = np.sort(order[a:a + k])
            t += 1
            _, g = svm_objective(theta, X[idx], y[idx], lam, bias)
            theta -= g / (lam * t)
            if project:
                nrm = float(np.linalg.norm(theta))
                if nrm > radius:
                    theta *= radius / nrm
            if t > first_avg:
                n_mean += 1
                mean += (theta - mean) / n_mean
        F, _ = svm_objective(theta, X, y, lam, bias)
        hist.append(F)
        if log:
            log(f"  pegasos epoch {ep + 1}: F {F:.6f}")
    out = mean if n_mean else theta
    F_out, _ = svm_objective(out, X, y, lam, bias)
    z = (X @ out[:-1].astype(X.dtype)).astype(np.float64)
    info = {"steps": t, "averaged_steps": n_mean, "objective": F_out,
            "objective_per_epoch": [round(v, 6) for v in hist],
            "train_margin_violators": float((y * (z + bias * out[-1]) < 1).mean())}
    return out[:-1].copy(), bias * float(out[-1]), info


def svm_dual_bound(X, y, lam, epochs=20, bias=BIAS, seed=0):
    """A certificate for Pegasos: a lower bound on min F from the SVM dual,
        max_alpha D(alpha) = sum_i alpha_i - 1/2 |sum_i alpha_i y_i x~_i|^2,   0 <= alpha_i <= U = 1/(lam n),
    since F(theta) = lam (1/2 |theta|^2 + U sum_i hinge_i), so min F = lam max D >= lam D(alpha) for every
    feasible alpha (weak duality). alpha comes from dual coordinate ascent (Hsieh et al. 2008: each step
    maximises D exactly in one alpha_i). Returns (lam D(alpha), theta(alpha) = sum alpha_i y_i x~_i); F at
    that theta is an upper bound on min F, and the two meet at the optimum."""
    X = np.asarray(X)
    y = np.asarray(y, np.float64)
    n, d = X.shape
    U = 1.0 / (lam * n)
    q = np.einsum("ij,ij->i", X, X).astype(np.float64) + bias * bias
    alpha = np.zeros(n)
    w, wb = np.zeros(d), 0.0
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for i in rng.permutation(n):
            xi = X[i]
            g = y[i] * (float(xi @ w) + bias * wb) - 1.0
            a = min(max(alpha[i] - g / q[i], 0.0), U)
            if a != alpha[i]:
                step = (a - alpha[i]) * y[i]
                w += step * xi
                wb += step * bias
                alpha[i] = a
    theta = np.r_[w, wb]
    return lam * (alpha.sum() - 0.5 * float(theta @ theta)), theta


def hinge_mean(s, y, b):
    return float(np.maximum(0, 1 - y * (s + b)).mean())


def refit_bias(s, y):
    """argmin_b 1/n sum_i max(0, 1 - y_i (s_i + b)) for scores s with the bias left out, exactly: the
    function is convex and piecewise linear, so the minimum is at a kink b = y_i - s_i; all kinks are
    evaluated at once with sorted prefix sums."""
    s, y = np.asarray(s, np.float64), np.asarray(y, np.float64)
    u = np.sort(1 - s[y > 0])            # a positive is active while b < u_i, costing u_i - b
    v = np.sort(-1 - s[y < 0])           # a negative is active while b > v_j, costing b - v_j
    cand = np.concatenate([u, v])
    cu, cv = np.r_[0, np.cumsum(u)], np.r_[0, np.cumsum(v)]
    iu = np.searchsorted(u, cand, side="right")
    iv = np.searchsorted(v, cand, side="left")
    pos = (cu[-1] - cu[iu]) - (len(u) - iu) * cand
    neg = iv * cand - cv[iv]
    return float(cand[np.argmin(pos + neg)])
