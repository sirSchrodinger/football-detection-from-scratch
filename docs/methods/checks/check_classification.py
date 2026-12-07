"""Classification losses of methods 2-4, gradients w.r.t. the logits.

Derivations: docs/methods/gradients.md sections 1-4. Every analytic gradient
below is written exactly as derived there and compared with central finite
differences (fd.check). Run: python docs/methods/checks/check_classification.py
"""
import numpy as np

from fd import HEADER, check_terms, row, sigmoid, softplus


# 1. sigmoid (binary) cross-entropy on logits, optional pos_weight and weights
def bce(z, t, pw=1.0, w=None):
    """l = pw t softplus(-z) + (1-t) softplus(z);  dl/dz = s (pw t + 1 - t) - pw t."""
    w = np.ones_like(z) if w is None else w
    s = sigmoid(z)
    loss = w * (pw * t * softplus(-z) + (1 - t) * softplus(z))
    grad = w * (s * (pw * t + 1 - t) - pw * t)
    return loss / z.size, grad / z.size          # per-term losses (total = sum), gradient


# 2. softmax cross-entropy with per-sample weights (weighted mean)
def softmax_ce(z, y, w):
    """L = -sum_n w_n log softmax(z_n)[y_n] / sum_n w_n;  dL/dz_nk = w_n (p_nk - [k=y_n]) / sum w."""
    m = z.max(1, keepdims=True)
    lse = m + np.log(np.exp(z - m).sum(1, keepdims=True))
    logp = z - lse
    n = np.arange(len(y))
    loss = -(w * logp[n, y]) / w.sum()           # one term per row
    g = np.exp(logp)
    g[n, y] -= 1
    return loss, g * (w / w.sum())[:, None]


# 3. alpha-balanced focal loss (Lin et al. 2017, eq. 5), sum / normalizer
def focal(z, t, alpha=0.25, gamma=2.0, norm=1.0):
    """t=1: l = -a (1-p)^g log p        dl/dz = a (1-p)^g (g p log p - (1-p))
       t=0: l = -(1-a) p^g log(1-p)     dl/dz = (1-a) p^g (p - g (1-p) log(1-p))"""
    p, q = sigmoid(z), sigmoid(-z)                 # q = 1 - p without cancellation
    logp, logq = -softplus(-z), -softplus(z)
    pos = t > 0.5
    loss = np.where(pos, -alpha * q ** gamma * logp, -(1 - alpha) * p ** gamma * logq)
    grad = np.where(pos, alpha * q ** gamma * (gamma * p * logp - q),
                    (1 - alpha) * p ** gamma * (p - gamma * q * logq))
    return loss / norm, grad / norm


def focal_grad_paper(z, y, gamma):
    """Lin et al. 2017, appendix B, eq. (9), non-alpha-balanced FL, y in {-1,+1}:
    dFL/dx = y (1 - pt)^g (g pt log pt + pt - 1),  pt = p if y = 1 else 1 - p."""
    p = sigmoid(z)
    pt = np.where(y > 0, p, 1 - p)
    return y * (1 - pt) ** gamma * (gamma * pt * np.log(pt) + pt - 1)


# 4. penalty-reduced focal loss (CornerNet eq. 1, CenterNet eq. 1), sum / N objects
def pr_focal(z, Y, N, a=2.0, b=4.0, mask=None):
    """Y = 1: l = -(1-p)^a log p                 dl/dz = (1-p)^a (a p log p - (1-p))
       Y < 1: l = -(1-Y)^b p^a log(1-p)          dl/dz = (1-Y)^b p^a (p - a (1-p) log(1-p))
       mask (0/1) removes ignored locations from both the loss and the gradient."""
    p, q = sigmoid(z), sigmoid(-z)
    logp, logq = -softplus(-z), -softplus(z)
    peak = Y >= 1.0
    loss = np.where(peak, -q ** a * logp, -(1 - Y) ** b * p ** a * logq)
    grad = np.where(peak, q ** a * (a * p * logp - q), (1 - Y) ** b * p ** a * (p - a * q * logq))
    if mask is not None:
        loss, grad = loss * mask, grad * mask
    return loss / N, grad / N


def gaussian_heatmap(H, W, centres, sig):
    """Elliptical Gaussian splats with exact 1 at each (integer) centre, element-wise max."""
    yy, xx = np.mgrid[0:H, 0:W]
    Y = np.zeros((H, W))
    for (cx, cy), (sx, sy) in zip(centres, sig):
        g = np.exp(-(xx - cx) ** 2 / (2 * sx ** 2) - (yy - cy) ** 2 / (2 * sy ** 2))
        Y = np.maximum(Y, g)
    return Y


def run():
    rng = np.random.default_rng(485)
    out = []

    z = rng.standard_normal((8, 5)) * 3
    t = rng.uniform(0, 1, (8, 5))
    w = rng.uniform(0.2, 2.0, (8, 5))
    L, g = bce(z, t, pw=3.0, w=w)
    out.append(("sigmoid BCE (pos_weight 3, weights)", "logits z",
                check_terms(lambda x: bce(x, t, 3.0, w)[0], z, g)))

    z = rng.standard_normal((10, 4)) * 2
    y = rng.integers(0, 4, 10)
    w = rng.uniform(0.2, 2.0, 10)
    L, g = softmax_ce(z, y, w)
    out.append(("softmax CE (weighted mean)", "logits z",
                check_terms(lambda x: softmax_ce(x, y, w)[0], z, g, grouped=True)))

    z = rng.standard_normal(200) * 3
    t = (rng.uniform(size=200) < 0.1).astype(float)
    L, g = focal(z, t, 0.25, 2.0, norm=max(1.0, t.sum()))
    out.append(("focal, alpha=0.25, gamma=2, /N_pos", "logits z",
                check_terms(lambda x: focal(x, t, 0.25, 2.0, max(1.0, t.sum()))[0], z, g)))
    # agreement with the paper's own derivative (alpha_t = 1): value comparison
    yy = np.where(t > 0.5, 1.0, -1.0)
    _, g1 = focal(z, t, alpha=1.0, gamma=2.0)          # alpha=1 on positives
    _, g0 = focal(z, t, alpha=0.0, gamma=2.0)          # (1-alpha)=1 on negatives
    mine = np.where(t > 0.5, g1, g0)
    paper = focal_grad_paper(z, yy, 2.0)
    out.append(("  (focal vs Lin et al. eq. 9, max abs diff)", "-",
                dict(n=z.size, max_rel=0.0, max_abs=float(np.abs(mine - paper).max()), floor=0.0,
                     n_zero=0, ok=bool(np.abs(mine - paper).max() < 1e-12))))

    H, W = 24, 32
    centres = [(5, 6), (20, 11), (22, 13), (12, 19)]      # two overlapping players
    sig = [(0.6, 1.2), (1.1, 2.9), (0.9, 2.2), (0.3, 0.5)]
    Y = gaussian_heatmap(H, W, centres, sig)
    z = rng.standard_normal((H, W)) * 2 - 2.0
    for cx, cy in centres:                                  # confident and unconfident peaks
        z[cy, cx] = rng.choice([-3.0, 0.5, 4.0])
    N = len(centres)
    L, g = pr_focal(z, Y, N)
    out.append(("penalty-reduced focal (a=2, b=4), /N", "logits z",
                check_terms(lambda x: pr_focal(x, Y, N)[0], z, g, n_max=H * W)))
    mask = np.ones((H, W))
    mask[15:24, 8:16] = 0                                   # an ignore region (e.g. occ-2 player)
    L, g = pr_focal(z, Y, N, mask=mask)
    out.append(("penalty-reduced focal with ignore mask", "logits z",
                check_terms(lambda x: pr_focal(x, Y, N, mask=mask)[0], z, g, n_max=H * W)))
    return out


if __name__ == "__main__":
    print(HEADER)
    for name, wrt, res in run():
        print(row(name, wrt, res))
