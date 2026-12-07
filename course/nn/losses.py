"""Losses as pure functions returning (loss, dL/dinput).

The returned gradient already contains the reduction factor (1/N for mean),
so it can be fed straight into model.backward(). Derivations are written next
to each formula; tests/test_gradcheck_losses.py checks them numerically.
"""
from course import backend as B
from course.nn.functional import log_softmax, sigmoid, softplus


def _reduce(loss_el, grad_el, reduction, normalizer=None):
    if reduction == "sum":
        return loss_el.sum(), grad_el
    n = loss_el.size if normalizer is None else normalizer
    return loss_el.sum() / n, grad_el / n


def softmax_cross_entropy(logits, y, weight=None):
    """logits (N,K), integer labels y (N,), optional per-sample weights w.
    L = -sum_n w_n log softmax(z_n)[y_n] / sum_n w_n
    dL/dz_n = w_n (softmax(z_n) - onehot(y_n)) / sum w."""
    xp = B.xp_of(logits)
    N = logits.shape[0]
    rows = xp.arange(N)
    lsm = log_softmax(logits, axis=1)
    w = xp.ones(N, dtype=logits.dtype) if weight is None else weight.astype(logits.dtype)
    denom = w.sum()
    loss = -(w * lsm[rows, y]).sum() / denom
    g = xp.exp(lsm)
    g[rows, y] -= 1
    return loss, g * (w / denom)[:, None]


def bce_with_logits(z, t, pos_weight=1.0, weight=None, reduction="mean"):
    """Binary cross-entropy on logits, targets t in [0,1].
    l = pw t softplus(-z) + (1-t) softplus(z)      [= -pw t log s - (1-t) log(1-s)]
    dl/dz = s (pw t + 1 - t) - pw t,  s = sigmoid(z)."""
    s = sigmoid(z)
    loss = pos_weight * t * softplus(-z) + (1 - t) * softplus(z)
    grad = s * (pos_weight * t + 1 - t) - pos_weight * t
    if weight is not None:
        loss, grad = loss * weight, grad * weight
    return _reduce(loss, grad, reduction)


def sigmoid_focal_loss(z, t, alpha=0.25, gamma=2.0, normalizer=1.0):
    """Focal loss (Lin et al., 2017) for binary targets t in {0,1}, summed and
    divided by `normalizer` (typically the number of positive anchors).
    p = sigmoid(z);  t=1: l = -a (1-p)^g log p;  t=0: l = -(1-a) p^g log(1-p)
    t=1: dl/dz = a (1-p)^g (g p log p - (1-p))
    t=0: dl/dz = (1-a) p^g (p - g (1-p) log(1-p))."""
    xp = B.xp_of(z)
    p = sigmoid(z)
    logp, log1mp = -softplus(-z), -softplus(z)
    pos = t > 0.5
    q, r = (1 - p) ** gamma, p ** gamma
    loss = xp.where(pos, -alpha * q * logp, -(1 - alpha) * r * log1mp)
    grad = xp.where(pos, alpha * q * (gamma * p * logp - (1 - p)),
                    (1 - alpha) * r * (p - gamma * (1 - p) * log1mp))
    return loss.sum() / normalizer, grad / normalizer


def penalty_reduced_focal(z, Y, mask=None, a=2.0, b=4.0, normalizer=1.0):
    """CornerNet / CenterNet heat-map loss on logits z; targets Y in [0, 1] are Gaussian bumps equal
    to 1 exactly at object centres. Summed, divided by `normalizer` (the number of objects, >= 1).
    p = sigmoid(z);  Y = 1: l = -(1-p)^a log p;  Y < 1: l = -(1-Y)^b p^a log(1-p)
    Y = 1: dl/dz = (1-p)^a (a p log p - (1-p))
    Y < 1: dl/dz = (1-Y)^b p^a (p - a (1-p) log(1-p))
    `mask` (0/1, shaped like z) removes cells from the loss and the gradient (ignore regions)."""
    xp = B.xp_of(z)
    p = sigmoid(z)
    logp, log1mp = -softplus(-z), -softplus(z)
    pos = Y >= 1.0
    q, r = (1 - p) ** a, p ** a
    negw = (1 - Y) ** b
    loss = xp.where(pos, -q * logp, -negw * r * log1mp)
    grad = xp.where(pos, q * (a * p * logp - (1 - p)), negw * r * (p - a * (1 - p) * log1mp))
    if mask is not None:
        loss, grad = loss * mask, grad * mask
    return loss.sum() / normalizer, grad / normalizer


def weighted_l1(p, t, w, normalizer=1.0):
    """l = sum_i w_i |p_i - t_i| / normalizer;  dl/dp = w sign(p - t) / normalizer
    (subgradient 0 at p = t)."""
    xp = B.xp_of(p)
    d = p - t
    return (w * xp.abs(d)).sum() / normalizer, w * xp.sign(d) / normalizer


def weighted_smooth_l1(p, t, w, beta=1.0, normalizer=1.0):
    """Huber / smooth L1 with per-element weights: with d = p - t,
    l = sum_i w_i (0.5 d_i^2 / beta if |d_i| < beta else |d_i| - beta / 2) / normalizer
    dl/dp = w (d / beta inside, sign(d) outside) / normalizer   (continuous at |d| = beta).
    Quadratic within beta of the target, so label noise of that size pulls gently."""
    xp = B.xp_of(p)
    d = p - t
    ad = xp.abs(d)
    inside = ad < beta
    loss = xp.where(inside, 0.5 * d * d / beta, ad - 0.5 * beta)
    grad = xp.where(inside, d / beta, xp.sign(d))
    return (w * loss).sum() / normalizer, w * grad / normalizer


def mse(p, t, reduction="mean"):
    """l = (p - t)^2;  dl/dp = 2 (p - t)."""
    d = p - t
    return _reduce(d * d, 2 * d, reduction)


def smooth_l1(p, t, beta=1.0, reduction="mean"):
    """Huber: l = 0.5 d^2/beta if |d| < beta else |d| - beta/2, d = p - t.
    dl/dp = d/beta inside, sign(d) outside (continuous at |d| = beta)."""
    xp = B.xp_of(p)
    d = p - t
    ad = xp.abs(d)
    inside = ad < beta
    loss = xp.where(inside, 0.5 * d * d / beta, ad - 0.5 * beta)
    grad = xp.where(inside, d / beta, xp.sign(d))
    return _reduce(loss, grad, reduction)


def hinge(scores, y, reduction="mean"):
    """Binary SVM hinge, y in {-1,+1}: l = max(0, 1 - y s);
    dl/ds = -y [y s < 1]  (subgradient 0 chosen at the kink y s = 1)."""
    margin = 1 - y * scores
    active = margin > 0
    return _reduce(margin * active, -y * active, reduction)


def _iou_parts(p, g, eps):
    """Intersection, union and enclosing box of corner boxes p, g (N,4), with dI/dp and dU/dp (N,4)."""
    xp = B.xp_of(p)
    x1, y1, x2, y2 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    wp, hp = x2 - x1, y2 - y1
    Ap, Ag = wp * hp, (gx2 - gx1) * (gy2 - gy1)
    iw_raw = xp.minimum(x2, gx2) - xp.maximum(x1, gx1)
    ih_raw = xp.minimum(y2, gy2) - xp.maximum(y1, gy1)
    iw, ih = xp.maximum(iw_raw, 0), xp.maximum(ih_raw, 0)
    I = iw * ih
    U = Ap + Ag - I + eps
    cw = xp.maximum(x2, gx2) - xp.minimum(x1, gx1)
    ch = xp.maximum(y2, gy2) - xp.minimum(y1, gy1)
    mw, mh = iw_raw > 0, ih_raw > 0
    dI = xp.stack([-ih * mw * (x1 > gx1), -iw * mh * (y1 > gy1),
                   ih * mw * (x2 < gx2), iw * mh * (y2 < gy2)], axis=1)
    dAp = xp.stack([-hp, -wp, hp, wp], axis=1)
    return I, U, cw, ch, dI, dAp - dI


def _reduce_boxes(loss, grad, reduction, weight):
    if weight is not None:
        loss, grad = loss * weight, grad * weight[:, None]
    if reduction == "sum":
        return loss.sum(), grad
    n = loss.shape[0]
    return loss.sum() / n, grad / n


def giou_loss(p, g, reduction="mean", eps=1e-9, weight=None):
    """Generalised IoU loss (Rezatofighi et al., 2019) for boxes (N,4) as
    x1,y1,x2,y2 with x2 > x1, y2 > y1; gradient only w.r.t. predictions p.
    I = intersection, U = Ap + Ag - I, C = enclosing-box area
    L = 1 - GIoU = 2 - I/U - U/C
    dL = -(dI U - I dU)/U^2 - (dU C - U dC)/C^2 with dU = dAp - dI, where
    dI/dx1 = -ih [iw>0][x1>gx1], dI/dx2 = ih [iw>0][x2<gx2] (y symmetric),
    dAp/dx1 = -hp, dAp/dx2 = hp, dC/dx1 = -ch [x1<gx1], dC/dx2 = ch [x2>gx2].
    Optional per-box weights multiply each term and its gradient."""
    xp = B.xp_of(p)
    x1, y1, x2, y2 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    I, U, cw, ch, dI, dU = _iou_parts(p, g, eps)
    C = cw * ch + eps
    loss = 2 - I / U - U / C
    dC = xp.stack([-ch * (x1 < gx1), -cw * (y1 < gy1),
                   ch * (x2 > gx2), cw * (y2 > gy2)], axis=1)
    I_, U_, C_ = I[:, None], U[:, None], C[:, None]
    grad = -(dI * U_ - I_ * dU) / U_ ** 2 - (dU * C_ - U_ * dC) / C_ ** 2
    return _reduce_boxes(loss, grad, reduction, weight)


def diou_loss(p, g, reduction="mean", eps=1e-9, weight=None):
    """Distance-IoU loss (Zheng et al., 2020, eqs. 6-7) for corner boxes (N,4); gradient w.r.t. p only.
    L = 1 - I/U + rho^2/c^2, rho^2 = (xc - gxc)^2 + (yc - gyc)^2 (box centres), c^2 = cw^2 + ch^2 (the
    enclosing box's squared diagonal).  d rho^2/dx1 = d rho^2/dx2 = xc - gxc (y alike),
    dc^2/dx1 = -2 cw [x1 < gx1], dc^2/dx2 = 2 cw [x2 > gx2] (y alike with ch),
    dL = -(dI U - I dU)/U^2 + (c^2 d rho^2 - rho^2 dc^2)/c^4   (docs/methods/gradients.md §10.2)."""
    xp = B.xp_of(p)
    x1, y1, x2, y2 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    I, U, cw, ch, dI, dU = _iou_parts(p, g, eps)
    ex, ey = (x1 + x2 - gx1 - gx2) / 2, (y1 + y2 - gy1 - gy2) / 2
    rho2 = ex * ex + ey * ey
    c2 = cw * cw + ch * ch + eps
    loss = 1 - I / U + rho2 / c2
    drho = xp.stack([ex, ey, ex, ey], axis=1)
    dc2 = xp.stack([-2 * cw * (x1 < gx1), -2 * ch * (y1 < gy1),
                    2 * cw * (x2 > gx2), 2 * ch * (y2 > gy2)], axis=1)
    I_, U_, r_, c_ = I[:, None], U[:, None], rho2[:, None], c2[:, None]
    grad = -(dI * U_ - I_ * dU) / U_ ** 2 + (c_ * drho - r_ * dc2) / c_ ** 2
    return _reduce_boxes(loss, grad, reduction, weight)
