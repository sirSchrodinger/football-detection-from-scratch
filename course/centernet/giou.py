"""GIoU loss on the decoded method-4 box, with the decoding's Jacobian by hand (docs/methods/giou_decoded.md,
docs/methods/gradients.md §10.6, docs/prereg/A3-giou-egitim.md).

At a trained player's centre cell (i, j) the network's four regression channels v = (dx, dy, t_h, t_r) decode to
the box that inference reports (course/centernet/decode.py):

    h = H_ANCHOR e^{t_h},   w = KAPPA h e^{t_r} = KAPPA H_ANCHOR e^{t_h} e^{t_r},
    cx = (i + dx) R,        cy = (j + dy) R,
    (x1, y1, x2, y2) = (cx - w/2, cy - h/2, cx + w/2, cy + h/2)          input pixels.

The ground-truth box is the same decoding of the targets at the same cell (targets.py stores off = c/R - (i, j) and
size = (log(h/H_ANCHOR), log(w/(KAPPA h)))), so no extra target is needed. course/nn/losses.giou_loss gives
dL/d(x1, y1, x2, y2); the chain rule through the decoding is

    dL/ddx  = R (L_x1 + L_x2)                 dL/ddy = R (L_y1 + L_y2)
    dL/dt_r = (w/2) (L_x2 - L_x1)                                 (w depends on t_r; h does not)
    dL/dt_h = (h/2) (L_y2 - L_y1) + (w/2) (L_x2 - L_x1)           (two paths: through h and through w = KAPPA h e^{t_r})

with L_x1 = dL/dx1 and so on. Shapes: v, targets (n, 4), cells i, j (n,), weights (n,); everything is per
player, no sums over the batch other than the final one. The value is sum_k w_k (1 - GIoU_k) / normalizer.
"""
from course import backend as B
from course.centernet.model import H_ANCHOR, KAPPA, R
from course.nn.losses import giou_loss


def decode_cells(v, i, j):
    """v (n, 4) columns (dx, dy, t_h, t_r) at cells i, j (n,) -> (corners (n, 4) in input pixels, h (n,), w (n,))."""
    xp = B.xp_of(v)
    i = i.astype(v.dtype)
    j = j.astype(v.dtype)
    h = H_ANCHOR * xp.exp(v[:, 2])
    w = KAPPA * h * xp.exp(v[:, 3])
    cx, cy = (i + v[:, 0]) * R, (j + v[:, 1]) * R
    return xp.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1), h, w


def decode_vjp(g, h, w):
    """dL/d(dx, dy, t_h, t_r) (n, 4) from dL/d(x1, y1, x2, y2) = g (n, 4) and the decoded h, w (n,)."""
    xp = B.xp_of(g)
    lx1, ly1, lx2, ly2 = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    d_tr = w / 2 * (lx2 - lx1)
    d_th = h / 2 * (ly2 - ly1) + d_tr
    return xp.stack([R * (lx1 + lx2), R * (ly1 + ly2), d_th, d_tr], axis=1)


def giou_on_cells(v, t, i, j, weight, normalizer=1.0):
    """v (n, 4) predicted (dx, dy, t_h, t_r), t (n, 4) the targets' same quantities, both at cells i, j (n,);
    weight (n,) per player. Returns (sum_k weight_k (1 - GIoU_k) / normalizer, dL/dv (n, 4))."""
    p, h, w = decode_cells(v, i, j)
    g, _, _ = decode_cells(t, i, j)
    loss, gp = giou_loss(p, g, reduction="sum", weight=weight)
    return loss / normalizer, decode_vjp(gp, h, w) / normalizer
