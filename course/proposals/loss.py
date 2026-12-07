"""Method-3 loss on the network output (N, 6) = [two class logits | four box deltas] and its gradient.

  L = CE + lam L_box
  CE      softmax cross-entropy of the two logits, mean over the batch (players and backgrounds; ignored
          proposals are never in a batch)                                       [gradients.md §3]
  L_box   on the players of the batch only, summed over them and divided by their number:
          smoothl1  smooth L1 (beta) on the deltas against the R-CNN targets normalised to zero mean and
                    unit variance, (t - mean) / std (Fast R-CNN §2.3)            [§8]
          l1        L1 on the same
          giou      GIoU of the decoded box against the ground truth, plus L1 on the normalised (d_x, d_y):
                    GIoU has no centre gradient when one box contains the other along an axis [§10.5]
          diou      DIoU of the decoded box                                      [§10.2]
          none      no box loss (classification only)
The network outputs normalised deltas d; the R-CNN deltas are d * std + mean, decoded by decode_rcnn.
The chain rule through a decoding is in rcnn_backward / geometry_backward [§10.4].

Geometry-anchored decoding (geometry §b.1) is here and checked, but the trainer regresses R-CNN deltas: the
network sees a crop normalised to its proposal, so the anchor's size relative to the crop, which geometry
deltas need, is not in its input (docs/methods/m3_proposals_cnn.md, implementation notes).
"""
import numpy as np

from course import backend as B
from course.nn import losses as L

BOX_LOSSES = ("smoothl1", "l1", "giou", "diou", "none")


def decode_rcnn(P, d):
    """Boxes from R-CNN deltas d (n, 4) on proposals P (n, 4): G_x = P_w d_x + P_x, G_w = P_w e^{d_w} (y alike)."""
    xp = B.xp_of(P, d)
    pw, ph = P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]
    gx, gy = pw * d[:, 0] + (P[:, 0] + P[:, 2]) / 2, ph * d[:, 1] + (P[:, 1] + P[:, 3]) / 2
    gw, gh = pw * xp.exp(d[:, 2]), ph * xp.exp(d[:, 3])
    return xp.stack([gx - gw / 2, gy - gh / 2, gx + gw / 2, gy + gh / 2], 1)


def rcnn_backward(P, d, gb):
    """dL/dd from dL/dbox gb (n, 4): dd_x = P_w (L_x1 + L_x2), dd_w = (G_w / 2)(L_x2 - L_x1) (y alike)."""
    xp = B.xp_of(P, d, gb)
    pw, ph = P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]
    gw, gh = pw * xp.exp(d[:, 2]), ph * xp.exp(d[:, 3])
    return xp.stack([pw * (gb[:, 0] + gb[:, 2]), ph * (gb[:, 1] + gb[:, 3]),
                     gw / 2 * (gb[:, 2] - gb[:, 0]), gh / 2 * (gb[:, 3] - gb[:, 1])], 1)


def decode_geometry(A, d, kappa):
    """Boxes from geometry deltas d (n, 4) = (d_x, d_y, d_h, d_r) at anchors A = (x_a, y_a, h_a):
    x_f = x_a + w_a d_x, y_f = y_a + h_a d_y, h = h_a e^{d_h}, w = kappa h e^{d_r}, w_a = kappa h_a."""
    xp = B.xp_of(A, d)
    xa, ya, ha = A[:, 0], A[:, 1], A[:, 2]
    xf, yf = xa + kappa * ha * d[:, 0], ya + ha * d[:, 1]
    h = ha * xp.exp(d[:, 2])
    w = kappa * h * xp.exp(d[:, 3])
    return xp.stack([xf - w / 2, yf - h, xf + w / 2, yf], 1)


def geometry_backward(A, d, gb, kappa):
    """dd_x = w_a (L_x1 + L_x2), dd_y = h_a (L_y1 + L_y2), dd_h = -h L_y1 + (w/2)(L_x2 - L_x1),
    dd_r = (w/2)(L_x2 - L_x1)."""
    xp = B.xp_of(A, d, gb)
    ha = A[:, 2]
    h = ha * xp.exp(d[:, 2])
    w = kappa * h * xp.exp(d[:, 3])
    sx = w / 2 * (gb[:, 2] - gb[:, 0])
    return xp.stack([kappa * ha * (gb[:, 0] + gb[:, 2]), ha * (gb[:, 1] + gb[:, 3]), -h * gb[:, 1] + sx, sx], 1)


def box_loss(d, t, P, G, kind, mean, std, weight=None, beta=1.0):
    """(loss, dL/dd) for normalised deltas d (n, 4) of n players; summed and divided by n."""
    xp = B.xp_of(d)
    n = d.shape[0]
    w = xp.ones(n, dtype=d.dtype) if weight is None else weight.astype(d.dtype)
    mean, std = xp.asarray(mean, dtype=d.dtype), xp.asarray(std, dtype=d.dtype)
    tn = (t - mean) / std
    w4 = xp.repeat(w[:, None], 4, axis=1)
    if kind == "smoothl1":
        return L.weighted_smooth_l1(d, tn, w4, beta, normalizer=n)
    if kind == "l1":
        return L.weighted_l1(d, tn, w4, normalizer=n)
    if kind in ("giou", "diou"):
        draw = d * std + mean
        boxes = decode_rcnn(P, draw)
        fn = L.giou_loss if kind == "giou" else L.diou_loss
        loss, gb = fn(boxes, G, reduction="sum", weight=w)
        g = rcnn_backward(P, draw, gb) * std / n
        loss = loss / n
        if kind == "giou":
            l1, g1 = L.weighted_l1(d[:, :2], tn[:, :2], w4[:, :2], normalizer=n)
            loss = loss + l1
            g[:, :2] += g1
        return loss, g
    raise ValueError(kind)


def m3_loss(out, y, t=None, P=None, G=None, kind="smoothl1", mean=0.0, std=1.0, weight=None, lam=1.0, beta=1.0):
    """out (N, 6), y (N,) in {0, 1}; t, P, G (N, 4): R-CNN targets, proposals and ground-truth boxes (rows of
    backgrounds are not read). Returns (loss, {"cls", "box", "n_pos"}, dL/dout (N, 6))."""
    xp = B.xp_of(out)
    dout = xp.zeros_like(out)
    ce, dout[:, :2] = L.softmax_cross_entropy(out[:, :2], y)
    parts = {"cls": float(ce), "box": 0.0, "n_pos": 0}
    total = ce
    pos = xp.nonzero(y == 1)[0]
    if kind != "none" and len(pos):
        w = None if weight is None else weight[pos]
        lb, gb = box_loss(out[pos, 2:], t[pos], None if P is None else P[pos], None if G is None else G[pos],
                          kind, mean, std, w, beta)
        dout[pos, 2:] = lam * gb
        total = total + lam * lb
        parts.update(box=float(lb), n_pos=int(len(pos)))
    return total, parts, dout


def target_stats(t):
    """(mean, std) of R-CNN targets (n, 4) over the training players, per coordinate (std floored)."""
    t = np.asarray(t, np.float64)
    return t.mean(0), np.maximum(t.std(0), 1e-3)
