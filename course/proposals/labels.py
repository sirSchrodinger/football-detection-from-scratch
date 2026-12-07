"""Training labels of proposals (design m3 §4) and their box-regression targets (§6.1).

Each proposal takes the labelled player with which it has the largest IoU (R-CNN, app. B):
  IoU >= POS_IOU (0.5)        player, regressed to that player's (amodal) box
  NEG_IOU <= IoU < POS_IOU    ignored (R-CNN's grey zone)
  IoU < NEG_IOU (0.3)         background, unless it touches a person that is no target:
                              IoU >= NEG_IOU with an occ-2 player or an ignored box, or at least
                              INSIDE (half) of its area inside an ignored box -> ignored instead.
So an occ-2 player or an ignore region is never a negative, and never a positive either (geometry §d):
a proposal on it is a player only when it also has IoU >= 0.5 with a visible player.
"""
import numpy as np

from course.eval.boxes import area, box_iou

POS_IOU, NEG_IOU = 0.5, 0.3
INSIDE = 0.5
PLAYER, BACKGROUND, IGNORED = 1, 0, -1


def assign(props, gt, occ=None, ignore=None, pos_iou=POS_IOU, neg_iou=NEG_IOU):
    """(label (n,) int8 in {1, 0, -1}, matched player index (n,) int32 or -1, best player IoU (n,) float32)."""
    props = np.asarray(props, np.float64).reshape(-1, 4)
    gt = np.asarray(gt, np.float64).reshape(-1, 4)
    n, m = len(props), len(gt)
    occ = np.zeros(m, int) if occ is None else np.asarray(occ)
    ignore = np.zeros(m, bool) if ignore is None else np.asarray(ignore, bool)
    label = np.zeros(n, np.int8)
    match = np.full(n, -1, np.int32)
    best = np.zeros(n, np.float32)
    if m == 0 or n == 0:
        return label, match, best
    iou = box_iou(props, gt)
    target = (occ < 2) & ~ignore
    if target.any():
        ip = np.where(target[None, :], iou, -1.0)
        j = ip.argmax(1)
        best = ip[np.arange(n), j].clip(0).astype(np.float32)
        label[best >= pos_iou] = PLAYER
        match[best >= pos_iou] = j[best >= pos_iou]
        label[(best >= neg_iou) & (best < pos_iou)] = IGNORED
    other = ~target
    if other.any():
        near = (iou[:, other] >= neg_iou).any(1)
        ib = gt[ignore]
        if len(ib):
            x1 = np.maximum(props[:, None, 0], ib[None, :, 0])
            y1 = np.maximum(props[:, None, 1], ib[None, :, 1])
            x2 = np.minimum(props[:, None, 2], ib[None, :, 2])
            y2 = np.minimum(props[:, None, 3], ib[None, :, 3])
            inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
            near |= (inter / np.maximum(area(props), 1e-12)[:, None] >= INSIDE).any(1)
        label[(label == BACKGROUND) & near] = IGNORED
    return label, match, best


def rcnn_targets(P, G):
    """R-CNN deltas (app. C) of ground truth G for proposals P, both (n, 4) corner boxes:
    t_x = (G_x - P_x) / P_w, t_y = (G_y - P_y) / P_h, t_w = log(G_w / P_w), t_h = log(G_h / P_h)."""
    P, G = np.asarray(P, np.float64), np.asarray(G, np.float64)
    pw, ph = P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]
    gw, gh = G[:, 2] - G[:, 0], G[:, 3] - G[:, 1]
    return np.stack([((G[:, 0] + G[:, 2]) - (P[:, 0] + P[:, 2])) / 2 / pw,
                     ((G[:, 1] + G[:, 3]) - (P[:, 1] + P[:, 3])) / 2 / ph,
                     np.log(gw / pw), np.log(gh / ph)], 1)


def geometry_targets(A, G, kappa):
    """Geometry-anchored deltas (geometry §b.1) of G for anchors A = (x_a, y_a, h_a) (n, 3), w_a = kappa h_a:
    t_x = (x_f - x_a) / w_a, t_y = (y_f - y_a) / h_a, t_h = log(h / h_a), t_r = log(w / (kappa h))."""
    A, G = np.asarray(A, np.float64), np.asarray(G, np.float64)
    xa, ya, ha = A[:, 0], A[:, 1], A[:, 2]
    w, h = G[:, 2] - G[:, 0], G[:, 3] - G[:, 1]
    return np.stack([((G[:, 0] + G[:, 2]) / 2 - xa) / (kappa * ha), (G[:, 3] - ya) / ha,
                     np.log(h / ha), np.log(w / (kappa * h))], 1)
