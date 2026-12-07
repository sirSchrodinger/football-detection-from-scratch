"""Training windows for method 2 (design m2 §4-5): positives, random negatives, hard negatives.

Positives. Every occ-0/1 player that is not ignored, cropped so its box height becomes H0 = 48 px, its
box top at TOP = 8 px in the 32 x 64 window and its centre in the window's middle column, with MARGIN px
of context around the window (the border cells take votes from outside the window, as in a scan). Plus
n_jitter copies moved by U(-1, 1) canonical px in x and y and scaled by U(0.95, 1.05) (test windows sit
on a 4 px grid, m2 §4), and the left-right reflection of every copy (features.flip_descriptors, exact).

Negatives stay clear of people: a window is a negative only when its box has IoU < NEG_IOU (0.3,
R-CNN's grid-searched value, m2 §4) with EVERY labelled box, players, occ-2 players and ignored boxes
(people off the pitch) alike. So no window at IoU >= 0.3 with an ignore region or an occ-2 player is
ever a negative, and windows at 0.3-0.5 with a player are neither positive nor negative.
  - random negatives: windows at log-uniform heights in the pyramid's range and, when the camera has a
    prior, half of them at the prior's height e^U(-delta, delta) of a random foot point; a window must
    lie inside the frame, as the scan's windows do;
  - hard negatives (D&T §4, Felzenszwalb et al. §4.4): the detector's windows on the training frames
    with score > -1 (inside the SVM margin), de-duplicated by NMS at IoU 0.7 (OHEM's value,
    Shrivastava et al. §4.1) and capped per frame, the highest scores first, so one bad frame cannot
    dominate. Their descriptors come from the scan's own block maps, i.e. exactly what the test sees.
"""
import math

import numpy as np

from course.eval.boxes import box_iou, nms
from course.hog.features import CROP_H, CROP_W, H0, MARGIN, TOP, WIN_H, WIN_W, window_descriptors
from course.hog.scan import DELTA, levels, score_windows, templates, window_boxes
from course.io.resize import crop_resize

NEG_IOU = 0.3
HARD_Z = -1.0
HARD_NMS = 0.7


def crop_at(frame, cx, top, h):
    """The training crop (CROP_H, CROP_W, 3) float32 of a window whose canonical box has height h, top
    row `top` and centre column cx, in frame pixels."""
    s = H0 / h
    crop, _ = crop_resize(frame, cx - (CROP_W / 2) / s, top - (TOP + MARGIN) / s, CROP_W / s, CROP_H / s,
                          CROP_W, CROP_H)
    return crop


def player_mask(boxes, occ, ignore, min_h=8.0):
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    return (np.asarray(occ) < 2) & ~np.asarray(ignore, bool) & (b[:, 3] - b[:, 1] >= min_h)


def positive_crops(frame, boxes, occ, ignore, rng, n_jitter=2, jit_px=1.0, jit_scale=0.05):
    """(crops (N, CROP_H, CROP_W, 3), rows (N, 2) = (box index, copy)) for the players of one frame."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    crops, rows = [], []
    for k in np.nonzero(player_mask(b, occ, ignore))[0]:
        x1, y1, x2, y2 = b[k]
        h, cx, cy = y2 - y1, (x1 + x2) / 2, (y1 + y2) / 2
        for q in range(1 + n_jitter):
            dx, dy, f = (0.0, 0.0, 1.0) if q == 0 else (*rng.uniform(-jit_px, jit_px, 2) * h / H0,
                                                         rng.uniform(1 - jit_scale, 1 + jit_scale))
            crops.append(crop_at(frame, cx + dx, cy + dy - f * h / 2, f * h))
            rows.append((k, q))
    shape = (0, CROP_H, CROP_W, 3)
    return (np.stack(crops) if crops else np.zeros(shape, np.float32)), np.asarray(rows, int).reshape(-1, 2)


def window_inside(xf, yf, h, W, H):
    s = H0 / h
    return (xf - WIN_W / 2 / s >= 0) & (xf + WIN_W / 2 / s <= W) & \
           (yf - (TOP + H0) / s >= 0) & (yf + (WIN_H - TOP - H0) / s <= H)


def random_negative_crops(frame, all_boxes, n, rng, h_range, kappa, prior=None, delta=DELTA, tries=50):
    """(crops, boxes (N, 4)): up to n random negatives of one frame (module docstring)."""
    H, W = frame.shape[:2]
    gt = np.asarray(all_boxes, np.float64).reshape(-1, 4)
    lo, hi = math.log(h_range[0]), math.log(h_range[1])
    crops, out = [], []
    for _ in range(n * tries):
        if len(out) >= n:
            break
        xf, yf = rng.uniform(0, W), rng.uniform(0, H)
        if prior is not None and rng.random() < 0.5:
            h = float(prior.h(xf, yf)) * math.exp(rng.uniform(-delta, delta))
        else:
            h = math.exp(rng.uniform(lo, hi))
        if not window_inside(xf, yf, h, W, H):
            continue
        box = np.array([[xf - kappa * h / 2, yf - h, xf + kappa * h / 2, yf]])
        if len(gt) and box_iou(box, gt).max() >= NEG_IOU:
            continue
        crops.append(crop_at(frame, xf, yf - h, h))
        out.append(box[0])
    return (np.stack(crops) if crops else np.zeros((0, CROP_H, CROP_W, 3), np.float32)), \
        np.asarray(out).reshape(-1, 4)


def mine_frame(frame, model, scales, eps, kappa, all_boxes, per_octave=5, z_min=HARD_Z, cap=300,
               per_level=None, nms_iou=HARD_NMS):
    """Hard negatives of one training frame for a linear model (w, b): dict(X (n, 3780), boxes, scores,
    level, j, i, max_iou), at most `cap`, best first."""
    Wt, bb = templates([model])
    gt = np.asarray(all_boxes, np.float64).reshape(-1, 4)
    per_level = 3 * cap if per_level is None else per_level
    parts = []
    for li, sx, sy, F, j0, _ in levels(frame, scales, eps, None, per_octave):
        S = score_windows(F, Wt, bb)[0]
        jj, ii = np.nonzero(S > z_min)
        if not len(jj):
            continue
        z = S[jj, ii]
        # the best per_level windows of the level that touch no person: walk down the scores in chunks
        # instead of testing every window above z_min against the labels (millions after round 0)
        k = min(len(z), 8 * per_level)
        order = np.argpartition(-z, k - 1)[:k] if k < len(z) else np.arange(len(z))
        order = order[np.argsort(-z[order], kind="stable")]
        picked, iou_p, start = [], [], 0
        while sum(len(p) for p in picked) < per_level and start < len(z):
            if start >= len(order):          # rare: the first chunks were all on people
                rest = np.setdiff1d(np.arange(len(z)), order)
                order = np.r_[order, rest[np.argsort(-z[rest], kind="stable")]]
            idx = order[start:start + 2 * per_level]
            start += len(idx)
            boxes = window_boxes(jj[idx], ii[idx], sx, sy, kappa)
            iou = box_iou(boxes, gt).max(axis=1) if len(gt) else np.zeros(len(idx))
            picked.append(idx[iou < NEG_IOU])
            iou_p.append(iou[iou < NEG_IOU])
        idx, iou = np.concatenate(picked)[:per_level], np.concatenate(iou_p)[:per_level]
        if len(idx):
            jj_, ii_ = jj[idx], ii[idx]
            parts.append((window_descriptors(F, jj_, ii_), window_boxes(jj_, ii_, sx, sy, kappa), z[idx],
                          np.full(len(idx), li), jj_, ii_, iou))
    if not parts:
        return {"X": np.zeros((0, Wt[0].size), np.float32), "boxes": np.zeros((0, 4)), "scores": np.zeros(0),
                "level": np.zeros(0, int), "j": np.zeros(0, int), "i": np.zeros(0, int), "max_iou": np.zeros(0)}
    X, boxes, z, lv, jj, ii, iou = (np.concatenate(v) for v in zip(*parts))
    keep = nms(boxes, z, nms_iou, max_det=cap)
    return {"X": X[keep], "boxes": boxes[keep], "scores": z[keep], "level": lv[keep], "j": jj[keep],
            "i": ii[keep], "max_iou": iou[keep]}
