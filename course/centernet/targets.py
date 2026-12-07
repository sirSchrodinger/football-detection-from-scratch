"""Training targets for course/centernet/model.py, built per image on the CPU (NumPy).

Centre heat map (docs/methods/m4_single_shot.md §3): each trained player adds an elliptical
Gaussian (TTFNet kernel, sigma_x = ALPHA w / 6, sigma_y = ALPHA h / 6 in output cells) centred on
its centre cell floor(c / R); overlapping bumps keep the element-wise maximum and every centre cell
is set to exactly 1 (the positive branch of the focal loss is chosen by equality).

A player is either trained or ignored:
  ignored  (outside the size range of this scale, cut by the crop, off the pitch, or its centre
           outside the image): its box's cells get heat-map mask 0 (neither positive nor negative)
           and it has no size, offset or pose target;
  occ 2    (mostly hidden): heat-map mask 0 over its box as well, but size and offset are trained
           with weight OCC2_WEIGHT (geometry §d);
  else     a positive: Gaussian, size, offset, and pose where labelled.
A centre cell of a trained player is never masked, even inside an ignored box.

Width weight (docs/methods/box_width.md, arm 1): with rw (n,) given, each trained player's row also gets
"w_r" = rw[k], the factor of its t_r term in the size loss (course/centernet/loss.py); without rw the dict has
no "w_r" and nothing else changes.

Pose (the CenterNet human-pose extension, three points): targets are the head and the two feet
relative to the centre in units of the box height; the feet are an unordered pair, so they are
ordered by image x (A = further left); a single labelled foot goes to the side of the centre it is
on. Head and foot heat maps use bumps of sigma = max(KP_SIGMA_MIN, KP_SIGMA h / R) output cells,
i.e. max(1 cell, 0.08 h): the points are tapped coarsely (a head, the shoes), so the target is as
tolerant as the labels; each point's cell also gets a sub-cell offset target. Their negatives are only trustworthy when every trained
player of the image has its points labelled, so otherwise the head/foot heat-map mask is all 0.
"""
import math

import numpy as np

from course.centernet.model import H_ANCHOR, KAPPA, R

ALPHA = 0.54
SIGMA_MIN = 0.1           # cells: keeps a sub-cell player's bump finite
KP_SIGMA = 0.08          # of the box height
KP_SIGMA_MIN = 1.0       # output cells
OCC2_WEIGHT = 0.5


def bump(grid_h, grid_w, cx, cy, sx, sy):
    """exp(-((x - cx)^2 / (2 sx^2) + (y - cy)^2 / (2 sy^2))) on the integer grid, zero beyond 3 sigma."""
    out = np.zeros((grid_h, grid_w), np.float32)
    x0, x1 = max(0, int(math.floor(cx - 3 * sx))), min(grid_w, int(math.ceil(cx + 3 * sx)) + 1)
    y0, y1 = max(0, int(math.floor(cy - 3 * sy))), min(grid_h, int(math.ceil(cy + 3 * sy)) + 1)
    if x0 >= x1 or y0 >= y1:
        return out
    xs = np.arange(x0, x1, dtype=np.float32) - cx
    ys = np.arange(y0, y1, dtype=np.float32) - cy
    out[y0:y1, x0:x1] = np.exp(-(ys[:, None] ** 2) / (2 * sy * sy) - (xs[None, :] ** 2) / (2 * sx * sx))
    return out


def _box_cells(box, grid_h, grid_w):
    x1, y1, x2, y2 = box
    return (slice(max(0, int(math.floor(y1 / R))), min(grid_h, int(math.ceil(y2 / R)))),
            slice(max(0, int(math.floor(x1 / R))), min(grid_w, int(math.ceil(x2 / R)))))


def image_targets(boxes, ignore, occ, pose, grid_h, grid_w, rw=None):
    """One image. boxes (n, 4) x1 y1 x2 y2 in input pixels; ignore (n,) bool; occ (n,) in {0, 1, 2};
    pose (n, 3, 3) rows [x, y, v] for head, foot, foot (v > 0: labelled; None: no pose at all);
    rw (n,) or None: the width weight of each box (module docstring).
    Returns a dict of NumPy arrays (see the module docstring)."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    n = len(boxes)
    ignore = np.zeros(n, bool) if ignore is None else np.asarray(ignore, bool)
    occ = np.zeros(n, int) if occ is None else np.asarray(occ, int)
    pose = None if pose is None else np.asarray(pose, np.float64).reshape(n, 3, 3)
    heat = np.zeros((grid_h, grid_w), np.float32)
    mask = np.ones((grid_h, grid_w), np.float32)
    kpheat = np.zeros((2, grid_h, grid_w), np.float32)
    centres, cells, off, size, w, wr = [], [], [], [], [], []
    kp, kp_w, kpcells, kpoff = [], [], [], []
    all_posed = True
    for k in range(n):
        x1, y1, x2, y2 = boxes[k]
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        i, j = int(math.floor(cx / R)), int(math.floor(cy / R))
        inside = 0 <= i < grid_w and 0 <= j < grid_h
        if ignore[k] or not inside or bw <= 0 or bh <= 0:
            mask[_box_cells(boxes[k], grid_h, grid_w)] = 0
            continue
        if occ[k] >= 2:
            mask[_box_cells(boxes[k], grid_h, grid_w)] = 0
            wk = OCC2_WEIGHT
        else:
            sx, sy = max(SIGMA_MIN, ALPHA * bw / 6 / R), max(SIGMA_MIN, ALPHA * bh / 6 / R)
            np.maximum(heat, bump(grid_h, grid_w, i, j, sx, sy), out=heat)
            centres.append((j, i))
            wk = 1.0
        cells.append((j, i))
        off.append((cx / R - i, cy / R - j))
        size.append((math.log(bh / H_ANCHOR), math.log(bw / (KAPPA * bh))))
        w.append(wk)
        if rw is not None:
            wr.append(float(rw[k]))
        # pose
        t, tw = np.zeros(6), np.zeros(6)
        pts = []
        if pose is not None:
            head, feet = pose[k, 0], [f for f in pose[k, 1:] if f[2] > 0]
            if head[2] > 0:
                t[0:2], tw[0:2] = ((head[0] - cx) / bh, (head[1] - cy) / bh), 1
                pts.append((0, head[0], head[1]))
            if len(feet) == 2:
                a, b = sorted(feet, key=lambda f: f[0])
                t[2:4], t[4:6], tw[2:6] = ((a[0] - cx) / bh, (a[1] - cy) / bh), ((b[0] - cx) / bh, (b[1] - cy) / bh), 1
            elif len(feet) == 1:
                f = feet[0]
                s = slice(2, 4) if f[0] < cx else slice(4, 6)
                t[s], tw[s] = ((f[0] - cx) / bh, (f[1] - cy) / bh), 1
            pts += [(1, f[0], f[1]) for f in feet]
        if not tw.any():
            all_posed = False
        kp.append(t)
        kp_w.append(tw * wk)
        sig = max(KP_SIGMA_MIN, KP_SIGMA * bh / R)
        for ch, px, py in pts:
            pi, pj = int(math.floor(px / R)), int(math.floor(py / R))
            if 0 <= pi < grid_w and 0 <= pj < grid_h:
                np.maximum(kpheat[ch], bump(grid_h, grid_w, pi, pj, sig, sig), out=kpheat[ch])
                kpcells.append((ch, pj, pi))
                kpoff.append((px / R - pi, py / R - pj))
    for j, i in centres:
        heat[j, i] = 1.0
        mask[j, i] = 1.0
    for ch, pj, pi in kpcells:
        kpheat[ch, pj, pi] = 1.0
    if all_posed and kpcells:
        kpmask = np.repeat(mask[None], 2, axis=0)
        for ch, pj, pi in kpcells:
            kpmask[ch, pj, pi] = 1.0
    else:
        kpmask = np.zeros((2, grid_h, grid_w), np.float32)
    out = {"heat": heat, "heat_mask": mask, "n_pos": len(centres),
           "cells": np.asarray(cells, np.int64).reshape(-1, 2), "off": np.asarray(off, np.float32).reshape(-1, 2),
           "size": np.asarray(size, np.float32).reshape(-1, 2), "w": np.asarray(w, np.float32),
           "kp": np.asarray(kp, np.float32).reshape(-1, 6), "kp_w": np.asarray(kp_w, np.float32).reshape(-1, 6),
           "kpheat": kpheat, "kpheat_mask": kpmask,
           "kpcells": np.asarray(kpcells, np.int64).reshape(-1, 3), "kpoff": np.asarray(kpoff, np.float32).reshape(-1, 2)}
    if rw is not None:
        out["w_r"] = np.asarray(wr, np.float32)
    return out


def batch_targets(per_image):
    """Stack image_targets() of a batch; object rows get their image index in column 0."""
    def rows(key, width):
        parts = [np.concatenate([np.full((len(t[key]), 1), b), t[key]], 1) for b, t in enumerate(per_image)]
        return np.concatenate(parts, 0).astype(np.int64) if parts else np.zeros((0, width + 1), np.int64)

    cat = lambda key, shape: (np.concatenate([t[key] for t in per_image], 0) if per_image else np.zeros(shape, np.float32))
    extra = {}
    if per_image and any("w_r" in t for t in per_image):   # the width weights (arm 1): every image must have them
        extra["w_r"] = np.concatenate([t["w_r"] for t in per_image], 0)
    return {"heat": np.stack([t["heat"] for t in per_image]), "heat_mask": np.stack([t["heat_mask"] for t in per_image]),
            "n_pos": int(sum(t["n_pos"] for t in per_image)),
            "cells": rows("cells", 2), "off": cat("off", (0, 2)), "size": cat("size", (0, 2)), "w": cat("w", (0,)),
            "kp": cat("kp", (0, 6)), "kp_w": cat("kp_w", (0, 6)),
            "kpheat": np.stack([t["kpheat"] for t in per_image]), "kpheat_mask": np.stack([t["kpheat_mask"] for t in per_image]),
            "kpcells": rows("kpcells", 3), "kpoff": cat("kpoff", (0, 2)), **extra}
