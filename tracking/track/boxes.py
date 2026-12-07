"""Box formats and the IoU used for association, vectorised over boxes.

Formats (pixels): ``xywh`` = [x, y, w, h] with (x, y) the top-left corner, as in
MOT files; ``xyxy`` = [x1, y1, x2, y2]; ``cxcywh`` = [cx, cy, w, h], the box
centre and size, which is what the Kalman filter measures.

Buffered IoU (Yang et al., "Hard to track objects with irregular motions and
similar appearances? Make it easier by buffering the matching space", WACV
2023): before the IoU is taken, every box is enlarged by ``buffer`` times its
width on the left and on the right, and by ``buffer`` times its height at the
top and at the bottom. A 20 px wide player who moved 15 px since the last
prediction shares no pixel with it, so plain IoU cannot match them; with
buffer 0.3 both boxes are 32 px wide and still overlap. buffer = 0 is plain IoU.
"""
import numpy as np


def xywh_to_cxcywh(b):
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    return np.stack([b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2, b[:, 2], b[:, 3]], axis=1)


def cxcywh_to_xywh(b):
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]], axis=1)


def cxcywh_to_xyxy(b, buffer=0.0):
    """Corners of centre-size boxes, optionally enlarged by ``buffer`` x size on each side.
    Sizes below 1e-3 px are clamped so that a degenerate prediction never gets
    a negative area."""
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    w = np.maximum(b[:, 2], 1e-3)
    h = np.maximum(b[:, 3], 1e-3)
    hw, hh = w * (0.5 + buffer), h * (0.5 + buffer)
    return np.stack([b[:, 0] - hw, b[:, 1] - hh, b[:, 0] + hw, b[:, 1] + hh], axis=1)


def iou_xyxy(a, b):
    """IoU matrix (N, M) between corner boxes a (N, 4) and b (M, 4)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    iw = np.maximum(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0.0)
    ih = np.maximum(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0.0)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def buffered_iou(a, b, buffer=0.0):
    """IoU matrix between centre-size boxes a (N, 4) and b (M, 4) after enlarging
    both by ``buffer`` (see module docstring)."""
    return iou_xyxy(cxcywh_to_xyxy(a, buffer), cxcywh_to_xyxy(b, buffer))
