"""Box utilities: pairwise IoU and greedy non-maximum suppression (own code).

Boxes are [x1, y1, x2, y2] with x2 > x1, y2 > y1 (see bgmodel/morphology.py).
"""
import numpy as np

from course import backend as B


def area(b):
    return (b[..., 2] - b[..., 0]).clip(0) * (b[..., 3] - b[..., 1]).clip(0)


def box_iou(a, b):
    """a (N,4), b (M,4) -> IoU matrix (N,M)."""
    xp = B.xp_of(a, b)
    x1 = xp.maximum(a[:, None, 0], b[None, :, 0])
    y1 = xp.maximum(a[:, None, 1], b[None, :, 1])
    x2 = xp.minimum(a[:, None, 2], b[None, :, 2])
    y2 = xp.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return inter / xp.maximum(union, 1e-12)


def nms(boxes, scores, iou_thr=0.5, max_det=None):
    """Greedy NMS: repeatedly keep the highest-scoring remaining box and drop
    every remaining box whose IoU with it exceeds iou_thr. Returns kept
    indices in descending-score order (CPU)."""
    boxes, scores = B.to_numpy(boxes), B.to_numpy(scores)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if max_det is not None and len(keep) >= max_det:
            break
        if order.size == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def xywh_to_xyxy(b):
    xp = B.xp_of(b)
    return xp.stack([b[..., 0], b[..., 1], b[..., 0] + b[..., 2], b[..., 1] + b[..., 3]], -1)


def cxcywh_to_xyxy(b):
    xp = B.xp_of(b)
    hw, hh = b[..., 2] / 2, b[..., 3] / 2
    return xp.stack([b[..., 0] - hw, b[..., 1] - hh, b[..., 0] + hw, b[..., 1] + hh], -1)
