"""Detection with method 3 (design m3 §7): proposals -> crops -> CNN -> decode -> NMS.

Every proposal of the frame (blob proposals and geometry windows together) is scored; p(player) is the
softmax of the two logits, i.e. sigmoid(z_1 - z_0). Boxes are the proposals moved by the decoded R-CNN deltas
(or the proposals themselves, regress=False), clipped to the frame. Proposals with p < thr are dropped, the
PRE_NMS best are kept, then greedy NMS (course/eval/boxes.py) at nms_iou keeps at most max_det: the same
cap of 100 detections per frame as methods 2 and 4.
"""
import time

import numpy as np

from course import backend as B
from course.eval.boxes import nms
from course.nn.functional import sigmoid
from course.proposals.crops import Levels, make_crops
from course.proposals.loss import decode_rcnn

THR = 0.05
NMS_IOU = 0.5
MAX_DET = 100
PRE_NMS = 3000
BATCH = 512            # crops per forward pass: the reference layers cache their im2col columns (~1 GB at 2048)


def classify(model, frame, boxes, extra=None, batch=BATCH):
    """(p (n,) float64, normalised deltas (n, 4)) on the host; the model in eval mode."""
    xp = frame.xp
    ps, ds = [], []
    for s in range(0, len(boxes), batch):
        x = make_crops(frame, boxes[s:s + batch], extra)
        out = model.forward(x)
        ps.append(B.to_numpy(sigmoid(out[:, 1] - out[:, 0])).astype(np.float64))
        ds.append(B.to_numpy(out[:, 2:]).astype(np.float64))
        del x, out
    if not ps:
        return np.zeros(0), np.zeros((0, 4))
    return np.concatenate(ps), np.concatenate(ds)


def decode(boxes, p, d, mean, std, W, H, thr=THR, nms_iou=NMS_IOU, max_det=MAX_DET, regress=True, pre_nms=PRE_NMS):
    """dict(boxes, scores) of one frame from classify()'s output."""
    keep = np.nonzero(p >= thr)[0]
    keep = keep[np.argsort(-p[keep], kind="stable")[:pre_nms]]
    P = np.asarray(boxes, np.float64)[keep]
    b = decode_rcnn(P, d[keep] * np.asarray(std) + np.asarray(mean)) if regress else P
    b = np.stack([b[:, 0].clip(0, W), b[:, 1].clip(0, H), b[:, 2].clip(0, W), b[:, 3].clip(0, H)], 1) \
        if len(b) else b.reshape(0, 4)
    ok = (b[:, 2] > b[:, 0] + 1) & (b[:, 3] > b[:, 1] + 1)
    b, s = b[ok], p[keep][ok]
    if not len(s):
        return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0)}
    k = nms(b, s, nms_iou, max_det)
    return {"boxes": b[k], "scores": s[k]}


def detect_frame(model, rgb, boxes, mean, std, extra_map=None, extra_unit=1.0, **kw):
    """Detections on one frame (H, W, 3) from its proposals; returns (with regression, without, seconds)."""
    t = time.perf_counter()
    H, W = rgb.shape[:2]
    lv = Levels(rgb)
    ex = Levels(extra_map, unit=extra_unit) if extra_map is not None else None
    p, d = classify(model, lv, boxes, ex)
    with_reg = decode(boxes, p, d, mean, std, W, H, regress=True, **kw)
    without = decode(boxes, p, d, mean, std, W, H, regress=False, **kw)
    B.synchronize()
    return with_reg, without, time.perf_counter() - t
