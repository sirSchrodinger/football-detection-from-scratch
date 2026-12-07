"""Greedy non-maximum suppression on the GPU (kernels/nms.cu): the boxes are put in descending score order (a
stable sort, as NumPy's argsort(-scores, kind="stable")), one block walks them in that order and removes, for each
box still alive, every later box whose IoU with it exceeds the threshold. The IoU is formed in float32 with every
operation rounded on its own, so the result is that of the same arithmetic in NumPy float32 (the reference:
nms_reference below, course/eval/boxes.nms's rule, the product's train/biz/decode.nms's arithmetic). Up to
MAXN = 1024 boxes (decoding keeps at most 400 candidates).
"""
import numpy as np

from course import backend as B
from course.engine import cuda as EC

MAXN = 1024


def nms(boxes, scores, thr):
    """Indices (into boxes) kept by greedy NMS, best score first, as a NumPy int64 array. boxes (n, 4) xyxy and
    scores (n,) float32 on the GPU (or NumPy: moved there)."""
    import cupy
    boxes = cupy.asarray(boxes, dtype=cupy.float32)
    scores = cupy.asarray(scores, dtype=cupy.float32)
    n = int(boxes.shape[0])
    if n == 0:
        return np.zeros(0, np.int64)
    if n > MAXN:
        raise ValueError(f"nms: {n} boxes, at most {MAXN}")
    order = cupy.argsort(-scores)  # CuPy's sort is a stable radix sort: ties keep their input order
    sb = cupy.ascontiguousarray(boxes[order])
    keep = cupy.empty(n, dtype=cupy.uint8)
    EC.kernel("nms.cu", "eng::nms_sorted")((1,), (256,), (sb, np.int32(n), np.float32(thr), keep))
    return B.to_numpy(order[keep.astype(bool)]).astype(np.int64)


def nms_reference(boxes, scores, thr):
    """The same greedy rule in NumPy float32 (train/biz/decode.nms's arithmetic)."""
    boxes = np.asarray(boxes, np.float32)
    scores = np.asarray(scores, np.float32)
    order = np.argsort(-scores, kind="stable")
    b = boxes[order]
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    keep, alive = [], np.ones(len(b), bool)
    for i in range(len(b)):
        if not alive[i]:
            continue
        keep.append(order[i])
        ix = np.clip(np.minimum(b[i, 2], b[i + 1:, 2]) - np.maximum(b[i, 0], b[i + 1:, 0]), 0, None)
        iy = np.clip(np.minimum(b[i, 3], b[i + 1:, 3]) - np.maximum(b[i, 1], b[i + 1:, 1]), 0, None)
        inter = ix * iy
        ov = inter / np.maximum(area[i] + area[i + 1:] - inter, 1e-9)
        alive[i + 1:] &= ov <= thr
    return np.array(keep, np.int64)
