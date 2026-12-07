"""Decoding CenterNet outputs, and detection on a whole frame through an image pyramid.

Candidates: a cell is a candidate when its probability is >= all 8 neighbours (CenterNet §4: a 3x3
max over the map padded with -inf) and >= a threshold, OR when its probability alone is >= CELL_THR.
The second rule is ours: two players whose centres fall on adjacent stride-4 cells (a crowd, or far
players) give two neighbouring high cells, and the max-pool rule keeps only the higher one (29 Sep,
the product detector's review: AP50 stuck at 0.966 on an overfit test with heat 0.96-0.97 on the lost
centres; every cell >= 0.3 plus box NMS gave 1.000). Because a single player's bump can also put
several cells above CELL_THR, the decoded boxes then go through greedy box NMS at NMS_IOU; both
thresholds are tuned on the select frames (course/centernet/evaluate.py).
The box is centred at (i + dx, j + dy) R with height H_ANCHOR e^{t_h} and width KAPPA h e^{t_r}. The
head and feet are the centre plus the KP offsets times the box height; when a head/foot heat-map peak
of the right kind lies within SNAP h of the regressed point, the point snaps to it (CenterNet's pose
decoding).

Pyramid (SNIP, Singh & Davis 2018): the network is trained on players of VALID height only, so a
frame is run at several scales and each scale keeps only the detections whose height at that scale
is in VALID (the largest scale also keeps smaller ones, the smallest scale larger ones). Boxes are
mapped back to the frame and merged with the same box NMS. scale_outputs() runs the network once per
scale, detect_from_outputs() does the rest, so thresholds can be tuned without running it again.

Flip test-time augmentation (flip=True; course/centernet/flip.py, docs/methods/flip_tta_capacity.md): each scale's
padded input is also run mirrored, and the mirror's output, turned back, is averaged with the plain one before
decoding. flip=False (the default) runs exactly the code before it, bit for bit.
"""
import math

import numpy as np

from course import backend as B
from course.centernet import flip as FL
from course.centernet.model import H_ANCHOR, HEAT, KAPPA, KP, KP_HEAT, KP_OFF, OFF, R, SIZE
from course.eval.boxes import nms
from course.io.resize import resize
from course.nn.functional import sigmoid

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
SCALES = (1.0, 0.7071, 0.5, 0.3536, 0.25)
VALID = (20.0, 96.0)
SNAP = 0.3
PEAK_THR = 0.05
CELL_THR = 0.3
NMS_IOU = 0.6


def to_input(rgb):
    """(H, W, 3) float/uint8 RGB -> (3, H, W) float32, normalised. (H, W, 3 + k): channels after RGB (the motion
    channel, course/centernet/motion.py) are stored 0-255 and enter as 0-1."""
    x = np.asarray(rgb, np.float32)
    if x.shape[-1] == 3:
        return ((x - MEAN) / STD).transpose(2, 0, 1)
    return np.concatenate([(x[..., :3] - MEAN) / STD, x[..., 3:] / np.float32(255.0)], axis=-1).transpose(2, 0, 1)


def peaks(prob, k=100, thr=PEAK_THR, cell_thr=None):
    """prob (N, C, h, w) -> per image an array of rows (c, j, i, score), best first, at most k:
    the cells >= all 8 neighbours and >= thr, plus (cell_thr) every cell >= cell_thr."""
    xp = B.xp_of(prob)
    N, C, h, w = prob.shape
    pad = xp.pad(prob, ((0, 0), (0, 0), (1, 1), (1, 1)), constant_values=-1.0)
    m = prob.copy()
    for dj in range(3):
        for di in range(3):
            m = xp.maximum(m, pad[:, :, dj:dj + h, di:di + w])
    keep = (prob >= m) & (prob >= thr)
    if cell_thr is not None:
        keep = keep | (prob >= cell_thr)
    score = B.to_numpy(xp.where(keep, prob, -1.0)).reshape(N, -1)
    out = []
    for n in range(N):
        s = score[n]
        kk = min(k, int((s >= 0).sum()))
        if kk == 0:
            out.append(np.zeros((0, 4)))
            continue
        top = np.argpartition(-s, kk - 1)[:kk]
        top = top[np.argsort(-s[top], kind="stable")]
        c, rem = np.divmod(top, h * w)
        j, i = np.divmod(rem, w)
        out.append(np.stack([c, j, i, s[top]], 1))
    return out


def box_corners(cx, cy, w, h, log_w_shift=0.0):
    """(n, 4) x1 y1 x2 y2 of boxes centred at (cx, cy). log_w_shift (docs/methods/box_width.md, arm 0): every
    width times e^shift, i.e. t_r + shift, centre and height kept; 0 leaves the expression untouched."""
    if log_w_shift:
        w = w * math.exp(log_w_shift)
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def candidates(out, k=100, thr=PEAK_THR, cell_thr=CELL_THR):
    """The boxes decode() starts from, before NMS: per image dict(cx, cy, w, h, scores), best first (the same
    peaks and the same arithmetic as decode(); course/tools/box_diag.py caches them to redo the decoding)."""
    o = B.to_numpy(out)
    pk = peaks(sigmoid(out[:, HEAT:HEAT + 1]), 4 * k if cell_thr is not None else k, thr, cell_thr)
    res = []
    for n, p in enumerate(pk):
        j, i, s = p[:, 1].astype(int), p[:, 2].astype(int), p[:, 3]
        dx, dy = o[n, OFF.start, j, i], o[n, OFF.start + 1, j, i]
        h = H_ANCHOR * np.exp(o[n, SIZE.start, j, i])
        w = KAPPA * h * np.exp(o[n, SIZE.start + 1, j, i])
        res.append({"cx": (i + dx) * R, "cy": (j + dy) * R, "w": w, "h": h, "scores": s})
    return res


def decode(out, k=100, thr=PEAK_THR, snap=True, cell_thr=CELL_THR, nms_iou=NMS_IOU, log_w_shift=0.0):
    """out (N, 15, h, w) -> per image dict(boxes (n, 4), scores (n,), kps (n, 3, 2)) in input pixels.
    Candidates as in the module docstring (cell_thr=None: max-pool peaks only), then box NMS at
    nms_iou (None: none), at most k per image. log_w_shift: box_corners()."""
    o = B.to_numpy(out)
    heat = sigmoid(out[:, HEAT:HEAT + 1])
    pk = peaks(heat, 4 * k if cell_thr is not None else k, thr, cell_thr)
    kpk = peaks(sigmoid(out[:, KP_HEAT]), 4 * k, 0.1) if snap else None
    res = []
    for n, p in enumerate(pk):
        j, i, s = p[:, 1].astype(int), p[:, 2].astype(int), p[:, 3]
        dx, dy = o[n, OFF.start, j, i], o[n, OFF.start + 1, j, i]
        h = H_ANCHOR * np.exp(o[n, SIZE.start, j, i])
        w = KAPPA * h * np.exp(o[n, SIZE.start + 1, j, i])
        cx, cy = (i + dx) * R, (j + dy) * R
        boxes = box_corners(cx, cy, w, h, log_w_shift)
        rel = o[n, KP][:, j, i].T.reshape(-1, 3, 2) if len(j) else np.zeros((0, 3, 2))
        kps = np.stack([cx, cy], 1)[:, None, :] + rel * h[:, None, None]
        if len(j) and nms_iou is not None:
            keep = nms(boxes, s, nms_iou, k)
            boxes, s, kps, h = boxes[keep], s[keep], kps[keep], h[keep]
        if snap and len(boxes) and len(kpk[n]):
            q = kpk[n]
            qc, qj, qi = q[:, 0].astype(int), q[:, 1].astype(int), q[:, 2].astype(int)
            qx = (qi + o[n, KP_OFF.start, qj, qi]) * R
            qy = (qj + o[n, KP_OFF.start + 1, qj, qi]) * R
            for d in range(len(boxes)):
                for p_ in range(3):
                    kind = 0 if p_ == 0 else 1
                    sel = qc == kind
                    if not sel.any():
                        continue
                    dist = np.hypot(qx[sel] - kps[d, p_, 0], qy[sel] - kps[d, p_, 1])
                    b = int(np.argmin(dist))
                    if dist[b] <= SNAP * h[d]:
                        kps[d, p_] = (qx[sel][b], qy[sel][b])
        res.append({"boxes": boxes, "scores": s, "kps": kps})
    return res


def pad_to(x, multiple):
    """(3, H, W) -> zero-padded (after normalisation: the mean colour) to multiples of `multiple`."""
    _, H, W = x.shape
    ph, pw = (-H) % multiple, (-W) % multiple
    return np.pad(x, ((0, 0), (0, ph), (0, pw))) if ph or pw else x


def scale_outputs(model, rgb, scales=SCALES, flip=False):
    """[(scale, raw output (1, 15, h, w) as NumPy, (ow, oh))], the network run once per scale
    (largest scale first). The model must be in eval mode. flip: the output is the flip average
    (course/centernet/flip.merge, float64) of the padded input and its mirror image."""
    H, W = rgb.shape[:2]
    outs = []
    for s in sorted(scales, reverse=True):
        ow, oh = max(1, int(round(W * s))), max(1, int(round(H * s)))
        img = rgb if (ow, oh) == (W, H) else resize(rgb, ow, oh)
        x = pad_to(to_input(img), model.multiple)[None]
        o = B.to_numpy(model.forward(B.asarray(x)))
        if flip:
            o = FL.merge(o, B.to_numpy(model.forward(B.asarray(FL.flip_input(x)))))
        outs.append((s, o, (ow, oh)))
    return outs


def detect_from_outputs(outs, W, H, valid=VALID, thr=PEAK_THR, k=100, cell_thr=CELL_THR, nms_iou=NMS_IOU,
                        max_det=100, log_w_shift=0.0, post=None):
    """Detections on a W x H frame from scale_outputs(): decode each scale, keep the heights valid
    there, map back, merge the scales with box NMS. dict(boxes, scores, kps) in frame pixels.
    post: None (the default: the result as it is) or a callable (dets, W, H) -> dets applied to the
    merged result, e.g. course/centernet/prior_decode.PriorDecode (P2: the camera's size prior)."""
    allb, alls, allk = [], [], []
    for si, (s, out, (ow, oh)) in enumerate(outs):
        d = decode(out, k, thr, cell_thr=cell_thr, nms_iou=nms_iou, log_w_shift=log_w_shift)[0]
        bh = d["boxes"][:, 3] - d["boxes"][:, 1]
        lo = -np.inf if si == 0 else valid[0]
        hi = np.inf if si == len(outs) - 1 else valid[1]
        keep = (bh >= lo) & (bh < hi)
        sx, sy = W / ow, H / oh
        allb.append(d["boxes"][keep] * np.array([sx, sy, sx, sy]))
        alls.append(d["scores"][keep])
        allk.append(d["kps"][keep] * np.array([sx, sy]))
    boxes, scores, kps = np.concatenate(allb), np.concatenate(alls), np.concatenate(allk)
    if len(boxes) == 0:
        res = {"boxes": boxes.reshape(0, 4), "scores": scores, "kps": kps.reshape(0, 3, 2)}
    else:
        keep = nms(boxes, scores, nms_iou if nms_iou is not None else 0.5, max_det)
        res = {"boxes": boxes[keep], "scores": scores[keep], "kps": kps[keep]}
    return res if post is None else post(res, W, H)


def detect_frame(model, rgb, scales=SCALES, valid=VALID, thr=PEAK_THR, k=100, nms_iou=NMS_IOU, max_det=100,
                 cell_thr=CELL_THR, log_w_shift=0.0, flip=False, post=None):
    """Pyramid detection on one (H, W, 3) RGB frame (the model in eval mode); log_w_shift: the decode-time
    log-width shift (A2-L7, 0.0 = off); flip: flip test-time augmentation (S2, False = off); post as in
    detect_from_outputs (P2, None = off)."""
    H, W = rgb.shape[:2]
    return detect_from_outputs(scale_outputs(model, rgb, scales, flip), W, H, valid, thr, k, cell_thr, nms_iou, max_det,
                               log_w_shift=log_w_shift, post=post)
