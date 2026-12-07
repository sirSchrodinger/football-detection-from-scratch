"""Proposals from method-1 foreground blobs, re-anchored with the camera prior (design m3 §2.1).

Method 1 (course/bgmodel): a per-pixel mixture fitted by EM on frames of the camera, foreground where a pixel
is more than 2.5 sigma from every background component, opening + closing, 8-connected components. Here it
runs on frames averaged over f x f blocks (f = 2 for frames >= 1600 px wide), and each blob box is scaled
back to the frame. The prior then fixes what blobs get wrong (the design's table):
  - fragments (turf texture, compression noise): a blob whose pixel area is below FRAGMENT of the prior box
    area at its foot point is dropped;
  - floodlight shadows lengthen a blob below the feet: besides the blob box, prior boxes at the foot rows
    y_b, y_b - 0.1 h_p, y_b - 0.2 h_p at the blob's centre column;
  - merged players: a blob wider than SPLIT_W w_p gets k = round(w_blob / w_p) prior boxes at the peaks of its
    column histogram of foreground pixels, each with its feet on the lowest foreground row near the peak (and
    the same two shadow rows above);
  - a blob box whose height is far from the prior, |log(h_blob / h_p)| > OFF_SIGMA s (s the prior's robust
    spread), is not kept itself: only the prior boxes at its foot point are (the blob is the unreliable part).
Without a prior the blob boxes are the proposals as they are. Players who stop moving give no blob: the
geometry windows cover them.

The background-difference map (design §3, optional fourth channel): min(sqrt(d2), BG_CLIP) / 4 with d2 the
squared Mahalanobis distance to the nearest background component, at the blob resolution.
"""
import math

import numpy as np

from course import backend as B
from course.bgmodel import PixelGMM
from course.bgmodel.morphology import blob_boxes, closing, connected_components, opening
from course.proposals.windows import KAPPA, prior_box

MIN_AREA = 25            # px at the blob resolution
FRAGMENT = 0.1
SPLIT_W = 1.5
SHADOW_ROWS = (0.0, 0.1, 0.2)
OFF_SIGMA = 3.0
S_DEFAULT = 0.15         # the prior's spread when it has none recorded
S_MIN = 0.1              # floor: an empirical-Bayes fit to a few boxes can report a tiny spread
BG_CLIP = 16.0
SRC_WINDOW, SRC_BLOB, SRC_PRIOR, SRC_SPLIT = 0, 1, 2, 3


def fit_background(stack, K=4, iters=10, seed=0):
    """(PixelGMM, EM log-likelihood trace) of a stack (T, h, w, 3) of one camera's frames."""
    gmm = PixelGMM(K=K)
    trace = gmm.fit(B.asarray(stack), iters=iters, seed=seed)
    return gmm, trace


def foreground(gmm, small):
    """(mask (h, w) bool, background-difference map (h, w) float16) of one frame at the blob resolution."""
    xp = B.xp_of(gmm.pi)
    d2 = gmm.bg_distance(B.asarray(small))
    mask = d2 > gmm.match_thresh
    diff = (xp.minimum(xp.sqrt(xp.minimum(d2, 1e6)), BG_CLIP) / 4).astype(np.float16)
    return B.to_numpy(mask), B.to_numpy(diff)


def find_blobs(mask, min_area=MIN_AREA, open_r=1, close_r=2):
    """(boxes (n, 4), areas (n,), labels (h, w) int32, blob ids (n,)) of a foreground mask, blobs >= min_area."""
    m = B.asarray(mask)
    if open_r:
        m = opening(m, open_r)
    if close_r:
        m = closing(m, close_r)
    labels, n = connected_components(m)
    labels = B.to_numpy(labels)
    if n == 0:
        return np.zeros((0, 4)), np.zeros(0), labels, np.zeros(0, int)
    boxes, areas = blob_boxes(labels, n)
    keep = np.nonzero(areas >= min_area)[0]
    return boxes[keep], areas[keep], labels, keep + 1


def column_peaks(hist, k, sep, rel=0.2):
    """Up to k peaks of a 1-D histogram, highest first, returned in order: local maxima only (a ramp beside a
    peak is none), a flat top taken at its middle, each at least `sep` from the others and >= rel x the maximum."""
    h = np.asarray(hist, np.float64)
    if not len(h) or h.max() <= 0:
        return []
    top = h.max()
    loc = (h >= np.r_[h[1:], 0.0]) & (h >= np.r_[0.0, h[:-1]]) & (h > 0)
    work = np.where(loc, h, 0.0)
    sep = int(sep)
    out = []
    while len(out) < k and work.max() > 0 and work.max() >= rel * top:
        c = e = int(np.argmax(work))
        while e + 1 < len(h) and h[e + 1] >= h[c] * (1 - 1e-9):
            e += 1
        m = (c + e) // 2
        out.append(m)
        work[c:e + 1] = 0
        work[max(0, m - sep):m + sep + 1] = 0
    return sorted(out)


def _shadow_boxes(prior, x, y, kappa):
    hp = float(prior.h(x, y))
    rows = [y - r * hp for r in SHADOW_ROWS]
    return [prior_box(x, yy, float(prior.h(x, yy)), kappa) for yy in rows]


def blob_proposals(boxes, areas, labels, ids, f, prior, kappa=KAPPA):
    """Proposals in frame pixels from blobs found at 1/f resolution (module docstring):
    (boxes (m, 4) float32, source (m,) int8: SRC_BLOB, SRC_PRIOR or SRC_SPLIT)."""
    out, src = [], []
    s_hat = max(prior.s if prior is not None and prior.s else S_DEFAULT, S_MIN)
    for bs, a, lid in zip(np.asarray(boxes).reshape(-1, 4), areas, ids):
        b = bs * f
        xb, yb = (b[0] + b[2]) / 2, b[3]
        wb, hb = b[2] - b[0], b[3] - b[1]
        if prior is None:
            out.append(b), src.append(SRC_BLOB)
            continue
        hp = float(prior.h(xb, yb))
        wp = kappa * hp
        if not math.isfinite(hp) or hp <= 1 or a * f * f < FRAGMENT * hp * wp:
            continue
        if abs(math.log(hb / hp)) <= OFF_SIGMA * s_hat:
            out.append(b), src.append(SRC_BLOB)
        if wb > SPLIT_W * wp:
            k = max(2, int(round(wb / wp)))
            x0, x1, y0, y1 = int(bs[0]), int(bs[2]), int(bs[1]), int(bs[3])
            sub = labels[y0:y1, x0:x1] == lid
            hist = sub.sum(0).astype(np.float64)
            r = max(1, int(round(wp / f / 4)))
            sm = np.convolve(hist, np.ones(2 * r + 1) / (2 * r + 1), mode="same")
            for c in column_peaks(sm, k, 0.6 * wp / f):
                band = sub[:, max(0, c - r):c + r + 1].any(1)
                rows = np.nonzero(band)[0]
                if not len(rows):
                    continue
                x, y = (x0 + c + 0.5) * f, (y0 + rows.max() + 1) * f
                for pb in _shadow_boxes(prior, x, y, kappa):
                    out.append(pb), src.append(SRC_SPLIT)
        else:
            for pb in _shadow_boxes(prior, xb, yb, kappa):
                out.append(pb), src.append(SRC_PRIOR)
    if not out:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int8)
    return np.asarray(out, np.float32).reshape(-1, 4), np.asarray(src, np.int8)


def prior_samples(boxes, areas, f, W, H, min_h=12.0, aspect=(1.5, 4.0), min_fill=0.3, border=2):
    """(x_foot, y_foot, h) of blobs shaped like one upright player (zero-label prior, geometry §a.5): height /
    width in `aspect`, fill ratio >= min_fill, at least min_h px tall, not touching the frame border."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4) * f
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    fill = np.asarray(areas) * f * f / np.maximum(w * h, 1)
    ok = (h >= min_h) & (h >= aspect[0] * w) & (h <= aspect[1] * w) & (fill >= min_fill) & \
         (b[:, 0] > border) & (b[:, 1] > border) & (b[:, 2] < W - border) & (b[:, 3] < H - border)
    return (b[ok, 0] + b[ok, 2]) / 2, b[ok, 3], h[ok]
