"""Binary morphology, connected components and blob boxes, written with
shifted array views so the same code runs on NumPy and CuPy (no SciPy).

Box convention everywhere in course/: [x1, y1, x2, y2] in pixels with x2, y2
exclusive (a single pixel at (r, c) is [c, r, c+1, r+1]).
"""
import numpy as np

from course import backend as B


def _shifts(r):
    return [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]


def _shifted(a, dy, dx, fill):
    """out[y, x] = a[y + dy, x + dx], `fill` outside the image."""
    xp = B.xp_of(a)
    H, W = a.shape
    out = xp.full_like(a, fill)
    ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
    xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
    out[yd, xd] = a[ys, xs]
    return out


def dilate(mask, r=1):
    out = mask.copy()
    for dy, dx in _shifts(r):
        out |= _shifted(mask, dy, dx, False)
    return out


def erode(mask, r=1):
    out = mask.copy()
    for dy, dx in _shifts(r):
        out &= _shifted(mask, dy, dx, False)
    return out


def opening(mask, r=1):
    return dilate(erode(mask, r), r)


def closing(mask, r=1):
    return erode(dilate(mask, r), r)


def connected_components(mask, max_iter=100000):
    """8-connected labelling by iterative max-label propagation: every
    foreground pixel starts with a unique label and repeatedly takes the
    maximum label in its 3x3 neighbourhood (restricted to foreground) until
    nothing changes. Iterations ~ the longest geodesic path inside a blob.
    Returns (labels int32 with 0 = background and 1..n, n)."""
    xp = B.xp_of(mask)
    H, W = mask.shape
    lab = xp.where(mask, xp.arange(1, H * W + 1, dtype=xp.int32).reshape(H, W), 0)
    for _ in range(max_iter):
        new = lab.copy()
        for dy, dx in _shifts(1):
            if dy or dx:
                new = xp.maximum(new, _shifted(lab, dy, dx, 0))
        new = xp.where(mask, new, 0)
        if bool((new == lab).all()):
            break
        lab = new
    else:
        raise RuntimeError("connected_components did not converge")
    uniq = xp.unique(lab)
    uniq = uniq[uniq > 0]
    relabel = xp.searchsorted(uniq, lab) + 1
    return xp.where(lab > 0, relabel, 0).astype(xp.int32), int(uniq.size)


def blob_boxes(labels, n):
    """Tight boxes and pixel areas of labelled blobs -> (boxes (n,4), areas (n,)).
    Computed on CPU: the label map is small and np.minimum.at is exact."""
    lab = B.to_numpy(labels)
    ys, xs = np.nonzero(lab)
    ids = lab[ys, xs] - 1
    x1 = np.full(n, np.inf)
    y1 = np.full(n, np.inf)
    x2 = np.full(n, -np.inf)
    y2 = np.full(n, -np.inf)
    np.minimum.at(x1, ids, xs)
    np.minimum.at(y1, ids, ys)
    np.maximum.at(x2, ids, xs + 1)
    np.maximum.at(y2, ids, ys + 1)
    areas = np.bincount(ids, minlength=n).astype(np.float64)
    return np.stack([x1, y1, x2, y2], 1), areas


def detect_from_mask(mask, score_map=None, min_area=30, open_r=1, close_r=2,
                     size_filter=None):
    """Foreground mask -> (boxes (n,4), scores (n,)) on CPU.
    score = mean of score_map (e.g. a squashed Mahalanobis distance) inside
    the blob, or the blob fill ratio when no score map is given.
    size_filter(boxes) -> bool keep-mask is the hook for the calibration
    prior (expected player height at each image row)."""
    m = mask
    if open_r:
        m = opening(m, open_r)
    if close_r:
        m = closing(m, close_r)
    labels, n = connected_components(m)
    if n == 0:
        return np.zeros((0, 4)), np.zeros(0)
    boxes, areas = blob_boxes(labels, n)
    lab = B.to_numpy(labels)
    if score_map is not None:
        sm = B.to_numpy(score_map)
        sums = np.bincount(lab.ravel(), weights=sm.ravel(), minlength=n + 1)[1:]
        scores = sums / np.maximum(areas, 1)
    else:
        wh = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        scores = areas / np.maximum(wh, 1)
    keep = areas >= min_area
    if size_filter is not None:
        keep &= size_filter(boxes)
    return boxes[keep], scores[keep]
