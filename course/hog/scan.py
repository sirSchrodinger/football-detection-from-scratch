"""Sliding windows over a whole frame for method 2: an image pyramid, or only the windows the camera
prior allows (design m2 §6), every window scored by linear templates as one convolution (m2 §2.6).

Levels. Level l resamples the frame by s_l = s_0 2^(-l / per_octave), s_0 = min(H0 / h_lo, MAX_UP)
(upsampling past 2x adds no information, m2 §1, and geometry §c caps it there too), down to the first
level at which a player of height h_hi shrinks to the canonical H0. course/io/resize.py averages over
blocks before interpolating when it shrinks by 2x or more, so the turf does not alias into edges.

Windows. The window at block (j, i) of a level covers the level pixels [4i, 4i + 32) x [4j, 4j + 64);
its detection box is the canonical player box inside it (height H0 from row TOP, width kappa H0,
centred), mapped back to the frame. Positions are quantised to the cell size of each level (about
+-2 px at the canonical scale, m2 §2.6); only NMS refines them.

Scores. A linear template w (3780 values) is a 15 x 7 x 36 filter on the block map F: every window's
score is sum_{dj, di} W[dj, di] . F[j + dj, i + di] + b. For each of the window's 15 block rows one GEMM,
F (blocks x 36) @ W[dj] (36 x 7M), gives the per-offset terms of M templates at once, and 105 shifted
additions sum them: the numbers of extracting every descriptor, without the 3780-wide im2col matrix
(15 KB per window) that the design's Conv2d(36, 1, (15, 7)) would build.

Geometry (with a CameraPrior). A window whose foot point is (x, y) is kept at level l only when
log(h_l / h_p(x, y)) is within half a level spacing of -delta, 0 or +delta, h_l = H0 / s_l its height
in the frame: three scales per foot point, quantised to the pyramid (m2 §6.2-6.3, delta = 0.15), in
place of the design's resampled tiles, which give the same windows up to that quantisation. HOG is
computed only on the rows of each level that hold a kept window.
"""
import math
import time

import numpy as np

from course.hog.features import ETA, H0, TOP, WIN_BLOCKS, WIN_W, hog_blocks
from course.io.resize import _axis, resize

MAX_UP = 2.0
DELTA = 0.15
KEEP = 2000


def pyramid(h_lo, h_hi, per_octave, max_up=MAX_UP):
    """Level scales, largest first."""
    s0 = min(H0 / h_lo, max_up)
    n = int(math.ceil(per_octave * math.log2(s0 * h_hi / H0))) + 1
    return [s0 * 2.0 ** (-l / per_octave) for l in range(max(n, 1))]


def level_size(frame, s):
    H, W = frame.shape[:2]
    return max(1, int(round(W * s))), max(1, int(round(H * s)))


def level_image(frame, s):
    """(image, sx, sy): the frame resampled by s, and the exact scales per axis after rounding the size."""
    H, W = frame.shape[:2]
    ow, oh = level_size(frame, s)
    img = np.asarray(frame, np.float32) if (ow, oh) == (W, H) else resize(frame, ow, oh)
    return img, ow / W, oh / H


def level_rows(frame, s, y0, y1):
    """Rows [y0, y1) of level_image(frame, s)[0], computed from the frame rows they need only: the same
    block averaging and bilinear weights as course/io/resize.py, restricted to a band."""
    H, W = frame.shape[:2]
    ow, oh = level_size(frame, s)
    if (ow, oh) == (W, H):
        return np.asarray(frame[y0:y1], np.float32)
    f = max(1, int(min(H / oh, W / ow)))
    ny, nx = (H // f, W // f) if f >= 2 else (H, W)
    gy0, gy1, wy = (v[y0:y1] for v in _axis(oh, H, f, ny))
    gx0, gx1, wx = _axis(ow, W, f, nx)
    a, b = int(gy0.min()), int(gy1.max()) + 1                 # the grid rows this band reads
    x = np.asarray(frame[a * f:b * f], np.float32)
    x = x if frame.ndim == 3 else x[..., None]
    if f >= 2:
        g = x[:, :nx * f].reshape(b - a, f, nx, f, -1).mean(axis=(1, 3))
    else:
        g = x
    gy0, gy1 = gy0 - a, gy1 - a
    top = g[gy0][:, gx0] * (1 - wx)[None, :, None] + g[gy0][:, gx1] * wx[None, :, None]
    bot = g[gy1][:, gx0] * (1 - wx)[None, :, None] + g[gy1][:, gx1] * wx[None, :, None]
    out = top * (1 - wy)[:, None, None] + bot * wy[:, None, None]
    return out if frame.ndim == 3 else out[..., 0]


def window_grid(shape):
    """(rows, cols) of window positions on an image of this shape."""
    ncy, ncx = shape[0] // ETA, shape[1] // ETA
    return max(0, ncy - WIN_BLOCKS[0]), max(0, ncx - WIN_BLOCKS[1])


def window_boxes(j, i, sx, sy, kappa):
    """Frame boxes (..., 4) of the windows at block (j, i) of a level with scales (sx, sy)."""
    j, i = np.asarray(j, np.float64), np.asarray(i, np.float64)
    cx = ETA * i + WIN_W / 2
    half = kappa * H0 / 2
    y1 = ETA * j + TOP
    return np.stack([(cx - half) / sx, y1 / sy, (cx + half) / sx, (y1 + H0) / sy], -1)


def templates(models):
    """[(w (3780,), b)] -> (Wt (M, 15, 7, 36) float32, b (M,) float32)."""
    Wt = np.stack([np.asarray(w, np.float32).reshape(WIN_BLOCKS + (-1,)) for w, _ in models])
    return Wt, np.asarray([b for _, b in models], np.float32)


def score_windows(F, Wt, b):
    """F (nby, nbx, 36), Wt (M, 15, 7, 36), b (M,) -> (M, nby - 14, nbx - 6) window scores."""
    by, bx = WIN_BLOCKS
    nby, nbx, C = F.shape
    M = len(Wt)
    nwy, nwx = nby - by + 1, nbx - bx + 1
    if nwy <= 0 or nwx <= 0:
        return np.zeros((M, max(nwy, 0), max(nwx, 0)), np.float32)
    out = np.zeros((nwy, nwx, M), np.float32)
    for dj in range(by):
        K = np.ascontiguousarray(Wt[:, dj].transpose(2, 1, 0)).reshape(C, bx * M)
        G = (F[dj:dj + nwy].reshape(-1, C) @ K).reshape(nwy, nbx, bx, M)
        for di in range(bx):
            out += G[:, di:di + nwx, di, :]
    out += b
    return out.transpose(2, 0, 1)


def geometry_mask(prior, nwy, nwx, sx, sy, per_octave, delta=DELTA):
    """(nwy, nwx) bool: the windows of a level that the camera prior keeps."""
    xf = (ETA * np.arange(nwx) + WIN_W / 2) / sx
    yf = (ETA * np.arange(nwy) + TOP + H0) / sy
    X, Y = np.broadcast_arrays(xf[None, :], yf[:, None])
    d = math.log(H0 / sy) - prior.log_h(X, Y)
    half = math.log(2) / per_octave / 2
    return (np.abs(d) <= half) | (np.abs(d - delta) <= half) | (np.abs(d + delta) <= half)


def levels(frame, scales, eps, prior=None, per_octave=10, delta=DELTA, stats=None):
    """Yields (level, sx, sy, F, j0, mask) per level: the block map F of the rows needed, starting at
    window row j0, and the geometry mask of its windows (None: every window is kept)."""
    H, W = frame.shape[:2]
    for li, s in enumerate(scales):
        t = time.perf_counter()
        ow, oh = level_size(frame, s)
        sx, sy = ow / W, oh / H
        nwy, nwx = window_grid((oh, ow))
        if nwy <= 0 or nwx <= 0:
            continue
        mask, j0 = None, 0
        if prior is not None:
            mask = geometry_mask(prior, nwy, nwx, sx, sy, per_octave, delta)
            rows = np.nonzero(mask.any(axis=1))[0]
            if not len(rows):
                continue
            j0, j1 = int(rows[0]), int(rows[-1]) + 1
            mask = mask[j0:j1]
            # the band of level rows whose votes and differences reach block rows [j0, j1 + 14): one
            # cell row and one pixel row beyond them either side, started on the cell grid
            p0 = max(0, ETA * (j0 - 2))
            p1 = min(oh, ETA * (j1 + WIN_BLOCKS[0] + 2) + 1)
            band = level_rows(frame, s, p0, p1)
            r0 = j0 - p0 // ETA
            F = hog_blocks(band, eps, rows=(r0, r0 + j1 - j0 + WIN_BLOCKS[0] - 1))
            pixels = band.shape[0] * band.shape[1]
        else:
            img, sx, sy = level_image(frame, s)
            F = hog_blocks(img, eps)
            pixels = img.shape[0] * img.shape[1]
        if stats is not None:
            stats["sec_hog"] = stats.get("sec_hog", 0.0) + time.perf_counter() - t
            stats["hog_pixels"] = stats.get("hog_pixels", 0) + pixels
        yield li, sx, sy, F, j0, mask


def scan(frame, Wt, b, scales, eps, kappa, prior=None, per_octave=10, delta=DELTA, keep=KEEP):
    """The `keep` best windows of every template on one frame, over all levels.
    Returns ([dict(boxes, scores, level, j, i)] per template, stats)."""
    M = len(Wt)
    acc = [[] for _ in range(M)]
    stats = {"windows": 0, "sec_score": 0.0, "sec_hog": 0.0, "hog_pixels": 0, "levels": 0}
    t_all, cpu_all = time.perf_counter(), time.process_time()
    for li, sx, sy, F, j0, mask in levels(frame, scales, eps, prior, per_octave, delta, stats):
        t = time.perf_counter()
        S = score_windows(F, Wt, b)
        if mask is not None:
            S = np.where(mask[None], S, -np.inf)
        n_win = S[0].size if mask is None else int(mask.sum())
        stats["windows"] += n_win
        stats["levels"] += 1
        nwx = S.shape[2]
        for m in range(M):
            flat = S[m].ravel()
            k = min(keep, flat.size)
            top = np.argpartition(-flat, k - 1)[:k] if k < flat.size else np.arange(flat.size)
            top = top[np.isfinite(flat[top])]
            j, i = np.divmod(top, nwx)
            acc[m].append((window_boxes(j + j0, i, sx, sy, kappa), flat[top], np.full(len(top), li), j + j0, i))
        stats["sec_score"] += time.perf_counter() - t
    out = []
    for m in range(M):
        if acc[m]:
            boxes, scores, lv, jj, ii = (np.concatenate(v) for v in zip(*acc[m]))
        else:
            boxes, scores, lv, jj, ii = np.zeros((0, 4)), np.zeros(0, np.float32), *(np.zeros(0, int),) * 3
        top = np.argsort(-scores, kind="stable")[:keep]
        out.append({"boxes": boxes[top], "scores": scores[top], "level": lv[top], "j": jj[top], "i": ii[top]})
    stats["sec_total"] = time.perf_counter() - t_all
    stats["cpu_total"] = time.process_time() - cpu_all      # CPU time: without waiting for a core on a busy host
    return out, stats
