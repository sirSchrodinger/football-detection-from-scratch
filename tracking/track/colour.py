"""Colour of a player's kit from the decoded picture: the appearance cue that costs nothing to train.

The student's 16-d embedding separates the same player from the others poorly on far, small boxes (AUC 0.69 at 0.2 s
on SoccerTrack v2, 0.58 at 4 s, docs/tracking_v0.md and HANDOFF); a team's kit colours are the one appearance cue
that survives 20 px of body, and they are what tells a referee, the other team and a bench player from "my" player.

For a box (x1, y1, x2, y2) in native pixels, two regions in its middle columns (shirt: rows 18-55 % of the height,
shorts and socks: rows 55-88 %, columns 25-75 % of the width) each give a normalised histogram of the chroma pair
(U, V) on `bins` x `bins` cells and of the luma on `luma_bins` cells, read straight from the planes (4:2:0: chroma at
half resolution, so no upsampling and no conversion to RGB; full-resolution chroma works too). Chroma ignores most of a shadow's or a floodlight's
brightness change; the luma cells keep light kits (white) apart from dark ones with the same neutral chroma.

The vector is the square root of those histograms, concatenated and scaled to unit length, so that the cosine of two
vectors is the Bhattacharyya coefficient of the histograms (averaged over the two regions): 1 for the same colour
distribution, towards 0 for disjoint ones. tracking.track.pitch_tracker takes such vectors as its `emb`.

    desc = box_colour(y, u, v, boxes_xyxy)       # (N, D) float32, D = 2 (bins^2 + luma_bins); rows of zeros: no pixels
    sim = desc_a @ desc_b.T                      # Bhattacharyya

NumPy only.
"""
import numpy as np

REGIONS = ((0.18, 0.55), (0.55, 0.88))     # rows of the box (share of its height): shirt, shorts and socks
COLUMNS = (0.25, 0.75)                     # columns (share of its width)


def dim(bins=8, luma_bins=4):
    return len(REGIONS) * (bins * bins + luma_bins)


def _hist(y, u, v, x0, x1, y0, y1, bins, luma_bins):
    """sqrt of [chroma histogram, luma histogram] of the region [x0, x1) x [y0, y1) of the luma plane, or None."""
    h, w = y.shape
    x0, x1 = max(0, int(np.floor(x0))), min(w, int(np.ceil(x1)))
    y0, y1 = max(0, int(np.floor(y0))), min(h, int(np.ceil(y1)))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    sy, sx = max(1, round(h / u.shape[0])), max(1, round(w / u.shape[1]))   # chroma subsampling: 2 for 4:2:0, 1 for 4:4:4
    cy0, cy1 = y0 // sy, max(y0 // sy + 1, (y1 + sy - 1) // sy)
    cx0, cx1 = x0 // sx, max(x0 // sx + 1, (x1 + sx - 1) // sx)
    uu = u[cy0:cy1, cx0:cx1].astype(np.int32).ravel()
    vv = v[cy0:cy1, cx0:cx1].astype(np.int32).ravel()
    yy = y[y0:y1, x0:x1].astype(np.int32).ravel()
    if len(uu) == 0 or len(yy) == 0:
        return None
    cell = (uu * bins // 256) * bins + (vv * bins // 256)
    hc = np.bincount(cell, minlength=bins * bins).astype(np.float64)
    hl = np.bincount(yy * luma_bins // 256, minlength=luma_bins).astype(np.float64)
    return np.sqrt(np.concatenate([hc / hc.sum(), hl / hl.sum()]))


def box_colour(y, u, v, boxes, bins=8, luma_bins=4):
    """Colour vectors (N, D) of boxes (N, 4) [x1, y1, x2, y2] (native px) on the planes y (H, W), u and v (H/2, W/2)
    uint8. A box with no pixels in a region gets zeros there."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    d = dim(bins, luma_bins)
    per = d // len(REGIONS)
    out = np.zeros((len(boxes), d), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        xa, xb = x1 + COLUMNS[0] * w, x1 + COLUMNS[1] * w
        for r, (ra, rb) in enumerate(REGIONS):
            s = _hist(y, u, v, xa, xb, y1 + ra * h, y1 + rb * h, bins, luma_bins)
            if s is not None:
                out[i, r * per:(r + 1) * per] = s
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(n, 1e-9)


def similarity(a, b):
    """Cosine (Bhattacharyya) matrix between the rows of a (N, D) and b (M, D); zero rows give 0."""
    return np.asarray(a, dtype=float) @ np.asarray(b, dtype=float).T


def team_labels(desc, k=2, iters=30, seed=0):
    """k-means with cosine distance on unit vectors (k-means++ start, fixed seed): (labels (N,), centres (k, D)).
    Rows of zeros are labelled -1. For one clip's detections of players (a team's kit is the biggest mode)."""
    desc = np.asarray(desc, dtype=float)
    ok = np.linalg.norm(desc, axis=1) > 0.5
    x = desc[ok]
    labels = np.full(len(desc), -1)
    if len(x) < k:
        return labels, np.zeros((k, desc.shape[1]))
    rng = np.random.default_rng(seed)
    c = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d = np.maximum(1.0 - np.max(x @ np.array(c).T, axis=1), 0.0)
        p = d / d.sum() if d.sum() > 0 else None
        c.append(x[rng.choice(len(x), p=p)])
    c = np.array(c)
    lab = np.zeros(len(x), dtype=int)
    for _ in range(iters):
        lab = np.argmax(x @ c.T, axis=1)
        new = np.array([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        new /= np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-9)
        if np.allclose(new, c):
            break
        c = new
    labels[ok] = lab
    return labels, c


LAYOUT_ROWS, LAYOUT_COLS, LAYOUT_X = 8, 3, (0.2, 0.8)     # colour layout: rows x cols cells over the box, the middle columns


def layout_dim(rows=LAYOUT_ROWS, cols=LAYOUT_COLS):
    return 3 * rows * cols


def _cell_matrix(n, k):
    """(k, n) averaging matrix: pixel i of n belongs to cell min(i k // n, k - 1) (k <= n cells all non-empty)."""
    a = np.zeros((k, n))
    a[np.minimum(np.arange(n) * k // n, k - 1), np.arange(n)] = 1.0
    return a / np.maximum(a.sum(1, keepdims=True), 1.0)


def _plane_cells(p, x0, x1, y0, y1, rows, cols):
    h, w = p.shape
    x0, x1 = max(0, int(np.floor(x0))), min(w, int(np.ceil(x1)))
    y0, y1 = max(0, int(np.floor(y0))), min(h, int(np.ceil(y1)))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    crop = p[y0:y1, x0:x1].astype(np.float64)
    return _cell_matrix(y1 - y0, rows) @ crop @ _cell_matrix(x1 - x0, cols).T


def box_layout(y, u, v, boxes, rows=LAYOUT_ROWS, cols=LAYOUT_COLS, x_range=LAYOUT_X):
    """Colour layout of boxes (N, 4) [x1, y1, x2, y2] (native px): the mean luma / U / V of rows x cols cells over the
    box (columns x_range of its width, the full height), so head, shirt, shorts and socks, and a left-right pattern,
    are separate numbers. Returns (N, 3 rows cols) float32 in [0, 1] (value / 255, order Y cells, U cells, V cells;
    cells row-major, top row first); rows of zeros for a box with no pixels. Read from the planes as they are (4:2:0:
    the chroma cells are taken at half resolution). NumPy only."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    out = np.zeros((len(boxes), layout_dim(rows, cols)), dtype=np.float32)
    sy, sx = max(1, round(y.shape[0] / u.shape[0])), max(1, round(y.shape[1] / u.shape[1]))
    n = rows * cols
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        xa, xb = x1 + x_range[0] * w, x1 + x_range[1] * w
        cy = _plane_cells(y, xa, xb, y1, y2, rows, cols)
        cu = _plane_cells(u, xa / sx, xb / sx, y1 / sy, y2 / sy, rows, cols)
        cv = _plane_cells(v, xa / sx, xb / sx, y1 / sy, y2 / sy, rows, cols)
        if cy is None or cu is None or cv is None:
            continue
        out[i, :n], out[i, n:2 * n], out[i, 2 * n:] = cy.ravel(), cu.ravel(), cv.ravel()
    return out / 255.0
