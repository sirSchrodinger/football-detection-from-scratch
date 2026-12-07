"""HOG features (Dalal & Triggs 2005) at half their scale, vectorised in NumPy.

Design: docs/methods/m2_hog_linear.md §1-2. A player of the canonical height H0 = 48 px stands in a
32 x 64 px window with TOP = 8 px above the head and 8 px below the feet (D&T's 96 px person in 64 x 128,
halved); 4 x 4 px cells, 2 x 2-cell blocks with a one-cell stride, 9 unsigned orientation bins over
[0, pi), trilinear votes, L2-Hys: 15 x 7 blocks x 36 = 3780 values per window, as D&T's detector.

Each step is a function, so the tests check it on its own:
  gradients        [-1, 0, 1] differences per colour channel, no smoothing, no gamma; the channel with
                   the largest gradient norm is kept (D&T §6.2). A pixel on the image border has no
                   centred difference across it and gets a zero gradient in that direction.
  cell_histograms  every pixel votes its magnitude into the 2 x 2 nearest cells and the 2 nearest
                   orientation bins with trilinear weights (design §2.3: cell i spans [i eta, (i+1) eta),
                   pixel x has centre x + 1/2, bin k centre (k + 1/2) pi/9; orientation wraps mod 9;
                   votes on cells outside the image are dropped).
  blocks           the four cell histograms of every 2 x 2 block, concatenated in the cell order
                   (0,0), (0,1), (1,0), (1,1), 9 bins each.
  l2hys            v / sqrt(|v|^2 + eps^2), entries clipped at 0.2, then the same map again.

The votes. The design writes them as 8 scatter-adds per pixel. Here the orientation part is a scatter
into the 2 bins and the spatial part is separable: along each axis a pixel's tent weights depend only
on its phase inside its cell, so the rows are pooled with eta strided slices and the columns with one
small GEMM. The numbers are the same (tests/test_hog.py compares with the literal 8-vote definition);
on a 1920 x 1080 frame this is about 0.1 us per pixel on one CPU core of our machine.

eps. D&T give no value for eps. The design starts it at 1 % of the median block norm of training
tiles (EPS_REL), in the units of the raw histograms; the renormalisation after clipping acts on
vectors of norm <= 1, so its eps is the same 1 % taken of a unit-norm block (eps2 = EPS_REL). A
consequence worth knowing when eps is ablated: a block much weaker than eps comes out of the first
map with a small norm, is not clipped, and the second map stretches it back to unit norm; eps then
changes a block only through the clipping, which may be why D&T found results insensitive to it.

Large images go through in horizontal strips (hog_cells, max_pixels) so memory stays bounded. A strip
reads one cell row and one pixel row beyond the cells it returns, so strips give exactly the cells of
one pass. Every function except the strip driver takes leading batch dimensions, so a stack of
training crops is one call.
"""
import numpy as np

H0 = 48                  # canonical player height in the window (px)
ETA = 4                  # cell size (px)
NBINS = 9                # unsigned orientation bins over [0, pi)
WIN_W, WIN_H = 32, 64    # window (px)
TOP = 8                  # px above the player's box inside the window; the feet are at TOP + H0 = 56
WIN_BLOCKS = (WIN_H // ETA - 1, WIN_W // ETA - 1)        # 15 x 7
BLOCK_DIM = 4 * NBINS                                     # 36
DIM = WIN_BLOCKS[0] * WIN_BLOCKS[1] * BLOCK_DIM           # 3780
CLIP = 0.2
EPS_REL = 0.01
MARGIN = 2 * ETA         # context around a window in a training crop: enough for its border cells' votes
CROP_W, CROP_H = WIN_W + 2 * MARGIN, WIN_H + 2 * MARGIN   # 48 x 80


def gradients(img):
    """img (..., H, W, C) -> (m, theta), each (..., H, W) float32: magnitude and unsigned orientation
    in [0, pi] (pi and 0 are the same orientation; the votes wrap)."""
    I = np.asarray(img, np.float32)
    gx = np.zeros(I.shape, np.float32)
    gy = np.zeros(I.shape, np.float32)
    gx[..., 1:-1, :] = I[..., 2:, :] - I[..., :-2, :]
    gy[..., 1:-1, :, :] = I[..., 2:, :, :] - I[..., :-2, :, :]
    n2 = gx * gx + gy * gy
    c = n2.argmax(axis=-1)[..., None]           # the channel with the largest gradient norm
    gx = np.take_along_axis(gx, c, -1)[..., 0]
    gy = np.take_along_axis(gy, c, -1)[..., 0]
    m = np.sqrt(np.take_along_axis(n2, c, -1)[..., 0])
    theta = np.arctan2(gy, gx)
    theta = np.where(theta < 0, theta + np.float32(np.pi), theta).astype(np.float32)
    return m, theta


def tent_weights(eta):
    """Weights of a pixel at phase r = 0..eta-1 of its cell into (its own cell, the previous cell,
    the next cell): with u = (r + 1/2)/eta - 1/2 its offset from the cell centre in cells, 1 - |u|,
    max(-u, 0), max(u, 0)."""
    u = (np.arange(eta) + 0.5) / eta - 0.5
    return 1 - np.abs(u), np.maximum(-u, 0), np.maximum(u, 0)


def _pool_rows(O, eta):
    """Tent-weighted sum of per-pixel votes O (..., H, W, K) along the rows into H // eta cells: cell i
    receives (1 - |zeta - i|) O[y] from every pixel row y with |zeta - i| < 1, zeta = (y + 1/2)/eta - 1/2.
    Votes for cells outside [0, n) are dropped. Row slices are contiguous, so this pass is cheap."""
    n = O.shape[-3] // eta
    own, prev, nxt = tent_weights(eta)
    out = np.zeros(O.shape[:-3] + (n,) + O.shape[-2:], np.float32)
    tmp = np.empty_like(out)
    for r in range(eta):
        g = O[..., r:n * eta:eta, :, :]         # phase r of the n full cells
        np.multiply(g, np.float32(own[r]), out=tmp)
        out += tmp
        if prev[r] > 0:
            out[..., :n - 1, :, :] += np.float32(prev[r]) * g[..., 1:, :, :]
        if nxt[r] > 0:
            out[..., 1:, :, :] += np.float32(nxt[r]) * g[..., :n - 1, :, :]
    for r in range(O.shape[-3] - n * eta):      # rows past the last full cell vote back into it
        if prev[r] > 0 and n > 0:
            out[..., n - 1, :, :] += np.float32(prev[r]) * O[..., n * eta + r, :, :]
    return out


def _pool_cols(O, eta):
    """The same along the columns of O (..., H, W, K). The eta pixels of a cell and their K bins are
    contiguous, so one GEMM with the (eta K, 3K) matrix of tent weights gives every cell's own, previous
    and next contributions at once."""
    W, K = O.shape[-2:]
    n = W // eta
    own, prev, nxt = tent_weights(eta)
    Wm = np.hstack([np.kron(w[:, None], np.eye(K)) for w in (own, prev, nxt)]).astype(np.float32)
    P = O[..., :n * eta, :].reshape(O.shape[:-2] + (n, eta * K)) @ Wm        # (..., n, 3K)
    out = np.ascontiguousarray(P[..., :K])
    out[..., :n - 1, :] += P[..., 1:, K:2 * K]          # a cell's pixels voting into the previous cell
    out[..., 1:, :] += P[..., :n - 1, 2 * K:]           # ... and into the next one
    for r in range(W - n * eta):                         # columns past the last full cell
        if prev[r] > 0 and n > 0:
            out[..., n - 1, :] += np.float32(prev[r]) * O[..., n * eta + r, :]
    return out


def cell_histograms(m, theta, eta=ETA, nbins=NBINS):
    """m, theta (..., H, W) -> (..., H // eta, W // eta, nbins) float32, the trilinear votes of
    design §2.3."""
    tau = theta * np.float32(nbins / np.pi) - np.float32(0.5)
    k0 = np.floor(tau)
    c = tau - k0
    k0 = k0.astype(np.intp) % nbins
    base = np.arange(m.size, dtype=np.intp).reshape(m.shape) * nbins
    O = np.zeros(m.shape + (nbins,), np.float32)
    flat = O.reshape(-1)
    flat[(base + k0).reshape(-1)] = (m * (1 - c)).reshape(-1)
    flat[(base + (k0 + 1) % nbins).reshape(-1)] = (m * c).reshape(-1)
    return _pool_cols(_pool_rows(O, eta), eta)


def blocks(cells):
    """(..., ny, nx, nbins) cells -> (..., ny - 1, nx - 1, 4 nbins) raw block vectors."""
    return np.concatenate([cells[..., :-1, :-1, :], cells[..., :-1, 1:, :],
                           cells[..., 1:, :-1, :], cells[..., 1:, 1:, :]], axis=-1)


def l2hys(v, eps, eps2=EPS_REL, clip=CLIP):
    """L2-Hys along the last axis: v / sqrt(|v|^2 + eps^2), clipped at `clip`, then / sqrt(|.|^2 + eps2^2)."""
    eps, eps2, clip = float(eps), float(eps2), float(clip)     # Python floats keep the array's dtype
    v = v / np.sqrt((v * v).sum(-1, keepdims=True) + eps * eps)
    v = np.minimum(v, clip)
    return v / np.sqrt((v * v).sum(-1, keepdims=True) + eps2 * eps2)


def hog_cells(img, rows=None, eta=ETA, nbins=NBINS, max_pixels=1 << 20):
    """Cell histograms of one image (H, W, C) for the cell rows [r0, r1) (all rows by default):
    (r1 - r0, W // eta, nbins). Computed in horizontal strips of about max_pixels pixels; a strip reads
    the pixel rows whose votes reach its cells (one cell row either side) plus one row for the centred
    differences, so the result does not depend on the strip size."""
    H, W = img.shape[:2]
    r0, r1 = (0, H // eta) if rows is None else rows
    step = max(1, max_pixels // max(1, W * eta))
    out = []
    for a in range(r0, r1, step):
        b = min(r1, a + step)
        ya, yb = max(0, eta * (a - 1)), min(H, eta * (b + 1))
        ga, gb = max(0, ya - 1), min(H, yb + 1)
        m, th = gradients(img[ga:gb])
        cells = cell_histograms(m[ya - ga:yb - ga], th[ya - ga:yb - ga], eta, nbins)
        off = a - ya // eta
        out.append(cells[off:off + (b - a)])
    return np.concatenate(out) if out else np.zeros((0, W // eta, nbins), np.float32)


def hog_blocks(img, eps, rows=None, max_pixels=1 << 20):
    """Normalised block map (nby, nbx, 36) of one image, or of its block rows [r0, r1)."""
    H = img.shape[0]
    r0, r1 = (0, H // ETA - 1) if rows is None else rows
    return l2hys(blocks(hog_cells(img, (r0, r1 + 1), max_pixels=max_pixels)), eps)


def window_descriptors(F, j, i):
    """Descriptors (n, 3780) of the windows at block positions (j[k], i[k]) of a block map F."""
    by, bx = WIN_BLOCKS
    j, i = np.asarray(j, np.intp).reshape(-1), np.asarray(i, np.intp).reshape(-1)
    jj = j[:, None, None] + np.arange(by)[None, :, None]
    ii = i[:, None, None] + np.arange(bx)[None, None, :]
    return F[jj, ii].reshape(len(j), DIM)


def crop_cells(crops):
    """Cell histograms (N, CROP_H / 4, CROP_W / 4, 9) of training crops (N, CROP_H, CROP_W, 3)."""
    return cell_histograms(*gradients(crops))


def window_blocks(cells):
    """Raw blocks (N, 15, 7, 36) of the window inside crops, from crop_cells()."""
    k = MARGIN // ETA
    by, bx = WIN_BLOCKS
    return blocks(cells)[:, k:k + by, k:k + bx]


def crop_descriptors(crops, eps):
    """Training crops (N, CROP_H, CROP_W, 3), the window at offset MARGIN -> (N, 3780)."""
    return l2hys(window_blocks(crop_cells(crops)), eps).reshape(len(crops), DIM)


def median_block_norm(cells):
    """Median |v| of the raw blocks of the crops' windows: eps = EPS_REL times this (design §2.5)."""
    v = window_blocks(cells)
    return float(np.median(np.sqrt((v * v).sum(-1))))


def flip_descriptors(X):
    """Descriptors of the mirrored windows, exactly: mirroring maps block column i to 6 - i, a block's
    cells (dy, dx) to (dy, 1 - dx) and orientation bin k to 8 - k (theta -> pi - theta)."""
    X = np.asarray(X).reshape(X.shape[:-1] + WIN_BLOCKS + (4, NBINS))
    X = X[..., ::-1, :, ::-1][..., [1, 0, 3, 2], :]
    return np.ascontiguousarray(X).reshape(X.shape[:-4] + (DIM,))
