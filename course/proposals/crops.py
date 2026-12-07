"""64 x 32 crops of proposals (design m3 §3), batched on the array backend (NumPy or CuPy).

Region. The proposal's height becomes the middle INNER = 48 of the crop's 64 rows: the region is the proposal
scaled by 64/48 in height about its centre, and its width is always half its height (the input aspect), so a
wide box still looks wide to the network (no anisotropic warping).

Resampling. Each region is read from the mip level at most 2x finer than the crop needs (level k = the frame
averaged over 2^k x 2^k blocks, as course/centernet/data.half), with bilinear interpolation at the output
pixels' centres in the convention of course/io/resize.py (pixel p spans [p, p + 1)). So shrinking averages
blocks first and enlarging is bilinear, as the design asks, and a crop costs the same at any proposal size.
Output pixels whose centre lies outside the frame take FILL (course/io/resize.crop_resize's grey).

Channels: RGB normalised as method 4's input (course/centernet/decode.to_input), plus optionally method 1's
background-difference map (blobs.foreground) sampled the same way, minus EXTRA_SHIFT.

Augmentation (training): horizontal flip of the crop, brightness and contrast x U(1 - JIT, 1 + JIT), grey with
probability P_GREY (as method 4's crops); scale and translation jitter act on the proposal (train_m3).
"""
import numpy as np

from course import backend as B
from course.centernet.decode import MEAN, STD
from course.proposals.model import CROP_H, CROP_W

INNER = 48
FILL = 114.0
EXTRA_SHIFT = 1.0
JIT = 0.25
P_GREY = 0.15
N_LEVELS = 6


def crop_regions(boxes, inner=INNER, out_h=CROP_H, out_w=CROP_W):
    """(n, 4) corner regions [x0, y0, x1, y1] that the crops of the proposals cover."""
    xp = B.xp_of(boxes)
    b = boxes.astype(np.float64) if xp is np else boxes.astype(xp.float64)
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    hr = (b[:, 3] - b[:, 1]) * out_h / inner
    wr = hr * out_w / out_h
    return xp.stack([cx - wr / 2, cy - hr / 2, cx + wr / 2, cy + hr / 2], 1)


def _block_mean(a):
    xp = B.xp_of(a)
    H, W = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    if a.dtype == np.uint8:
        s = (a[0:H:2, 0:W:2].astype(xp.uint16) + a[1:H:2, 0:W:2] + a[0:H:2, 1:W:2] + a[1:H:2, 1:W:2])
        return ((s + 2) // 4).astype(xp.uint8)
    return (a[0:H:2, 0:W:2] + a[1:H:2, 0:W:2] + a[0:H:2, 1:W:2] + a[1:H:2, 1:W:2]) / 4


class Levels:
    """Mip levels of one image (H, W[, C]) on the current backend; `unit` is the size of a level-0 pixel in
    frame pixels (1 for the frame, f for a map at 1/f resolution)."""

    def __init__(self, img, unit=1.0, n=N_LEVELS):
        a = B.asarray(img)
        if a.ndim == 2:
            a = a[..., None]
        self.unit, self.levels = float(unit), [a]
        while len(self.levels) < n and min(self.levels[-1].shape[:2]) >= 4:
            self.levels.append(_block_mean(self.levels[-1]))
        self.H, self.W = a.shape[0] * unit, a.shape[1] * unit      # frame extent covered

    @property
    def xp(self):
        return B.xp_of(self.levels[0])


def _axis(c, f, n):
    """Level-grid positions (g0, g1, weight) of continuous frame coordinates c on a level of pixel size f."""
    xp = B.xp_of(c)
    g = xp.clip(c / f - 0.5, 0, n - 1)
    g0 = xp.floor(g)
    return g0.astype(xp.int64), xp.minimum(g0 + 1, n - 1).astype(xp.int64), (g - g0).astype(xp.float32)


def sample(lv, regions, out_h=CROP_H, out_w=CROP_W, fill=FILL):
    """(n, out_h, out_w, C) float32: each region of `regions` (n, 4) resampled from the levels of lv."""
    xp = lv.xp
    R = xp.asarray(regions, dtype=xp.float64)
    n = R.shape[0]
    C = lv.levels[0].shape[2]
    out = xp.empty((n, out_h, out_w, C), dtype=xp.float32)
    if n == 0:
        return out
    hr = R[:, 3] - R[:, 1]
    shrink = xp.maximum(hr / (out_h * lv.unit), 1.0)
    lev = xp.clip(xp.floor(xp.log2(shrink)), 0, len(lv.levels) - 1).astype(xp.int64)
    lev_h = B.to_numpy(lev)
    ti, tj = (xp.arange(out_h) + 0.5) / out_h, (xp.arange(out_w) + 0.5) / out_w
    for k in np.unique(lev_h):
        idx = xp.asarray(np.nonzero(lev_h == k)[0])
        img = lv.levels[int(k)]
        f = lv.unit * 2 ** int(k)
        r = R[idx]
        ys = r[:, 1:2] + ti[None, :] * (r[:, 3:4] - r[:, 1:2])        # (m, out_h) frame coordinates
        xs = r[:, 0:1] + tj[None, :] * (r[:, 2:3] - r[:, 0:1])        # (m, out_w)
        y0, y1, wy = _axis(ys, f, img.shape[0])
        x0, x1, wx = _axis(xs, f, img.shape[1])
        Y0, Y1, X0, X1 = y0[:, :, None], y1[:, :, None], x0[:, None, :], x1[:, None, :]
        wy_, wx_ = wy[:, :, None, None], wx[:, None, :, None]
        top = img[Y0, X0].astype(xp.float32) * (1 - wx_) + img[Y0, X1].astype(xp.float32) * wx_
        bot = img[Y1, X0].astype(xp.float32) * (1 - wx_) + img[Y1, X1].astype(xp.float32) * wx_
        v = top * (1 - wy_) + bot * wy_
        outside = ((ys < 0) | (ys >= lv.H))[:, :, None] | ((xs < 0) | (xs >= lv.W))[:, None, :]
        out[idx] = xp.where(outside[..., None], xp.float32(fill), v)
    return out


def photometric(rgb, rng):
    """Brightness and contrast jitter and random grey, per crop, on (n, h, w, 3) values in 0-255."""
    xp = B.xp_of(rgb)
    n = rgb.shape[0]
    a = xp.asarray(rng.uniform(1 - JIT, 1 + JIT, n).astype(np.float32))[:, None, None, None]
    c = xp.asarray(rng.uniform(1 - JIT, 1 + JIT, n).astype(np.float32))[:, None, None, None]
    grey = xp.asarray(rng.random(n) < P_GREY)[:, None, None, None]
    x = rgb * a
    m = x.mean(axis=(1, 2, 3), keepdims=True)
    x = (x - m) * c + m
    x = xp.where(grey, x.mean(axis=3, keepdims=True), x)
    return xp.clip(x, 0, 255)


def make_crops(frame, boxes, extra=None, flip=None, rng=None):
    """Network input (n, 3 [+1], CROP_H, CROP_W) float32 for proposals `boxes` (n, 4) of one frame.
    frame, extra: Levels; flip: (n,) bool or None; rng: a NumPy Generator for photometric jitter, or None."""
    xp = frame.xp
    regions = crop_regions(xp.asarray(boxes))
    rgb = sample(frame, regions)
    if rng is not None:
        rgb = photometric(rgb, rng)
    x = ((rgb - xp.asarray(MEAN)) / xp.asarray(STD)).transpose(0, 3, 1, 2)
    if extra is not None:
        e = sample(extra, regions, fill=0.0).transpose(0, 3, 1, 2) - EXTRA_SHIFT
        x = xp.concatenate([x, e.astype(x.dtype)], axis=1)
    if flip is not None:
        fl = xp.asarray(flip)
        x = xp.where(fl[:, None, None, None], x[:, :, :, ::-1], x)
    return xp.ascontiguousarray(x.astype(xp.float32))

