"""Image resampling with NumPy only (course/ may not use an image library).

resize(img, out_w, out_h): when shrinking by 2x or more, block averages over f x f pixels first
(f = the integer part of the factor, the "area" behaviour that avoids aliasing), then bilinear
interpolation with pixel centres at half-integers (as OpenCV's INTER_LINEAR). The bilinear step
maps output pixel centres back to the ORIGINAL image's coordinates and only then into the
block-averaged grid, so the geometry is exact even when the size is not a multiple of f.
"""
import numpy as np


def _axis(n_out, n_in, f, n_grid):
    """Source positions on the (block-averaged) grid for n_out output pixels over n_in input pixels."""
    u = (np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5     # original pixel coordinates
    g = (u + 0.5) / f - 0.5                                 # block-averaged grid coordinates
    g = np.clip(g, 0, n_grid - 1)
    g0 = np.floor(g).astype(np.int64)
    g1 = np.minimum(g0 + 1, n_grid - 1)
    return g0, g1, (g - g0).astype(np.float32)


def resize(img, out_w, out_h):
    """(H, W, C) or (H, W) array -> float32 (out_h, out_w[, C])."""
    x = np.asarray(img, np.float32)
    squeeze = x.ndim == 2
    if squeeze:
        x = x[..., None]
    H, W = x.shape[:2]
    f = max(1, int(min(H / out_h, W / out_w)))
    if f >= 2:
        Hc, Wc = (H // f) * f, (W // f) * f
        g = x[:Hc, :Wc].reshape(Hc // f, f, Wc // f, f, -1).mean(axis=(1, 3))
    else:
        g = x
    y0, y1, wy = _axis(out_h, H, f, g.shape[0])
    x0, x1, wx = _axis(out_w, W, f, g.shape[1])
    top = g[y0][:, x0] * (1 - wx)[None, :, None] + g[y0][:, x1] * wx[None, :, None]
    bot = g[y1][:, x0] * (1 - wx)[None, :, None] + g[y1][:, x1] * wx[None, :, None]
    out = top * (1 - wy)[:, None, None] + bot * wy[:, None, None]
    return out[..., 0] if squeeze else out


def crop_resize(img, x0, y0, w, h, out_w, out_h, fill=114.0):
    """The region [x0, x0 + w) x [y0, y0 + h) of img (outside the image: `fill`), resized to
    out_w x out_h. x0, y0, w, h may be fractional; they are rounded to whole source pixels, and the
    exact scale used is returned: (resized, (x0r, y0r, sx, sy)) with output = (input - x0r) * s."""
    H, W = img.shape[:2]
    x0r, y0r = int(round(x0)), int(round(y0))
    wr, hr = max(1, int(round(w))), max(1, int(round(h)))
    region = np.full((hr, wr) + img.shape[2:], fill, np.float32)
    sx0, sy0 = max(0, x0r), max(0, y0r)
    sx1, sy1 = min(W, x0r + wr), min(H, y0r + hr)
    if sx1 > sx0 and sy1 > sy0:
        region[sy0 - y0r:sy1 - y0r, sx0 - x0r:sx1 - x0r] = img[sy0:sy1, sx0:sx1]
    return resize(region, out_w, out_h), (x0r, y0r, out_w / wr, out_h / hr)
