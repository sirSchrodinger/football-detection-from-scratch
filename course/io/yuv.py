"""Video Y'CbCr -> RGB with the stream's own matrix, range and chroma siting,
in integer fixed point (identical results on NumPy and CuPy).

This is the conversion after media/video.py hands over decoded planes; the
decoder (ffmpeg as the oracle backend, or ours) never converts colour.

Matrices (ITU-R): bt601 (Kr 0.299, Kb 0.114; ffmpeg's bt470bg, smpte170m),
bt709 (0.2126, 0.0722), bt2020 (0.2627, 0.0593; bt2020nc). Range: "limited"
(8-bit Y' 16..235, C 16..240; ffmpeg's "tv"/"mpeg") or "full" (0..255;
"pc"/"jpeg"). Untagged streams are BT.601 limited, as swscale assumes.

Chroma upsampling (4:2:0, 4:2:2): linear interpolation at the stream's
siting by default, edges replicated; "nearest" replicates samples instead,
which is what cv2.VideoCapture gets from swscale (OpenCV 5.0, which does
follow the stream's matrix and range). Measured on four match clips (1080p and
720p, untagged BT.601 and tagged full-range BT.709): with "nearest" every
compared pixel is within 3 levels of cv2's; "linear" differs by 0.71-1.20
levels on average (p99 2-4) and by up to 28-70 levels at the sharpest chroma
edges, where cv2's colour is blocky.
"swscale" is cv2.VideoCapture's conversion itself, bit for bit: swscale's
unscaled yuv420p/yuv422p -> bgr24 converter (libswscale yuv2rgb, the kernel
cv2 runs), chroma replicated and every term the high half of a 16-bit product
(yuv_to_rgb_swscale below). Measured: 0 differing values against cv2 5.0.0
(libswscale 9.5) on match clips in BT.601 limited (720p, 1080p), BT.709 full and
BT.601 full range.
"left" (MPEG-2/H.264 default, ffmpeg chroma_location
left): chroma co-sited with even luma columns, vertically halfway between two
luma rows, so output rows take 3/4 and 1/4 of the nearer and farther chroma
row and odd columns the mean of two chroma columns. "center" (JPEG/MPEG-1):
3/4-1/4 in both directions. "topleft": co-sited both ways. The interpolated
chroma is kept unnormalised (scaled by 4, 8 or 16) and folded into the
matrix constants (20 fractional bits), so pixel values are rounded once, at
the end (half up), then clamped to [0, 255]; against the exact real-valued
formula a result is one level off only where that value lies within the
constants' error (about 0.002 levels) of a rounding boundary.
"""
import numpy as np

from course import backend as B

MATRICES = {"bt601": (0.299, 0.114), "bt709": (0.2126, 0.0722), "bt2020": (0.2627, 0.0593)}
ALIASES = {"bt470bg": "bt601", "smpte170m": "bt601", "bt601": "bt601", "bt709": "bt709",
           "bt2020nc": "bt2020", "bt2020c": "bt2020", "bt2020": "bt2020"}
RANGES = {"tv": "limited", "mpeg": "limited", "limited": "limited",
          "pc": "full", "jpeg": "full", "full": "full"}


def canonical(matrix, range_):
    """ffprobe's color_space / color_range strings (or None, "unknown") ->
    (matrix, range) names of this module; untagged -> BT.601 limited."""
    m = ALIASES.get(str(matrix).lower(), "bt601")
    r = RANGES.get(str(range_).lower(), "limited")
    return m, r


SHIFT = 20          # fractional bits of the constants; every sum stays below 2**31


def _coefficients(matrix, range_, scale):
    """Fixed-point (SHIFT fractional bits) constants of R, G, B as functions of
    (Y - y0) and of chroma interpolated at `scale` times its value minus the
    `scale` x 128 offset."""
    kr, kb = MATRICES[matrix]
    kg = 1.0 - kr - kb
    if range_ == "limited":
        ys, cs, y0 = 255.0 / 219.0, 255.0 / 224.0, 16
    else:
        ys, cs, y0 = 1.0, 1.0, 0
    one = float(1 << SHIFT)
    cr_r = 2.0 * (1.0 - kr) * cs
    cb_b = 2.0 * (1.0 - kb) * cs
    cb_g = -2.0 * kb * (1.0 - kb) / kg * cs
    cr_g = -2.0 * kr * (1.0 - kr) / kg * cs
    return (int(round(ys * one)), int(round(cr_r * one / scale)), int(round(cb_g * one / scale)),
            int(round(cr_g * one / scale)), int(round(cb_b * one / scale)), y0)


def _up_axis(c, axis, phase, xp):
    """Interpolate along `axis` by 2 at the given siting; returns (values, scale).
    phase "cosited": even outputs 2*c[j], odd outputs c[j] + c[j+1] (scale 2);
    "center": 3*c[j] + c[j-1] and 3*c[j] + c[j+1] (scale 4)."""
    n = c.shape[axis]
    idx = xp.arange(n)
    prev = xp.take(c, xp.maximum(idx - 1, 0), axis=axis)
    nxt = xp.take(c, xp.minimum(idx + 1, n - 1), axis=axis)
    if phase == "cosited":
        even, odd, scale = 2 * c, c + nxt, 2
    else:
        even, odd, scale = 3 * c + prev, 3 * c + nxt, 4
    out = xp.stack([even, odd], axis=axis + 1)
    shape = list(c.shape)
    shape[axis] = 2 * n
    return out.reshape(shape), scale


def upsample_chroma(c, fh, fv, chroma="left", xp=None, upsample="linear"):
    """(rows, cols) chroma plane -> (int32 plane at fv*rows x fh*cols, scale).
    upsample "nearest" replicates each sample fv x fh times (what cv2's
    VideoCapture gets from swscale's unscaled yuv420p -> bgr24 path)."""
    xp = xp or B.xp_of(c)
    c = c.astype(xp.int32)
    if upsample == "nearest":
        return xp.repeat(xp.repeat(c, fv, axis=0), fh, axis=1), 1
    if upsample != "linear":
        raise ValueError(f"upsample must be 'linear' or 'nearest', got {upsample!r}")
    scale = 1
    if fv == 2:
        c, s = _up_axis(c, 0, "cosited" if chroma == "topleft" else "center", xp)
        scale *= s
    elif fv != 1:
        raise ValueError(f"vertical chroma factor {fv}")
    if fh == 2:
        c, s = _up_axis(c, 1, "center" if chroma == "center" else "cosited", xp)
        scale *= s
    elif fh != 1:
        raise ValueError(f"horizontal chroma factor {fh}")
    return c, scale


def yuv_to_rgb(y, u, v, matrix="bt601", range="limited", chroma="left", upsample="linear"):
    """Planes (Y full size, U and V at 4:4:4, 4:2:2 or 4:2:0) -> (H, W, 3)
    uint8 RGB. matrix/range as ffprobe names them or canonical; chroma is the
    siting; upsample "linear" (default), "nearest" (within 3 levels of cv2) or
    "swscale" (cv2.VideoCapture's own arithmetic, bit-exact; siting ignored)."""
    if upsample == "swscale":
        return yuv_to_rgb_swscale(y, u, v, matrix, range)
    xp = B.xp_of(y, u, v)
    matrix, range_ = canonical(matrix, range)
    H, W = y.shape
    fh = 2 if u.shape[1] * 2 >= W and u.shape[1] < W else 1
    fv = 2 if u.shape[0] * 2 >= H and u.shape[0] < H else 1
    cb, scale = upsample_chroma(u, fh, fv, chroma, xp, upsample)
    cr, _ = upsample_chroma(v, fh, fv, chroma, xp, upsample)
    cb = cb[:H, :W] - 128 * scale
    cr = cr[:H, :W] - 128 * scale
    ky, crr, cbg, crg, cbb, y0 = _coefficients(matrix, range_, scale)
    yy = (y.astype(xp.int32) - y0) * ky + (1 << (SHIFT - 1))
    out = xp.empty((H, W, 3), xp.uint8)
    out[..., 0] = xp.clip((yy + crr * cr) >> SHIFT, 0, 255)
    out[..., 1] = xp.clip((yy + cbg * cb + crg * cr) >> SHIFT, 0, 255)
    out[..., 2] = xp.clip((yy + cbb * cb) >> SHIFT, 0, 255)
    return out


# ------------------------------------------------------------------ swscale's converter (what cv2.VideoCapture runs)
# FFmpeg's ff_yuv2rgb_coeffs (libswscale/yuv2rgb.c): crv, cbu, -cgu, -cgv in 16.16 fixed point, the limited-range
# chroma scale 255/224 included. bt2020 is left out: no stream of the project carries it, so it is not measured.
SWS_COEFFS = {"bt601": (104597, 132201, 25675, 53279), "bt709": (117489, 138438, 13975, 34925)}


def _cdiv(a, b):
    """C integer division (truncated towards zero) of Python ints."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def _round_int16(f):
    """roundToInt16 of libswscale: (f + 2^15) >> 16, clipped to int16."""
    r = (int(f) + (1 << 15)) >> 16
    return max(-0x7FFF, min(0x7FFF, r))


def swscale_coefficients(matrix, range_):
    """The 16-bit constants ff_yuv2rgb_c_init_tables gives the x86 kernel (brightness 0, contrast and saturation
    1.0, as cv2 leaves them): y_coeff, y_offset and the chroma coefficients vr, ub, ug, vg (13 fractional bits)."""
    matrix, range_ = canonical(matrix, range_)
    if matrix not in SWS_COEFFS:
        raise ValueError(f"swscale conversion of {matrix} is not measured")
    crv, cbu, cgu, cgv = SWS_COEFFS[matrix]
    cgu, cgv = -cgu, -cgv
    cy, oy = 1 << 16, 0
    if range_ == "limited":
        cy = (cy * 255) // 219
        oy = 16 << 16
    else:                                     # int64 C division: truncated towards zero
        crv, cbu, cgu, cgv = (_cdiv(c * 224, 255) for c in (crv, cbu, cgu, cgv))
    return {"yc": _round_int16(cy << 13), "yoff": _round_int16(oy << 3), "vr": _round_int16(crv << 13),
            "ub": _round_int16(cbu << 13), "ug": _round_int16(cgu << 13), "vg": _round_int16(cgv << 13)}


def yuv_to_rgb_swscale(y, u, v, matrix="bt601", range="limited"):
    """(H, W, 3) uint8 RGB as cv2.VideoCapture returns it (reversed to RGB): swscale's unscaled yuv420p / yuv422p
    -> bgr24 path. Chroma is replicated (each sample over its 2x2 or 2x1 block), and with c = swscale_coefficients:
        ty = ((8 Y - y_offset) * y_coeff) >> 16
        B = clip(ty + (((8 U - 1024) * ub) >> 16)),  R = clip(ty + (((8 V - 1024) * vr) >> 16)),
        G = clip(ty + (((8 U - 1024) * ug) >> 16) + (((8 V - 1024) * vg) >> 16)),
    each >> 16 the high half of a 16-bit product (pmulhw), clip to [0, 255] (packuswb). 4:4:4 does not take this
    path in swscale and is refused."""
    xp = B.xp_of(y, u, v)
    H, W = y.shape
    fh = 2 if u.shape[1] * 2 >= W and u.shape[1] < W else 1
    fv = 2 if u.shape[0] * 2 >= H and u.shape[0] < H else 1
    if fh != 2:
        raise ValueError("swscale's yuv2rgb path takes 4:2:0 and 4:2:2 only")
    c = swscale_coefficients(matrix, range)
    Y = y.astype(xp.int32)
    U = xp.repeat(xp.repeat(u.astype(xp.int32), fv, axis=0), fh, axis=1)[:H, :W] * 8 - 1024
    V = xp.repeat(xp.repeat(v.astype(xp.int32), fv, axis=0), fh, axis=1)[:H, :W] * 8 - 1024
    ty = ((Y * 8 - c["yoff"]) * c["yc"]) >> 16
    out = xp.empty((H, W, 3), xp.uint8)
    out[..., 0] = xp.clip(ty + ((V * c["vr"]) >> 16), 0, 255)
    out[..., 1] = xp.clip(ty + ((U * c["ug"]) >> 16) + ((V * c["vg"]) >> 16), 0, 255)
    out[..., 2] = xp.clip(ty + ((U * c["ub"]) >> 16), 0, 255)
    return out
