"""The pitch-line data (.npz from data_tools/export_pitchlines.py) and train/pitchlines/train.py's
augmentation, ported to NumPy/CuPy (the same code runs on either; on the GPU during training).

Every OpenCV call of train.py's augment() / colour_cast() / erase_centre() is written out here:
  cv2.resize INTER_LINEAR (half-pixel centres, edge clamp) and INTER_NEAREST (floor(x * scale));
  cv2.getRotationMatrix2D + warpAffine (inverse map; INTER_LINEAR with BORDER_REFLECT and OpenCV's 1/32 px
  coordinate grid for the image, INTER_NEAREST with the IGNORE border for the labels);
  cv2.cvtColor BGR<->HSV and BGR->GRAY on float images (OpenCV's float formulas, H in degrees);
  cv2.GaussianBlur with ksize (0, 0) (OpenCV's kernel size from sigma for float images, BORDER_REFLECT_101);
  cv2.imencode/imdecode JPEG at quality q: baseline JPEG's lossy steps, i.e. uint8, JFIF YCbCr, 4:2:0 chroma
  (2x2 means), 8x8 DCT quantised with the IJG tables scaled by q, and back with triangular ("fancy") chroma
  upsampling -- not libjpeg's integer DCT and rounding, so values can differ by a grey level or so;
  cv2.dilate with a 9x9 box;
  cv2.inpaint(..., 5, INPAINT_TELEA) -- simplified: the hole is filled from its edge inwards, each pixel the
  mean of the known pixels within the radius weighted by 1/d^2 (Telea's distance term; his direction and
  level-set terms are left out).
The random draws follow train.py's order; one seeded generator runs through the whole training instead of
train.py's per-sample generators seeded with the clock.
"""
import json
import math

import numpy as np

from course import backend as B

MAGENTA_BGR = ((1.0, 1.5), (0.35, 0.7), (1.2, 1.8))  # train.py's gains for his magenta halls
FLT_EPS = 1.1920929e-07


def load(path):
    """The exported data: dict of NumPy arrays plus 'meta' (dict)."""
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


# ------------------------------------------------------------------------------ colour (OpenCV float formulas)
def bgr2hsv(x):
    """(..., 3) BGR in [0, 1] -> H in [0, 360), S, V (cv2.COLOR_BGR2HSV on float32)."""
    xp = B.xp_of(x)
    b, g, r = x[..., 0], x[..., 1], x[..., 2]
    v = xp.maximum(xp.maximum(b, g), r)
    vmin = xp.minimum(xp.minimum(b, g), r)
    diff = v - vmin
    s = diff / (xp.abs(v) + FLT_EPS)
    k = 60.0 / (diff + FLT_EPS)
    h = xp.where(v == r, (g - b) * k, xp.where(v == g, (b - r) * k + 120.0, (r - g) * k + 240.0))
    h = xp.where(h < 0, h + 360.0, h)
    return xp.stack([h, s, v], axis=-1).astype(x.dtype)


_SECTORS = np.array([[1, 3, 0], [1, 0, 2], [3, 0, 1], [0, 2, 1], [0, 1, 3], [2, 1, 0]])


def hsv2bgr(hsv):
    """cv2.COLOR_HSV2BGR on float32 (H in degrees)."""
    xp = B.xp_of(hsv)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    h6 = xp.mod(h * (6.0 / 360.0), 6.0)
    sec = xp.clip(xp.floor(h6), 0, 5).astype(np.int64)
    f = h6 - sec
    tab = xp.stack([v, v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))], axis=0)
    sd = xp.asarray(_SECTORS)[sec]  # (..., 3): which tab entry is b, g, r
    out = xp.take_along_axis(tab, xp.moveaxis(sd, -1, 0), axis=0)
    return xp.moveaxis(out, 0, -1).astype(hsv.dtype)


def bgr2gray(x):
    return 0.114 * x[..., 0] + 0.587 * x[..., 1] + 0.299 * x[..., 2]


# ------------------------------------------------------------------------------ geometry
def _lin_axis(n_out, n_in):
    """cv2 INTER_LINEAR source indices and weights along one axis (NumPy, CPU)."""
    u = (np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5
    i0 = np.floor(u).astype(np.int64)
    f = u - i0
    f[i0 < 0], i0[i0 < 0] = 0.0, 0
    over = i0 >= n_in - 1
    f[over], i0[over] = 0.0, n_in - 1
    return i0, np.minimum(i0 + 1, n_in - 1), f


def resize_linear(img, out_w, out_h):
    """cv2.resize(img, (out_w, out_h), INTER_LINEAR) for enlarging; img (h, w, C) float."""
    xp = B.xp_of(img)
    h, w = img.shape[:2]
    y0, y1, fy = (xp.asarray(a) for a in _lin_axis(out_h, h))
    x0, x1, fx = (xp.asarray(a) for a in _lin_axis(out_w, w))
    fx = fx.astype(img.dtype)[None, :, None]
    fy = fy.astype(img.dtype)[:, None, None]
    top = img[y0][:, x0] * (1 - fx) + img[y0][:, x1] * fx
    bot = img[y1][:, x0] * (1 - fx) + img[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def resize_nearest(lab, out_w, out_h):
    """cv2.resize(lab, (out_w, out_h), INTER_NEAREST): source index floor(x * in / out)."""
    xp = B.xp_of(lab)
    h, w = lab.shape[:2]
    ys = np.minimum(np.floor(np.arange(out_h) * (h / out_h)).astype(np.int64), h - 1)
    xs = np.minimum(np.floor(np.arange(out_w) * (w / out_w)).astype(np.int64), w - 1)
    return lab[xp.asarray(ys)][:, xp.asarray(xs)]


def rotation_matrix(cx, cy, angle_deg, scale=1.0):
    """cv2.getRotationMatrix2D."""
    a = math.radians(angle_deg)
    al, be = math.cos(a) * scale, math.sin(a) * scale
    return np.array([[al, be, (1 - al) * cx - be * cy], [-be, al, be * cx + (1 - al) * cy]])


def _inverse_affine(M):
    A = np.vstack([M, [0, 0, 1]])
    return np.linalg.inv(A)[:2]


def _source_coords(M, W, H, cx):
    """The inverse map's source coordinates of every output pixel, float64, on cx (NumPy, or CuPy: the same
    IEEE operations in the same order, so the same values)."""
    Mi = _inverse_affine(M)
    yy, xx = cx.mgrid[0:H, 0:W].astype(np.float64)
    sx = Mi[0, 0] * xx + Mi[0, 1] * yy + Mi[0, 2]
    sy = Mi[1, 0] * xx + Mi[1, 1] * yy + Mi[1, 2]
    return sx, sy


def _reflect(i, n):
    """BORDER_REFLECT: ... c b a | a b c ... x y z | z y x ..."""
    cx = B.xp_of(i)
    i = cx.where(i < 0, -i - 1, i)
    return cx.where(i >= n, 2 * n - i - 1, i)


def warp_linear_reflect(img, M, W, H, on_device=False):
    """cv2.warpAffine(img, M, (W, H), INTER_LINEAR, BORDER_REFLECT); coordinates on OpenCV's 1/32 px grid.
    on_device: the coordinates computed next to a CuPy image instead of on the CPU and copied over (the
    engine's trainer: ~15 ms of CPU less per rotated frame; tests/test_engine.py checks the two are equal)."""
    xp = B.xp_of(img)
    cx = xp if on_device else np
    h, w = img.shape[:2]
    sx, sy = _source_coords(M, W, H, cx)
    sx, sy = cx.round(sx * 32) / 32, cx.round(sy * 32) / 32
    x0, y0 = cx.floor(sx).astype(np.int64), cx.floor(sy).astype(np.int64)
    fx, fy = xp.asarray((sx - x0)[..., None], dtype=img.dtype), xp.asarray((sy - y0)[..., None], dtype=img.dtype)
    X0, X1 = xp.asarray(_reflect(x0, w)), xp.asarray(_reflect(x0 + 1, w))
    Y0, Y1 = xp.asarray(_reflect(y0, h)), xp.asarray(_reflect(y0 + 1, h))
    return ((img[Y0, X0] * (1 - fx) + img[Y0, X1] * fx) * (1 - fy) +
            (img[Y1, X0] * (1 - fx) + img[Y1, X1] * fx) * fy)


def warp_nearest_const(lab, M, W, H, fill, on_device=False):
    """cv2.warpAffine(lab, M, (W, H), INTER_NEAREST, borderValue=fill); on_device as warp_linear_reflect."""
    xp = B.xp_of(lab)
    cx = xp if on_device else np
    h, w = lab.shape[:2]
    sx, sy = _source_coords(M, W, H, cx)
    xi, yi = cx.floor(sx + 0.5).astype(np.int64), cx.floor(sy + 0.5).astype(np.int64)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    out = lab[xp.asarray(cx.clip(yi, 0, h - 1)), xp.asarray(cx.clip(xi, 0, w - 1))]
    return xp.where(xp.asarray(inside), out, fill).astype(lab.dtype)


def gaussian_kernel(sigma):
    """cv2.getGaussianKernel for GaussianBlur(ksize=(0, 0)) on float images: ksize = round(8 sigma + 1) | 1."""
    k = int(round(sigma * 4 * 2 + 1)) | 1
    t = np.arange(k) - (k - 1) / 2
    g = np.exp(-t * t / (2 * sigma * sigma))
    return g / g.sum()


def gaussian_blur(x, sigma):
    """cv2.GaussianBlur(x, (0, 0), sigma), BORDER_REFLECT_101, separable; x (H, W, C)."""
    xp = B.xp_of(x)
    g = gaussian_kernel(sigma)
    r = len(g) // 2
    p = xp.pad(x, ((r, r), (r, r), (0, 0)), mode="reflect")
    H, W = x.shape[:2]
    t = sum(float(g[i]) * p[:, i:i + W] for i in range(len(g)))
    return sum(float(g[i]) * t[i:i + H] for i in range(len(g))).astype(x.dtype)


# ------------------------------------------------------------------------------ JPEG (quality q)
_QL = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float).reshape(8, 8)
_QC = np.full((8, 8), 99.0)
_QC[:4, :4] = [[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]]


def quant_table(base, q):
    """IJG jpeg_quality_scaling + jpeg_add_quant_table (baseline: 1..255)."""
    scale = 5000 // q if q < 50 else 200 - 2 * q
    return np.clip((base * scale + 50) // 100, 1, 255)


def _dct8():
    D = np.zeros((8, 8))
    for k in range(8):
        for n in range(8):
            D[k, n] = math.sqrt((1 if k == 0 else 2) / 8) * math.cos((2 * n + 1) * k * math.pi / 16)
    return D


def _code_plane(p, Q, xp):
    """One plane (H, W multiples of 8, samples 0..255) through 8x8 DCT, quantisation and back."""
    H, W = p.shape
    D = xp.asarray(_dct8(), dtype=p.dtype)
    Qx = xp.asarray(Q, dtype=p.dtype)
    blk = p.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3) - 128
    coef = xp.rint(xp.matmul(xp.matmul(D, blk), D.T) / Qx) * Qx
    rec = xp.matmul(xp.matmul(D.T, coef), D) + 128
    return xp.clip(xp.rint(rec.transpose(0, 2, 1, 3).reshape(H, W)), 0, 255)


def jpeg_roundtrip(x, q):
    """cv2.imdecode(cv2.imencode('.jpg', (x * 255).astype(uint8), quality q)) / 255 for a BGR image in [0, 1]."""
    xp = B.xp_of(x)
    H, W = x.shape[:2]
    u = xp.floor(xp.clip(x, 0, 1) * 255).astype(np.float32)
    ph, pw = (-H) % 16, (-W) % 16
    if ph or pw:
        u = xp.pad(u, ((0, ph), (0, pw), (0, 0)), mode="edge")
    b, g, r = u[..., 0], u[..., 1], u[..., 2]
    Y = xp.rint(0.299 * r + 0.587 * g + 0.114 * b)
    Cb = xp.rint(-0.168736 * r - 0.331264 * g + 0.5 * b + 128)
    Cr = xp.rint(0.5 * r - 0.418688 * g - 0.081312 * b + 128)
    Hp, Wp = Y.shape

    def sub(c):
        return xp.rint(c.reshape(Hp // 2, 2, Wp // 2, 2).mean(axis=(1, 3)))

    Y = _code_plane(Y, quant_table(_QL, q), xp)
    Cb = resize_linear(_code_plane(sub(Cb), quant_table(_QC, q), xp)[..., None], Wp, Hp)[..., 0] - 128
    Cr = resize_linear(_code_plane(sub(Cr), quant_table(_QC, q), xp)[..., None], Wp, Hp)[..., 0] - 128
    out = xp.stack([Y + 1.772 * Cb, Y - 0.344136 * Cb - 0.714136 * Cr, Y + 1.402 * Cr], axis=-1)
    return (xp.clip(xp.rint(out), 0, 255)[:H, :W] / 255.0).astype(np.float32)


# ------------------------------------------------------------------------------ halfway line painted out
def dilate_box(m, k):
    """cv2.dilate(m, ones((k, k))) for a boolean mask (NumPy)."""
    r = k // 2
    p = np.pad(m, r)
    H, W = m.shape
    rows = np.zeros((H + 2 * r, W), bool)
    for dx in range(k):
        rows |= p[:, dx:dx + W]
    out = np.zeros((H, W), bool)
    for dy in range(k):
        out |= rows[dy:dy + H]
    return out


def inpaint(img, mask, radius=5):
    """Fill mask's pixels from the hole's edge inwards: each pass fills the hole pixels touching a known
    pixel with the 1/d^2-weighted mean of the known pixels within `radius` (NumPy, img (H, W, C) float)."""
    out = img.astype(np.float64).copy()
    known = ~mask
    H, W = mask.shape
    offs = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
            if 0 < dy * dy + dx * dx <= radius * radius]
    while not known.all():
        kp = np.pad(known, 1)
        touch = np.zeros_like(known)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    touch |= kp[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        front = ~known & touch
        if not front.any():
            break
        ys, xs = np.nonzero(front)
        acc, wsum = np.zeros((len(ys), out.shape[2])), np.zeros(len(ys))
        for dy, dx in offs:
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            ok[ok] &= known[yy[ok], xx[ok]]
            wgt = 1.0 / (dy * dy + dx * dx)
            acc[ok] += wgt * out[yy[ok], xx[ok]]
            wsum[ok] += wgt
        out[ys, xs] = acc / wsum[:, None]
        known[ys, xs] = True
    return np.clip(np.rint(out), 0, 255).astype(img.dtype)


def erase_centre(img, lab, centre_id, grow=9):
    """train.py erase_centre: the halfway line's pixels (grown by a grow x grow box) painted over from the
    turf around them and taught as background; nothing to do with fewer than 50 line pixels (NumPy)."""
    m = lab == centre_id
    if m.sum() < 50:
        return img, lab
    img = inpaint(img, dilate_box(m, grow), 5)
    lab = lab.copy()
    lab[m] = 0
    return img, lab


# ------------------------------------------------------------------------------ train.py's augment()
def colour_cast(x, rng):
    """--aug v2: a magenta hall, a blue and dimmer night light, or another colour temperature (gains on BGR),
    and sometimes a wider turf hue."""
    xp = B.xp_of(x)
    k = rng.random()
    if k < 0.15:
        g = np.array([rng.uniform(*r) for r in MAGENTA_BGR], np.float32)
    elif k < 0.25:
        g = np.array([rng.uniform(1.1, 1.5), rng.uniform(0.8, 1.0), rng.uniform(0.55, 0.85)], np.float32) * rng.uniform(0.45, 0.85)
    elif k < 0.55:
        g = rng.uniform(0.8, 1.2, 3).astype(np.float32)
    else:
        g = None
    if g is not None:
        x = xp.clip(x * xp.asarray(g, dtype=np.float32), 0, 1)
    if rng.random() < 0.2:
        hsv = bgr2hsv(x.astype(np.float32))
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-30, 30)) % 360
        x = hsv2bgr(hsv)
    return x.astype(np.float32)


def normal_field(nrs, shape, scale, xp):
    """N(0, scale^2) noise from the backend's RandomState."""
    if xp is np:
        return (nrs.standard_normal(shape) * scale).astype(np.float32)
    return nrs.standard_normal(shape, dtype=np.float32) * np.float32(scale)


def augment(img, lab, rng, colour="v1", nrs=None, ignore=255, device_coords=False):
    """train.py augment(): img (H, W, 3) BGR float 0..255, lab (H, W) ints, rng a NumPy Generator, nrs the
    backend's RandomState for the noise field. Returns (x BGR float32 in [0, 1], lab).
    device_coords: the rotation's coordinates computed on the image's device (warp_linear_reflect)."""
    xp = B.xp_of(img)
    H, W = lab.shape
    if rng.random() < 0.8:  # zoom in a little, anywhere
        s = rng.uniform(0.8, 1.0)
        cw, ch = int(W * s), int(H * s)
        x0, y0 = rng.integers(0, W - cw + 1), rng.integers(0, H - ch + 1)
        img = xp.clip(xp.rint(resize_linear(img[y0:y0 + ch, x0:x0 + cw], W, H)), 0, 255)
        lab = resize_nearest(lab[y0:y0 + ch, x0:x0 + cw], W, H)
    if rng.random() < 0.5:  # NEAR / FAR do not change in a mirror image
        img, lab = img[:, ::-1], lab[:, ::-1]
    if rng.random() < 0.4:
        M = rotation_matrix(W / 2, H / 2, rng.uniform(-3, 3))
        img = xp.clip(xp.rint(warp_linear_reflect(img, M, W, H, device_coords)), 0, 255)
        lab = warp_nearest_const(lab, M, W, H, ignore, device_coords)
    x = (img / 255.0).astype(np.float32)
    if colour == "v2":
        x = colour_cast(x, rng)
    if rng.random() < 0.8:
        hsv = bgr2hsv(x)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 360
        hsv[..., 1] *= rng.uniform(0.7, 1.3)
        hsv = xp.clip(hsv, 0, xp.asarray([360.0, 1.0, 1.0], dtype=np.float32))
        x = hsv2bgr(hsv.astype(np.float32))
    c, bright, gam = rng.uniform(0.75, 1.25), rng.uniform(-0.2, 0.2), rng.uniform(0.7, 1.4)
    x = xp.clip((x - 0.5) * c + 0.5 + bright, 0, 1) ** gam
    if rng.random() < 0.15:  # infrared night frame
        x = xp.repeat(bgr2gray(x.astype(np.float32))[..., None], 3, axis=2)
    if rng.random() < 0.1:  # glare
        cy, cx, r = rng.uniform(0, H * 0.5), rng.uniform(0, W), rng.uniform(40, 220)
        amp = rng.uniform(0.3, 0.8)
        yy, xx = xp.arange(H, dtype=np.float32)[:, None], xp.arange(W, dtype=np.float32)[None, :]
        x = xp.clip(x + amp * xp.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))[..., None], 0, 1)
    if rng.random() < 0.1:
        x = gaussian_blur(x.astype(np.float32), rng.uniform(0.6, 1.6))
    sd = rng.uniform(0, 0.03)
    noise = normal_field(nrs, x.shape, sd, xp) if nrs is not None else xp.asarray(rng.normal(0, sd, x.shape), dtype=np.float32)
    x = xp.clip(x + noise, 0, 1)
    if rng.random() < 0.1:
        x = jpeg_roundtrip(x.astype(np.float32), int(rng.integers(30, 80)))
    return x.astype(np.float32), lab


class TrainStream:
    """Batches as train.py's DataLoader makes them: each sample a random training frame (with replacement),
    its halfway line painted out with probability erase_p, then augment(); RGB (N, 3, H, W) in [0, 1] and
    labels (N, H, W) on the current backend."""

    def __init__(self, d, batch, seed=0, aug="v1", erase_p=0.0, device_coords=False):
        xp = B.xp
        self.idx = np.flatnonzero(d["part"] == "train")
        self.meta = d["meta"]
        self.ignore = int(self.meta["ignore"])
        self.centre = list(self.meta["classes"]).index("center")
        self.img = {int(i): B.asarray(d["img"][i].astype(np.float32)) for i in self.idx}
        self.lab = {int(i): B.asarray(d["lab"][i].astype(np.int32)) for i in self.idx}
        self._np = {int(i): (d["img"][i], d["lab"][i]) for i in self.idx}
        self.erased = {}
        self.batch, self.aug, self.erase_p, self.device_coords = batch, aug, erase_p, device_coords
        self.rng = np.random.default_rng(seed)
        self.nrs = xp.random.RandomState(seed + 1)

    def _erased(self, i):
        if i not in self.erased:
            img, lab = self._np[i]
            e_img, e_lab = erase_centre(img, lab, self.centre)
            self.erased[i] = (B.asarray(e_img.astype(np.float32)), B.asarray(e_lab.astype(np.int32)))
        return self.erased[i]

    def next(self):
        xp = B.xp
        xs, ys = [], []
        for _ in range(self.batch):
            i = int(self.idx[self.rng.integers(len(self.idx))])
            img, lab = self.img[i], self.lab[i]
            if self.erase_p and self.rng.random() < self.erase_p:
                img, lab = self._erased(i)
            x, y = augment(img, lab, self.rng, colour=self.aug, nrs=self.nrs, ignore=self.ignore,
                           device_coords=self.device_coords)
            xs.append(x[..., ::-1].transpose(2, 0, 1))
            ys.append(y)
        return xp.ascontiguousarray(xp.stack(xs)), xp.stack(ys).astype(np.int32)


def select_set(d):
    """train.py's select frames: RGB (N, 3, H, W) float32 in [0, 1] (NumPy) and labels (N, H, W)."""
    sel = np.flatnonzero((d["part"] == "select") & (d["source"] == "label"))
    x = d["img"][sel][..., ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2)), d["lab"][sel].astype(np.int32), [str(s) for s in d["ids"][sel]]
