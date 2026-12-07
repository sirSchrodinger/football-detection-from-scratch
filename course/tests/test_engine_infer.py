"""course/engine/infer.py (kernels/infer.cu): the inference kernels against NumPy references.

Exactness by construction: with inputs and weights small integers (sparse weights), every product and partial sum
is an integer below 2^11, exact in float16 and float32 whatever the order of the tensor cores' accumulation, so the
convolution, the heads and their epilogues must equal the float64 reference bit for bit; an index error anywhere
(a tap, a channel, a padding row, a residual pixel, a head's slice) shows as an exact mismatch. Random float inputs
then check the float16 rounding against float64 (relative 8e-3, test_engine.py's float16 tolerance). Each check
has a broken variant that must fail it.
Runs only with CuPy, a GPU and HALISAHA_TEST_CUPY=1."""
import os

import numpy as np
import pytest

from course import backend as B

GPU = os.environ.get("HALISAHA_TEST_CUPY") == "1" and B.cupy_available()
pytestmark = pytest.mark.skipif(not GPU, reason="set HALISAHA_TEST_CUPY=1 on a CUDA machine")


def ref_conv(x, W, b, stride, pad, act=None, res=None, rs=0):
    """float64 NHWC reference: x (N, H, W, Cin), W (F, C, kh, kw) with C <= Cin (the rest of x's channels unused)."""
    N, H, Wd, _ = x.shape
    F, C, kh, kw = W.shape
    Ho, Wo = (H + 2 * pad - kh) // stride + 1, (Wd + 2 * pad - kw) // stride + 1
    xp = np.zeros((N, H + 2 * pad, Wd + 2 * pad, C))
    xp[:, pad:pad + H, pad:pad + Wd] = x[..., :C]
    y = np.zeros((N, Ho, Wo, F))
    for i in range(kh):
        for j in range(kw):
            win = xp[:, i:i + stride * (Ho - 1) + 1:stride, j:j + stride * (Wo - 1) + 1:stride, :]
            y += win @ W[:, :, i, j].T
    if b is not None:
        y += b
    if res is not None:
        y += np.repeat(np.repeat(res, 1 << rs, 1), 1 << rs, 2)[:, :Ho, :Wo]
    if act == "relu":
        y = np.maximum(y, 0)
    return y


CASES = [  # kh, stride, pad, C (real), cin (in memory), F, H, W, residual shift or None, act
    (7, 2, 3, 3, 4, 64, 37, 50, None, "relu"),
    (3, 1, 1, 64, 64, 64, 23, 29, 0, "relu"),
    (3, 2, 1, 64, 64, 128, 22, 31, None, "relu"),
    (3, 1, 1, 128, 128, 128, 13, 17, 0, "relu"),
    (1, 2, 0, 64, 64, 128, 22, 30, None, None),
    (1, 1, 0, 256, 256, 128, 12, 16, 1, None),
    (3, 1, 1, 32, 32, 96, 9, 70, None, None),
    (3, 1, 1, 512, 512, 256, 5, 7, 0, "relu"),
]


def _int_case(rng, kh, C, cin, F, H, W, N=2):
    x = rng.integers(-1, 2, (N, H, W, cin)).astype(np.float64)
    x[..., C:] = 0
    Wt = rng.integers(-1, 2, (F, C, kh, kh)) * (rng.random((F, C, kh, kh)) < 0.15)
    b = rng.integers(-3, 4, F).astype(np.float64)
    return x, Wt.astype(np.float64), b


def _run(conv, x, res=None, rs=0, out32=False):
    import cupy
    xd = cupy.asarray(x.astype(np.float16))
    rd = cupy.asarray(res.astype(np.float16)) if res is not None else None
    return B.to_numpy(conv(xd, rd, rs, out32)).astype(np.float64)


@pytest.mark.parametrize("case", CASES)
def test_conv_integers_exact(case):
    """Every tile configuration the layer admits, both output types."""
    from course.engine import infer as EI
    kh, s, p, C, cin, F, H, W, rs, act = case
    rng = np.random.default_rng(kh * 1000 + F)
    x, Wt, b = _int_case(rng, kh, C, cin, F, H, W)
    conv = EI.Conv(Wt, b, s, p, act, cin=cin)
    Ho, Wo = conv.out_hw(H, W)
    res = None
    if rs is not None:
        res = rng.integers(-2, 3, (2, Ho >> rs, Wo >> rs, F)).astype(np.float64)
    ref = ref_conv(x, Wt, b, s, p, act, res, rs or 0)
    assert np.abs(ref).max() < 2048
    for cfg in conv.candidates():
        conv.cfg = cfg
        for out32 in (False, True):
            got = _run(conv, x, res, rs or 0, out32)
            assert np.array_equal(got, ref), (case, cfg, out32, np.argwhere(got != ref)[:5])


def test_conv_configs_same_bits():
    """On random float inputs every tile configuration gives the same bits (the same order of the products),
    which is what lets infer.tune choose by speed alone."""
    from course.engine import infer as EI
    rng = np.random.default_rng(13)
    for kh, s, p, C, F in ((3, 1, 1, 64, 64), (3, 2, 1, 128, 128), (1, 1, 0, 256, 128), (3, 1, 1, 128, 256)):
        x = rng.normal(size=(2, 33, 47, C))
        conv = EI.Conv(rng.normal(size=(F, C, kh, kh)) / np.sqrt(C * kh * kh), rng.normal(size=F), s, p, "relu")
        outs = {}
        for cfg in conv.candidates():
            conv.cfg = cfg
            outs[cfg] = _run(conv, x)
        first = next(iter(outs.values()))
        assert len(outs) > 1 and all(np.array_equal(o, first) for o in outs.values()), (kh, C, F, list(outs))


def test_conv_negative_control():
    """The same convolution launched with the input's channel count halved (a wrong tap stride) must not pass."""
    import cupy
    from course.engine import infer as EI
    rng = np.random.default_rng(5)
    x, Wt, b = _int_case(rng, 3, 64, 64, 64, 11, 13)
    conv = EI.Conv(Wt, b, 1, 1, "relu", cin=64)
    ref = ref_conv(x, Wt, b, 1, 1, "relu")
    good = _run(conv, x)
    assert np.array_equal(good, ref)
    xd = cupy.asarray(x.astype(np.float16))
    y = cupy.empty((2, 11, 13, 64), np.float16)
    k = EI.kernel(EI.conv_name(3, 3, conv.cfg, 8, False))
    args = (xd, conv.wk, conv.bias, xd, y) + EI.i32(2, 11, 13, 5, 64, 11, 13, 1, 1, conv.K, conv.Kp, 1, 0, 0, 2)
    k((-(-2 * 11 * 13 // 128), 1, 1), (256, 1, 1), args, shared_mem=EI.smem_bytes(conv.cfg))
    assert not np.array_equal(B.to_numpy(y).astype(np.float64), ref)


def test_conv_float16_tolerance():
    from course.engine import infer as EI
    rng = np.random.default_rng(11)
    for kh, s, p, C, F in ((3, 1, 1, 64, 128), (3, 2, 1, 128, 256), (7, 2, 3, 3, 64)):
        cin = 4 if C == 3 else C
        x = rng.normal(size=(2, 30, 41, cin))
        x[..., C:] = 0
        Wt = rng.normal(size=(F, C, kh, kh)) / np.sqrt(C * kh * kh)
        b = rng.normal(size=F)
        conv = EI.Conv(Wt, b, s, p, None, cin=cin)
        x16 = x.astype(np.float16).astype(np.float64)
        W16 = Wt.astype(np.float16).astype(np.float64)
        ref = ref_conv(x16, W16, b.astype(np.float32), s, p)
        got = _run(conv, x)
        err = np.abs(got - ref).max() / np.abs(ref).max()
        assert err < 8e-3, (kh, s, C, F, err)


def ref_heads(z, W1, b1, W2, b2, sizes):
    """float64 reference of infer.Heads, with the hidden map rounded to float16 as the kernel stores it."""
    hid = ref_conv(z, W1, b1, 1, 1, "relu").astype(np.float16).astype(np.float64)
    out = hid @ W2[:, :, 0, 0].T + b2
    return out


def _heads_case(rng, cin=128, sizes=(1, 2, 2, 6, 2)):
    W1 = rng.integers(-1, 2, (640, cin, 3, 3)) * (rng.random((640, cin, 3, 3)) < 0.05)
    b1 = rng.integers(-2, 3, 640).astype(np.float64)
    W2 = np.zeros((sum(sizes), 640, 1, 1))
    o = np.cumsum([0] + list(sizes))
    for h in range(5):
        W2[o[h]:o[h + 1], h * 128:(h + 1) * 128] = rng.integers(-1, 2, (sizes[h], 128, 1, 1))
    b2 = rng.integers(-2, 3, sum(sizes)).astype(np.float64)
    return W1.astype(np.float64), b1, W2, b2


def test_heads_integers_exact():
    import cupy
    from course.engine import infer as EI
    rng = np.random.default_rng(3)
    W1, b1, W2, b2 = _heads_case(rng)
    sizes = [1, 2, 2, 6, 2]
    heads = EI.Heads(W1, b1, W2, b2, sizes)
    z = rng.integers(-1, 2, (2, 19, 37, 128)).astype(np.float64)
    ref = ref_heads(z, W1, b1, W2, b2, sizes)
    for cfg in heads.candidates():
        heads.cfg = cfg
        got = B.to_numpy(heads(cupy.asarray(z.astype(np.float16)))).astype(np.float64)
        assert np.array_equal(got, ref), (cfg, np.argwhere(got != ref)[:5])
    # broken variant: the heads' 1 x 1 weights shifted by one head must not pass
    W2b = np.roll(W2, 128, axis=1)
    bad = EI.Heads(W1, b1, W2b, b2, sizes)
    assert not np.array_equal(B.to_numpy(bad(cupy.asarray(z.astype(np.float16)))).astype(np.float64), ref)


def test_maxpool_exact():
    import cupy
    from course.engine import infer as EI
    rng = np.random.default_rng(2)
    for H, W in ((17, 22), (32, 40)):
        x = rng.normal(size=(2, H, W, 64)).astype(np.float16)
        got = B.to_numpy(EI.maxpool3s2(cupy.asarray(x)))
        Ho, Wo = (H - 1) // 2 + 1, (W - 1) // 2 + 1
        xp = np.full((2, H + 2, W + 2, 64), -np.inf, np.float32)
        xp[:, 1:H + 1, 1:W + 1] = x
        ref = np.full((2, Ho, Wo, 64), -np.inf, np.float32)
        for i in range(3):
            for j in range(3):
                ref = np.maximum(ref, xp[:, i:i + 2 * (Ho - 1) + 1:2, j:j + 2 * (Wo - 1) + 1:2])
        assert np.array_equal(got.astype(np.float32), ref)


@pytest.mark.parametrize("matrix,range_", [("bt601", "limited"), ("bt601", "full"), ("bt709", "limited"),
                                           ("bt709", "full")])
def test_colour_bit_exact(matrix, range_):
    """yuv_norm_nhwc4 = yuv_to_rgb_swscale -> (v / 255 - mean) / std in float32 -> float16 -> zero padding."""
    import cupy
    from course.engine import infer as EI
    from course.io.yuv import yuv_to_rgb_swscale
    rng = np.random.default_rng(7)
    Bn, H, W, Hp, Wp = 3, 46, 62, 64, 64
    pic = W * H + 2 * (W // 2) * (H // 2)
    planes = rng.integers(0, 256, (Bn, pic), dtype=np.uint8)
    planes[1, : W * H] = np.arange(W * H) % 256           # every luma value
    coef = np.stack([EI.swscale_table(matrix, range_)] * Bn)
    got = B.to_numpy(EI.colour(cupy.asarray(planes), cupy.asarray(coef), cupy.asarray(EI.mean_std()), Bn, H, W,
                               Hp, Wp, pic))
    mean, std = np.array(EI.MEAN, np.float32), np.array(EI.STD, np.float32)
    for b in range(Bn):
        y = planes[b, : W * H].reshape(H, W)
        u = planes[b, W * H: W * H + (W // 2) * (H // 2)].reshape(H // 2, W // 2)
        v = planes[b, W * H + (W // 2) * (H // 2):].reshape(H // 2, W // 2)
        rgb = yuv_to_rgb_swscale(y, u, v, matrix, range_)
        ref = np.zeros((Hp, Wp, 4), np.float16)
        ref[:H, :W, :3] = ((rgb.astype(np.float32) / 255.0 - mean) / std).astype(np.float16)
        assert np.array_equal(got[b].view(np.uint16), ref.view(np.uint16)), (matrix, range_, b)
    # broken variant: another stream's constants must not pass
    other = EI.swscale_table("bt709" if matrix == "bt601" else "bt601", range_)
    bad = B.to_numpy(EI.colour(cupy.asarray(planes), cupy.asarray(np.stack([other] * Bn)),
                               cupy.asarray(EI.mean_std()), Bn, H, W, Hp, Wp, pic))
    assert not np.array_equal(bad.view(np.uint16), got.view(np.uint16))
