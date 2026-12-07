"""course/engine/ragged.py (kernels/rconv.cu): ragged convolutions in float16, INT8 and FP8 against references.

CPU: the e4m3 codec (every code round trips; midpoints go to the even code; saturation at 448; -0 and NaN), the
weight matrices (float16 = infer.weight_matrix; INT8 per-channel scales within half a step; e4m3 within its relative
step), the INT8 reference against the float64 network it quantises.
GPU (HALISAHA_TEST_CUPY=1): float16 blocks give conv_nhwc's bits whatever the order of the list, on slots of other
sizes, and unlisted blocks are not written; INT8 equals ref_conv8 bit for bit for u8 / s8 inputs, u8 / s8 / float32
outputs and residuals of each format (a reference rounding half away from zero fails it on the ties it was built to
have); the device's e4m3 conversions equal the codec, and FP8 convolutions its reference to float32 summation.
"""
import os

import numpy as np
import pytest

from course import backend as B
from course.engine import ragged as R

GPU = os.environ.get("HALISAHA_TEST_CUPY") == "1" and B.cupy_available()
gpu_only = pytest.mark.skipif(not GPU, reason="set HALISAHA_TEST_CUPY=1 on a CUDA machine")


# ------------------------------------------------------------------------------------------------- CPU
def test_e4m3_codec():
    codes = np.arange(256, dtype=np.uint8)
    v = R.e4m3_decode(codes)
    fin = ~np.isnan(v)
    assert fin.sum() == 254 and np.nanmax(v) == 448.0 and v[1] == 2.0 ** -9
    assert np.array_equal(R.e4m3_encode(v[fin]), codes[fin])
    mids = (v[1:126].astype(np.float64) + v[2:127]) / 2
    want = np.where(np.arange(1, 126) % 2 == 0, np.arange(1, 126), np.arange(2, 127)).astype(np.uint8)
    assert np.array_equal(R.e4m3_encode(mids.astype(np.float32)), want)
    assert list(R.e4m3_encode(np.array([500.0, -1e9, 448.0, 1e-12, -0.0, np.nan], np.float32))) == \
        [0x7e, 0xfe, 0x7e, 0x00, 0x80, 0x7f]


def test_weight_matrices():
    from course.engine import infer as EI
    rng = np.random.default_rng(0)
    W = rng.standard_normal((16, 8, 3, 3))
    m16, K, Kp, _ = R.weight_bytes(W, 8, 0)
    ref, K2, Kp2 = EI.weight_matrix(W, 8)
    assert (K, Kp) == (K2, Kp2) and np.array_equal(m16, ref)
    q, K, Kp, s = R.weight_bytes(W, 8, 1)
    assert Kp % 64 == 0 and q.dtype == np.uint8
    back = q.view(np.int8)[:, :K].astype(np.float64) * s[:, None]
    flat = W.transpose(0, 2, 3, 1).reshape(16, K)
    assert np.abs(back - flat).max() <= s.max() / 2 + 1e-12
    f8, K, Kp, s = R.weight_bytes(W, 8, 3)
    back = R.e4m3_decode(f8[:, :K]).astype(np.float64) * s[:, None]
    big = np.abs(flat) > s[:, None] * 2.0 ** -6           # normal e4m3 range: relative step 1/8, error <= 1/16
    assert (np.abs(back - flat)[big] <= np.abs(flat)[big] / 16 + 1e-12).all()


class _Conv:
    """The fields RConv reads from course/engine/infer.Conv (no device needed)."""

    def __init__(self, W, b, stride, pad, act, cin):
        self.W64 = np.asarray(W, np.float64)
        self.b64 = None if b is None else np.asarray(b, np.float64)
        self.F, _, self.kh, self.kw = self.W64.shape
        self.cin, self.stride, self.pad, self.act = cin, stride, pad, act


def ref_float(x, W, b, stride, pad, act):
    H, Wd, _ = x.shape
    F, C, kh, kw = W.shape
    Ho, Wo = (H + 2 * pad - kh) // stride + 1, (Wd + 2 * pad - kw) // stride + 1
    xp = np.zeros((H + 2 * pad, Wd + 2 * pad, C))
    xp[pad:pad + H, pad:pad + Wd] = x[..., :C]
    y = np.zeros((Ho, Wo, F))
    for i in range(kh):
        for j in range(kw):
            y += xp[i:i + stride * (Ho - 1) + 1:stride, j:j + stride * (Wo - 1) + 1:stride] @ W[:, :, i, j].T
    if b is not None:
        y += b
    return np.maximum(y, 0) if act == 2 else y


def test_int8_reference_quantises_the_network():
    rng = np.random.default_rng(1)
    W = rng.standard_normal((8, 8, 3, 3)) * 0.2
    b = rng.standard_normal(8) * 0.1
    x = np.abs(rng.standard_normal((12, 16, 8)))
    s_in = x.max() / 255
    xq = np.clip(np.rint(x / s_in), 0, 255).astype(np.uint8)
    yf = ref_float(xq * s_in, W, b, 1, 1, 2)
    s_out = yf.max() / 255
    L = R.RConv(_Conv(W, b, 1, 1, 2, 8), 1, "u8", s_in, s_out)
    yq = R.ref_conv8(xq, L).astype(np.float64) * s_out
    # weights rounded to s_w / 2 per element over 72 products, then the output step s_out / 2
    bound = s_out / 2 + 72 * x.max() * L.s_w.max() / 2 + 1e-6
    assert np.abs(yq - yf).max() <= bound


# ------------------------------------------------------------------------------------------------- GPU
def blocks_of(sizes, keep=None, seed=0):
    """(list of block entries of every slot, shuffled) and, with keep < 1, a random part of them."""
    rng = np.random.default_rng(seed)
    e = []
    for s, (Ho, Wo) in enumerate(sizes):
        for by in range(-(-Ho // R.BH)):
            for bx in range(-(-Wo // R.BW)):
                if keep is None or rng.random() < keep:
                    e.append((s << 20) | (by << 10) | bx)
    e = np.array(e, np.uint32)
    rng.shuffle(e)
    return e


def run(layer, xs, ress=None, res_fmt="fp16", rs=0, keep=None, sentinel=0xAB, s_res=1.0):
    """Launch `layer` on slots of inputs xs [(H, W, cin) arrays of the input's element type]; -> outputs per slot as
    host arrays of the output's element type, and the block list used."""
    import cupy
    es_in = 2 if layer.kind == 0 else 1
    out_t = {"fp16": np.float16, "f32": np.float32, "u8": np.uint8, "s8": np.uint8, "e4m3": np.uint8}[layer.out]
    sizes = []
    for x in xs:
        H, W = x.shape[:2]
        sizes.append(((H + 2 * layer.pad - layer.kh) // layer.stride + 1,
                      (W + 2 * layer.pad - layer.kw) // layer.stride + 1))
    in_off, o = [], 0
    for x in xs:
        in_off.append(o)
        o += x.size
    src = cupy.asarray(np.concatenate([np.asarray(x).ravel() for x in xs]).view(np.uint8))
    out_off, o = [], 0
    for (Ho, Wo) in sizes:
        out_off.append(o)
        o += Ho * Wo * layer.F
    out = cupy.full(o * np.dtype(out_t).itemsize, sentinel, np.uint8)
    res_off = [0] * len(xs)
    res_dev = src
    if ress is not None:
        o = 0
        for i, r in enumerate(ress):
            res_off[i] = o
            o += r.size
        res_dev = cupy.asarray(np.concatenate([np.asarray(r).ravel() for r in ress]).view(np.uint8))
    slots = np.zeros((len(xs), R.RSLOT_N), np.int32)
    for s, x in enumerate(xs):
        slots[s, [R.RS_IN, R.RS_OUT, R.RS_RES, R.RS_W, R.RS_B, R.RS_H, R.RS_WD, R.RS_HO, R.RS_WO, R.RS_M]] = [
            in_off[s], out_off[s], res_off[s], 0, 0, x.shape[0], x.shape[1], sizes[s][0], sizes[s][1], 0]
        slots[s, R.RS_QOUT] = R.f32bits(layer.inv_out)
        slots[s, R.RS_QRES] = R.f32bits(s_res)
    lst = blocks_of(sizes, keep)
    cnt = cupy.asarray(np.array([len(lst)], np.int32))
    nxt = cupy.zeros(layer.ny(), np.int32)
    w = cupy.asarray(layer.wmat.view(np.uint8).ravel())
    layer.launch(src, res_dev, out, w, cupy.asarray(layer.b), cupy.asarray(layer.m), cupy.asarray(slots),
                 cupy.asarray(lst), cnt, nxt, 64, ress is not None, res_fmt, rs)
    host = cupy.asnumpy(out)
    res = []
    for s, (Ho, Wo) in enumerate(sizes):
        nb = np.dtype(out_t).itemsize
        a = host[out_off[s] * nb:(out_off[s] + Ho * Wo * layer.F) * nb].view(out_t).reshape(Ho, Wo, layer.F)
        res.append(a)
    return res, lst, sizes


CASES16 = [  # (k, stride, cin, F, act, res rs or None, out)
    (3, 2, 4, 8, 2, None, "fp16"), (3, 2, 8, 16, 2, None, "fp16"), (3, 1, 16, 16, 2, 0, "fp16"),
    (3, 1, 32, 32, 2, 0, "fp16"), (1, 1, 32, 8, 0, None, "fp16"), (1, 1, 16, 8, 0, 1, "fp16"),
    (3, 1, 8, 8, 2, None, "fp16"), (1, 1, 8, 26, 0, None, "f32"), (3, 1, 16, 64, 1, None, "fp16")]


@gpu_only
@pytest.mark.parametrize("case", CASES16)
def test_fp16_blocks_are_conv_nhwc(case):
    import cupy
    from course.engine import infer as EI
    k, s, cin, F, act, rs, out = case
    rng = np.random.default_rng(3)
    W = rng.standard_normal((F, cin, k, k)) * 0.3
    b = rng.standard_normal(F) * 0.1
    conv = EI.Conv(W, b, s, k // 2, {0: None, 1: "silu", 2: "relu"}[act], cin=cin)
    L = R.RConv.fp16(conv, out=out)
    xs = [rng.standard_normal((H, Wd, cin)).astype(np.float16) for (H, Wd) in ((24, 40), (16, 72))]
    ress = None
    if rs is not None:
        ress = []
        for x in xs:
            Ho, Wo = (x.shape[0] + 2 * (k // 2) - k) // s + 1, (x.shape[1] + 2 * (k // 2) - k) // s + 1
            ress.append(rng.standard_normal((Ho >> rs, Wo >> rs, F)).astype(np.float16))
    got, _, _ = run(L, xs, ress, "fp16", rs or 0)
    for i, x in enumerate(xs):
        kw = {}
        if ress is not None:
            kw = {"res": cupy.asarray(ress[i][None]), "rs": rs}
        want = conv(cupy.asarray(x[None]), out32=(out == "f32"), **kw)[0]
        dt = np.uint32 if out == "f32" else np.uint16
        assert np.array_equal(got[i].view(dt), cupy.asnumpy(want).view(dt)), (case, i)


@gpu_only
def test_unlisted_blocks_are_not_written():
    from course.engine import infer as EI
    rng = np.random.default_rng(4)
    conv = EI.Conv(rng.standard_normal((16, 8, 3, 3)), None, 1, 1, "relu", cin=8)
    L = R.RConv.fp16(conv)
    xs = [rng.standard_normal((40, 48, 8)).astype(np.float16)]
    full, _, _ = run(L, xs)
    part, lst, sizes = run(L, xs, keep=0.3, sentinel=0xAB)
    listed = np.zeros(sizes[0], bool)
    for e in lst:
        by, bx = (int(e) >> 10) & 1023, int(e) & 1023
        listed[by * 8:by * 8 + 8, bx * 8:bx * 8 + 8] = True
    a, f = part[0].view(np.uint16), full[0].view(np.uint16)
    assert np.array_equal(a[listed], f[listed])
    assert (a[~listed] == 0xABAB).all() and (~listed).any()


CASES8 = [  # (k, stride, cin, F, act, in signed, out, res (fmt, rs) or None)
    (3, 2, 4, 8, 2, True, "u8", None), (3, 2, 8, 8, 2, False, "u8", None), (3, 1, 16, 16, 2, False, "u8", ("u8", 0)),
    (3, 2, 16, 32, 2, False, "u8", None), (1, 1, 32, 8, 0, False, "s8", None), (1, 1, 16, 8, 0, False, "s8", ("s8", 1)),
    (3, 1, 8, 8, 2, True, "u8", None), (1, 1, 8, 26, 0, False, "f32", None), (3, 1, 32, 32, 2, False, "u8", ("u8", 0))]


def q_input(rng, shape, signed):
    if signed:
        return rng.integers(-127, 128, shape).astype(np.int8).view(np.uint8)
    return rng.integers(0, 256, shape).astype(np.uint8)


@gpu_only
@pytest.mark.parametrize("case", CASES8)
def test_int8_equals_reference(case):
    k, s, cin, F, act, sgn, out, res = case
    rng = np.random.default_rng(5)
    W = rng.standard_normal((F, cin, k, k))
    b = np.rint(rng.standard_normal(F) * 50)
    L = R.RConv(_Conv(W, b, s, k // 2, act, cin), 2 if sgn else 1, out, 1.0, 2.0)
    L.m = np.ones(F, np.float32)        # integer values before the output scale: v * 0.5 has ties
    xs = [q_input(rng, (20, 36, cin), sgn), q_input(rng, (12, 24, cin), sgn)]
    ress, fmt, rs = None, "u8", 0
    if res is not None:
        fmt, rs = res
        ress = []
        for x in xs:
            Ho, Wo = (x.shape[0] + 2 * (k // 2) - k) // s + 1, (x.shape[1] + 2 * (k // 2) - k) // s + 1
            ress.append(q_input(rng, (Ho >> rs, Wo >> rs, F), fmt == "s8"))
    got, _, _ = run(L, xs, ress, fmt, rs, s_res=1.0)
    for i, x in enumerate(xs):
        want = R.ref_conv8(x, L, None if ress is None else ress[i], fmt, 1.0, rs)
        assert np.array_equal(got[i].view(np.uint8) if out != "f32" else got[i].view(np.uint32),
                              want.view(np.uint8) if out != "f32" else want.view(np.uint32)), (case, i)
    if out in ("u8", "s8"):        # negative control: rounding half away from zero is not the kernel's
        x = xs[0]
        Lf = R.RConv(_Conv(W, b, s, k // 2, act, cin), L.kind, "f32", 1.0, 1.0)
        Lf.m = np.ones(F, np.float32)
        v = R.ref_conv8(x, Lf, None if ress is None else ress[0], fmt, 1.0, rs)
        q = np.floor(np.abs(v * 0.5) + 0.5) * np.sign(v)
        q = np.clip(q, -127, 127) if out == "s8" else np.clip(q, 0, 255)
        bad = (q.astype(np.int8).view(np.uint8) if out == "s8" else q.astype(np.uint8))
        assert not np.array_equal(got[0].view(np.uint8), bad), "ties: half away from zero must differ"


@gpu_only
def test_e4m3_device_conversions_equal_the_codec():
    import cupy
    rng = np.random.default_rng(6)
    codes = np.arange(256, dtype=np.uint8)
    v = R.e4m3_decode(codes)
    mids = ((v[1:126].astype(np.float64) + v[2:127]) / 2).astype(np.float32)
    x = np.concatenate([v[~np.isnan(v)], mids, -mids, rng.standard_normal(5000).astype(np.float32) * 30,
                        np.array([500, -600, 1e-12, -1e-12, 2.0 ** -10, 3 * 2.0 ** -11], np.float32)])
    x = x.astype(np.float32)
    out = cupy.zeros(x.size, np.uint8)
    R.kernel("eng::rc_to_e4m3")((64, 1, 1), (256, 1, 1), (cupy.asarray(x), out, np.int32(x.size)))
    assert np.array_equal(cupy.asnumpy(out), R.e4m3_encode(x))
    back = cupy.zeros(256, np.float32)
    R.kernel("eng::rc_from_e4m3")((1, 1, 1), (256, 1, 1), (cupy.asarray(codes), back, np.int32(256)))
    b = cupy.asnumpy(back)
    fin = ~np.isnan(v)
    assert np.array_equal(b[fin], v[fin])


@gpu_only
@pytest.mark.skipif(GPU and not R.fp8_supported(), reason="the e4m3 mma needs NVRTC >= 12.4")
@pytest.mark.parametrize("case", [(3, 2, 4, 8, 2, "e4m3"), (3, 1, 16, 16, 2, "e4m3"), (1, 1, 8, 26, 0, "f32"),
                                  (3, 1, 32, 32, 2, "f32")])
def test_fp8_equals_reference(case):
    k, s, cin, F, act, out = case
    rng = np.random.default_rng(7)
    W = rng.standard_normal((F, cin, k, k)) * 0.2
    b = rng.standard_normal(F) * 0.1
    L = R.RConv(_Conv(W, b, s, k // 2, act, cin), 3, out, 0.05, 0.02)
    xs = [R.e4m3_encode(rng.standard_normal((20, 36, cin)).astype(np.float32) * 20)]
    got, _, _ = run(L, xs)
    want = R.ref_conv_f8(xs[0], L)
    # The e4m3 tensor cores do not add their products in full float32 (efficiency_20261004, job t9_w12_04: errors
    # up to 0.5 of an output near zero and ~3e-4 of typical ones against float64 sums for K = 144-288): the bound is
    # relative to the map's largest value, and a code may move where a sum lies near a rounding boundary
    if out == "f32":
        err = np.abs(got[0] - want).max() / np.abs(want).max()
        assert err < 2e-2, err
    else:
        g, w = got[0].astype(np.int32), want.astype(np.int32)
        gv, wv = R.e4m3_decode(got[0]).astype(np.float64), R.e4m3_decode(want).astype(np.float64)
        diff = g != w
        assert diff.mean() < 0.05 and np.abs(gv - wv).max() <= 0.15 * np.abs(wv).max(), (diff.mean(),
                                                                                         np.abs(g - w).max())


# ------------------------------------------------------------------------------------------------- 2:4 sparse
def sparse_weight(rng, F, C, k):
    W = rng.standard_normal((F, C, k, k))
    Cp = -(-C // 4) * 4
    Wp = np.zeros((F, Cp, k, k))
    Wp[:, :C] = W
    g = np.abs(Wp).reshape(F, Cp // 4, 4, k, k)
    order = np.argsort(-g, axis=2, kind="stable")
    keep = np.zeros(g.shape, bool)
    np.put_along_axis(keep, order[:, :, :2], True, axis=2)
    return (Wp * keep.reshape(Wp.shape))[:, :C]


def test_sparse_pack_refuses_dense_and_keeps_values():
    rng = np.random.default_rng(8)
    with pytest.raises(ValueError):
        R.sparse_pack(rng.standard_normal((8, 8, 3, 3)), 8)
    W = sparse_weight(rng, 16, 8, 3)
    packed, nrb, ks, K, Kp = R.sparse_pack(W, 8)
    assert nrb == 1 and ks == Kp // 32 and packed.size == nrb * ks * 32 * 20
    a = packed[:nrb * ks * 32 * 16].view(np.uint32).reshape(nrb, ks, 32, 4)
    vals = np.sort(np.abs(a.view(np.float16).astype(np.float64)).ravel())
    want = np.sort(np.abs(W[W != 0]).astype(np.float16).astype(np.float64))
    assert np.array_equal(vals[-len(want):], want)      # every kept weight once, the rest zeros


@gpu_only
@pytest.mark.parametrize("case", [(3, 1, 8, 8, 2, None, "fp16"), (3, 2, 4, 8, 2, None, "fp16"),
                                  (3, 1, 16, 16, 2, 0, "fp16"), (3, 2, 16, 32, 2, None, "fp16"),
                                  (1, 1, 8, 26, 0, None, "f32"), (1, 1, 16, 8, 0, 1, "fp16")])
def test_sparse_equals_the_dense_float64_reference(case):
    import cupy
    k, s, cin, F, act, rs, out = case
    rng = np.random.default_rng(9)
    W = sparse_weight(rng, F, cin, k) * 0.3
    b = rng.standard_normal(F) * 0.1
    L = R.RConvSparse(_Conv(W, b, s, k // 2, act, cin), out=out)
    xs = [rng.standard_normal((H, Wd, cin)).astype(np.float16) for (H, Wd) in ((24, 40), (16, 72))]
    ress = None
    if rs is not None:
        ress = []
        for x in xs:
            Ho, Wo = (x.shape[0] + 2 * (k // 2) - k) // s + 1, (x.shape[1] + 2 * (k // 2) - k) // s + 1
            ress.append(rng.standard_normal((Ho >> rs, Wo >> rs, F)).astype(np.float16))
    got, _, _ = run(L, xs, ress, "fp16", rs or 0)
    for i, x in enumerate(xs):
        want = ref_float(x.astype(np.float64), W, b, s, k // 2, 0)
        if ress is not None:
            want = want + np.repeat(np.repeat(ress[i].astype(np.float64), 1 << rs, 0), 1 << rs, 1)[:want.shape[0],
                                                                                                 :want.shape[1]]
        if act == 2:
            want = np.maximum(want, 0)
        g = got[i].astype(np.float64)
        tol = 2e-3 * np.abs(want).max() + (1e-3 if out == "fp16" else 1e-5) * np.abs(want)
        assert (np.abs(g - want) <= tol + 1e-3).all(), (case, i, float(np.abs(g - want).max()))


# ------------------------------------------------------------------------------------------------- direct
@gpu_only
@pytest.mark.parametrize("case", [(3, 2, 4, 8, 2, None, "fp16"), (3, 2, 8, 8, 2, None, "fp16"),
                                  (3, 1, 16, 16, 2, 0, "fp16"), (1, 1, 32, 8, 0, None, "fp16"),
                                  (1, 1, 16, 8, 0, 1, "fp16"), (3, 1, 8, 8, 2, None, "fp16"),
                                  (1, 1, 8, 26, 0, None, "f32"), (3, 2, 8, 32, 2, None, "fp16")])
def test_direct_equals_its_reference_and_the_line(case):
    import cupy
    from course.engine import infer as EI
    k, s, cin, F, act, rs, out = case
    rng = np.random.default_rng(10)
    W = rng.standard_normal((F, cin, k, k)) * 0.3
    b = rng.standard_normal(F) * 0.1
    conv = EI.Conv(W, b, s, k // 2, {0: None, 2: "relu"}[act], cin=cin)
    L = R.RConvDirect(conv, out=out)
    xs = [rng.standard_normal((H, Wd, cin)).astype(np.float16) for (H, Wd) in ((24, 40), (16, 72))]
    ress = None
    if rs is not None:
        ress = []
        for x in xs:
            Ho, Wo = (x.shape[0] + 2 * (k // 2) - k) // s + 1, (x.shape[1] + 2 * (k // 2) - k) // s + 1
            ress.append(rng.standard_normal((Ho >> rs, Wo >> rs, F)).astype(np.float16))
    got, _, _ = run(L, xs, ress, "fp16", rs or 0)
    for i, x in enumerate(xs):
        v = R.ref_direct(x, L, None if ress is None else ress[i], rs or 0)
        want = v if out == "f32" else v.astype(np.float16)
        dt = np.uint32 if out == "f32" else np.uint16
        assert np.array_equal(got[i].view(dt), want.view(dt)), (case, i)
        kw = {"res": cupy.asarray(ress[i][None]), "rs": rs} if ress is not None else {}
        line = cupy.asnumpy(conv(cupy.asarray(x[None]), out32=(out == "f32"), **kw)[0]).astype(np.float64)
        assert np.abs(got[i].astype(np.float64) - line).max() <= 2e-3 * max(np.abs(line).max(), 1.0), case


@gpu_only
@pytest.mark.parametrize("case", [(3, 2, 4, 8, 2, True, "u8", None), (3, 2, 8, 8, 2, False, "u8", None),
                                  (3, 1, 16, 16, 2, False, "u8", ("u8", 0)), (1, 1, 32, 8, 0, False, "s8", None),
                                  (1, 1, 16, 8, 0, False, "s8", ("s8", 1)), (3, 1, 8, 8, 2, True, "u8", None),
                                  (1, 1, 8, 26, 0, False, "f32", None), (3, 1, 32, 32, 2, False, "u8", ("u8", 0))])
def test_int8_direct_equals_reference(case):
    k, s, cin, F, act, sgn, out, res = case
    rng = np.random.default_rng(11)
    W = rng.standard_normal((F, cin, k, k))
    b = np.rint(rng.standard_normal(F) * 50)
    L = R.RConvDirect8(_Conv(W, b, s, k // 2, act, cin), 1.0, 2.0, sgn, out)
    L.m = np.ones(F, np.float32)
    xs = [q_input(rng, (20, 36, cin), sgn), q_input(rng, (12, 24, cin), sgn)]
    ress, fmt, rs = None, "u8", 0
    if res is not None:
        fmt, rs = res
        ress = []
        for x in xs:
            Ho, Wo = (x.shape[0] + 2 * (k // 2) - k) // s + 1, (x.shape[1] + 2 * (k // 2) - k) // s + 1
            ress.append(q_input(rng, (Ho >> rs, Wo >> rs, F), fmt == "s8"))
    got, _, _ = run(L, xs, ress, fmt, rs, s_res=1.0)
    for i, x in enumerate(xs):
        L.q.m = L.m
        want = R.ref_conv8(x, L.q, None if ress is None else ress[i], fmt, 1.0, rs)
        dt = np.uint32 if out == "f32" else np.uint8
        assert np.array_equal(got[i].view(dt), want.view(dt)), (case, i)
