"""course/engine/pool.py and course/engine/upsample.py on the GPU: the padded max-pool (kernels/pool.cu) and the fused
nearest upsampling + addition (kernels/upsample.cu) against their references in course/nn (float32), against central
differences through their float64 instantiation, the float16 path against float64, and a broken variant of each
that the gradient check must reject. The padded reference itself is checked against a loop and against central
differences on the CPU (no GPU needed for those).

GPU tests run only with CuPy, a GPU and HALISAHA_TEST_CUPY=1."""
import os

import numpy as np
import pytest

from course import backend as B
from course import engine
from course import nn
from course.gradcheck import all_ok, check_module
from course.nn.module import Module, Parameter

GPU = os.environ.get("HALISAHA_TEST_CUPY") == "1" and B.cupy_available()
gpu = pytest.mark.skipif(not GPU, reason="set HALISAHA_TEST_CUPY=1 on a CUDA machine")
F16_REL = 8e-3


def distinct(*shape, seed=0, xp=None):
    """Values with pairwise gaps >= 0.01, so the argmax is stable under +-eps."""
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    a = (rng.permutation(n).astype(np.float64) * 0.01 - 0.005 * n).reshape(shape)
    return B.asarray(a) if xp is None else xp.asarray(a)


def rel(a, b):
    a, b = B.to_numpy(a).astype(np.float64), B.to_numpy(b).astype(np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def assert_ok(rows):
    assert all_ok(rows), "\n".join(str(r) for r in rows)


def loop_maxpool(x, k, s, p):
    """PyTorch's rule written out: windows clipped to the image, the first maximum in scan order."""
    N, C, H, W = x.shape
    Ho, Wo = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    y = np.zeros((N, C, Ho, Wo))
    for i in range(Ho):
        for j in range(Wo):
            y0, x0 = i * s - p, j * s - p
            y[:, :, i, j] = x[:, :, max(y0, 0):min(y0 + k, H), max(x0, 0):min(x0 + k, W)].max(axis=(2, 3))
    return y


# ------------------------------------------------------------------------------ the padded reference (CPU)
@pytest.mark.parametrize("k,s,p,shape", [(3, 2, 1, (2, 3, 8, 9)), (3, 1, 1, (1, 2, 5, 6)), (5, 2, 2, (1, 2, 9, 7))])
def test_padded_reference_matches_loop(k, s, p, shape):
    old = B.name()
    B.use("numpy")
    try:
        x = np.random.default_rng(3).standard_normal(shape)
        np.testing.assert_array_equal(nn.MaxPool2d(k, s, p).forward(x), loop_maxpool(x, k, s, p))
        assert_ok(check_module(nn.MaxPool2d(k, s, p), distinct(*shape)))
    finally:
        B.use(old)


# ------------------------------------------------------------------------------ the kernels (GPU)
@pytest.fixture
def on_gpu():
    old = B.name()
    B.use("cupy")
    engine.enable(False)
    yield
    engine.enable(False)
    B.use(old)


POOLS = [(3, 2, 1, (2, 3, 16, 12)), (3, 2, 1, (1, 2, 7, 9)), (3, 1, 1, (2, 2, 6, 5)), (2, 2, 0, (1, 3, 8, 6)),
         (5, 3, 2, (1, 2, 11, 10))]


@gpu
@pytest.mark.parametrize("k,s,p,shape", POOLS)
def test_maxpool_kernel_float32_and_float16(on_gpu, k, s, p, shape):
    """Forward: the same values as the reference, exactly (a max only copies). Backward: the same routing; sums of
    up to four overlapping windows in another order, so float32 roundoff. Float16 against float64."""
    x = distinct(*shape, seed=1).astype(np.float32)
    ref = nn.MaxPool2d(k, s, p)
    yr = ref.forward(x)
    d = B.asarray(np.random.default_rng(2).standard_normal(yr.shape).astype(np.float32))
    dxr = ref.backward(d)
    engine.enable()
    m = nn.MaxPool2d(k, s, p)
    ye = m.forward(x)
    dxe = m.backward(d)
    assert (B.to_numpy(ye) == B.to_numpy(yr)).all()
    assert rel(dxe, dxr) < 1e-6, rel(dxe, dxr)
    h = nn.MaxPool2d(k, s, p)
    y16 = h.forward(x.astype(np.float16))
    dx16 = h.backward(d.astype(np.float16))
    assert y16.dtype == np.float16 and dx16.dtype == np.float16
    assert rel(y16, yr) < F16_REL and rel(dx16, dxr) < F16_REL


@gpu
def test_maxpool_kernel_ties_like_pytorch(on_gpu):
    """All-equal windows (ReLU zeros): the gradient goes to the first position inside the image, as PyTorch's."""
    engine.enable()
    x = B.xp.zeros((1, 1, 4, 4), dtype=np.float32)
    m = nn.MaxPool2d(3, 2, 1)
    y = m.forward(x)
    dx = B.to_numpy(m.backward(B.xp.ones(y.shape, dtype=np.float32)))
    want = np.zeros((4, 4))
    want[0, 0] = 1   # window (0, 0) spans rows/cols -1..1: first inside position (0, 0)
    want[0, 1] += 1  # window (0, 1) spans cols 1..3
    want[1, 0] += 1
    want[1, 1] += 1
    np.testing.assert_array_equal(dx[0, 0], want)


@gpu
@pytest.mark.parametrize("k,s,p,shape", [(3, 2, 1, (2, 2, 7, 6)), (3, 1, 1, (1, 2, 5, 5))])
def test_maxpool_kernel_float64_gradcheck(on_gpu, k, s, p, shape):
    engine.enable()
    assert_ok(check_module(nn.MaxPool2d(k, s, p), distinct(*shape, seed=4)))


class PoolShiftedArg(nn.MaxPool2d):
    """Backward with the window origin taken without the padding (the gradient lands one pixel off)."""

    def backward(self, dout):
        from course.engine import pool as EP
        arg, xs = self._cache
        return EP.backward(dout, arg, xs, self.k, self.stride, 0)


@gpu
def test_maxpool_negative_control(on_gpu):
    engine.enable()
    assert not all_ok(check_module(PoolShiftedArg(3, 2, 1), distinct(2, 2, 7, 6, seed=4)))


@gpu
def test_peaks_matches_reference(on_gpu):
    from course.engine import pool as EP
    x = B.asarray(np.random.default_rng(5).standard_normal((2, 1, 9, 11)).astype(np.float32))
    ref = nn.MaxPool2d(3, 1, 1).forward(x) == x
    assert (B.to_numpy(EP.peaks(x)) == B.to_numpy(ref)).all()


class UpAdd(Module):
    """y = a + up_f(x) with the skip a as a parameter (so the check covers both inputs); on the engine the fused
    kernel, else course/nn Upsample + an addition."""

    def __init__(self, a, f=2, broken=False):
        self.a = Parameter(a)
        self.f, self.broken = f, broken
        self.up = nn.Upsample(f)

    def forward(self, x):
        self._eng = engine.active(x)
        if self._eng:
            from course.engine import upsample as EU
            return EU.forward(x, self.f, self.a.data)
        return self.up.forward(x) + self.a.data

    def backward(self, dout):
        self.a.grad += dout
        if self._eng:
            from course.engine import upsample as EU
            if self.broken:  # only the top-left copy of each pixel counted
                return B.xp.ascontiguousarray(dout[:, :, ::self.f, ::self.f])
            return EU.backward(dout, self.f)
        return self.up.backward(dout)


@gpu
@pytest.mark.parametrize("f", [2, 4])
def test_up_add_kernel(on_gpu, f):
    x = B.asarray(np.random.default_rng(6).standard_normal((2, 3, 4, 5)).astype(np.float32))
    a = B.asarray(np.random.default_rng(7).standard_normal((2, 3, 4 * f, 5 * f)).astype(np.float32))
    d = B.asarray(np.random.default_rng(8).standard_normal(a.shape).astype(np.float32))
    ref = UpAdd(a.copy(), f)
    yr, dxr = ref.forward(x), ref.backward(d)
    engine.enable()
    m = UpAdd(a.copy(), f)
    ye, dxe = m.forward(x), m.backward(d)
    assert rel(ye, yr) < 1e-7 and rel(dxe, dxr) < 1e-6 and rel(m.a.grad, ref.a.grad) == 0.0
    from course.engine import upsample as EU
    up = EU.forward(x, f)  # without the addition
    assert (B.to_numpy(up) == B.to_numpy(nn.Upsample(f).forward(x))).all()
    y16 = EU.forward(x.astype(np.float16), f, a.astype(np.float16))
    ds16 = EU.backward(d.astype(np.float16), f)
    assert y16.dtype == np.float16 and rel(y16, yr) < F16_REL and rel(ds16, dxr) < F16_REL


@gpu
def test_up_add_float64_gradcheck_and_negative_control(on_gpu):
    engine.enable()
    rng = np.random.default_rng(9)
    x = B.asarray(rng.standard_normal((2, 2, 3, 4)))
    a = rng.standard_normal((2, 2, 6, 8))
    assert_ok(check_module(UpAdd(B.asarray(a)), x))
    assert not all_ok(check_module(UpAdd(B.asarray(a), broken=True), x))
