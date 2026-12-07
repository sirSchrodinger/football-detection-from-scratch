"""The engine convolution's index arithmetic on the CPU: the A matrix its kernels build tile by tile (emulated in
NumPy, course/engine/conv.emulate_a) times its weight matrices must give the reference convolution's output and
input gradient (course/nn Conv2d, float64), for strides 1 and 2, kernels 1 and 3, odd sizes; and the A of the
direct mode must give the reference weight gradient. A transposed mode fed the unflipped weight must not."""
import numpy as np
import pytest

from course import backend as B
from course import nn
from course.engine.conv import emulate_a, out_size, weight_matrix


@pytest.fixture(autouse=True)
def numpy_backend():
    old = B.name()
    B.use("numpy")
    yield
    B.use(old)


CASES = [(3, 4, 3, 1, 1), (3, 5, 3, 2, 1), (4, 3, 1, 1, 0), (4, 6, 1, 2, 0), (2, 3, 3, 2, 0), (5, 2, 3, 1, 0)]


@pytest.mark.parametrize("cin,cout,k,s,p", CASES)
def test_implicit_gemm_index_math(cin, cout, k, s, p):
    rng = np.random.default_rng(0)
    conv = nn.Conv2d(cin, cout, k, s, p, bias=False, seed=2).astype(np.float64)
    x = rng.standard_normal((2, cin, 7, 8))
    y = conv.forward(x)
    N, F, Ho, Wo = y.shape
    d = rng.standard_normal(y.shape)
    conv.zero_grad()
    dx = conv.backward(d)
    W = conv.W.data
    A = emulate_a(x, k, k, s, p, (Ho, Wo), False)
    y_e = (A @ weight_matrix(W, False, np.float64)).reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)
    assert np.allclose(y_e, y, atol=1e-12)
    At = emulate_a(d, k, k, s, p, x.shape[2:], True)
    dx_e = (At @ weight_matrix(W, True, np.float64)).reshape(N, 7, 8, cin).transpose(0, 3, 1, 2)
    assert np.allclose(dx_e, dx, atol=1e-12)
    dW = d.transpose(0, 2, 3, 1).reshape(-1, F).T @ A
    assert np.allclose(dW.reshape(W.shape), conv.W.grad, atol=1e-12)
    assert out_size(7, k, s, p) == Ho


def test_index_math_negative_control():
    rng = np.random.default_rng(1)
    conv = nn.Conv2d(3, 4, 3, 2, 1, bias=False, seed=2).astype(np.float64)
    x = rng.standard_normal((1, 3, 7, 8))
    d = rng.standard_normal(conv.forward(x).shape)
    dx = conv.backward(d)
    F, C, kh, kw = conv.W.data.shape
    unflipped = conv.W.data.transpose(0, 2, 3, 1).reshape(F * kh * kw, C)
    At = emulate_a(d, 3, 3, 2, 1, (7, 8), True)
    assert not np.allclose((At @ unflipped).reshape(1, 7, 8, C).transpose(0, 3, 1, 2), dx, atol=1e-6)


@pytest.mark.parametrize("n_in,n_out", [(4, 8), (1, 6), (5, 3), (9, 18), (18, 32), (288, 576), (6, 6)])
def test_resize_tables_are_the_reference_matrix(n_in, n_out):
    """The resize kernels' tables (forward taps and the CSR form of the adjoint) rebuild exactly the reference
    bilinear matrix (course/pitchlines/layers.bilinear_matrix)."""
    from course.engine.resize import _axis
    from course.pitchlines.layers import bilinear_matrix
    A = bilinear_matrix(n_in, n_out)
    i0, i1, w0, w1, rp, oi, wt = (np.asarray(t) for t in _axis(n_in, n_out, np.float64, np))
    F = np.zeros_like(A)
    for o in range(n_out):
        F[o, i0[o]] += w0[o]
        F[o, i1[o]] += w1[o]
    assert np.array_equal(F, A)
    T = np.zeros((n_in, n_out))
    for i in range(n_in):
        for u in range(rp[i], rp[i + 1]):
            T[i, oi[u]] += wt[u]
    assert np.array_equal(T, A.T)


def _emulate_bn_act(x1, g1, b1, x2, g2, b2, mode2, act, dy, eps=1e-5):
    """The fused batch-norm kernels' arithmetic (kernels/bn.cu) in NumPy: statistics, forward, the two backward
    passes. Returns y, dx1, dx2, dgamma1, dbeta1, dgamma2, dbeta2."""
    def stats(x):
        m = x.size // x.shape[1]
        s = x.sum(axis=(0, 2, 3))
        q = (x * x).sum(axis=(0, 2, 3))
        mean = s / m
        var = np.maximum(q / m - mean * mean, 0)
        return mean, 1 / np.sqrt(var + eps), m
    sh = (1, -1, 1, 1)
    mean1, inv1, m = stats(x1)
    a1, c1 = g1 * inv1, b1 - mean1 * g1 * inv1
    pre = a1.reshape(sh) * x1 + c1.reshape(sh)
    if mode2 == 2:
        mean2, inv2, _ = stats(x2)
        a2, c2 = g2 * inv2, b2 - mean2 * g2 * inv2
        pre = pre + a2.reshape(sh) * x2 + c2.reshape(sh)
    elif mode2 == 1:
        pre = pre + x2
    s = 1 / (1 + np.exp(-pre))
    y = pre * s if act == "silu" else pre
    dp = dy * (s * (1 + pre * (1 - s)) if act == "silu" else 1)
    xh1 = (x1 - mean1.reshape(sh)) * inv1.reshape(sh)
    S1, S21 = dp.sum(axis=(0, 2, 3)), (dp * xh1).sum(axis=(0, 2, 3))
    dx1 = a1.reshape(sh) * (dp - (S1 / m).reshape(sh) - xh1 * (S21 / m).reshape(sh))
    out = [y, dx1, None, S21, S1, None, None]
    if mode2 == 2:
        xh2 = (x2 - mean2.reshape(sh)) * inv2.reshape(sh)
        S22 = (dp * xh2).sum(axis=(0, 2, 3))
        out[2] = a2.reshape(sh) * (dp - (S1 / m).reshape(sh) - xh2 * (S22 / m).reshape(sh))
        out[5], out[6] = S22, S1
    elif mode2 == 1:
        out[2] = dp
    return out


@pytest.mark.parametrize("mode2,act", [(0, "silu"), (0, None), (1, "silu"), (2, "silu")])
def test_fused_bn_arithmetic(mode2, act):
    """The fused kernels' formulas against the reference layers composed (BatchNorm, + second branch, SiLU)."""
    rng = np.random.default_rng(3)
    C = 4
    x1 = rng.standard_normal((3, C, 5, 6)) * 2 + 0.5
    x2 = rng.standard_normal((3, C, 5, 6))
    dy = rng.standard_normal((3, C, 5, 6))
    bn1, bn2, sl = nn.BatchNorm2d(C).astype(np.float64), nn.BatchNorm2d(C).astype(np.float64), nn.SiLU()
    bn1.gamma.data[:] = rng.uniform(0.5, 1.5, C)
    bn1.beta.data[:] = rng.standard_normal(C)
    bn2.gamma.data[:] = rng.uniform(0.5, 1.5, C)
    bn2.beta.data[:] = rng.standard_normal(C)
    pre = bn1.forward(x1) + (bn2.forward(x2) if mode2 == 2 else x2 if mode2 == 1 else 0)
    y = sl.forward(pre) if act else pre
    dp = sl.backward(dy) if act else dy
    for b in (bn1, bn2):
        b.zero_grad()
    dx1 = bn1.backward(dp)
    dx2 = bn2.backward(dp) if mode2 == 2 else dp
    e = _emulate_bn_act(x1, bn1.gamma.data, bn1.beta.data, x2, bn2.gamma.data, bn2.beta.data, mode2, act, dy)
    assert np.allclose(e[0], y, atol=1e-12) and np.allclose(e[1], dx1, atol=1e-12)
    assert np.allclose(e[3], bn1.gamma.grad, atol=1e-12) and np.allclose(e[4], bn1.beta.grad, atol=1e-12)
    if mode2:
        assert np.allclose(e[2], dx2, atol=1e-12)
    if mode2 == 2:
        assert np.allclose(e[5], bn2.gamma.grad, atol=1e-12) and np.allclose(e[6], bn2.beta.grad, atol=1e-12)
