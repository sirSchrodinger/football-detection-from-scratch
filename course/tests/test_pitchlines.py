"""course/pitchlines: every new layer and loss against central finite differences (float64), against
loop implementations of the PyTorch formulas they port, and negative controls (broken variants the
checker must reject), plus the whole network's hand-wired backward on a small input."""
import math

import numpy as np
import pytest

from course import backend as B
from course import nn
from course.gradcheck import all_ok, check_loss, check_module
from course.pitchlines import layers as PL
from course.pitchlines import loss as PLoss
from course.pitchlines.model import PPM, ConvBN, PitchLineNet, Res, from_torch_state, torch_key


def randn(*shape, seed=0):
    return B.asarray(np.random.default_rng(seed).standard_normal(shape))


def assert_ok(rows):
    assert all_ok(rows), "\n".join(str(r) for r in rows)


# ------------------------------------------------------------------------------ reference formulas
def torch_bilinear_ref(x, ho, wo):
    """Loop form of PyTorch's upsample_bilinear2d (align_corners=False, output size given)."""
    x = B.to_numpy(x)
    N, C, H, W = x.shape
    out = np.zeros((N, C, ho, wo))

    def idx(i, n_in, n_out):
        src = max((i + 0.5) * (n_in / n_out) - 0.5, 0.0)
        i0 = int(src)
        i1 = i0 + (1 if i0 < n_in - 1 else 0)
        return i0, i1, src - i0

    for yy in range(ho):
        y0, y1, ly = idx(yy, H, ho)
        for xx in range(wo):
            x0, x1, lx = idx(xx, W, wo)
            out[:, :, yy, xx] = ((1 - ly) * ((1 - lx) * x[:, :, y0, x0] + lx * x[:, :, y0, x1]) +
                                 ly * ((1 - lx) * x[:, :, y1, x0] + lx * x[:, :, y1, x1]))
    return out


def torch_adaptive_pool_ref(x, b):
    x = B.to_numpy(x)
    N, C, H, W = x.shape
    out = np.zeros((N, C, b, b))
    for i in range(b):
        h0, h1 = math.floor(i * H / b), math.ceil((i + 1) * H / b)
        for j in range(b):
            w0, w1 = math.floor(j * W / b), math.ceil((j + 1) * W / b)
            out[:, :, i, j] = x[:, :, h0:h1, w0:w1].mean(axis=(2, 3))
    return out


# ------------------------------------------------------------------------------ forward correctness
@pytest.mark.parametrize("shape,size", [((2, 3, 5, 7), (10, 14)), ((1, 2, 4, 4), (9, 5)), ((1, 2, 1, 1), (3, 6)),
                                        ((1, 2, 2, 2), (18, 32)), ((1, 1, 9, 12), (4, 5)), ((1, 2, 6, 5), (6, 5))])
def test_resize_matches_pytorch_formula(shape, size):
    x = randn(*shape)
    y = PL.Resize().forward(x, size)
    assert np.allclose(B.to_numpy(y), torch_bilinear_ref(x, *size), atol=1e-12)


def test_resize_x2_is_three_quarters_one_quarter():
    x = randn(1, 1, 4, 6)
    y = B.to_numpy(PL.Resize().forward(x, (8, 12)))
    xn = B.to_numpy(x)
    # interior output row 3 lies between input rows 1 and 2: 0.75 x[1] + 0.25 x[2] (columns likewise)
    assert np.allclose(y[0, 0, 3, 5], 0.75 * (0.75 * xn[0, 0, 1, 2] + 0.25 * xn[0, 0, 1, 3]) +
                       0.25 * (0.75 * xn[0, 0, 2, 2] + 0.25 * xn[0, 0, 2, 3]))


@pytest.mark.parametrize("shape,b", [((2, 3, 18, 32), 4), ((1, 2, 18, 32), 2), ((1, 2, 18, 32), 1),
                                     ((1, 2, 7, 5), 4), ((1, 1, 3, 3), 2)])
def test_adaptive_pool_matches_pytorch_formula(shape, b):
    x = randn(*shape)
    y = PL.AdaptiveAvgPool2d(b).forward(x)
    assert np.allclose(B.to_numpy(y), torch_adaptive_pool_ref(x, b), atol=1e-12)


@pytest.mark.parametrize("cin,cout,k,s", [(3, 4, 3, 1), (3, 4, 3, 2), (4, 3, 1, 1), (4, 3, 1, 2), (5, 2, 3, 2)])
def test_lean_conv_equals_course_conv(cin, cout, k, s):
    """Same weights -> same output and same gradients as course/nn Conv2d (the checked reference)."""
    ref = nn.Conv2d(cin, cout, k, s, k // 2, bias=True, seed=3).astype(np.float64)
    lean = PL.LeanConv2d(cin, cout, k, s, k // 2, bias=True, seed=3, chunk_bytes=1).astype(np.float64)
    lean.W.data = ref.W.data.copy()
    lean.b.data = ref.b.data.copy()
    x = randn(3, cin, 7, 6)
    y1, y2 = ref.forward(x), lean.forward(x)
    assert np.allclose(B.to_numpy(y1), B.to_numpy(y2), atol=1e-12)
    d = randn(*y1.shape, seed=5)
    dx1, dx2 = ref.backward(d), lean.backward(d)
    assert np.allclose(B.to_numpy(dx1), B.to_numpy(dx2), atol=1e-12)
    assert np.allclose(B.to_numpy(ref.W.grad), B.to_numpy(lean.W.grad), atol=1e-12)
    assert np.allclose(B.to_numpy(ref.b.grad), B.to_numpy(lean.b.grad), atol=1e-12)


def test_lean_conv_torch_init_bounds():
    c = PL.LeanConv2d(16, 8, 3, seed=0)
    bound = 1 / math.sqrt(16 * 9)
    w = B.to_numpy(c.W.data)
    assert np.abs(w).max() <= bound and np.abs(w).max() > 0.9 * bound
    assert np.abs(B.to_numpy(c.b.data)).max() <= bound


def test_concat_split_roundtrip():
    a, b = randn(2, 3, 4, 4), randn(2, 5, 4, 4, seed=1)
    y, sizes = PL.concat([a, b])
    da, db = PL.split(y, sizes)
    assert np.array_equal(B.to_numpy(da), B.to_numpy(a)) and np.array_equal(B.to_numpy(db), B.to_numpy(b))


# ------------------------------------------------------------------------------ gradient checks
class ResizeTo(nn.Module):
    def __init__(self, size):
        self.r, self.size = PL.Resize(), size

    def forward(self, x):
        return self.r.forward(x, self.size)

    def backward(self, d):
        return self.r.backward(d)


class ConcatSplit(nn.Module):
    """x -> concat([2 x, x[:, :1]]): the gradient must route both pieces back."""

    def forward(self, x):
        y, self.sizes = PL.concat([2 * x, x[:, :1]])
        return y

    def backward(self, d):
        a, b = PL.split(d, self.sizes)
        g = 2 * a
        g[:, :1] += b
        return g


GRAD_CASES = [
    ("lean_conv3x3_s1", lambda: PL.LeanConv2d(3, 4, 3, 1, 1, seed=1), lambda: randn(2, 3, 6, 5)),
    ("lean_conv3x3_s2", lambda: PL.LeanConv2d(3, 4, 3, 2, 1, seed=2), lambda: randn(2, 3, 7, 6)),
    ("lean_conv1x1", lambda: PL.LeanConv2d(4, 3, 1, seed=3), lambda: randn(2, 4, 3, 3)),
    ("lean_conv1x1_s2_nobias", lambda: PL.LeanConv2d(4, 3, 1, 2, 0, bias=False, seed=4), lambda: randn(2, 4, 5, 6)),
    ("lean_conv_chunked", lambda: PL.LeanConv2d(2, 3, 3, 1, 1, seed=5, chunk_bytes=1), lambda: randn(3, 2, 5, 4)),
    ("resize_up_x2", lambda: ResizeTo((8, 10)), lambda: randn(2, 3, 4, 5)),
    ("resize_any", lambda: ResizeTo((7, 3)), lambda: randn(1, 2, 5, 6)),
    ("resize_from_1x1", lambda: ResizeTo((4, 5)), lambda: randn(2, 3, 1, 1)),
    ("adaptive_pool4_uneven", lambda: PL.AdaptiveAvgPool2d(4), lambda: randn(2, 3, 9, 7)),
    ("adaptive_pool2", lambda: PL.AdaptiveAvgPool2d(2), lambda: randn(1, 2, 5, 8)),
    ("adaptive_pool1", lambda: PL.AdaptiveAvgPool2d(1), lambda: randn(2, 2, 3, 4)),
    ("concat_split", lambda: ConcatSplit(), lambda: randn(2, 3, 2, 2)),
    ("convbn_silu", lambda: ConvBN(3, 4, seed=1), lambda: randn(3, 3, 5, 5)),
    ("res_down", lambda: Res(3, 5, s=2, seed=2), lambda: randn(3, 3, 6, 6)),
    ("res_same", lambda: Res(4, 4, seed=3), lambda: randn(3, 4, 4, 4)),
    ("ppm", lambda: PPM(8, seed=4), lambda: randn(3, 8, 5, 6)),
]


@pytest.mark.parametrize("name,make,data", GRAD_CASES, ids=[c[0] for c in GRAD_CASES])
def test_pitchline_layer_gradients(name, make, data):
    assert_ok(check_module(make(), data()))


NET_REL_TOL = 1e-5  # the composed network: the central difference's truncation error (eps^2 times the third
                    # derivative) reaches ~1e-6 relative on a few entries; wiring bugs sit orders of magnitude
                    # above that (test_checker_catches_network_wiring_bug)


def small_net(cls=PitchLineNet):
    return cls(n_classes=3, widths=(2, 3, 4, 4, 8), seed=1)


def test_whole_network_gradient():
    """The hand-wired backward of the full graph (stem, encoder, PPM, decoder skips, head, output resize)
    on a small float64 network: every parameter tensor and the input."""
    net = small_net()
    rows = check_module(net, randn(2, 3, 64, 64), n_samples=6, rel_tol=NET_REL_TOL)
    assert_ok(rows)
    assert len(rows) == 1 + len(net.parameters())


class NetDropsSkipGrad(PitchLineNet):
    """PitchLineNet.backward with the e2 skip's gradient left out (a wiring slip)."""

    def backward(self, dout):
        from course.pitchlines.model import _back
        dd = self.head.backward(self.ups[4].backward(dout))
        dskips = []
        for up, dec, sizes in zip(reversed(self.ups[:4]), (self.d0, self.d1, self.d2, self.d3), reversed(self._cat)):
            du, dskip = PL.split(dec.backward(dd), sizes)
            dskips.append(dskip)
            dd = up.backward(du)
        ds_, de1_, de2_, de3_ = dskips
        de3 = _back(self.e4, dd) + de3_
        de2 = _back(self.e3, de3)  # + de2_ forgotten
        de1 = _back(self.e2, de2) + de1_
        ds = _back(self.e1, de1) + ds_
        return _back(self.stem, ds)[:, :3]


def test_checker_catches_network_wiring_bug():
    assert not all_ok(check_module(small_net(NetDropsSkipGrad), randn(2, 3, 64, 64), n_samples=6,
                                   rel_tol=NET_REL_TOL))


def label_map(N, H, W, K, seed=0, ignore_share=0.2):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, (N, H, W))
    y[rng.random((N, H, W)) < ignore_share] = 255
    return B.asarray(y)


def test_role_loss_gradient():
    K = 5
    z = randn(2, K, 4, 5) * 2
    y = label_map(2, 4, 5, K)
    w = np.array([0.2, 1.0, 1.5, 0.7, 2.0])
    assert_ok(check_loss(lambda zz: PLoss.role_loss(zz, y, w), z))


def test_role_loss_matches_definition():
    """CE and Dice against a direct (loop-free but plain) evaluation of the definitions."""
    K = 4
    z = randn(2, K, 3, 3)
    y = label_map(2, 3, 3, K, seed=2)
    w = np.array([0.5, 1.0, 2.0, 1.5])
    L, _, parts = PLoss.role_loss(z, y, w, parts=True)
    zn, yn = B.to_numpy(z), B.to_numpy(y)
    p = np.exp(zn) / np.exp(zn).sum(1, keepdims=True)
    num = den_ = 0.0
    inter, den = np.zeros(K), np.zeros(K)
    for n in range(2):
        for i in range(3):
            for j in range(3):
                c = yn[n, i, j]
                if c == 255:
                    continue
                num += -w[c] * math.log(p[n, c, i, j])
                den_ += w[c]
                for k in range(K):
                    t = float(k == c)
                    inter[k] += p[n, k, i, j] * t
                    den[k] += p[n, k, i, j] + t
    ce = num / den_
    dice = 1 - (2 * inter + 1) / (den + 1)
    assert abs(parts["ce"] - ce) < 1e-12
    assert abs(parts["dice"] - dice[1:].mean()) < 1e-12
    assert abs(float(L) - (ce + 0.5 * dice[1:].mean())) < 1e-12


def test_ignored_pixels_get_no_gradient():
    K = 3
    z = randn(1, K, 4, 4)
    y = label_map(1, 4, 4, K, seed=3, ignore_share=0.5)
    _, g = PLoss.role_loss(z, y, np.ones(K))
    ign = B.to_numpy(y) == 255
    assert ign.any() and np.abs(B.to_numpy(g)[:, :, ign[0]]).max() == 0


def test_class_weights_as_train_py():
    px = {"background": 1000, "a": 10, "b": 40}
    w = PLoss.class_weights(px, ("background", "a", "b"), bg=3.0)
    f = np.array([1000, 10, 40.0])
    ref = (f / f.sum()) ** -0.5
    ref = ref / ref[1:].mean()
    ref[0] *= 3.0
    assert np.allclose(w, ref, rtol=1e-6)


# ------------------------------------------------------------------------------ negative controls
def align_corners_matrix(n_in, n_out):
    """Bilinear weights with align_corners=True: the classic mix-up with align_corners=False."""
    A = np.zeros((n_out, n_in))
    for i in range(n_out):
        src = i * (n_in - 1) / max(n_out - 1, 1)
        i0 = min(int(src), n_in - 1)
        i1 = min(i0 + 1, n_in - 1)
        A[i, i0] += 1 - (src - i0)
        A[i, i1] += src - i0
    return A


def floor_partition_matrix(n_in, n_out):
    """Average pooling over the non-overlapping cells [i n // b, (i + 1) n // b): not PyTorch's cells."""
    P = np.zeros((n_out, n_in))
    for i in range(n_out):
        a, b = i * n_in // n_out, (i + 1) * n_in // n_out
        P[i, a:b] = 1.0 / (b - a)
    return P


class ResizeWrongCorners(ResizeTo):
    """Backward with align_corners=True weights (forward is align_corners=False)."""

    def backward(self, d):
        xp = B.xp_of(d)
        H, W, ho, wo = self.r._in
        Mh = xp.asarray(align_corners_matrix(H, ho))
        Mw = xp.asarray(align_corners_matrix(W, wo))
        return xp.matmul(xp.matmul(Mh.T, d), Mw)


class PoolForgetsOverlap(PL.AdaptiveAvgPool2d):
    """Backward over non-overlapping floor cells instead of PyTorch's overlapping ones."""

    def backward(self, d):
        xp = B.xp_of(d)
        H, W, ho, wo = self._in
        Ph = xp.asarray(floor_partition_matrix(H, ho))
        Pw = xp.asarray(floor_partition_matrix(W, wo))
        return xp.matmul(xp.matmul(Ph.T, d), Pw)


class ConcatSwapped(ConcatSplit):
    """The gradient cut as if the pieces had been concatenated in the other order."""

    def backward(self, d):
        g = 2 * d[:, 1:]
        g[:, :1] += d[:, :1]
        return g


class LeanConvNoBiasGrad(PL.LeanConv2d):
    def backward(self, dout):
        dx = super().backward(dout)
        self.b.grad *= 0.999  # 0.1% bias-gradient error
        return dx


BROKEN = [
    ("resize_align_corners_mixup", lambda: ResizeWrongCorners((8, 10)), lambda: randn(1, 2, 4, 5)),
    ("pool_forgets_overlap", lambda: PoolForgetsOverlap(4), lambda: randn(1, 2, 9, 7)),
    ("concat_split_swapped", lambda: ConcatSwapped(), lambda: randn(2, 3, 2, 2)),
    ("lean_conv_bias_grad", lambda: LeanConvNoBiasGrad(2, 3, 3, 1, 1, seed=1), lambda: randn(1, 2, 4, 4)),
]


@pytest.mark.parametrize("name,make,data", BROKEN, ids=[b[0] for b in BROKEN])
def test_checker_catches_pitchline_bug(name, make, data):
    assert not all_ok(check_module(make(), data())), f"{name}: bug went undetected"


def test_checker_catches_dice_without_softmax_chain():
    """The Dice gradient w.r.t. the probabilities passed on as if it were w.r.t. the logits (the softmax
    Jacobian forgotten)."""
    K = 4
    z = randn(1, K, 3, 4)
    y = label_map(1, 3, 4, K, seed=4)
    w = np.ones(K)

    def wrong(zz):
        L, _ = PLoss.role_loss(zz, y, w)
        _, g_ce = PLoss.role_loss(zz, y, w, dice_w=0.0)
        xp = B.xp_of(zz)
        p = xp.exp(zz) / xp.exp(zz).sum(1, keepdims=True)
        valid = (y != 255)[:, None]
        t = (y[:, None] == xp.arange(K).reshape(1, K, 1, 1)) & valid
        pv = p * valid
        inter, den = (pv * t).sum((0, 2, 3)), (pv + t).sum((0, 2, 3))
        g = -(0.5 / (K - 1)) * valid * (2 * t / (den + 1).reshape(1, K, 1, 1) -
                                       ((2 * inter + 1) / (den + 1) ** 2).reshape(1, K, 1, 1))
        g[:, 0] = 0
        return L, g_ce + g
    assert not all_ok(check_loss(wrong, z))


def test_checker_catches_unweighted_ce():
    K = 3
    z = randn(1, K, 3, 3)
    y = label_map(1, 3, 3, K, seed=5)
    w = np.array([0.3, 1.0, 2.0])

    def wrong(zz):
        L, _ = PLoss.role_loss(zz, y, w)
        _, g = PLoss.role_loss(zz, y, np.ones(K))  # the weights forgotten in the gradient
        return L, g
    assert not all_ok(check_loss(wrong, z))


# ------------------------------------------------------------------------------ the network itself
def test_parameter_count_as_pytorch():
    """4,913,440 parameters: the PyTorch PitchLineNet's count (smoke.json of its runs)."""
    assert PitchLineNet().num_params() == 4913440


def test_every_name_maps_to_a_torch_key():
    net = PitchLineNet(n_classes=3, widths=(2, 3, 4, 4, 8))
    names = [k for k, _ in net.named_parameters()] + [k for k, _ in net.named_buffers()]
    keys = [torch_key(k) for k in names]
    assert len(set(keys)) == len(keys)
    assert "e4.2.proj.1.0.weight" in keys and "e4.2.out.1.running_var" in keys and "head.bias" in keys
    assert "stem.0.0.weight" in keys and "d0.skip.1.weight" in keys and "e1.0.a.1.bias" in keys
    sd = {k: np.zeros(1) for k in keys}
    assert set(from_torch_state(sd, net)) == set(names)


def test_output_shape_and_eval_mode():
    net = PitchLineNet(n_classes=8, widths=(2, 3, 4, 4, 8))
    x = randn(1, 3, 64, 96)
    assert net.forward(x).shape == (1, 8, 64, 96)
    net.eval()
    p = B.to_numpy(net.predict(x))
    assert np.allclose(p.sum(1), 1)
