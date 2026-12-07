"""course/engine on the GPU: every kernel against central differences in float64 (the kernels' float64
instantiation), against the reference code in float32 (tight tolerances, stated per test), the float16 path against
float64, and a negative control per operation (a deliberately broken variant the checker must reject).

Runs only with CuPy, a GPU and HALISAHA_TEST_CUPY=1 (GPU work goes through the shared queue)."""
import os

import numpy as np
import pytest

from course import backend as B
from course import engine
from course import nn
from course.gradcheck import all_ok, check_loss, check_module

GPU = os.environ.get("HALISAHA_TEST_CUPY") == "1" and B.cupy_available()
pytestmark = pytest.mark.skipif(not GPU, reason="set HALISAHA_TEST_CUPY=1 on a CUDA machine")

F32_REL = 2e-5   # float32 kernel vs float32 reference: max |a - b| / max |b| (summation order differs, no TF32)
F16_REL = 8e-3   # float16 storage (fp32 accumulation) vs float64: the inputs' rounding, 2^-11 relative each


@pytest.fixture(autouse=True)
def on_gpu():
    old = B.name()
    B.use("cupy")
    engine.enable(False)
    yield
    engine.enable(False)
    B.use(old)


def randn(*shape, seed=0, dtype=np.float64):
    return B.asarray(np.random.default_rng(seed).standard_normal(shape).astype(dtype))


def rel(a, b):
    a, b = B.to_numpy(a).astype(np.float64), B.to_numpy(b).astype(np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def assert_ok(rows):
    assert all_ok(rows), "\n".join(str(r) for r in rows)


def record(name, value):
    """Measured errors for the report (HALISAHA_ENGINE_REPORT=<json lines file>)."""
    path = os.environ.get("HALISAHA_ENGINE_REPORT")
    if path:
        import json
        with open(path, "a") as f:
            f.write(json.dumps({"check": name, "value": value}) + "\n")


# ------------------------------------------------------------------------------ convolution
CONV_CASES = [(3, 5, 3, 1, 1), (5, 24, 3, 2, 1), (24, 37, 3, 1, 1), (40, 70, 1, 1, 0), (6, 9, 1, 2, 0),
              (16, 8, 3, 2, 1)]


def run_conv(layer, x, d):
    layer.zero_grad()
    y = layer.forward(x)
    dx = layer.backward(d)
    return y, dx, layer.W.grad.copy(), (layer.b.grad.copy() if layer.b is not None else None)


@pytest.mark.parametrize("cin,cout,k,s,p", CONV_CASES)
def test_conv_float32_matches_reference(cin, cout, k, s, p):
    """Implicit GEMM (float32, CUDA cores) vs course/nn Conv2d's im2col + cuBLAS: forward, dX, dW, db."""
    ref = nn.Conv2d(cin, cout, k, s, p, bias=True, seed=1)
    x = randn(3, cin, 13, 11, dtype=np.float32)
    y_shape = ref.forward(x).shape
    d = randn(*y_shape, seed=2, dtype=np.float32)
    r = run_conv(ref, x, d)
    engine.enable()
    e = run_conv(ref, x, d)
    for a, b, name in zip(e, r, ("y", "dx", "dW", "db")):
        record(f"conv_f32_vs_ref_{cin}_{cout}_k{k}s{s}_{name}", rel(a, b))
        assert rel(a, b) < F32_REL, (name, rel(a, b))


@pytest.mark.parametrize("cin,cout,k,s,p", CONV_CASES[:4])
def test_conv_float16_close_to_float64(cin, cout, k, s, p):
    """Tensor-core path: float16 inputs, float32 accumulation, against the float64 reference."""
    ref = nn.Conv2d(cin, cout, k, s, p, bias=True, seed=1).astype(np.float64)
    x = randn(2, cin, 17, 23)
    d = randn(*ref.forward(x).shape, seed=2)
    r = run_conv(ref, x, d)
    h = nn.Conv2d(cin, cout, k, s, p, bias=True, seed=1)          # float32 master weights
    e = run_conv(h, x.astype(np.float16), d.astype(np.float16))  # float16 tensors -> the engine
    assert e[0].dtype == np.float16 and h.W.grad.dtype == np.float32
    for a, b, name in zip(e, r, ("y", "dx", "dW", "db")):
        record(f"conv_f16_vs_f64_{cin}_{cout}_k{k}s{s}_{name}", rel(a, b))
        assert rel(a, b) < F16_REL, (name, rel(a, b))


@pytest.mark.parametrize("cin,cout,k,s,p", [(3, 4, 3, 1, 1), (3, 5, 3, 2, 1), (4, 3, 1, 1, 0), (4, 6, 1, 2, 0)])
def test_conv_float64_gradcheck(cin, cout, k, s, p):
    from course.pitchlines.layers import LeanConv2d
    engine.enable()
    assert_ok(check_module(LeanConv2d(cin, cout, k, s, p, seed=3), randn(2, cin, 7, 6)))


class ConvUnflippedDX(nn.Conv2d):
    """Backward-data with the weight not flipped (the transposed-mode kernel fed W's plain layout)."""

    def backward(self, dout):
        from course.engine import conv as EC
        x = self._eng_x
        dx = super().backward(dout)
        F, C, kh, kw = self.W.data.shape
        wrong = B.xp.ascontiguousarray(self.W.data.transpose(0, 2, 3, 1).reshape(F * kh * kw, C))
        return EC.backward_data(dout, self.W.data, x.shape, self.stride, self.pad, wkt=wrong) if dx is not None else dx


def test_conv_negative_control():
    engine.enable()
    assert not all_ok(check_module(ConvUnflippedDX(3, 4, 3, 1, 1, seed=3), randn(2, 3, 6, 5)))


@pytest.mark.parametrize("cin,cout,k,s,p", CONV_CASES)
def test_tab_conv_float32_and_float64(cin, cout, k, s, p, monkeypatch):
    """The tap-table loader (conv.TAB): float32 parity with the reference as above, and the float64 gradient check."""
    from course.engine import conv as EC
    from course.pitchlines.layers import LeanConv2d
    monkeypatch.setattr(EC, "TAB", True)
    ref = nn.Conv2d(cin, cout, k, s, p, bias=True, seed=1)
    x = randn(3, cin, 13, 11, dtype=np.float32)
    d = randn(*ref.forward(x).shape, seed=2, dtype=np.float32)
    r = run_conv(ref, x, d)
    engine.enable()
    e = run_conv(ref, x, d)
    for a, b, name in zip(e, r, ("y", "dx", "dW", "db")):
        record(f"tab_conv_f32_vs_ref_{cin}_{cout}_k{k}s{s}_{name}", rel(a, b))
        assert rel(a, b) < F32_REL, (name, rel(a, b))
    h = nn.Conv2d(cin, cout, k, s, p, bias=True, seed=1)
    e16 = run_conv(h, x.astype(np.float16), d.astype(np.float16))
    for a, b, name in zip(e16, r, ("y", "dx", "dW", "db")):
        assert rel(a, b) < F16_REL, (name, rel(a, b))
    if cin <= 6:
        assert_ok(check_module(LeanConv2d(cin, cout, k, s, p, seed=3), randn(2, cin, 7, 6)))


@pytest.mark.parametrize("cin,cout,k,s,p", CONV_CASES)
def test_pipe_conv_float32_float16_float64(cin, cout, k, s, p, monkeypatch):
    """The pipelined kernels (conv.PIPE): float32 parity with the reference, float16 against it, and the float64
    gradient check through their float64 instantiation (the same loop structure and buffer swaps)."""
    from course.engine import conv as EC
    from course.pitchlines.layers import LeanConv2d
    monkeypatch.setattr(EC, "PIPE", True)
    ref = nn.Conv2d(cin, cout, k, s, p, bias=True, seed=1)
    x = randn(3, cin, 13, 11, dtype=np.float32)
    d = randn(*ref.forward(x).shape, seed=2, dtype=np.float32)
    r = run_conv(ref, x, d)
    engine.enable()
    e = run_conv(ref, x, d)
    for a, b, name in zip(e, r, ("y", "dx", "dW", "db")):
        record(f"pipe_conv_f32_vs_ref_{cin}_{cout}_k{k}s{s}_{name}", rel(a, b))
        assert rel(a, b) < F32_REL, (name, rel(a, b))
    h = nn.Conv2d(cin, cout, k, s, p, bias=True, seed=1)
    e16 = run_conv(h, x.astype(np.float16), d.astype(np.float16))
    for a, b, name in zip(e16, r, ("y", "dx", "dW", "db")):
        record(f"pipe_conv_f16_vs_f32_{cin}_{cout}_k{k}s{s}_{name}", rel(a, b))
        assert rel(a, b) < F16_REL, (name, rel(a, b))
    if cin <= 6:
        assert_ok(check_module(LeanConv2d(cin, cout, k, s, p, seed=3), randn(2, cin, 7, 6)))


def test_pipe_whole_network_half_matches_unpipelined(monkeypatch):
    """The mixed-precision network with the pipelined kernels against the same network without them (same float16
    inputs; only the accumulation order differs): logits and every parameter gradient."""
    from course.engine import conv as EC
    from course.pitchlines.loss import role_loss
    x = randn(2, 3, 64, 96, seed=5, dtype=np.float32)
    y = labels(2, 64, 96, 3, seed=6)
    w = np.array([0.3, 1.0, 1.5])

    def run(pipe):
        monkeypatch.setattr(EC, "PIPE", pipe)
        net = small_net().half()
        net.zero_grad()
        z = net.forward(x)
        L, g = role_loss(z, y, w)
        net.backward(g * 1024)
        return [z] + [p.grad.copy() for p in net.parameters()]
    engine.enable()
    a, b = run(False), run(True)
    worst = max(rel(u, v) for u, v in zip(b, a))
    record("pipe_net_f16_vs_unpipelined", worst)
    assert worst < 1e-2, worst


# ------------------------------------------------------------------------------ fused batch norm + act
def small_blocks():
    from course.pitchlines.model import ConvBN, Res
    return [("convbn_silu", lambda: ConvBN(3, 4, seed=1), (3, 3, 5, 6)),
            ("convbn_noact", lambda: ConvBN(3, 4, act=False, seed=1), (3, 3, 5, 6)),
            ("res_identity", lambda: Res(4, 4, seed=2), (3, 4, 5, 4)),
            ("res_projected", lambda: Res(3, 5, s=2, seed=3), (3, 3, 6, 7))]


@pytest.mark.parametrize("i", range(4))
def test_fused_blocks_float64_gradcheck(i):
    name, make, shape = small_blocks()[i]
    engine.enable()
    assert_ok(check_module(make(), randn(*shape)))


@pytest.mark.parametrize("i", range(4))
def test_fused_blocks_float32_match_reference(i):
    """Fused batch norm + residual + SiLU (float32) vs the reference layers: output, input gradient, every
    parameter gradient within 5e-5 of the largest entry."""
    name, make, shape = small_blocks()[i]
    m = make()
    x = randn(*shape, dtype=np.float32)
    d = randn(*m.forward(x).shape, seed=4, dtype=np.float32)

    def run():
        m.zero_grad()
        y = m.forward(x)
        dx = m.backward(d)
        return [y, dx] + [p.grad.copy() for p in m.parameters()]
    ref = run()
    engine.enable()
    eng = run()
    worst = max(rel(a, b) for a, b in zip(eng, ref))
    record(f"fused_{name}_f32_vs_ref", worst)
    assert worst < 5e-5, (name, worst)


def test_batchnorm_running_stats_as_reference():
    bn = nn.BatchNorm2d(5)
    x = randn(4, 5, 6, 7, dtype=np.float32) * 3 + 1
    bn.forward(x)
    rm, rv = B.to_numpy(bn.running_mean).copy(), B.to_numpy(bn.running_var).copy()
    bn2 = nn.BatchNorm2d(5)
    engine.enable()
    bn2.forward(x)
    assert rel(bn2.running_mean, rm) < 1e-5 and rel(bn2.running_var, rv) < 1e-5


def test_fused_bn_negative_control(monkeypatch):
    """The batch-norm backward without its mean(dpre) term (S1 / m left out): the checker must reject it."""
    from course.engine import bn as EB
    from course.pitchlines.model import ConvBN
    engine.enable()
    real = EB.backward

    def broken(dy, cache):
        dz, d2 = real(dy, cache)
        br1 = cache[0]
        a1 = (br1.g * br1.inv).reshape(1, -1, 1, 1)
        m = dy.size // dy.shape[1]
        return dz + a1 * dy.sum(axis=(0, 2, 3)).reshape(1, -1, 1, 1) / m, d2
    monkeypatch.setattr(EB, "backward", broken)
    assert not all_ok(check_module(ConvBN(3, 4, act=False, seed=1), randn(3, 3, 5, 6)))


def test_fused_sequential_and_centernet():
    """engine.fuse(): batch norm + SiLU in one pass inside a Sequential (float64 gradient check), and method 4's
    CenterNet on the engine (float32) against its reference."""
    from course.centernet.model import CenterNet
    engine.enable()
    seq = engine.fuse(nn.Sequential(nn.Conv2d(3, 4, 3, 1, 1, bias=False, seed=1), nn.BatchNorm2d(4), nn.SiLU(),
                                    nn.Conv2d(4, 2, 1, seed=2)))
    assert seq.layers[1].fuse_act == "silu" and seq.layers[2].fused_into_bn
    assert_ok(check_module(seq, randn(2, 3, 5, 6)))
    engine.enable(False)
    net = CenterNet(c=8, head_c=4, levels=2, seed=1)
    x = randn(2, 3, 32, 48, dtype=np.float32)
    d = randn(*net.forward(x).shape, seed=7, dtype=np.float32)

    def run():
        net.zero_grad()
        y = net.forward(x)
        net.backward(d)
        return [y] + [p.grad.copy() for p in net.parameters()]
    ref = run()
    engine.enable()
    engine.fuse(net)
    eng = run()
    worst = max(rel(a, b) for a, b in zip(eng, ref))
    record("centernet_f32_vs_ref", worst)
    assert worst < 1e-3, worst


def test_activation_kernels():
    engine.enable()
    for act in (nn.SiLU, nn.ReLU):
        r = randn(2, 3, 4, 5)
        assert_ok(check_module(act(), r + 0.1 * B.xp.sign(r)))   # away from ReLU's kink
        m = act()
        x = randn(2, 3, 4, 5, dtype=np.float32)
        engine.enable(False)
        y_ref = m.forward(x)
        engine.enable()
        assert rel(m.forward(x), y_ref) < 1e-6


class SiLUWrongDerivative(nn.Module):
    """SiLU forward on the engine, backward with the ReLU derivative (a kernel fed the wrong activation code)."""

    def forward(self, x):
        from course.engine import bn as EB
        self.x = x
        return EB.act_forward(x, "silu")

    def backward(self, d):
        from course.engine import bn as EB
        return EB.act_backward(d, self.x, "relu")


def test_activation_negative_control():
    engine.enable()
    r = randn(2, 3, 4, 5)
    assert not all_ok(check_module(SiLUWrongDerivative(), r + 0.1 * B.xp.sign(r)))


# ------------------------------------------------------------------------------ resize
class ResizeTo(nn.Module):
    def __init__(self, size):
        from course.pitchlines.layers import Resize
        self.r, self.size = Resize(), size

    def forward(self, x):
        return self.r.forward(x, self.size)

    def backward(self, d):
        return self.r.backward(d)


@pytest.mark.parametrize("shape,size", [((2, 3, 4, 5), (8, 10)), ((1, 2, 1, 1), (3, 6)), ((1, 2, 5, 6), (7, 3)),
                                        ((2, 3, 9, 16), (18, 32))])
def test_resize_engine(shape, size):
    engine.enable()
    assert_ok(check_module(ResizeTo(size), randn(*shape)))
    x = randn(*shape, dtype=np.float32)
    m = ResizeTo(size)
    d = randn(shape[0], shape[1], *size, seed=3, dtype=np.float32)
    engine.enable(False)
    y_ref, dx_ref = m.forward(x), m.backward(d)
    engine.enable()
    assert rel(m.forward(x), y_ref) < 1e-6 and rel(m.backward(d), dx_ref) < 1e-6


def test_resize_negative_control():
    """The gradient resized back down with the forward's bilinear weights (a resize, not the adjoint)."""
    from course.engine import resize as ER

    class ResizedBack(ResizeTo):
        def backward(self, d):
            return ER.forward(d, self.r._in[:2])
    engine.enable()
    assert not all_ok(check_module(ResizedBack((7, 9)), randn(1, 2, 4, 6)))


# ------------------------------------------------------------------------------ loss
def labels(N, H, W, K, seed=0, ignore_share=0.2):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, (N, H, W))
    y[rng.random((N, H, W)) < ignore_share] = 255
    return B.asarray(y)


def test_fused_loss_matches_reference_and_gradcheck():
    from course.engine.loss import role_loss as fused
    from course.pitchlines.loss import role_loss as ref
    K = 8
    z = randn(2, K, 6, 7) * 2
    y = labels(2, 6, 7, K)
    w = np.linspace(0.2, 2.0, K)
    L1, g1 = ref(z, y, w)
    L2, g2 = fused(z, y, w)
    assert abs(float(L1) - float(L2)) < 1e-12 and rel(g2, g1) < 1e-12
    assert_ok(check_loss(lambda zz: fused(zz, y, w), z))
    z32 = z.astype(np.float32)
    L1, g1 = ref(z32, y, w.astype(np.float32))
    L2, g2 = fused(z32, y, w, scale=4.0)
    assert abs(float(L1) - float(L2)) < 1e-5 * abs(float(L1)) and rel(g2 / 4.0, g1) < 1e-5


def test_fused_loss_negative_control():
    from course.engine.loss import role_loss as fused
    K = 5
    z = randn(1, K, 3, 4)
    y = labels(1, 3, 4, K, seed=4)
    w = np.ones(K)
    assert not all_ok(check_loss(lambda zz: (fused(zz, y, w)[0], fused(zz, y, w, dice_w=0.45)[1]), z))


# ------------------------------------------------------------------------------ optimiser
def test_flat_adamw_matches_reference():
    """FlatAdamW (scale 1, float32) against course/optim.clip_grad_norm + AdamW over a few steps, with decayed and
    undecayed parameters; then a non-finite gradient must skip the step and halve the scale."""
    from course.engine.optim import FlatAdamW
    from course.optim import AdamW, clip_grad_norm
    rng = np.random.default_rng(0)

    def params():
        ps = [nn.Parameter(B.asarray(rng.standard_normal(s).astype(np.float32)), decay=d)
              for s, d in (((4, 3), True), ((5,), False), ((2, 3, 3, 3), True))]
        return ps
    a, b = params(), None
    b = [nn.Parameter(p.data.copy(), decay=p.decay) for p in a]
    ref = AdamW(a, lr=1e-2, weight_decay=0.1)
    fl = FlatAdamW(b, lr=1e-2, weight_decay=0.1, max_norm=1.0, loss_scale=1.0, dynamic=False)
    for t in range(4):
        gs = [rng.standard_normal(p.shape).astype(np.float32) * (3 if t % 2 else 0.1) for p in a]
        for p, q, g in zip(a, b, gs):
            p.grad[...] = B.asarray(g)
            q.grad[...] = B.asarray(g)
        clip_grad_norm(a, 1.0)
        ref.step()
        fl.step()
        for p, q in zip(a, b):
            assert rel(q.data, p.data) < 2e-6
    # negative control: the same comparison against an optimiser that decays the undecayed parameter too must
    # fail (a clipping slip would not do: Adam's first step is invariant to the gradient's scale)
    c = [nn.Parameter(p.data.copy(), decay=p.decay) for p in a]
    d = [nn.Parameter(p.data.copy(), decay=True) for p in a]
    ref2 = AdamW(c, lr=1e-2, weight_decay=0.1)
    nc = FlatAdamW(d, lr=1e-2, weight_decay=0.1, max_norm=1.0, loss_scale=1.0, dynamic=False)
    gs = [rng.standard_normal(p.shape).astype(np.float32) for p in a]
    for p, q, g in zip(c, d, gs):
        p.grad[...] = B.asarray(g)
        q.grad[...] = B.asarray(g)
    clip_grad_norm(c, 1.0)
    ref2.step()
    nc.step()
    assert max(rel(q.data, p.data) for p, q in zip(c, d)) > 1e-4
    fl2 = FlatAdamW(b, lr=1e-2, loss_scale=1024.0)
    before = [p.data.copy() for p in b]
    b[0].grad[0, 0] = np.inf
    assert not np.isfinite(fl2.step()) and fl2.scale == 512.0
    assert all(bool((p.data == q).all()) for p, q in zip(b, before))


def test_rotation_coordinates_on_device_are_the_cpu_ones():
    """The augmentation's warpAffine ports with the coordinates computed on the GPU (the engine's trainer) give
    exactly the values of the CPU-computed coordinates (the reference)."""
    from course.pitchlines import data as D
    rng = np.random.default_rng(0)
    img = B.asarray(rng.uniform(0, 255, (57, 83, 3)).astype(np.float32))
    lab = B.asarray(rng.integers(0, 8, (57, 83)).astype(np.int32))
    for ang in (-2.7, 0.4, 3.0):
        M = D.rotation_matrix(83 / 2, 57 / 2, ang)
        a = D.warp_linear_reflect(img, M, 83, 57)
        b = D.warp_linear_reflect(img, M, 83, 57, on_device=True)
        assert bool((a == b).all())
        c = D.warp_nearest_const(lab, M, 83, 57, 255)
        e = D.warp_nearest_const(lab, M, 83, 57, 255, on_device=True)
        assert bool((c == e).all())


# ------------------------------------------------------------------------------ the whole network
def small_net():
    from course.pitchlines.model import PitchLineNet
    return PitchLineNet(n_classes=3, widths=(2, 3, 4, 4, 8), seed=1)


def test_whole_network_float64_gradcheck_on_engine():
    engine.enable()
    net = small_net()
    rows = check_module(net, randn(2, 3, 64, 64), n_samples=6, rel_tol=1e-5)
    assert_ok(rows)


def test_whole_network_negative_control_on_engine():
    """The network with the e2 skip's gradient left out (test_pitchlines's wiring slip) on the engine kernels."""
    from course.tests.test_pitchlines import NetDropsSkipGrad
    engine.enable()
    net = NetDropsSkipGrad(n_classes=3, widths=(2, 3, 4, 4, 8), seed=1)
    assert not all_ok(check_module(net, randn(2, 3, 64, 64), n_samples=6, rel_tol=1e-5))


def test_whole_network_float32_and_float16_against_reference():
    """Forward logits and every parameter gradient: engine float32 vs reference float32 (tight), engine mixed
    precision (net.half()) vs reference float64 (loose, stated)."""
    from course.pitchlines.loss import role_loss
    x = randn(2, 3, 64, 96, seed=5)
    y = labels(2, 64, 96, 3, seed=6)
    w = np.array([0.3, 1.0, 1.5])

    def grads(net, xx, scale=1.0):
        net.zero_grad()
        z = net.forward(xx)
        L, g = role_loss(z.astype(np.float64), y, w)
        net.backward((g * scale).astype(z.dtype))
        return float(L), [B.to_numpy(p.grad).astype(np.float64) / scale for p in net.parameters()]

    ref64 = small_net().astype(np.float64)
    L64, G64 = grads(ref64, x)
    ref32 = small_net()
    L32, G32 = grads(ref32, x.astype(np.float32))
    engine.enable()
    e32 = small_net()
    Le, Ge = grads(e32, x.astype(np.float32))
    assert abs(Le - L32) < 1e-5 * abs(L32)
    w32 = max(rel(a, b) for a, b in zip(Ge, G32))
    record("net_f32_engine_vs_ref_grads", w32)
    record("net_f32_engine_vs_ref_loss", abs(Le - L32) / abs(L32))
    assert w32 < 1e-3, w32
    h = small_net().half()
    Lh, Gh = grads(h, x.astype(np.float32), scale=1024.0)
    worst = max(rel(a, b) for a, b in zip(Gh, G64))
    record("net_f16_vs_f64_grads", worst)
    record("net_f16_vs_f64_loss", abs(Lh - L64) / abs(L64))
    assert abs(Lh - L64) < 2e-2 * abs(L64)
    assert worst < 0.1, worst
