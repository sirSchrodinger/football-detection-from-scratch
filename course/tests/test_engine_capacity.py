"""The capacity comparison's network (CenterNet c 64, levels 3, skip; docs/methods/flip_tta_capacity.md §5) on the
training engine (course/engine): the paths test_engine.py checks only for levels 2. Float64 central differences
through the engine's kernels (levels 3 + skip), the two wiring negative controls of test_centernet.py on the engine,
engine float32 against the reference float32 for c 8 and c 64 (forward and every parameter gradient), and the mixed
precision path (net.half(), what --engine fast trains with) against the reference float64.

Runs only with CuPy, a GPU and HALISAHA_TEST_CUPY=1."""
import os

import numpy as np
import pytest

from course import backend as B
from course import engine
from course.centernet.model import CenterNet
from course.gradcheck import all_ok, check_module

GPU = os.environ.get("HALISAHA_TEST_CUPY") == "1" and B.cupy_available()
pytestmark = pytest.mark.skipif(not GPU, reason="set HALISAHA_TEST_CUPY=1 on a CUDA machine")

F32_NET_REL = 1e-3   # test_engine.py's bound for the whole CenterNet, engine float32 vs reference float32
F16_OUT_REL = 2e-2   # mixed precision (float16 activations, float32 accumulation) vs float64, whole network;
F16_GRAD_REL = 0.1   # the bounds of test_engine.py's mixed-precision network test (loss 2e-2, gradients 0.1); the
                     # measured worst values are recorded (HALISAHA_ENGINE_REPORT)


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


def record(name, value):
    path = os.environ.get("HALISAHA_ENGINE_REPORT")
    if path:
        import json
        with open(path, "a") as f:
            f.write(json.dumps({"check": name, "value": value}) + "\n")


@pytest.mark.parametrize("seed", [1, 2])
def test_levels3_skip_float64_gradcheck_on_engine(seed):
    engine.enable()
    net = engine.fuse(CenterNet(c=4, head_c=4, levels=3, skip=True, seed=seed, dtype=np.float64))
    net.to_backend()
    rows = check_module(net, randn(2, 3, 32, 32, seed=seed + 10), n_samples=12)
    assert all_ok(rows), "\n".join(str(r) for r in rows)


@pytest.mark.parametrize("name", ["SkipGradientLost", "DeepGradientLost"])
def test_levels3_skip_negative_controls_on_engine(name):
    from course.tests import test_centernet as TC
    engine.enable()
    net = engine.fuse(getattr(TC, name)(c=4, head_c=4, levels=3, skip=True, seed=1, dtype=np.float64))
    net.to_backend()
    assert not all_ok(check_module(net, randn(2, 3, 32, 32, seed=6), n_samples=12))


def run(net, x, d, scale=1.0):
    """[output, every parameter gradient]; scale: the gradient fed back is d * scale (a loss scale, as
    engine.optim.FlatAdamW uses in float16) and the gradients are divided by it again."""
    net.zero_grad()
    y = net.forward(x)
    net.backward((d * scale).astype(y.dtype))
    return [y] + [p.grad.astype(np.float64) / scale for p in net.parameters()]


@pytest.mark.parametrize("c,head_c", [(8, 4), (64, 16)])
def test_levels3_skip_engine_float32_vs_reference(c, head_c):
    net = CenterNet(c=c, head_c=head_c, levels=3, skip=True, seed=3)
    net.to_backend()
    x = randn(2, 3, 32, 48, seed=4, dtype=np.float32)
    d = randn(*net.forward(x).shape, seed=7, dtype=np.float32)
    ref = run(net, x, d)
    engine.enable()
    engine.fuse(net)
    eng = run(net, x, d)
    worst = max(rel(a, b) for a, b in zip(eng, ref))
    record(f"centernet_c{c}_l3_skip_f32_vs_ref", worst)
    assert worst < F32_NET_REL, worst


def test_levels3_skip_mixed_precision_vs_float64():
    """Forward output and the parameter gradients of net.half() on the engine against the reference in float64."""
    ref = CenterNet(c=64, head_c=16, levels=3, skip=True, seed=3).astype(np.float64)
    ref.to_backend()
    x64 = randn(2, 3, 32, 48, seed=4)
    d64 = randn(*ref.forward(x64).shape, seed=7)
    want = run(ref, x64, d64)
    engine.enable()
    net = engine.fuse(CenterNet(c=64, head_c=16, levels=3, skip=True, seed=3))
    net.to_backend()
    net.half()
    got = run(net, x64.astype(np.float32), d64.astype(np.float32), scale=1024.0)
    y = rel(got[0], want[0])
    g = max(rel(a, b) for a, b in zip(got[1:], want[1:]))
    record("centernet_c64_l3_skip_f16_vs_f64_out", y)
    record("centernet_c64_l3_skip_f16_vs_f64_grads", g)
    assert y < F16_OUT_REL and g < F16_GRAD_REL, (y, g)
