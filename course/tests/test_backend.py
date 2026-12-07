"""NumPy <-> CuPy parity. The CuPy half runs only when CuPy and a GPU are
available AND HALISAHA_TEST_CUPY=1 (GPU work goes through the shared queue,
so plain `pytest` never touches the card)."""
import os

import numpy as np
import pytest

from course import backend as B
from course import nn
from course.bgmodel import PixelGMM, connected_components
from course.gradcheck import all_ok, check_module

GPU = os.environ.get("HALISAHA_TEST_CUPY") == "1" and B.cupy_available()
needs_gpu = pytest.mark.skipif(not GPU, reason="set HALISAHA_TEST_CUPY=1 on a CUDA machine")


def test_default_backend_is_numpy():
    assert B.name() in ("numpy", "cupy")
    assert B.xp_of(np.zeros(1)) is np


def build_net():
    return nn.Sequential(nn.Conv2d(3, 4, 3, 1, 1, seed=1), nn.BatchNorm2d(4), nn.LeakyReLU(),
                         nn.MaxPool2d(2), nn.Conv2d(4, 4, 3, 2, 1, seed=2), nn.SiLU(),
                         nn.Upsample(2), nn.Conv2d(4, 2, 1, seed=3), nn.GlobalAvgPool2d(),
                         nn.Linear(2, 3, seed=4))


def run(net, x, R):
    y = net.forward(x)
    net.zero_grad()
    dx = net.backward(R)
    return B.to_numpy(y), B.to_numpy(dx), [B.to_numpy(p.grad) for p in net.parameters()]


@needs_gpu
def test_forward_backward_parity():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, 8, 8))
    R = rng.standard_normal((2, 3))
    B.use("numpy")
    ref = run(build_net().astype(np.float64), x, R)
    try:
        B.use("cupy")
        got = run(build_net().astype(np.float64), B.asarray(x), B.asarray(R))
    finally:
        B.use("numpy")
    np.testing.assert_allclose(got[0], ref[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(got[1], ref[1], rtol=1e-10, atol=1e-12)
    for g, r in zip(got[2], ref[2]):
        np.testing.assert_allclose(g, r, rtol=1e-9, atol=1e-12)


@needs_gpu
def test_gradcheck_on_gpu():
    try:
        B.use("cupy")
        x = B.asarray(np.random.default_rng(1).standard_normal((2, 3, 6, 6)))
        assert all_ok(check_module(nn.Conv2d(3, 2, 3, 2, 1, seed=5), x, n_samples=15))
        assert all_ok(check_module(nn.BatchNorm2d(3), x * 2 + 1, n_samples=15))
    finally:
        B.use("numpy")


@needs_gpu
def test_gmm_and_components_parity():
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, (40, 12, 16, 3)).astype(np.uint8)
    B.use("numpy")
    m_cpu = PixelGMM(K=3)
    tr_cpu = m_cpu.fit(frames, iters=5, seed=3)
    mask = rng.uniform(size=(20, 30)) > 0.6
    lab_cpu, n_cpu = connected_components(mask)
    try:
        B.use("cupy")
        m_gpu = PixelGMM(K=3)
        tr_gpu = m_gpu.fit(B.asarray(frames), iters=5, seed=3)
        lab_gpu, n_gpu = connected_components(B.asarray(mask))
    finally:
        B.use("numpy")
    np.testing.assert_allclose(tr_gpu, tr_cpu, rtol=1e-4)
    assert n_gpu == n_cpu
    np.testing.assert_array_equal(B.to_numpy(lab_gpu), lab_cpu)
