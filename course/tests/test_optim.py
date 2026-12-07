"""Optimizers: exact first steps against hand computation, convergence on a
convex problem, decoupled decay, clipping, schedules, and a tiny end-to-end
training run that must actually learn."""
import math

import numpy as np
import pytest

from course import backend as B
from course import nn, optim
from course.nn import losses as L


def param(values):
    return nn.Parameter(B.asarray(np.asarray(values, dtype=np.float64)))


def test_sgd_plain_and_momentum_first_steps():
    p = param([1.0, -2.0])
    opt = optim.SGD([p], lr=0.1, momentum=0.9)
    p.grad[...] = B.asarray([0.5, 1.0])
    opt.step()                       # v = g
    np.testing.assert_allclose(B.to_numpy(p.data), [0.95, -2.1])
    opt.step()                       # v = 0.9 g + g = 1.9 g (same grad)
    np.testing.assert_allclose(B.to_numpy(p.data), [0.95 - 0.095, -2.1 - 0.19])


def test_sgd_nesterov_first_step():
    p = param([0.0])
    opt = optim.SGD([p], lr=1.0, momentum=0.5, nesterov=True)
    p.grad[...] = 2.0
    opt.step()                       # v = 2, update = g + mu v = 3
    np.testing.assert_allclose(B.to_numpy(p.data), [-3.0])


def test_adam_first_step_is_lr_sign_g():
    p = param([1.0, 1.0, 1.0])
    opt = optim.Adam([p], lr=0.01)
    p.grad[...] = B.asarray([3.0, -0.2, 1e-3])
    opt.step()   # bias-corrected m/sqrt(v) = g/|g| at t=1
    np.testing.assert_allclose(B.to_numpy(p.data), [0.99, 1.01, 0.99], rtol=0, atol=1e-6)


def test_adam_second_step_matches_formula():
    b1, b2, eps, lr = 0.9, 0.999, 1e-8, 0.1
    p = param([0.0])
    opt = optim.Adam([p], lr=lr, betas=(b1, b2), eps=eps)
    g1, g2 = 1.0, -3.0
    p.grad[...] = g1
    opt.step()
    p.grad[...] = g2
    opt.step()
    m1, v1 = (1 - b1) * g1, (1 - b2) * g1 ** 2
    x1 = -lr * (m1 / (1 - b1)) / (math.sqrt(v1 / (1 - b2)) + eps)
    m2, v2 = b1 * m1 + (1 - b1) * g2, b2 * v1 + (1 - b2) * g2 ** 2
    x2 = x1 - lr * (m2 / (1 - b1 ** 2)) / (math.sqrt(v2 / (1 - b2 ** 2)) + eps)
    assert abs(float(p.data[0]) - x2) < 1e-12


def test_adamw_decay_is_decoupled_and_skips_no_decay_params():
    w = param([1.0])
    b = nn.Parameter(B.asarray(np.array([1.0])), decay=False)
    opt = optim.AdamW([w, b], lr=0.1, weight_decay=0.5)
    opt.step()                       # zero grads: only the decay acts on w
    assert abs(float(w.data[0]) - 0.95) < 1e-12
    assert float(b.data[0]) == 1.0


@pytest.mark.parametrize("make", [
    lambda ps: optim.SGD(ps, lr=0.1),
    lambda ps: optim.SGD(ps, lr=0.05, momentum=0.9),
    lambda ps: optim.SGD(ps, lr=0.05, momentum=0.9, nesterov=True),
    lambda ps: optim.Adam(ps, lr=0.05),
])
def test_converges_on_ill_conditioned_quadratic(make):
    A = np.diag([1.0, 10.0])
    target = np.array([2.0, -1.0])
    p = param([0.0, 0.0])
    opt = make([p])
    for _ in range(2000):
        x = B.to_numpy(p.data)
        p.grad[...] = B.asarray(A @ (x - target))
        opt.step()
    np.testing.assert_allclose(B.to_numpy(p.data), target, atol=1e-4)


def test_clip_grad_norm():
    a, b = param([3.0, 0.0]), param([0.0, 4.0])
    a.grad[...] = B.asarray([3.0, 0.0])
    b.grad[...] = B.asarray([0.0, 4.0])
    norm = optim.clip_grad_norm([a, b], 1.0)
    assert abs(norm - 5.0) < 1e-12
    total = math.sqrt(float((a.grad ** 2).sum() + (b.grad ** 2).sum()))
    assert abs(total - 1.0) < 1e-9


def test_cosine_schedule_endpoints():
    opt = optim.SGD([param([0.0])], lr=0.0)
    s = optim.CosineSchedule(opt, total=110, base_lr=1.0, warmup=10, min_lr=0.1)
    assert abs(s.lr_at(0) - 0.1) < 1e-12 and abs(s.lr_at(9) - 1.0) < 1e-12
    assert abs(s.lr_at(10) - 1.0) < 1e-12 and abs(s.lr_at(110) - 0.1) < 1e-12
    assert abs(s.lr_at(60) - 0.55) < 1e-12


def test_tiny_cnn_learns_bright_blob_vs_background():
    """End-to-end: a 2-class toy problem (bright square present or not) must be
    learned to >95% train accuracy with our layers + losses + Adam."""
    rng = np.random.default_rng(0)
    n = 128
    X = rng.normal(0, 0.3, (n, 1, 12, 12))
    y = rng.integers(0, 2, n)
    for i in np.where(y == 1)[0]:
        r, c = rng.integers(0, 8, 2)
        X[i, 0, r:r + 4, c:c + 4] += 1.5
    X, yb = B.asarray(X.astype(np.float32)), B.asarray(y)
    net = nn.Sequential(nn.Conv2d(1, 8, 3, 1, 1, seed=1), nn.BatchNorm2d(8), nn.ReLU(),
                        nn.MaxPool2d(2), nn.Conv2d(8, 8, 3, 1, 1, seed=2), nn.ReLU(),
                        nn.GlobalAvgPool2d(), nn.Linear(8, 2, seed=3, init="lecun"))
    opt = optim.Adam(net.parameters(), lr=0.02)
    for _ in range(60):
        opt.zero_grad()
        loss, g = L.softmax_cross_entropy(net.forward(X), yb)
        net.backward(g)
        opt.step()
    net.eval()
    acc = float((B.to_numpy(net.forward(X)).argmax(1) == y).mean())
    assert acc > 0.95, f"train accuracy {acc:.3f}, final loss {float(loss):.3f}"
