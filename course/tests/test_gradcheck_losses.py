"""Loss gradients vs finite differences, plus value sanity checks."""
import numpy as np
import pytest

from course import backend as B
from course.gradcheck import all_ok, check_loss
from course.nn import losses as L
from course.nn.functional import log_softmax


def arr(x):
    return B.asarray(np.asarray(x, dtype=np.float64))


rng = np.random.default_rng(0)


def assert_ok(rows):
    assert all_ok(rows), "\n".join(str(r) for r in rows)


def test_softmax_ce():
    z = arr(rng.standard_normal((6, 4)) * 2)
    y = B.asarray(rng.integers(0, 4, 6))
    assert_ok(check_loss(L.softmax_cross_entropy, z, y))
    w = arr(rng.uniform(0.2, 2.0, 6))
    assert_ok(check_loss(L.softmax_cross_entropy, z, y, weight=w))
    loss, _ = L.softmax_cross_entropy(z, y)
    ref = -B.to_numpy(log_softmax(z, 1))[np.arange(6), B.to_numpy(y)].mean()
    assert abs(float(loss) - ref) < 1e-12


@pytest.mark.parametrize("pw", [1.0, 3.0])
def test_bce_with_logits(pw):
    z = arr(rng.standard_normal((5, 3)) * 3)
    t = arr(rng.uniform(0, 1, (5, 3)))
    assert_ok(check_loss(L.bce_with_logits, z, t, pos_weight=pw))
    w = arr(rng.uniform(0, 2, (5, 3)))
    assert_ok(check_loss(L.bce_with_logits, z, t, pos_weight=pw, weight=w, reduction="sum"))


def test_bce_extreme_logits_are_finite():
    z = arr([-800.0, -30.0, 0.0, 30.0, 800.0])
    t = arr([0, 1, 1, 0, 1])
    loss, g = L.bce_with_logits(z, t)
    assert np.isfinite(float(loss)) and np.all(np.isfinite(B.to_numpy(g)))


def test_focal():
    z = arr(rng.standard_normal(40) * 3)
    t = arr((rng.uniform(size=40) < 0.2).astype(float))
    assert_ok(check_loss(L.sigmoid_focal_loss, z, t, normalizer=3.0))
    assert_ok(check_loss(L.sigmoid_focal_loss, z, t, alpha=0.5, gamma=0.0))
    # gamma = 0, alpha = 0.5 reduces to half the (summed) BCE
    f, _ = L.sigmoid_focal_loss(z, t, alpha=0.5, gamma=0.0)
    b, _ = L.bce_with_logits(z, t, reduction="sum")
    assert abs(float(f) - 0.5 * float(b)) < 1e-10


def test_mse():
    p, t = arr(rng.standard_normal(7)), arr(rng.standard_normal(7))
    assert_ok(check_loss(L.mse, p, t))


def test_smooth_l1_away_from_beta():
    t = arr(rng.standard_normal(20))
    d = rng.choice([-1, 1], 20) * rng.choice([0.3, 0.6, 1.4, 2.5], 20)  # |d| != beta
    assert_ok(check_loss(L.smooth_l1, t + arr(d), t, beta=1.0))


def test_hinge_away_from_margin():
    y = arr(rng.choice([-1.0, 1.0], 30))
    m = rng.choice([-1, 1], 30) * rng.uniform(0.05, 1.5, 30)  # y*s - 1 = m, never 0
    s = (1 + arr(m)) * y
    assert_ok(check_loss(L.hinge, s, y))


def random_boxes(n, seed):
    r = np.random.default_rng(seed)
    xy = r.uniform(0, 20, (n, 2))
    wh = r.uniform(1, 10, (n, 2))
    return np.c_[xy, xy + wh]


def test_giou_gradients():
    p = arr(random_boxes(40, 1))
    g = arr(random_boxes(40, 2))
    assert_ok(check_loss(L.giou_loss, p, g, n_samples=160))
    # heavily overlapping pairs exercise the intersection terms
    g2 = p + arr(np.random.default_rng(3).uniform(-0.8, 0.8, (40, 4)))
    assert_ok(check_loss(L.giou_loss, p, g2, n_samples=160))


def test_giou_values():
    b = arr([[0.0, 0.0, 2.0, 2.0]])
    assert float(L.giou_loss(b, b)[0]) < 1e-8                      # identical -> 0
    far = arr([[100.0, 100.0, 102.0, 102.0]])
    assert 1.9 < float(L.giou_loss(b, far)[0]) < 2.0                # disjoint & far -> ~2
    half = arr([[1.0, 0.0, 3.0, 2.0]])                              # IoU = 2/6, C = U
    assert abs(float(L.giou_loss(b, half)[0]) - (1 - 1 / 3)) < 1e-8
