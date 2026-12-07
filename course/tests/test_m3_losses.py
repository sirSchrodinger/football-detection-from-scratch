"""Method 3 (course/proposals/loss.py, course/nn/losses.diou_loss): gradients vs central finite differences in
float64, and negative controls (deliberately wrong derivatives the checker must catch)."""
import numpy as np
import pytest

from course import backend as B
from course.gradcheck import all_ok, check_loss
from course.nn import losses as L
from course.proposals import loss as PL
from course.proposals.labels import geometry_targets, rcnn_targets


def assert_ok(rows):
    assert all_ok(rows), "\n".join(str(r) for r in rows)


def arr(x):
    return B.asarray(np.asarray(x, np.float64))


def boxes(n, seed, lo=0, hi=40, wh=(4, 20)):
    r = np.random.default_rng(seed)
    xy = r.uniform(lo, hi, (n, 2))
    s = r.uniform(*wh, (n, 2))
    return np.c_[xy, xy + s]


def near(p, seed, jit=3.0):
    return p + np.random.default_rng(seed).uniform(-jit, jit, p.shape)


# ---------------------------------------------------------------- DIoU and weighted GIoU

def test_diou_gradient_overlapping_and_disjoint():
    p = boxes(40, 1)
    assert_ok(check_loss(L.diou_loss, arr(p), arr(near(p, 2)), n_samples=160))
    far = p + 80.0
    assert_ok(check_loss(L.diou_loss, arr(p), arr(far), n_samples=160, eps=1e-4))
    w = arr(np.random.default_rng(3).uniform(0.2, 2.0, 40))
    assert_ok(check_loss(L.diou_loss, arr(p), arr(near(p, 4)), weight=w, reduction="sum", n_samples=160))


def test_diou_values():
    b = arr([[0.0, 0.0, 2.0, 4.0]])
    assert float(L.diou_loss(b, b)[0]) < 1e-8
    inner = arr([[0.5, 1.0, 1.5, 3.0]])                    # same centre: DIoU = 1 - IoU
    assert abs(float(L.diou_loss(inner, b)[0]) - (1 - 2 / 8)) < 1e-8
    shifted = arr([[2.0, 0.0, 4.0, 4.0]])                  # touching: IoU 0, rho^2 = 4, c^2 = 16 + 16
    assert abs(float(L.diou_loss(shifted, b)[0]) - (1 + 4 / 32)) < 1e-8


def test_diou_restores_the_centre_gradient_giou_lacks():
    """gradients.md §10.5: under containment along x, GIoU has dL/dx1 + dL/dx2 = 0; DIoU does not."""
    p = arr([[0.0, 0.0, 10.0, 20.0]])
    g = arr([[1.0, 2.0, 4.0, 22.0]])                        # p contains g along x
    _, gg = L.giou_loss(p, g)
    _, gd = L.diou_loss(p, g)
    assert abs(float(gg[0, 0] + gg[0, 2])) < 1e-12
    assert abs(float(gd[0, 0] + gd[0, 2])) > 1e-3


def test_weighted_giou_gradient_and_unweighted_equal():
    p, g = boxes(30, 5), near(boxes(30, 5), 6)
    w = arr(np.random.default_rng(7).uniform(0.2, 2.0, 30))
    assert_ok(check_loss(L.giou_loss, arr(p), arr(g), weight=w, n_samples=120))
    a, ga = L.giou_loss(arr(p), arr(g))
    b, gb = L.giou_loss(arr(p), arr(g), weight=arr(np.ones(30)))
    assert abs(float(a) - float(b)) < 1e-14 and float(abs(ga - gb).max()) < 1e-14


def diou_missing_c2_term(p, g, reduction="mean", eps=1e-9, weight=None):
    """Broken on purpose: the enclosing diagonal treated as a constant."""
    loss, grad = L.diou_loss(p, g, reduction, eps, weight)
    xp = B.xp_of(p)
    x1, y1, x2, y2 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    cw = xp.maximum(x2, g[:, 2]) - xp.minimum(x1, g[:, 0])
    ch = xp.maximum(y2, g[:, 3]) - xp.minimum(y1, g[:, 1])
    ex, ey = (x1 + x2 - g[:, 0] - g[:, 2]) / 2, (y1 + y2 - g[:, 1] - g[:, 3]) / 2
    c2, rho2 = cw * cw + ch * ch + eps, ex * ex + ey * ey
    dc2 = xp.stack([-2 * cw * (x1 < g[:, 0]), -2 * ch * (y1 < g[:, 1]), 2 * cw * (x2 > g[:, 2]),
                    2 * ch * (y2 > g[:, 3])], 1)
    n = 1 if reduction == "sum" else p.shape[0]
    return loss, grad + (rho2 / c2 ** 2)[:, None] * dc2 / n    # undoes the -rho^2 dc^2 / c^4 term


def test_diou_negative_control():
    p = boxes(30, 8)
    assert not all_ok(check_loss(diou_missing_c2_term, arr(p), arr(near(p, 9, 6.0)), n_samples=120))


# ---------------------------------------------------------------- the decodings' chain rules

def through(decoder, backward, lossfn):
    """L(d) = lossfn(decoder(d), G), gradient by the hand-written chain rule."""
    def fn(d, P, G):
        b = decoder(P, d)
        l, gb = lossfn(b, G)
        return l, backward(P, d, gb)
    return fn


def test_rcnn_decoding_round_trip_and_chain_rule():
    P = boxes(40, 10, wh=(10, 30))
    G = near(P, 11, 4.0)
    t = rcnn_targets(P, G)
    assert np.abs(B.to_numpy(PL.decode_rcnn(arr(P), arr(t))) - G).max() < 1e-10
    d = arr(t + np.random.default_rng(12).normal(0, 0.1, t.shape))
    for lossfn in (L.giou_loss, L.diou_loss):
        assert_ok(check_loss(through(PL.decode_rcnn, PL.rcnn_backward, lossfn), d, arr(P), arr(G), n_samples=160))


def rcnn_backward_half_dropped(P, d, gb):
    g = PL.rcnn_backward(P, d, gb)
    g[:, 2:] *= 2                                           # the 1/2 of dx_{1,2}/dd_w = -+ G_w / 2 forgotten
    return g


def test_rcnn_chain_rule_negative_control():
    P = boxes(30, 13, wh=(10, 30))
    G = near(P, 14, 4.0)
    d = arr(rcnn_targets(P, G) + 0.1)
    assert not all_ok(check_loss(through(PL.decode_rcnn, rcnn_backward_half_dropped, L.giou_loss), d, arr(P), arr(G),
                                 n_samples=120))


KAPPA = 0.43


def test_geometry_decoding_round_trip_and_chain_rule():
    G = boxes(40, 15, wh=(10, 30))
    A = np.c_[(G[:, 0] + G[:, 2]) / 2 + 1.5, G[:, 3] - 2.0, (G[:, 3] - G[:, 1]) * 1.1]
    t = geometry_targets(A, G, KAPPA)
    assert np.abs(B.to_numpy(PL.decode_geometry(arr(A), arr(t), KAPPA)) - G).max() < 1e-10
    d = arr(t + np.random.default_rng(16).normal(0, 0.1, t.shape))
    dec = lambda A_, d_: PL.decode_geometry(A_, d_, KAPPA)
    bwd = lambda A_, d_, gb: PL.geometry_backward(A_, d_, gb, KAPPA)
    for lossfn in (L.giou_loss, L.diou_loss):
        assert_ok(check_loss(through(dec, bwd, lossfn), d, arr(A), arr(G), n_samples=160))


def test_geometry_chain_rule_negative_control():
    """-h L_y1 dropped from dL/dd_h: the height's effect on the box top forgotten."""
    G = boxes(30, 17, wh=(10, 30))
    A = np.c_[(G[:, 0] + G[:, 2]) / 2, G[:, 3], G[:, 3] - G[:, 1]]
    d = arr(geometry_targets(A, G, KAPPA) + 0.15)
    dec = lambda A_, d_: PL.decode_geometry(A_, d_, KAPPA)

    def bwd(A_, d_, gb):
        g = PL.geometry_backward(A_, d_, gb, KAPPA)
        h = A_[:, 2] * B.xp_of(d_).exp(d_[:, 2])
        g[:, 2] += h * gb[:, 1]
        return g
    assert not all_ok(check_loss(through(dec, bwd, L.giou_loss), d, arr(A), arr(G), n_samples=120))


# ---------------------------------------------------------------- the whole method-3 loss

def batch(n=24, seed=20):
    r = np.random.default_rng(seed)
    y = (np.arange(n) % 3 == 0).astype(np.int64)            # a third players
    P = boxes(n, seed + 1, wh=(10, 30))
    G = np.where(y[:, None] == 1, near(P, seed + 2, 3.0), P)
    t = np.where(y[:, None] == 1, rcnn_targets(P, G), 0.0)
    mean, std = t[y == 1].mean(0), t[y == 1].std(0) + 0.05
    out = r.normal(0, 1, (n, 6))
    # residuals of the normalised deltas away from the kinks of L1 (0) and smooth L1 (+-1)
    tn = (t - mean) / std
    res = r.choice([-1, 1], (n, 4)) * r.choice([0.3, 0.6, 1.4, 2.5], (n, 4))
    out[:, 2:] = np.where(y[:, None] == 1, tn + res, out[:, 2:])
    return arr(out), B.asarray(y), arr(t), arr(P), arr(G), mean, std


@pytest.mark.parametrize("kind", ["smoothl1", "l1", "giou", "diou", "none"])
def test_m3_loss_gradient(kind):
    out, y, t, P, G, mean, std = batch()

    def fn(o):
        l, _, g = PL.m3_loss(o, y, t, P, G, kind, mean, std, lam=0.7)
        return l, g
    rows = check_loss(fn, out, n_samples=144)
    assert_ok(rows)
    _, parts, g = PL.m3_loss(out, y, t, P, G, kind, mean, std)
    bg = B.to_numpy(y) == 0
    assert float(abs(B.to_numpy(g)[bg, 2:]).max()) == 0.0          # backgrounds get no box gradient
    assert parts["n_pos"] == (0 if kind == "none" else int((~bg).sum()))


def test_m3_loss_negative_control():
    """Box loss divided by the batch size instead of the number of players."""
    out, y, t, P, G, mean, std = batch()

    def wrong(o):
        l, _, g = PL.m3_loss(o, y, t, P, G, "smoothl1", mean, std)
        n_pos = int((B.to_numpy(y) == 1).sum())
        g = g.copy()
        g[:, 2:] *= n_pos / o.shape[0]
        return l, g
    assert not all_ok(check_loss(wrong, out, n_samples=144))


def test_ce_part_is_the_benchmark_loss():
    out, y, *_ = batch()
    l, parts, g = PL.m3_loss(out, y, kind="none")
    ref, gref = L.softmax_cross_entropy(out[:, :2], y)
    assert abs(float(l) - float(ref)) < 1e-14 and float(abs(g[:, :2] - gref).max()) < 1e-14
