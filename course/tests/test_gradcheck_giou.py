"""A3: GIoU on the decoded method-4 box (course/centernet/giou.py, docs/methods/giou_decoded.md).

  - the decoding is inference's (course/centernet/decode.decode) and the targets decode to their own boxes
  - dL/d(dx, dy, t_h, t_r) against float64 central differences for overlapping, disjoint and nested boxes (the
    prediction inside the ground truth and around it), several seeds and sizes, every input >= 1e-2 px from a
    min/max kink
  - negative controls the same checker must reject: w's dependence on t_r forgotten, the t_h path through w
    forgotten, the stride R dropped from the centre, the 1/2 dropped from the size chain rule
  - at an exact tie (a shared edge, touching boxes) the gradient chosen lies between the one-sided derivatives
  - centernet_loss with giou > 0 against central differences over the whole output; giou = 0 is the old loss bit
    for bit, and so is train_centernet --giou 0; course/tools/recipe_check treats E2's runs (no giou key) as --giou 0
"""
import json

import numpy as np
import pytest

from course import backend as B
from course.centernet import giou as G
from course.centernet import loss as CL
from course.centernet.decode import decode
from course.centernet.model import H_ANCHOR, HEAT, KAPPA, N_OUT, OFF, R, SIZE
from course.centernet.targets import batch_targets, image_targets
from course.gradcheck import all_ok, check_loss
from course.nn import losses as L

MARGIN = 1e-2   # px: every compared edge pair and every intersection side is at least this far from its kink


@pytest.fixture(autouse=True)
def on_numpy():
    old = B.name()
    B.use("numpy")
    yield
    B.use(old)


def bits(a):
    return np.ascontiguousarray(B.to_numpy(a)).view(np.uint8).tobytes()


def assert_ok(rows):
    assert all_ok(rows), "\n".join(str(r) for r in rows)


def corners(v, i, j):
    return B.to_numpy(G.decode_cells(B.asarray(v), B.asarray(i), B.asarray(j))[0])


def kink_gap(p, g):
    """Smallest distance (px) of a pair to a min/max kink: equal edges, or an intersection side of 0."""
    same = np.abs(p - g).min(axis=1)
    iw = np.minimum(p[:, 2], g[:, 2]) - np.maximum(p[:, 0], g[:, 0])
    ih = np.minimum(p[:, 3], g[:, 3]) - np.maximum(p[:, 1], g[:, 1])
    return np.minimum(same, np.minimum(np.abs(iw), np.abs(ih)))


def gt_rows(rng, n):
    i, j = rng.integers(0, 30, n), rng.integers(0, 20, n)
    t = np.c_[rng.uniform(0, 1, (n, 2)), rng.uniform(np.log(20 / H_ANCHOR), np.log(90 / H_ANCHOR), n),
              rng.uniform(-0.3, 0.3, n)]
    return t, i, j


def regime(kind, seed, n):
    """(v, t, i, j) float64 with every pair of the named kind and away from the kinks."""
    rng = np.random.default_rng(seed)
    t, i, j = gt_rows(rng, n)
    v = np.empty_like(t)
    todo = np.ones(n, bool)
    for _ in range(200):
        m = int(todo.sum())
        if not m:
            break
        tt = t[todo]
        if kind == "overlap":
            d = np.c_[rng.uniform(-0.4, 0.4, (m, 2)), rng.uniform(-0.3, 0.3, (m, 2))]
        elif kind == "disjoint":     # 8-14 cells (32-56 px) to either side: beyond any player's width here
            d = np.c_[rng.choice([-1, 1], m) * rng.uniform(8, 14, m), rng.uniform(-0.5, 0.5, m),
                      rng.uniform(-0.3, 0.3, (m, 2))]
        elif kind == "contains":     # the prediction around the ground truth
            d = np.c_[rng.uniform(-0.1, 0.1, (m, 2)), rng.uniform(0.35, 0.7, m), rng.uniform(0.15, 0.4, m)]
        else:                        # "inside": the prediction inside the ground truth
            d = np.c_[rng.uniform(-0.1, 0.1, (m, 2)), -rng.uniform(0.35, 0.7, m), -rng.uniform(0.15, 0.4, m)]
        v[todo] = tt + d
        p, g = corners(v, i, j), corners(t, i, j)
        ok = kink_gap(p, g) > MARGIN
        iw = np.minimum(p[:, 2], g[:, 2]) - np.maximum(p[:, 0], g[:, 0])
        if kind == "overlap":
            ok &= (iw > 0) & (np.minimum(p[:, 3], g[:, 3]) - np.maximum(p[:, 1], g[:, 1]) > 0)
            ok &= ~(np.all(p[:, :2] < g[:, :2], 1) & np.all(p[:, 2:] > g[:, 2:], 1))   # partial, not nested
        elif kind == "disjoint":
            ok &= iw < 0
        elif kind == "contains":
            ok &= np.all(p[:, :2] < g[:, :2], 1) & np.all(p[:, 2:] > g[:, 2:], 1)
        else:
            ok &= np.all(p[:, :2] > g[:, :2], 1) & np.all(p[:, 2:] < g[:, 2:], 1)
        todo &= ~ok
    assert not todo.any(), f"{kind}: could not draw {int(todo.sum())} rows"
    w = np.random.default_rng(seed + 1).uniform(0.5, 1.0, n)
    return B.asarray(v), B.asarray(t), B.asarray(i), B.asarray(j), B.asarray(w)


KINDS = ("overlap", "disjoint", "contains", "inside")
CASES = [(k, s, n) for k in KINDS for s, n in ((485, 1), (486, 7), (487, 40))]


def fn(v, t, i, j, w, normalizer=3.0):
    return G.giou_on_cells(v, t, i, j, w, normalizer)


# ------------------------------------------------------------------------------ the decoding
def test_decoding_is_inferences():
    """decode_cells gives the boxes course/centernet/decode.decode reports for the same outputs."""
    rng = np.random.default_rng(0)
    out = np.full((1, N_OUT, 20, 30), -20.0)
    cells = [(2, 3), (2, 10), (9, 5), (15, 25), (6, 18)]                # (j, i), no two neighbours
    v = np.c_[rng.uniform(0, 1, (5, 2)), rng.uniform(-0.8, 0.8, (5, 2))]
    for k, (j, i) in enumerate(cells):
        out[0, HEAT, j, i] = 10.0 - k                                   # distinct scores: a fixed order
        out[0, OFF.start:SIZE.stop, j, i] = v[k]
    got = decode(B.asarray(out), thr=0.5, snap=False, cell_thr=None, nms_iou=None)[0]["boxes"]
    j, i = np.array(cells).T
    assert np.allclose(got, corners(v, i, j), rtol=0, atol=1e-9)


def test_targets_decode_to_their_boxes():
    boxes = np.array([[8, 6, 20, 34], [40, 20, 52, 50], [60, 2, 70, 26], [3.5, 40.25, 15.75, 77.5]])
    T = batch_targets([image_targets(boxes, None, None, None, 24, 24)])
    t = np.concatenate([T["off"], T["size"]], 1).astype(np.float64)
    got = corners(t, T["cells"][:, 2], T["cells"][:, 1])
    assert np.allclose(got, boxes, rtol=0, atol=1e-4)                  # float32 targets


def test_jacobian_by_hand_at_one_point():
    """The four columns of d(x1, y1, x2, y2)/d(dx, dy, t_h, t_r), each as decode_vjp sees it (one unit row)."""
    v = np.array([[0.3, 0.6, 0.2, -0.1]])
    _, h, w = G.decode_cells(v, np.array([4]), np.array([7]))
    h, w = float(h[0]), float(w[0])
    assert abs(h - H_ANCHOR * np.exp(0.2)) < 1e-12 and abs(w - KAPPA * h * np.exp(-0.1)) < 1e-12
    J = np.stack([G.decode_vjp(np.eye(4)[k:k + 1], np.array([h]), np.array([w]))[0] for k in range(4)])
    want = np.array([[R, 0, -w / 2, -w / 2],          # x1 = (i + dx) R - w/2
                     [0, R, -h / 2, 0],               # y1 = (j + dy) R - h/2
                     [R, 0, w / 2, w / 2],            # x2
                     [0, R, h / 2, 0]])               # y2
    assert np.allclose(J, want, rtol=0, atol=1e-12)


# ------------------------------------------------------------------------------ gradients
@pytest.mark.parametrize("kind,seed,n", CASES, ids=[f"{k}-{s}-{n}" for k, s, n in CASES])
def test_gradient(kind, seed, n):
    v, t, i, j, w = regime(kind, seed, n)
    assert_ok(check_loss(fn, v, t, i, j, w, n_samples=4 * n))


def test_nested_boxes_have_no_centre_gradient():
    """gradients.md §10.5 through this decoding: one box inside the other, sliding the centre changes nothing."""
    for kind in ("contains", "inside"):
        v, t, i, j, w = regime(kind, 3, 20)
        _, g = fn(v, t, i, j, w)
        assert float(np.abs(B.to_numpy(g)[:, :2]).max()) < 1e-12
        assert float(np.abs(B.to_numpy(g)[:, 2:]).min()) > 1e-6        # the size terms still move


def _mutant(kind):
    def vjp(g, h, w):
        lx1, ly1, lx2, ly2 = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
        d_tr = w / 2 * (lx2 - lx1)
        d_th = h / 2 * (ly2 - ly1) + d_tr
        d_dx, d_dy = R * (lx1 + lx2), R * (ly1 + ly2)
        if kind == "w_without_t_r":         # w = KAPPA h e^{t_r} treated as if it did not depend on t_r
            d_tr = 0 * d_tr
        elif kind == "t_h_only_through_h":  # the second path of t_h (through w) forgotten
            d_th = h / 2 * (ly2 - ly1)
        elif kind == "stride_dropped":      # cx = (i + dx) R differentiated as i + dx
            d_dx, d_dy = lx1 + lx2, ly1 + ly2
        elif kind == "half_dropped":        # d(w/2)/dt_r taken as w
            d_tr = w * (lx2 - lx1)
            d_th = h * (ly2 - ly1) + d_tr
        return np.stack([d_dx, d_dy, d_th, d_tr], axis=1)
    return vjp


MUTANTS = ("w_without_t_r", "t_h_only_through_h", "stride_dropped", "half_dropped")


@pytest.mark.parametrize("mutant", MUTANTS)
@pytest.mark.parametrize("kind", KINDS)
def test_checker_catches_broken_jacobian(monkeypatch, mutant, kind):
    v, t, i, j, w = regime(kind, 11, 12)
    assert_ok(check_loss(fn, v, t, i, j, w, n_samples=48))          # the same input passes with the real one
    monkeypatch.setattr(G, "decode_vjp", _mutant(mutant))
    rows = check_loss(fn, v, t, i, j, w, n_samples=48)
    if kind in ("contains", "inside") and mutant == "stride_dropped":
        assert all_ok(rows)    # nested: the true centre gradient is 0 (test above), so no scale on it is visible
    else:
        assert not all_ok(rows), f"{mutant} on {kind} went undetected"


def test_stride_mutant_is_caught_somewhere_on_nested_rows(monkeypatch):
    """Nested in x but partial in y: the centre's y gradient is nonzero and the dropped R shows."""
    v, t, i, j, w = regime("contains", 12, 12)
    v = v.copy()
    p, g = corners(v, i, j), corners(t, i, j)
    hp, hg = p[:, 3] - p[:, 1], g[:, 3] - g[:, 1]
    v[:, 1] += ((hp - hg) / 2 + 0.2 * hg) / R                          # slide down: p's top 0.2 h below g's top
    p = corners(v, i, j)
    assert (kink_gap(p, g) > MARGIN).all() and (p[:, 1] > g[:, 1]).all() and (p[:, 3] > g[:, 3]).all()
    assert (p[:, 0] < g[:, 0]).all() and (p[:, 2] > g[:, 2]).all()     # still around it in x
    assert_ok(check_loss(fn, v, t, i, j, w, n_samples=48))
    monkeypatch.setattr(G, "decode_vjp", _mutant("stride_dropped"))
    assert not all_ok(check_loss(fn, v, t, i, j, w, n_samples=48))


def test_perfect_box_is_a_minimum():
    v, t, i, j, w = regime("overlap", 5, 10)
    loss, g = fn(t.copy(), t, i, j, w)
    assert abs(float(loss)) < 1e-9 and float(np.abs(B.to_numpy(g)).max()) < 1e-9


def test_descent_on_the_gradient_finds_the_box():
    """Positive control of direction: gradient descent on L alone brings every box closer to its target. Slowly:
    once a box is nested its centre gets no gradient (§10.5), so it first has to shrink or grow out of it."""
    v, t, i, j, w = regime("overlap", 6, 20)
    v = v.copy()
    def per_box(v):    # 1 - GIoU of each box, from the definition (not from the code under test)
        return 2 - _giou(B.to_numpy(G.decode_cells(v, i, j)[0]), B.to_numpy(G.decode_cells(t, i, j)[0]))
    b0, lr = per_box(v), 0.5
    for _ in range(1000):
        _, g = fn(v, t, i, j, w, 1.0)
        v -= lr * g / B.to_numpy(w)[:, None]
        lr *= 0.996
    b1 = per_box(v)
    assert b0.sum() > 4.0 and b1.sum() < 0.1 * b0.sum() and (b1 < b0).all()


def _giou(p, g):
    """1 + GIoU per box (so 2 - this is the loss), straight from the definition."""
    iw = np.clip(np.minimum(p[:, 2], g[:, 2]) - np.maximum(p[:, 0], g[:, 0]), 0, None)
    ih = np.clip(np.minimum(p[:, 3], g[:, 3]) - np.maximum(p[:, 1], g[:, 1]), 0, None)
    I = iw * ih
    U = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]) + (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]) - I
    C = (np.maximum(p[:, 2], g[:, 2]) - np.minimum(p[:, 0], g[:, 0])) * \
        (np.maximum(p[:, 3], g[:, 3]) - np.minimum(p[:, 1], g[:, 1]))
    return 1 + I / U - (C - U) / C


@pytest.mark.parametrize("coord", range(4))
def test_tie_takes_a_subgradient_between_the_one_sided_derivatives(coord):
    """course/nn/losses.giou_loss uses strict comparisons: at p_k = g_k the min/max follow the ground truth and
    the prediction gets no derivative through them. For GIoU that value lies between the left and the right
    derivative (dL/dI < 0, dL/dC > 0: docs/methods/giou_decoded.md §5), i.e. it is a valid subgradient."""
    p = np.array([[10.0, 20.0, 30.0, 70.0]])
    g = np.array([[13.0, 24.0, 36.0, 77.0]])
    p[0, coord] = g[0, coord]                                          # an exact shared edge
    a = float(L.giou_loss(p, g, reduction="sum")[1][0, coord])
    e = 1e-6

    def at(x):
        q = p.copy()
        q[0, coord] = x
        return float(L.giou_loss(q, g, reduction="sum")[0])
    x = p[0, coord]
    right, left = (at(x + e) - at(x)) / e, (at(x) - at(x - e)) / e
    assert abs(right - left) > 1e-3                                    # it is a real kink
    assert min(left, right) - 1e-6 <= a <= max(left, right) + 1e-6, (left, a, right)


def test_touching_boxes_take_the_zero_overlap_side():
    p = np.array([[0.0, 0.0, 10.0, 30.0]])
    g = np.array([[10.0, 5.0, 22.0, 33.0]])                            # p's right edge on g's left edge: i_w = 0
    a = float(L.giou_loss(p, g, reduction="sum")[1][0, 2])
    e = 1e-6
    q = p.copy()
    q[0, 2] -= e
    left = (float(L.giou_loss(p, g, reduction="sum")[0]) - float(L.giou_loss(q, g, reduction="sum")[0])) / e
    assert abs(a - left) < 1e-6                                        # [i_w > 0] = 0: the disjoint side


# ------------------------------------------------------------------------------ in the CenterNet loss
BOXES = np.array([[8, 6, 20, 34], [12, 10, 22, 36], [40, 20, 52, 50], [60, 2, 70, 26]], float)


def batch():
    t = image_targets(BOXES, None, np.array([0, 0, 1, 2]), None, 16, 24)
    t2 = image_targets(BOXES[:2] + [4, 4, 4, 4], None, None, None, 16, 24)
    return {k: (B.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in batch_targets([t, t2]).items()}


def out_for(T, seed):
    """A random output whose decoded boxes at the target cells sit near (not on) the targets, kinks avoided."""
    rng = np.random.default_rng(seed)
    out = rng.standard_normal((2, N_OUT, 16, 24))
    b, j, i = (B.to_numpy(T["cells"])[:, k] for k in range(3))
    t = np.concatenate([B.to_numpy(T["off"]), B.to_numpy(T["size"])], 1).astype(np.float64)
    for _ in range(100):
        v = t + np.c_[rng.uniform(-0.4, 0.4, (len(t), 2)), rng.uniform(-0.3, 0.3, (len(t), 2))]
        if (kink_gap(corners(v, i, j), corners(t, i, j)) > MARGIN).all() and len(set(zip(b, j, i))) == len(b):
            break
    else:
        raise AssertionError("no kink-free draw")
    for k in range(4):
        out[b, OFF.start + k, j, i] = v[:, k]
    return B.asarray(out)


@pytest.mark.parametrize("seed,lam", [(485, 1.0), (486, 2.5), (487, 0.5)])
def test_centernet_loss_with_giou_gradient(seed, lam):
    T = batch()
    out = out_for(T, seed)

    def f(o):
        total, _, dout = CL.centernet_loss(o, T, {"giou": lam})
        return total, dout
    assert_ok(check_loss(f, out, n_samples=400))
    total, parts, dout = CL.centernet_loss(out, T, {"giou": lam})
    assert set(parts) == {"heat", "off", "size", "giou"}                  # no pose labels in this batch
    assert abs(float(total) - (parts["heat"] + parts["off"] + parts["size"] + lam * parts["giou"])) < 1e-9
    base_total, _, base = CL.centernet_loss(out, T)
    assert parts["giou"] > 0 and abs(float(total) - float(base_total) - lam * parts["giou"]) < 1e-9
    moved = set(np.argwhere(B.to_numpy(dout != base))[:, 1].tolist())
    assert moved <= set(range(OFF.start, SIZE.stop)) and {SIZE.start, SIZE.start + 1} <= moved   # box channels only


def test_centernet_loss_catches_the_t_r_mutant(monkeypatch):
    T = batch()
    out = out_for(T, 485)

    def f(o):
        total, _, dout = CL.centernet_loss(o, T, {"giou": 1.0})
        return total, dout
    monkeypatch.setattr(G, "decode_vjp", _mutant("w_without_t_r"))
    assert not all_ok(check_loss(f, out, n_samples=out.size))


def test_giou_zero_is_the_old_loss_bit_for_bit():
    T = batch()
    for seed in (0, 1, 2):
        out = B.asarray(np.random.default_rng(seed).standard_normal((2, N_OUT, 16, 24)).astype(np.float32))
        a = CL.centernet_loss(out, T)
        b = CL.centernet_loss(out, T, {"giou": 0.0})
        assert bits(a[0]) == bits(b[0]) and a[1] == b[1] and bits(a[2]) == bits(b[2]) and "giou" not in a[1]


def test_float32_matches_float64():
    """The training runs in float32 (the fast engine's outputs are float32 too)."""
    T = batch()
    out = out_for(T, 7)
    l64, p64, g64 = CL.centernet_loss(out, T, {"giou": 1.0})
    l32, p32, g32 = CL.centernet_loss(out.astype(np.float32), T, {"giou": 1.0})
    assert g32.dtype == np.float32 and abs(p32["giou"] - p64["giou"]) < 1e-5
    assert float(np.abs(B.to_numpy(g32) - B.to_numpy(g64)).max()) < 1e-5


def test_float32_limit_is_where_the_note_says():
    """giou_decoded.md §6, the float32 limit: one box against a ground truth at t = 0. At t_h = 18 the float32
    gradient is finite; at t_h = 28 the loss is still a finite 1.0 but the gradient is NaN (U^2, C^2 and dU C
    overflow), so only the optimiser's gradient-norm check can catch it; float64 stays finite there. If this test
    fails, the limit moved and the note must be rewritten."""
    def one(th, dt):
        v, t = np.array([[0.3, 0.4, th, 0.0]], dt), np.array([[0.5, 0.5, 0.0, 0.0]], dt)
        with np.errstate(over="ignore", invalid="ignore"):
            return G.giou_on_cells(v, t, np.array([10]), np.array([20]), np.ones(1, dt))
    loss, g = one(18.0, np.float32)
    assert np.isfinite(loss) and np.isfinite(B.to_numpy(g)).all()
    loss, g = one(28.0, np.float32)
    assert float(loss) == pytest.approx(1.0, abs=1e-6) and not np.isfinite(B.to_numpy(g)).all()
    loss, g = one(28.0, np.float64)
    assert np.isfinite(loss) and np.isfinite(B.to_numpy(g)).all()


def test_lambda_rounding_of_the_float32_weights_is_the_size_the_note_says():
    """giou_decoded.md §6 (T["w"] is float32): the per-player weight times lambda is formed in float32, so with a float64
    output parts["giou"] is off from the float64-weight value by at most one float32 rounding (< 6e-8 relative) when
    lambda is not a float32 number, and by exactly 0 for lambda = 1 (the preregistered value), 0.5 and 2.5 (the
    weights are 1 and 0.5, OCC2_WEIGHT). If this fails the note must be rewritten."""
    T = batch()
    assert T["w"].dtype == np.float32 and set(np.unique(B.to_numpy(T["w"])).tolist()) == {0.5, 1.0}
    out = out_for(T, 485)
    T64 = {**T, "w": T["w"].astype(np.float64)}
    rel = {}
    for lam in (1.0, 0.5, 2.5, 0.3, 0.1, 1.7):
        a = CL.centernet_loss(out, T, {"giou": lam})[1]["giou"]
        b = CL.centernet_loss(out, T64, {"giou": lam})[1]["giou"]
        rel[lam] = abs(a - b) / abs(b)
    assert rel[1.0] == rel[0.5] == rel[2.5] == 0.0
    assert all(0 < rel[lam] < 6e-8 for lam in (0.3, 0.1, 1.7))


# ------------------------------------------------------------------------------ train_centernet and recipe_check
def _train(root, out, steps, *extra):
    from course.tests.test_motion import train
    return train(root, out, steps, *extra)


def test_train_giou_zero_is_the_old_run_bit_for_bit(tmp_path):
    from course.tests.test_motion import export, npz
    root, _ = export(tmp_path / "d", np.random.default_rng(5))
    a = npz(_train(root, tmp_path / "old", 30) / "last.npz")
    b = npz(_train(root, tmp_path / "zero", 30, "--giou", "0") / "last.npz")
    c = npz(_train(root, tmp_path / "one", 30, "--giou", "1") / "last.npz")
    assert a.keys() == b.keys() and all(bits(a[k]) == bits(b[k]) for k in a)
    assert sum(bits(a[k]) != bits(c[k]) for k in a) > len(a) // 2
    logs = [[{k: v for k, v in json.loads(x).items() if k != "sec_per_step"}
             for x in (tmp_path / d / "log.jsonl").read_text().splitlines()] for d in ("old", "zero", "one")]
    assert logs[0] == logs[1] and all("giou" not in r for r in logs[0])
    assert all(r["giou"] > 0 for r in logs[2])
    assert json.loads((tmp_path / "one" / "config.json").read_text())["args"]["giou"] == 1.0


def test_recipe_check_reads_a_run_without_the_key_as_giou_zero(tmp_path):
    from course.tests.test_motion import export
    from course.tools import recipe_check as RC
    root, _ = export(tmp_path / "d", np.random.default_rng(6))
    _train(root, tmp_path / "r", 2)
    cfg = json.loads((tmp_path / "r" / "config.json").read_text())
    base = ["--data", str(root), "--parts", "train", "--val-parts", "", "--steps", "2", "--batch", "2", "--crop",
            "64", "--c", "8", "--head-c", "4", "--warmup", "5", "--log-every", "50", "--xp", "numpy", "--workers",
            "0", "--select", "none", "--out", str(tmp_path / "x")]
    assert cfg["args"]["giou"] == 0.0 and RC.differences(cfg, base) == []
    old = json.loads(json.dumps(cfg))
    del old["args"]["giou"]                               # an E2 run: made before the flag
    assert RC.differences(old, base) == []
    assert any(d.startswith("args.giou") for d in RC.differences(old, base + ["--giou", "1"]))
    assert any(d.startswith("args.giou") for d in RC.differences(cfg, base + ["--giou", "1"]))
    del old["args"]["bn_batches"]                         # other missing keys are still differences
    assert any(d.startswith("args.bn_batches") for d in RC.differences(old, base))
