"""tracking/solve/assign.py against brute force and against scipy's linear_sum_assignment (the implementation it
replaces, used here only as the reference).

Positive controls: the summed cost is the best over all permutations on hundreds of random small matrices
(square and rectangular, integer costs full of ties, forbidden +inf cells, large gate costs as train/ball/context
uses them, maximising as the tracker and the metrics do); the pairs are scipy's exactly, ties included, on those and
on larger matrices shaped like the tracker's; the errors are scipy's. Negative controls: a greedy matching, a
plausible wrong answer, fails the same brute-force check (the check can fail); a tie broken the other way is an
equally cheap assignment that the pair-by-pair comparison with scipy tells apart (the comparison can fail).
"""
import itertools

import numpy as np
import pytest

from tracking.solve.assign import linear_sum_assignment

scipy_opt = pytest.importorskip("scipy.optimize")


def brute(C):
    """The least summed cost over all one-to-one assignments of min(n_r, n_c) pairs, inf if none is finite."""
    C = np.asarray(C, float)
    if C.shape[0] > C.shape[1]:
        C = C.T
    nr, nc = C.shape
    best = np.inf
    for cols in itertools.permutations(range(nc), nr):
        best = min(best, C[np.arange(nr), list(cols)].sum())
    return best


def greedy(C):
    """The cheapest cell, then the cheapest among the rows and columns left, ...: not optimal in general."""
    C = np.array(C, float)
    rows, cols = [], []
    for _ in range(min(C.shape)):
        i, j = np.unravel_index(np.argmin(C), C.shape)
        rows.append(i)
        cols.append(j)
        C[i, :] = np.inf
        C[:, j] = np.inf
    return np.array(rows), np.array(cols)


def random_matrix(rng, nr, nc, kind):
    if kind == "ties":         # few distinct values: many optimal assignments
        C = rng.integers(0, 3, (nr, nc)).astype(float)
    elif kind == "float":
        C = rng.normal(size=(nr, nc))
    elif kind == "forbidden":  # +inf cells, sometimes too many for a complete assignment
        C = rng.integers(0, 5, (nr, nc)).astype(float)
        C[rng.random((nr, nc)) < 0.35] = np.inf
    elif kind == "gate":       # train/ball/context: distances, pairs beyond the gate at 1e6
        C = rng.uniform(0, 50, (nr, nc))
        C[rng.random((nr, nc)) < 0.5] = 1e6
    elif kind == "weights":    # the tracker / metrics: weights >= 0, 0 where gated, maximised
        C = np.where(rng.random((nr, nc)) < 0.4, np.round(rng.random((nr, nc)), 1), 0.0)
    return C


def same_as_scipy(C, maximize=False):
    """(ours, scipy's) results, or the two error messages."""
    try:
        ours = linear_sum_assignment(C, maximize=maximize)
    except ValueError as e:
        ours = ("error", str(e))
    try:
        ref = scipy_opt.linear_sum_assignment(C, maximize=maximize)
    except ValueError as e:
        ref = ("error", str(e))
    return ours, ref


@pytest.mark.parametrize("kind", ["ties", "float", "forbidden", "gate", "weights"])
def test_small_matrices_against_brute_force_and_scipy(kind):
    rng = np.random.default_rng(["ties", "float", "forbidden", "gate", "weights"].index(kind))
    n_cases = n_infeasible = 0
    for _ in range(300):
        nr, nc = rng.integers(1, 7, 2)
        C = random_matrix(rng, nr, nc, kind)
        maximize = kind == "weights"
        best = -brute(-C) if maximize else brute(C)
        ours, ref = same_as_scipy(C, maximize)
        if not np.isfinite(best):
            assert ours[0] == "error" and ref[0] == "error" and ours[1] == ref[1] == "cost matrix is infeasible"
            n_infeasible += 1
            continue
        r, c = ours
        assert r.dtype == np.int64 and c.dtype == np.int64 and len(r) == min(nr, nc)
        assert np.all(np.diff(r) > 0) and len(set(c.tolist())) == len(c)
        assert C[r, c].sum() == pytest.approx(best, rel=1e-12, abs=1e-12)
        assert np.array_equal(r, ref[0]) and np.array_equal(c, ref[1])
        n_cases += 1
    assert n_cases >= 150
    if kind == "forbidden":
        assert n_infeasible > 5   # the infeasible branch was exercised


@pytest.mark.parametrize("shape", [(20, 20), (25, 30), (30, 25), (60, 45), (8, 120)])
def test_larger_matrices_same_pairs_as_scipy(shape):
    """Tracker-like weights (sparse, ties at 0 and at equal IoUs), maximised; integer costs; floats."""
    rng = np.random.default_rng(shape[0] * 1000 + shape[1])
    for trial in range(40):
        kind = ("weights", "ties", "float", "gate")[trial % 4]
        C = random_matrix(rng, *shape, kind)
        for maximize in (False, True):
            ours, ref = same_as_scipy(C, maximize)
            assert np.array_equal(ours[0], ref[0]) and np.array_equal(ours[1], ref[1]), (kind, maximize)


def test_tracker_shaped_weights_same_pairs_as_scipy():
    """tracking/track/tracker.match: IoU-like similarities, gated, max(sim - gate, 0) maximised."""
    rng = np.random.default_rng(7)
    for _ in range(300):
        n_t, n_d = rng.integers(0, 30, 2)
        pos_t = rng.uniform(0, 400, (n_t, 2))
        pos_d = np.r_[pos_t[: n_d // 2] + rng.normal(0, 8, (min(n_d // 2, n_t), 2)), rng.uniform(0, 400, (n_d - min(n_d // 2, n_t), 2))]
        dist = np.hypot(*(pos_t[:, None, :] - pos_d[None, :, :]).transpose(2, 0, 1))
        sim = np.clip(1 - dist / 30.0, 0, 1)
        w = np.where(sim > 0.2, sim - 0.2, 0.0)
        ours, ref = same_as_scipy(w, True)
        assert np.array_equal(ours[0], ref[0]) and np.array_equal(ours[1], ref[1])


def test_constant_matrix_gives_the_identity():
    for shape in ((4, 4), (3, 5), (5, 3)):
        r, c = linear_sum_assignment(np.zeros(shape))
        assert np.array_equal(r, np.arange(min(shape))) and np.array_equal(c, np.arange(min(shape)))


def test_known_answers():
    C = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
    r, c = linear_sum_assignment(C)
    assert C[r, c].sum() == 5 and np.array_equal(c, [1, 0, 2])
    r, c = linear_sum_assignment(C, maximize=True)
    assert C[r, c].sum() == 11
    # rectangular, tall: every column gets the row that suits it, rows ascending
    r, c = linear_sum_assignment(np.array([[1.0, 9.0], [9.0, 1.0], [0.5, 8.0]]))
    assert np.array_equal(r, [1, 2]) and np.array_equal(c, [1, 0])
    # +inf forbids a pair; the only finite assignment is taken
    C = np.array([[np.inf, 1.0], [2.0, np.inf]])
    r, c = linear_sum_assignment(C)
    assert np.array_equal(c, [1, 0])


def test_errors_and_empty():
    for bad in (np.array([[1.0, np.nan]]), np.array([[1.0, -np.inf]])):
        with pytest.raises(ValueError, match="invalid numeric entries"):
            linear_sum_assignment(bad)
    with pytest.raises(ValueError, match="invalid numeric entries"):
        linear_sum_assignment(np.array([[1.0, np.inf]]), maximize=True)   # +inf maximised is -inf
    with pytest.raises(ValueError, match="infeasible"):
        linear_sum_assignment(np.array([[np.inf, np.inf], [1.0, 2.0]]))
    with pytest.raises(ValueError, match="2-D"):
        linear_sum_assignment(np.zeros(3))
    for shape in ((0, 3), (3, 0), (0, 0)):
        r, c = linear_sum_assignment(np.zeros(shape))
        assert r.shape == c.shape == (0,) and r.dtype == np.int64
    r, c = linear_sum_assignment([[True, False], [False, True]])   # bools and lists are matrices too
    assert np.array_equal(c, [1, 0])


def test_negative_control_greedy_fails_the_brute_force_check():
    """The brute-force check can fail: on these random matrices a greedy matching is often not optimal."""
    rng = np.random.default_rng(3)
    worse = 0
    for _ in range(100):
        C = rng.normal(size=(5, 5))
        r, c = greedy(C)
        worse += C[r, c].sum() > brute(C) + 1e-9
    assert worse > 20


def test_negative_control_a_tie_broken_otherwise_is_seen():
    """Two assignments equally cheap: the one found by searching the columns in the other order has the same
    cost but other pairs, so comparing pairs with scipy's (above) does test the tie rule, not only the cost."""
    C = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    r, c = linear_sum_assignment(C)
    rf, cf = linear_sum_assignment(C[:, ::-1])
    cf = C.shape[1] - 1 - cf
    assert C[r, c].sum() == C[rf, cf].sum() == 0.0
    assert not np.array_equal(c, cf)
    ref = scipy_opt.linear_sum_assignment(C)
    assert np.array_equal(c, ref[1]) and not np.array_equal(cf, ref[1])
