"""course/nn/sets.py: masked sum, masked max and the set NLL against loops written out by hand and against central
differences in float64; broken backward passes that the check has to catch (negative controls).

Every entry of every input is checked (n_samples above the input size), so a wrong gradient at one padded entry
or one empty set cannot hide among the sampled ones."""
import math

import numpy as np
import pytest

from course import backend as B
from course import nn
from course.gradcheck import all_ok, check_loss, check_module
from course.nn.sets import MaskedMax, MaskedSum, set_nll, set_nll_backward, set_nll_mean

ALL = 10_000      # n_samples: more than any input here, so every entry is checked
SIZES = (3, 0, 1, 4)   # members of four sets with room for 4: an empty set and a full one among them


def membership(sizes=SIZES, room=4):
    """(B, 1, P, 1) mask for x (B, M, P, W): set b holds its first sizes[b] entries."""
    m = np.arange(room)[None, :] < np.asarray(sizes)[:, None]
    return B.asarray(m[:, None, :, None])


def distinct(*shape, seed=0):
    """Values with pairwise gaps >= 0.01 in random order: no max is within reach of eps of a tie."""
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    return B.asarray((rng.permutation(n) * 0.01 - 0.005 * n).reshape(shape))


def padded_largest(x, mask):
    """x with every padded entry above every member: a backward that ignores the mask routes the max there."""
    xp = B.xp_of(x)
    return xp.where(xp.broadcast_to(mask, x.shape), x, x + 100.0)


class Bound(nn.Module):
    """A set operation with its mask fixed: the one-input module the gradient checker drives."""

    def __init__(self, op, mask):
        self.op, self.mask = op, mask

    def forward(self, x):
        return self.op.forward(x, self.mask)

    def backward(self, dout):
        return self.op.backward(dout)


def assert_ok(rows):
    assert all_ok(rows), "\n".join(str(r) for r in rows)


# ------------------------------------------------------------------------------------------- forward by hand
def test_masked_sum_and_max_by_hand():
    mask = membership()
    x = padded_largest(distinct(4, 3, 4, 5), mask)
    s = B.to_numpy(MaskedSum(2).forward(x, mask))
    mx = B.to_numpy(MaskedMax(2, empty=-7.0).forward(x, mask))
    xn = B.to_numpy(x)
    for b, n in enumerate(SIZES):
        for q in range(3):
            for w in range(5):
                members = [xn[b, q, i, w] for i in range(n)]
                assert math.isclose(s[b, q, w], sum(members), abs_tol=1e-12)
                assert mx[b, q, w] == (max(members) if members else -7.0)


def test_negative_axis_and_a_full_mask_shape():
    rng = np.random.default_rng(1)
    x = B.asarray(rng.standard_normal((2, 5, 3)))
    full = B.asarray(rng.random((2, 5, 3)) < 0.6)
    full[:, 0] = True
    assert np.allclose(B.to_numpy(MaskedSum(-2).forward(x, full)), (B.to_numpy(x) * B.to_numpy(full)).sum(1))
    want = np.where(B.to_numpy(full), B.to_numpy(x), -np.inf).max(1)
    assert np.allclose(B.to_numpy(MaskedMax(-2).forward(x, full)), want)


def test_max_ties_go_to_the_first_member_and_empty_sets_get_no_gradient():
    op = MaskedMax(1)
    x = B.asarray(np.array([[2.0, 5.0, 5.0, 1.0], [9.0, 9.0, 9.0, 9.0]]))
    mask = B.asarray(np.array([[True, True, True, False], [False, False, False, False]]))
    y = B.to_numpy(op.forward(x, mask))
    assert y.tolist() == [5.0, 0.0]
    dx = B.to_numpy(op.backward(B.asarray(np.array([1.0, 1.0]))))
    assert dx.tolist() == [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]


def test_set_nll_by_hand_and_a_uniform_row():
    rng = np.random.default_rng(2)
    z = rng.standard_normal((3, 6)) * 2
    valid = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1], [0, 1, 1, 0, 1, 0]], bool)
    pos = np.array([[0, 1, 0, 0, 0, 0], [1, 0, 0, 1, 1, 0], [0, 0, 1, 0, 1, 0]], bool)
    z[~valid] = 50.0  # padded entries far above the rest: they must not matter
    l, _ = set_nll(B.asarray(z), B.asarray(valid), B.asarray(pos))
    for n in range(3):
        tot = sum(math.exp(z[n, k]) for k in range(6) if valid[n, k])
        on = sum(math.exp(z[n, k]) for k in range(6) if pos[n, k])
        assert math.isclose(float(B.to_numpy(l)[n]), -math.log(on / tot), rel_tol=1e-12)
    flat, _ = set_nll(B.asarray(np.zeros((1, 6))), B.asarray(valid[1:2]), B.asarray(pos[1:2]))
    assert math.isclose(float(B.to_numpy(flat)[0]), math.log(6 / 3), rel_tol=1e-12)


def test_set_nll_refuses_a_row_without_positive_and_a_positive_outside_the_valid_entries():
    z = B.asarray(np.zeros((2, 3)))
    valid = B.asarray(np.array([[1, 1, 0], [1, 1, 1]], bool))
    with pytest.raises(ValueError):
        set_nll(z, valid, B.asarray(np.array([[1, 0, 0], [0, 0, 0]], bool)))
    with pytest.raises(ValueError):
        set_nll(z, valid, B.asarray(np.array([[0, 0, 1], [1, 0, 0]], bool)))


# ------------------------------------------------------------------------------------------------ gradients
def test_masked_sum_gradients():
    mask = membership()
    assert_ok(check_module(Bound(MaskedSum(2), mask), distinct(4, 3, 4, 5), n_samples=ALL))


def test_masked_max_gradients_with_padded_entries_above_the_members():
    mask = membership()
    assert_ok(check_module(Bound(MaskedMax(2), mask), padded_largest(distinct(4, 3, 4, 5), mask), n_samples=ALL))


def set_nll_case(seed=3):
    rng = np.random.default_rng(seed)
    z = B.asarray(rng.standard_normal((4, 7)) * 2)
    valid = B.asarray(np.arange(7)[None, :] < np.array([[7], [5], [3], [6]]))
    pos = B.asarray(np.array([[0, 0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0],
                              [0, 1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0]], bool))
    return z, valid, pos


def test_set_nll_gradients():
    z, valid, pos = set_nll_case()
    assert_ok(check_loss(set_nll_mean, z, valid, pos, n_samples=ALL))


def test_set_nll_backward_takes_any_upstream_gradient():
    z, valid, pos = set_nll_case(4)
    dl = B.asarray(np.array([0.5, -1.0, 2.0, 0.25]))

    def weighted(zz, valid, pos):
        l, cache = set_nll(zz, valid, pos)
        return (l * dl).sum(), set_nll_backward(dl, cache)
    assert_ok(check_loss(weighted, z, valid, pos, n_samples=ALL))


# ---------------------------------------------------------------------------------------- negative controls
class SumIgnoresMask(MaskedSum):
    def backward(self, dout):  # the padded entries get the gradient too
        xp = B.xp_of(dout)
        return xp.broadcast_to(xp.expand_dims(dout, self._ax), self._shape).copy()


class MaxIgnoresMask(MaskedMax):
    def backward(self, dout):  # routes to the largest entry of all, padded or not
        xp = B.xp_of(dout)
        idx, has, shape, ax = self._cache
        idx = self._x.argmax(axis=ax)
        return (xp.expand_dims(idx, ax) == xp.arange(shape[ax]).reshape(1, 1, -1, 1)) * xp.expand_dims(dout, ax)

    def forward(self, x, mask):
        self._x = x
        return super().forward(x, mask)


class MaxFeedsEmptySets(MaskedMax):
    def backward(self, dout):  # an empty set still sends its gradient to entry 0
        xp = B.xp_of(dout)
        idx, has, shape, ax = self._cache
        return (xp.expand_dims(idx, ax) == xp.arange(shape[ax]).reshape(1, 1, -1, 1)) * xp.expand_dims(dout, ax)


@pytest.mark.parametrize("op", [SumIgnoresMask(2), MaxIgnoresMask(2), MaxFeedsEmptySets(2)],
                         ids=["sum_ignores_mask", "max_ignores_mask", "max_feeds_empty_sets"])
def test_checker_catches_broken_set_pooling(op):
    mask = membership()
    x = padded_largest(distinct(4, 3, 4, 5), mask)
    assert not all_ok(check_module(Bound(op, mask), x, n_samples=ALL))


def test_checker_catches_broken_set_nll_gradients():
    z, valid, pos = set_nll_case()

    def softmax_over_all_entries(zz, valid, pos):  # padded entries left in the normaliser
        l, (p, q) = set_nll(zz, valid, pos)
        xp = B.xp_of(zz)
        e = xp.exp(zz - zz.max(1, keepdims=True))
        return l.mean(), (e / e.sum(1, keepdims=True) - q) / len(l)

    def first_positive_only(zz, valid, pos):  # one positive per row, as a plain cross-entropy would have it
        l, (p, q) = set_nll(zz, valid, pos)
        xp = B.xp_of(zz)
        first = xp.zeros_like(q)
        first[xp.arange(len(l)), pos.argmax(1)] = 1.0
        return l.mean(), (p - first) / len(l)

    for broken in (softmax_over_all_entries, first_positive_only):
        assert not all_ok(check_loss(broken, z, valid, pos, n_samples=ALL)), broken.__name__
