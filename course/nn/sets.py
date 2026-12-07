"""Operations over sets of different sizes, padded to one size and marked by a mask.

A batch of sets is stored padded: the set axis of x has room for the largest set, and a boolean mask that
broadcasts against x is True on the real members. Padded entries take no part in any value and receive zero
gradient. The ball context prior of the product (halisaha/nets/context_prior.py) pools a frame's players with
MaskedSum and MaskedMax (DeepSets) and trains on set_nll: a softmax over a frame's grid cells in which several
cells may hold the ball, and frames of different shapes have different numbers of cells.

Forward maps and the derivatives the backward passes implement:

  MaskedSum  y = sum_i m_i x_i                              dx_i = m_i dy
  MaskedMax  y = max of x_i over the members i;             dx_i = dy at the first maximal member, 0 elsewhere;
             y = `empty` for a set without members          no gradient for such a set
  set_nll    per row n, V its valid entries, P its positives (P a non-empty subset of V):
             l_n = logsumexp_{k in V} z_nk - logsumexp_{k in P} z_nk      (-log of the softmax mass on P)
             dl_n/dz_nk = softmax_V(z_n)_k - softmax_P(z_n)_k             (each softmax 0 outside its own set)

The max is not differentiable where two members tie; MaskedMax then sends the gradient to the lowest index, the
index argmax returns (PyTorch's max(dim) routes its gradient the same way, to the index it returns).
course/tests/test_sets.py checks every map against loops written out by hand and every derivative against
central differences in float64, with broken backward passes the check has to catch.
"""
from course import backend as B
from course.nn.module import Module


def _one_hot(idx, axis, n, xp):
    """idx (the shape of x without `axis`) as a one-hot along a new axis `axis` of length n."""
    shape = [1] * (idx.ndim + 1)
    shape[axis] = n
    return xp.expand_dims(idx, axis) == xp.arange(n).reshape(shape)


class MaskedSum(Module):
    """y = sum of the members of x along the set axis: y = sum_i m_i x_i;  dx_i = m_i dy."""

    def __init__(self, axis):
        self.axis = axis

    def forward(self, x, mask):
        self._ax, self._shape, self._mask = self.axis % x.ndim, x.shape, mask
        return (x * mask).sum(axis=self._ax)

    def backward(self, dout):
        xp = B.xp_of(dout)
        g = xp.expand_dims(dout, self._ax) * self._mask
        return g if g.shape == self._shape else xp.broadcast_to(g, self._shape).copy()


class MaskedMax(Module):
    """y = the largest member of x along the set axis, `empty` for a set without members.
    dx_i = dy at the first maximal member i (lowest index on ties), 0 at every other entry and for empty sets."""

    def __init__(self, axis, empty=0.0):
        self.axis, self.empty = axis, empty

    def forward(self, x, mask):
        xp = B.xp_of(x)
        ax = self.axis % x.ndim
        member = xp.broadcast_to(mask, x.shape)
        xm = xp.where(member, x, -xp.inf)
        idx = xm.argmax(axis=ax)                      # first maximum: the members' own on any set with members
        y = xp.take_along_axis(xm, xp.expand_dims(idx, ax), ax).squeeze(ax)
        has = member.any(axis=ax)
        self._cache = (idx, has, x.shape, ax)
        return xp.where(has, y, self.empty).astype(x.dtype, copy=False)

    def backward(self, dout):
        xp = B.xp_of(dout)
        idx, has, shape, ax = self._cache
        return _one_hot(idx, ax, shape[ax], xp) * xp.expand_dims(xp.where(has, dout, 0), ax)


def _masked_log_softmax(z, mask, xp):
    """(logsumexp over the masked entries of each row, the softmax over them: 0 outside the mask)."""
    zm = xp.where(mask, z, -xp.inf)
    m = zm.max(axis=1, keepdims=True)
    e = xp.exp(zm - m)
    s = e.sum(axis=1, keepdims=True)
    return (m + xp.log(s))[:, 0], e / s


def set_nll(z, valid, pos):
    """Per row of logits z (N, K): l_n = -log of the softmax mass the positives hold, the softmax taken over the
    row's valid entries only (padded entries take no part).
        l_n = logsumexp_{k valid} z_nk - logsumexp_{k pos} z_nk
        dl_n/dz_nk = p_nk - q_nk,  p the softmax over the valid entries, q the softmax over the positives
    valid, pos: boolean (N, K). Positives are a set (an entry counts once) inside the valid entries, and every row
    needs one; ValueError otherwise. Returns (l (N,), cache); set_nll_backward(dl, cache) gives dL/dz."""
    xp = B.xp_of(z)
    if not bool(pos.any(axis=1).all()):
        raise ValueError("set_nll: a row without a positive entry")
    if bool((pos & ~valid).any()):
        raise ValueError("set_nll: a positive entry outside its row's valid entries")
    lse_v, p = _masked_log_softmax(z, valid, xp)
    lse_p, q = _masked_log_softmax(z, pos, xp)
    return lse_v - lse_p, (p, q)


def set_nll_backward(dl, cache):
    """dL/dz from dL/dl (N,): (p - q) dl_n per row."""
    p, q = cache
    return (p - q) * dl[:, None]


def set_nll_mean(z, valid, pos):
    """The mean of set_nll over the rows and its gradient, in course.nn.losses' form: (loss, dL/dz)."""
    l, cache = set_nll(z, valid, pos)
    n = l.shape[0]
    return l.mean(), set_nll_backward(B.xp_of(z).full(n, 1.0 / n, dtype=z.dtype), cache)
