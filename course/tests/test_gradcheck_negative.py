"""Negative controls: the checker must FAIL on deliberately wrong backward
passes. A gradient checker that never fails measures nothing."""
import numpy as np
import pytest

from course import backend as B
from course import nn
from course.gradcheck import all_ok, check_loss, check_module
from course.nn import losses as L


def randn(*shape, seed=0):
    return B.asarray(np.random.default_rng(seed).standard_normal(shape))


class BiasGradTwice(nn.Linear):
    def backward(self, dout):
        dx = super().backward(dout)
        self.b.grad += dout.reshape(-1, dout.shape[-1]).sum(0)  # counted twice
        return dx


class ConvFlippedKernel(nn.Conv2d):
    def backward(self, dout):  # uses the spatially flipped kernel for dX: a classic bug
        W = self.W.data
        self.W.data = W[:, :, ::-1, ::-1].copy()
        dx = super().backward(dout)
        self.W.data = W
        return dx


class BNMissingXhatTerm(nn.BatchNorm2d):
    def backward(self, dout):
        xhat, inv, axes, sh = self._cache
        self.gamma.grad += (dout * xhat).sum(axis=axes)
        self.beta.grad += dout.sum(axis=axes)
        g = self.gamma.data.reshape(sh) * inv.reshape(sh)
        m = dout.size // dout.shape[1]
        return g * (dout - dout.sum(axis=axes).reshape(sh) / m)  # "- xhat*mean(dy xhat)" dropped


class ReLULeaks(nn.ReLU):
    def backward(self, dout):
        return dout * self._mask + 1e-3 * dout  # tiny leak: 0.1% of the gradient


BROKEN = [
    ("linear_bias_twice", lambda: BiasGradTwice(5, 3, seed=1), lambda: randn(4, 5)),
    ("conv_flipped_kernel", lambda: ConvFlippedKernel(2, 3, 3, 1, 1, seed=2), lambda: randn(1, 2, 5, 5)),
    ("bn_missing_term", lambda: BNMissingXhatTerm(3), lambda: randn(4, 3, 3, 3) * 2 + 1),
    ("relu_small_leak", lambda: ReLULeaks(), lambda: randn(3, 4) + 0.0),
]


@pytest.mark.parametrize("name,make,data", BROKEN, ids=[b[0] for b in BROKEN])
def test_checker_catches_bug(name, make, data):
    assert not all_ok(check_module(make(), data())), f"{name}: bug went undetected"


def test_checker_catches_wrong_loss_gradient():
    def bce_wrong(z, t):
        loss, g = L.bce_with_logits(z, t)
        return loss, g * 1.001  # 0.1% scale error
    z = randn(6, 3)
    t = B.asarray(np.random.default_rng(1).uniform(0, 1, (6, 3)))
    assert not all_ok(check_loss(bce_wrong, z, t))
