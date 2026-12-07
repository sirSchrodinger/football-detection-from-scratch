"""Layers with hand-derived backward passes (tensors are NCHW).

Each docstring states the forward map and the derivative that backward
implements; tests/test_gradcheck_layers.py checks every one of them against
central finite differences in float64.
"""
import math

import numpy as np

from course import backend as B
from course import engine
from course.nn.functional import col2im, conv_out_size, im2col, sigmoid
from course.nn.module import Module, Parameter


def _std(fan_in, init):
    if init == "he":      # ReLU-family layers
        return math.sqrt(2.0 / fan_in)
    if init == "lecun":   # linear / sigmoid outputs
        return math.sqrt(1.0 / fan_in)
    raise ValueError(init)


class Linear(Module):
    """y = x W + b, W: (in, out); leading dims of x are batch dims.
    dW = x^T dy,  db = sum_n dy,  dx = dy W^T."""

    def __init__(self, n_in, n_out, bias=True, init="he", seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.W = Parameter(B.randn(rng, (n_in, n_out), dtype) * _std(n_in, init))
        self.b = Parameter(B.xp.zeros(n_out, dtype=dtype), decay=False) if bias else None

    def forward(self, x):
        self._x = x
        y = x @ self.W.data
        return y + self.b.data if self.b is not None else y

    def backward(self, dout):
        x2 = self._x.reshape(-1, self._x.shape[-1])
        d2 = dout.reshape(-1, dout.shape[-1])
        self.W.grad += x2.T @ d2
        if self.b is not None:
            self.b.grad += d2.sum(0)
        return dout @ self.W.data.T


class Conv2d(Module):
    """Cross-correlation with weight (F, C, kh, kw) via im2col + one GEMM.
    Y[n,f,y,x] = sum_{c,i,j} W[f,c,i,j] Xpad[n,c,s*y+i,s*x+j] + b[f]
    With cols2 = im2col rows (N*Ho*Wo, C*kh*kw) and dY2 = dY as (N*Ho*Wo, F):
      dW = dY2^T cols2,  db = sum dY2,  dX = col2im(dY2 W2)."""

    def __init__(self, c_in, c_out, k, stride=1, pad=0, bias=True, init="he", seed=0,
                 dtype=np.float32):
        kh, kw = (k, k) if isinstance(k, int) else k
        rng = np.random.default_rng(seed)
        self.W = Parameter(B.randn(rng, (c_out, c_in, kh, kw), dtype) * _std(c_in * kh * kw, init))
        self.b = Parameter(B.xp.zeros(c_out, dtype=dtype), decay=False) if bias else None
        self.stride, self.pad = stride, pad

    def _pointwise(self):
        F, C, kh, kw = self.W.data.shape
        return kh == 1 and kw == 1 and self.stride == 1 and self.pad == 0

    def forward(self, x):
        self._cache = None
        if engine.active(x):  # implicit-GEMM kernels (course/engine/conv.py); the code below is the reference
            from course.engine import conv as EC
            od = getattr(self, "out_dtype", None) if x.dtype == np.float16 else None
            return EC.layer_forward(self, x, out_dtype=od)
        F, C, kh, kw = self.W.data.shape
        N, _, H, W = x.shape
        s, p = self.stride, self.pad
        Ho, Wo = conv_out_size(H, kh, s, p), conv_out_size(W, kw, s, p)
        if self._pointwise():
            cols2 = x.transpose(0, 2, 3, 1).reshape(-1, C)
        else:
            cols2 = im2col(x, kh, kw, s, p).transpose(0, 4, 5, 1, 2, 3).reshape(N * Ho * Wo, C * kh * kw)
        out2 = cols2 @ self.W.data.reshape(F, -1).T
        if self.b is not None:
            out2 += self.b.data
        self._cache = (cols2, x.shape, Ho, Wo)
        return out2.reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)

    def backward(self, dout):
        if self._cache is None:
            from course.engine import conv as EC
            return EC.layer_backward(self, dout, need_dx=getattr(self, "need_dx", True))
        cols2, xs, Ho, Wo = self._cache
        F, C, kh, kw = self.W.data.shape
        d2 = dout.transpose(0, 2, 3, 1).reshape(-1, F)
        self.W.grad += (d2.T @ cols2).reshape(self.W.data.shape)
        if self.b is not None:
            self.b.grad += d2.sum(0)
        dcols2 = d2 @ self.W.data.reshape(F, -1)
        if self._pointwise():
            return dcols2.reshape(xs[0], Ho, Wo, C).transpose(0, 3, 1, 2)
        dcols = dcols2.reshape(xs[0], Ho, Wo, C, kh, kw).transpose(0, 3, 4, 5, 1, 2)
        return col2im(dcols, xs, self.stride, self.pad)


class MaxPool2d(Module):
    """y = max over each k x k window (stride s, padding p: positions outside the
    image take no part, as PyTorch's max_pool2d; the input is padded with -inf).
    Backward routes each window's upstream gradient to its argmax (first
    index on ties); overlapping windows accumulate through col2im.
    On the engine: course/engine/pool.py (kernels/pool.cu), the same rule."""

    def __init__(self, k=2, stride=None, pad=0):
        self.k, self.stride, self.pad = k, stride or k, pad

    def forward(self, x):
        xp = B.xp_of(x)
        k, s, p = self.k, self.stride, getattr(self, "pad", 0)
        self._eng = engine.active(x)
        if self._eng:
            from course.engine import pool as EP
            y, arg = EP.forward(x, k, s, p)
            self._cache = (arg, x.shape)
            return y
        N, C, H, W = x.shape
        if p == 0 and k == s and H % k == 0 and W % k == 0:  # non-overlapping fast path
            win = (x.reshape(N, C, H // k, k, W // k, k)
                   .transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H // k, W // k, k * k))
            idx = win.argmax(-1)
            self._cache = (True, idx, x.shape)
            return xp.take_along_axis(win, idx[..., None], -1)[..., 0]
        if p:
            x = xp.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), constant_values=-np.inf)
        win = im2col(x, k, k, s, 0)
        Ho, Wo = win.shape[-2:]
        win = win.reshape(N, C, k * k, Ho, Wo)
        idx = win.argmax(2)
        self._cache = (False, idx, x.shape)
        return xp.take_along_axis(win, idx[:, :, None], 2)[:, :, 0]

    def backward(self, dout):
        xp = B.xp_of(dout)
        k, s, p = self.k, self.stride, getattr(self, "pad", 0)
        if getattr(self, "_eng", False):
            from course.engine import pool as EP
            arg, xs = self._cache
            return EP.backward(dout, arg, xs, k, s, p)
        fast, idx, xs = self._cache
        N, C, H, W = xs
        if fast:
            hot = idx[..., None] == xp.arange(k * k)
            dwin = hot * dout[..., None]
            return (dwin.reshape(N, C, H // k, W // k, k, k)
                    .transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H, W))
        Ho, Wo = idx.shape[-2:]
        hot = idx[:, :, None] == xp.arange(k * k).reshape(1, 1, -1, 1, 1)
        dwin = hot * dout[:, :, None]
        dx = col2im(dwin.reshape(N, C, k, k, Ho, Wo), xs, s, 0)
        return dx[:, :, p:H - p, p:W - p] if p else dx


class GlobalAvgPool2d(Module):
    """y[n,c] = mean_{h,w} x[n,c,h,w];  dx = dy / (H W) broadcast."""

    def forward(self, x):
        self._shape = x.shape
        return x.mean(axis=(2, 3))

    def backward(self, dout):
        xp = B.xp_of(dout)
        H, W = self._shape[2:]
        return xp.broadcast_to(dout[:, :, None, None] / (H * W), self._shape).copy()


class BatchNorm(Module):
    """Normalises over every axis except channel axis 1 (N,C) or (N,C,H,W).
    Train: xhat = (x - mu_B)/sqrt(var_B + eps), y = gamma xhat + beta.
    With m elements per channel:
      dgamma = sum dy xhat,  dbeta = sum dy,
      dx = gamma/sqrt(var+eps) * (dy - mean(dy) - xhat mean(dy xhat)).
    Eval uses running statistics (constants), so dx = gamma dy / sqrt(rv+eps).
    Running variance uses the unbiased estimate, as is conventional."""
    _buffers = ("running_mean", "running_var")

    def __init__(self, c, momentum=0.1, eps=1e-5, dtype=np.float32):
        xp = B.xp
        self.gamma = Parameter(xp.ones(c, dtype=dtype), decay=False)
        self.beta = Parameter(xp.zeros(c, dtype=dtype), decay=False)
        self.running_mean = xp.zeros(c, dtype=dtype)
        self.running_var = xp.ones(c, dtype=dtype)
        self.momentum, self.eps = momentum, eps

    def forward(self, x):
        self._fused = None
        if x.ndim == 4 and engine.active(x):  # statistics + normalise (+ the next activation) in one pass each
            from course.engine import bn as EB
            y, self._fused = EB.forward(self, x, getattr(self, "fuse_act", None))
            return y
        xp = B.xp_of(x)
        axes = (0,) + tuple(range(2, x.ndim))
        sh = (1, -1) + (1,) * (x.ndim - 2)
        if self.training:
            mu, var = x.mean(axis=axes), x.var(axis=axes)
            m = x.size // x.shape[1]
            a = self.momentum
            self.running_mean = (1 - a) * self.running_mean + a * mu
            self.running_var = (1 - a) * self.running_var + a * var * (m / max(m - 1, 1))
        else:
            mu, var = self.running_mean, self.running_var
        inv = 1.0 / xp.sqrt(var + self.eps)
        xhat = (x - mu.reshape(sh)) * inv.reshape(sh)
        self._cache = (xhat, inv, axes, sh)
        return self.gamma.data.reshape(sh) * xhat + self.beta.data.reshape(sh)

    def backward(self, dout):
        if getattr(self, "_fused", None) is not None:
            from course.engine import bn as EB
            dx, _ = EB.backward(dout, self._fused)
            self._fused = None
            return dx
        xhat, inv, axes, sh = self._cache
        self.gamma.grad += (dout * xhat).sum(axis=axes)
        self.beta.grad += dout.sum(axis=axes)
        g = self.gamma.data.reshape(sh) * inv.reshape(sh)
        if not self.training:
            return dout * g
        m = dout.size // dout.shape[1]
        s1 = dout.sum(axis=axes).reshape(sh) / m
        s2 = (dout * xhat).sum(axis=axes).reshape(sh) / m
        return g * (dout - s1 - xhat * s2)


BatchNorm1d = BatchNorm
BatchNorm2d = BatchNorm


class _EngineAct(Module):
    """On the engine an activation is one elementwise kernel each way, or nothing at all when the batch norm in
    front of it applies it (fused_into_bn, set by course.engine.fuse); the reference arithmetic is the subclass's."""
    kind = None

    def _eng_forward(self, x):
        self._eng = engine.active(x)
        if not self._eng:
            return None
        if getattr(self, "fused_into_bn", False):
            return x
        from course.engine import bn as EB
        self._xe = x
        return EB.act_forward(x, self.kind)

    def _eng_backward(self, dout):
        if getattr(self, "fused_into_bn", False):
            return dout
        from course.engine import bn as EB
        x, self._xe = self._xe, None
        return EB.act_backward(dout, x, self.kind)


class ReLU(_EngineAct):
    """y = max(x, 0);  dx = dy [x > 0]."""
    kind = "relu"

    def forward(self, x):
        y = self._eng_forward(x)
        if y is not None:
            return y
        self._mask = x > 0
        return x * self._mask

    def backward(self, dout):
        if getattr(self, "_eng", False):
            return self._eng_backward(dout)
        return dout * self._mask


class LeakyReLU(Module):
    """y = x if x > 0 else a x;  dx = dy (1 if x > 0 else a)."""

    def __init__(self, slope=0.1):
        self.slope = slope

    def forward(self, x):
        self._pos = x > 0
        return B.xp_of(x).where(self._pos, x, self.slope * x)

    def backward(self, dout):
        return B.xp_of(dout).where(self._pos, dout, self.slope * dout)


class Sigmoid(Module):
    """y = 1/(1+e^-x);  dx = dy y (1-y)."""

    def forward(self, x):
        self._y = sigmoid(x)
        return self._y

    def backward(self, dout):
        return dout * self._y * (1 - self._y)


class Tanh(Module):
    """y = tanh x;  dx = dy (1 - y^2)."""

    def forward(self, x):
        self._y = B.xp_of(x).tanh(x)
        return self._y

    def backward(self, dout):
        return dout * (1 - self._y * self._y)


class SiLU(_EngineAct):
    """y = x sigmoid(x);  dx = dy s (1 + x (1 - s)) with s = sigmoid(x)."""
    kind = "silu"

    def forward(self, x):
        y = self._eng_forward(x)
        if y is not None:
            return y
        self._x, self._s = x, sigmoid(x)
        return x * self._s

    def backward(self, dout):
        if getattr(self, "_eng", False):
            return self._eng_backward(dout)
        s = self._s
        return dout * s * (1 + self._x * (1 - s))


class Flatten(Module):
    def forward(self, x):
        self._shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self._shape)


class Upsample(Module):
    """Nearest-neighbour upsampling by an integer factor f.
    dx[n,c,h,w] = sum of dy over the f x f block that copied x[n,c,h,w]."""

    def __init__(self, f=2):
        self.f = f

    def forward(self, x):
        self._shape = x.shape
        return x.repeat(self.f, axis=2).repeat(self.f, axis=3)

    def backward(self, dout):
        N, C, H, W = self._shape
        f = self.f
        if dout.dtype == np.float16:  # the f x f sums in float32
            return dout.reshape(N, C, H, f, W, f).sum(axis=(3, 5), dtype=np.float32).astype(np.float16)
        return dout.reshape(N, C, H, f, W, f).sum(axis=(3, 5))


class Dropout(Module):
    """Inverted dropout: y = x m / (1-p), m ~ Bernoulli(1-p); identity in eval."""

    def __init__(self, p=0.5):
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            self._mask = None
            return x
        xp = B.xp_of(x)
        self._mask = (xp.random.random(x.shape) >= self.p).astype(x.dtype) / (1 - self.p)
        return x * self._mask

    def backward(self, dout):
        return dout if self._mask is None else dout * self._mask


class Identity(Module):
    def forward(self, x):
        return x

    def backward(self, dout):
        return dout
