"""Layers the pitch-line network needs beyond course/nn (tensors are NCHW).

LeanConv2d         the convolution of course/nn/layers.Conv2d (same map, same derivatives), written for
                   full-resolution frames: the GEMM runs channel-first per image, Y[n] = W2 cols[n] with
                   cols[n] (C*kh*kw, Ho*Wo), so no transposing copy of the column matrix is made; backward
                   recomputes the columns from the cached input instead of keeping them; and the batch is
                   worked through in chunks, so one chunk's column matrix is the largest temporary.
                   (Caching every layer's columns, as Conv2d does, needs ~10 GB for this network at batch 6
                   on 1024x576 frames.)  With cols[n] as above and dY[n] as (F, Ho*Wo):
                     dW = sum_n dY[n] cols[n]^T,  db = sum dY,  dX[n] = col2im(W2^T dY[n]).
Resize             bilinear resize with align_corners=False (PyTorch's F.interpolate(mode="bilinear"),
                   OpenCV's INTER_LINEAR), any input and output size. Separable and linear:
                   y = A_h x A_w^T, so dx = A_h^T dy A_w (A: at most two non-zeros per row).
AdaptiveAvgPool2d  PyTorch's adaptive average pooling to b x b cells; cell i spans
                   floor(i H / b) .. ceil((i + 1) H / b) (cells may overlap). Also separable:
                   y = P_h x P_w^T, dx = P_h^T dy P_w.
concat / split     channel concatenation and its adjoint (the gradient is cut back into the pieces).

With course.engine on (or float16 inputs), LeanConv2d and the bilinear Resize run the engine's kernels
(course/engine: implicit-GEMM convolution, one-pass resize) instead of the code below, which stays the reference.

tests/test_pitchlines.py checks every backward here against central finite differences in float64,
LeanConv2d against course/nn Conv2d, Resize and AdaptiveAvgPool2d against loop implementations of the
PyTorch formulas, and has broken variants that the checker must reject.
"""
import math

import numpy as np

from course import backend as B
from course import engine
from course.nn.functional import col2im, conv_out_size, im2col
from course.nn.module import Module, Parameter

CHUNK_BYTES = 512 * 2 ** 20  # the column matrix of one chunk of the batch stays under this


class LeanConv2d(Module):
    """Cross-correlation, weight (F, C, kh, kw), zero padding `pad`, stride `stride`:
    Y[n,f,y,x] = sum_{c,i,j} W[f,c,i,j] Xpad[n,c,s*y+i,s*x+j] + b[f].
    init="torch": PyTorch's default for nn.Conv2d (kaiming_uniform_ with a=sqrt(5)), i.e. weights and
    bias uniform in +-1/sqrt(fan_in), drawn on the CPU with a seeded NumPy generator."""

    def __init__(self, c_in, c_out, k, stride=1, pad=0, bias=True, seed=0, dtype=np.float32,
                 chunk_bytes=CHUNK_BYTES):
        kh, kw = (k, k) if isinstance(k, int) else k
        rng = np.random.default_rng(seed)
        bound = 1.0 / math.sqrt(c_in * kh * kw)
        self.W = Parameter(B.asarray(rng.uniform(-bound, bound, (c_out, c_in, kh, kw)).astype(dtype)))
        self.b = Parameter(B.asarray(rng.uniform(-bound, bound, c_out).astype(dtype)), decay=False) if bias else None
        self.stride, self.pad, self.chunk_bytes = stride, pad, chunk_bytes

    def _pointwise(self):
        F, C, kh, kw = self.W.data.shape
        return kh == 1 and kw == 1 and self.stride == 1 and self.pad == 0

    def _cols(self, x):
        """x (n,C,H,W) -> columns (n, C*kh*kw, Ho*Wo); a view of x for a 1x1 stride-1 conv."""
        F, C, kh, kw = self.W.data.shape
        n = x.shape[0]
        if self._pointwise():
            return x.reshape(n, C, -1)
        return im2col(x, kh, kw, self.stride, self.pad).reshape(n, C * kh * kw, -1)

    def _chunk(self, x_shape):
        F, C, kh, kw = self.W.data.shape
        N, _, H, W = x_shape
        Ho, Wo = conv_out_size(H, kh, self.stride, self.pad), conv_out_size(W, kw, self.stride, self.pad)
        per_image = C * kh * kw * Ho * Wo * self.W.data.dtype.itemsize
        return Ho, Wo, max(1, min(N, self.chunk_bytes // max(per_image, 1)))

    def forward(self, x):
        if engine.active(x):  # the implicit-GEMM kernels (course/engine/conv.py); out_dtype: float32 logits
            from course.engine import conv as EC
            od = getattr(self, "out_dtype", None) if x.dtype == np.float16 else None
            return EC.layer_forward(self, x, out_dtype=od)
        self._eng_x = None
        xp = B.xp_of(x)
        F = self.W.data.shape[0]
        N = x.shape[0]
        Ho, Wo, nb = self._chunk(x.shape)
        W2 = self.W.data.reshape(F, -1)
        out = xp.empty((N, F, Ho * Wo), dtype=x.dtype)
        for n0 in range(0, N, nb):
            out[n0:n0 + nb] = xp.matmul(W2, self._cols(x[n0:n0 + nb]))
        if self.b is not None:
            out += self.b.data[:, None]
        self._x = x
        return out.reshape(N, F, Ho, Wo)

    def backward(self, dout):
        if getattr(self, "_eng_x", None) is not None:  # need_dx = False: the network's first layer
            from course.engine import conv as EC
            return EC.layer_backward(self, dout, need_dx=getattr(self, "need_dx", True))
        xp = B.xp_of(dout)
        x = self._x
        F, C, kh, kw = self.W.data.shape
        N, _, H, W = x.shape
        Ho, Wo, nb = self._chunk(x.shape)
        W2 = self.W.data.reshape(F, -1)
        d = dout.reshape(N, F, Ho * Wo)
        if self.b is not None:
            self.b.grad += d.sum(axis=(0, 2))
        dW2 = xp.zeros_like(W2)
        dx = xp.empty(x.shape, dtype=dout.dtype)
        for n0 in range(0, N, nb):
            dn = d[n0:n0 + nb]
            cols = self._cols(x[n0:n0 + nb])
            for i in range(dn.shape[0]):
                dW2 += dn[i] @ cols[i].T
            dcols = xp.matmul(W2.T, dn)
            if self._pointwise():
                dx[n0:n0 + nb] = dcols.reshape(-1, C, H, W)
            else:
                dx[n0:n0 + nb] = col2im(dcols.reshape(-1, C, kh, kw, Ho, Wo), (dn.shape[0], C, H, W),
                                        self.stride, self.pad)
        self.W.grad += dW2.reshape(self.W.data.shape)
        return dx


# ------------------------------------------------------------------------------ separable linear maps
def bilinear_matrix(n_in, n_out):
    """(n_out, n_in) float64: PyTorch's bilinear weights with align_corners=False and a given size
    (scale n_in / n_out; source index clamped at 0; the last pixel repeated past the end)."""
    A = np.zeros((n_out, n_in))
    scale = n_in / n_out
    for i in range(n_out):
        src = max((i + 0.5) * scale - 0.5, 0.0)
        i0 = min(int(math.floor(src)), n_in - 1)
        i1 = i0 + 1 if i0 < n_in - 1 else i0
        l1 = src - i0
        A[i, i0] += 1.0 - l1
        A[i, i1] += l1
    return A


def adaptive_pool_matrix(n_in, n_out):
    """(n_out, n_in) float64: PyTorch's adaptive average pooling, cell i over
    [floor(i n_in / n_out), ceil((i + 1) n_in / n_out))."""
    P = np.zeros((n_out, n_in))
    for i in range(n_out):
        a = (i * n_in) // n_out
        b = -((-(i + 1) * n_in) // n_out)
        P[i, a:b] = 1.0 / (b - a)
    return P


_MATS = {}


def _mat(kind, n_in, n_out, like):
    """The matrix on the array's backend and dtype (cached)."""
    xp = B.xp_of(like)
    key = (kind, n_in, n_out, np.dtype(like.dtype).str, xp.__name__)
    if key not in _MATS:
        m = bilinear_matrix(n_in, n_out) if kind == "bilinear" else adaptive_pool_matrix(n_in, n_out)
        _MATS[key] = xp.asarray(m.astype(like.dtype))
    return _MATS[key]


class _Separable(Module):
    """y = M_h x M_w^T over the last two axes; dx = M_h^T dy M_w."""
    kind = None

    def _forward(self, x, ho, wo):
        xp = B.xp_of(x)
        H, W = x.shape[-2:]
        self._in = (H, W, ho, wo)
        self._eng = self.kind == "bilinear" and engine.active(x)
        if self._eng:  # one gather pass each way (course/engine/resize.py), the same weights
            from course.engine import resize as ER
            return ER.forward(x, (ho, wo))
        Mh, Mw = _mat(self.kind, H, ho, x), _mat(self.kind, W, wo, x)
        t = x if W == wo and self.kind == "bilinear" else xp.matmul(x, Mw.T)
        return t if H == ho and self.kind == "bilinear" else xp.matmul(Mh, t)

    def backward(self, dout):
        xp = B.xp_of(dout)
        H, W, ho, wo = self._in
        if getattr(self, "_eng", False):
            from course.engine import resize as ER
            return ER.backward(dout, (H, W))
        Mh, Mw = _mat(self.kind, H, ho, dout), _mat(self.kind, W, wo, dout)
        t = dout if H == ho and self.kind == "bilinear" else xp.matmul(Mh.T, dout)
        return t if W == wo and self.kind == "bilinear" else xp.matmul(t, Mw)


class Resize(_Separable):
    """Bilinear resize to (ho, wo), align_corners=False. forward(x, size=(ho, wo)); a Resize built with
    `size` uses it when forward gets none."""
    kind = "bilinear"

    def __init__(self, size=None):
        self.size = size

    def forward(self, x, size=None):
        ho, wo = size or self.size
        return self._forward(x, ho, wo)


class AdaptiveAvgPool2d(_Separable):
    """Average pooling to b x b cells (PyTorch's adaptive_avg_pool2d)."""
    kind = "pool"

    def __init__(self, b):
        self.b = b

    def forward(self, x):
        return self._forward(x, self.b, self.b)


def concat(xs):
    """Channel concatenation; returns (y, sizes) with sizes for split()."""
    xp = B.xp_of(*xs)
    return xp.concatenate(xs, axis=1), [x.shape[1] for x in xs]


def split(dy, sizes):
    """Adjoint of concat: dy cut back into the pieces' channel ranges."""
    out, c = [], 0
    for s in sizes:
        out.append(dy[:, c:c + s])
        c += s
    return out
