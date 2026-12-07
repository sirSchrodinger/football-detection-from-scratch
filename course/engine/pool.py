"""Max pooling with padding, forward and backward (kernels/pool.cu), as PyTorch's F.max_pool2d(x, k, s, p).

    y[n,c,oy,ox] = max over the k x k window at (oy s - p, ox s - p), positions outside the image left out
    dx[n,c,iy,ix] = sum of dy over the windows whose (first, in scan order) maximum is (iy, ix)

The reference is course/nn/layers.MaxPool2d(k, stride, pad) (im2col over a -inf padded input, argmax, col2im);
tests/test_engine_pool.py checks the kernels against it (float32, exact: a max-pool only copies and adds), against
central differences (float64) and with a broken variant that must fail.

peaks(x) is decoding's local-maximum test, max_pool2d(x, 3, 1, 1) == x, with no backward.
"""
import numpy as np

from course import backend as B
from course.engine import cuda as EC


def out_size(n, k, s, p):
    return (n + 2 * p - k) // s + 1


def forward(x, k, s, p):
    """(y, arg) for x (N, C, H, W) float16/32/64 on CuPy; arg (uint8) is what backward needs."""
    xp = B.xp_of(x)
    x = xp.ascontiguousarray(x)
    if k > 15 or p > k // 2:
        raise ValueError(f"max-pool {k}x{k} p{p}: k <= 15 and p <= k // 2 (as PyTorch)")
    N, C, H, W = x.shape
    Ho, Wo = out_size(H, k, s, p), out_size(W, k, s, p)
    y = xp.empty((N, C, Ho, Wo), dtype=x.dtype)
    arg = xp.empty((N, C, Ho, Wo), dtype=np.uint8)
    total = y.size
    EC.kernel("pool.cu", f"eng::maxpool_fwd<{EC.ctype(x.dtype)}>")(
        EC.flat_grid(total, 2), (EC.THREADS,), (x, y, arg) + EC.i32(H, W, Ho, Wo, k, s, p) + (np.int64(total),))
    return y, arg


def backward(dy, arg, x_shape, k, s, p):
    """dx (x_shape) in dy's dtype."""
    xp = B.xp_of(dy)
    dy = xp.ascontiguousarray(dy)
    N, C, H, W = x_shape
    Ho, Wo = dy.shape[2:]
    dx = xp.empty(tuple(x_shape), dtype=dy.dtype)
    total = dx.size
    EC.kernel("pool.cu", f"eng::maxpool_bwd<{EC.ctype(dy.dtype)}>")(
        EC.flat_grid(total, 2), (EC.THREADS,), (dy, arg, dx) + EC.i32(H, W, Ho, Wo, k, s, p) + (np.int64(total),))
    return dx


def peaks(x):
    """Boolean (N, C, H, W): x equals the maximum of its 3 x 3 neighbourhood (decoding's peak test)."""
    y, _ = forward(x, 3, 1, 1)
    return y == x
