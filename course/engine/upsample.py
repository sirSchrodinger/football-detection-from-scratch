"""Nearest upsampling by an integer factor, fused with the addition after it (kernels/upsample.cu): the top-down
step of a feature pyramid, y = a + up_F(s), in one pass; and its adjoint, ds = the F x F block sums of dy.

    y[n,c,i,j] = a[n,c,i,j] + s[n,c,i // F,j // F],   ds[n,c,u,v] = sum_{i,j < F} dy[n,c,uF+i,vF+j],   da = dy

The reference is course/nn/layers.Upsample(F) and an addition; tests/test_engine_pool.py checks the kernels against
it (float32), against central differences (float64) and with a broken variant that must fail.
"""
import numpy as np

from course import backend as B
from course.engine import acc_dtype
from course.engine import cuda as EC


def forward(s, f, a=None):
    """up_f(s) (+ a): s (N, C, h, w), a (N, C, h f, w f) or None; in s's dtype."""
    xp = B.xp_of(s)
    s = xp.ascontiguousarray(s)
    N, C, h, w = s.shape
    if a is not None:
        if tuple(a.shape) != (N, C, h * f, w * f):
            raise ValueError(f"up_add: {a.shape} is not {(N, C, h * f, w * f)}")
        a = xp.ascontiguousarray(a, dtype=s.dtype)
    y = xp.empty((N, C, h * f, w * f), dtype=s.dtype)
    total = y.size
    T, P = EC.ctype(s.dtype), EC.ctype(acc_dtype(s.dtype))
    EC.kernel("upsample.cu", f"eng::up_add_fwd<{T},{P}>")(
        EC.flat_grid(total), (EC.THREADS,), (s, a if a is not None else s, np.int32(a is not None), y) +
        EC.i32(h, w, f) + (np.int64(total),))
    return y


def backward(dy, f):
    """ds (N, C, H / f, W / f): the f x f block sums of dy (float32 sums for float16)."""
    xp = B.xp_of(dy)
    dy = xp.ascontiguousarray(dy)
    N, C, H, W = dy.shape
    h, w = H // f, W // f
    ds = xp.empty((N, C, h, w), dtype=dy.dtype)
    total = ds.size
    T, P = EC.ctype(dy.dtype), EC.ctype(acc_dtype(dy.dtype))
    EC.kernel("upsample.cu", f"eng::up_sum_bwd<{T},{P}>")(
        EC.flat_grid(total), (EC.THREADS,), (dy, ds) + EC.i32(h, w, f) + (np.int64(total),))
    return ds
