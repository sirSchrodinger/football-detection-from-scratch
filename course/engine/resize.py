"""Bilinear resize, align_corners=False (PyTorch's F.interpolate(mode="bilinear") with a size), in one pass
forward and one pass backward (kernels/resize.cu).

    y = A_h x A_w^T,   dx = A_h^T dy A_w

A (n_out, n_in) has two entries per row, (1 - l) at i0 and l at i1, from course/pitchlines/layers.bilinear_matrix
itself: the tables below are read off that float64 matrix, so the kernels and the reference use identical weights.
The forward gathers the four taps of each output pixel; the backward gathers, for each input pixel, the outputs
that read it (A^T in CSR form per axis), so no two threads write the same element and the sum is deterministic.
"""
import numpy as np

from course import backend as B
from course.engine import acc_dtype
from course.engine import cuda as EC

_TAB = {}


def _axis(n_in, n_out, dt, xp):
    """Forward taps (i0, i1, w0, w1) and backward CSR (rowptr, out index, weight) of one axis, cached."""
    key = (n_in, n_out, np.dtype(dt).str, xp.__name__)    # the tables are xp arrays: a NumPy caller must not get CuPy ones
    t = _TAB.get(key)
    if t is None:
        from course.pitchlines.layers import bilinear_matrix
        A = bilinear_matrix(n_in, n_out)                        # (n_out, n_in) float64
        i0 = np.zeros(n_out, np.int32)
        i1 = np.zeros(n_out, np.int32)
        w0, w1 = np.zeros(n_out), np.zeros(n_out)
        for o in range(n_out):
            nz = np.flatnonzero(A[o])
            if len(nz) == 1:
                i0[o] = i1[o] = nz[0]
                w0[o], w1[o] = A[o, nz[0]], 0.0
            else:
                i0[o], i1[o] = nz[0], nz[1]
                w0[o], w1[o] = A[o, nz[0]], A[o, nz[1]]
        rp, oi, wt = [0], [], []
        for i in range(n_in):
            outs = np.flatnonzero(A[:, i])
            oi += outs.tolist()
            wt += A[outs, i].tolist()
            rp.append(len(oi))
        t = _TAB[key] = tuple(xp.asarray(a) for a in (
            i0, i1, w0.astype(dt), w1.astype(dt), np.asarray(rp, np.int32), np.asarray(oi, np.int32),
            np.asarray(wt, dtype=dt)))
    return t


def forward(x, size, out_dtype=None):
    """x (N, C, H, W) -> (N, C, ho, wo)."""
    xp = B.xp_of(x)
    x = xp.ascontiguousarray(x)
    N, C, H, W = x.shape
    ho, wo = size
    P = acc_dtype(x.dtype)
    h0, h1, wh0, wh1 = _axis(H, ho, P, xp)[:4]
    w0, w1, ww0, ww1 = _axis(W, wo, P, xp)[:4]
    y = xp.empty((N, C, ho, wo), dtype=out_dtype or x.dtype)
    k = EC.kernel("resize.cu", f"eng::bilinear_fwd<{EC.ctype(x.dtype)},{EC.ctype(y.dtype)},{EC.ctype(P)}>")
    k(EC.plane_grid(ho * wo, N * C, 4), (EC.THREADS,), (x, y, h0, h1, wh0, wh1, w0, w1, ww0, ww1) + EC.i32(H, W, ho, wo))
    return y


def backward(dy, in_hw, out_dtype=None):
    """dx (N, C, H, W) = A_h^T dy A_w for dy (N, C, ho, wo)."""
    xp = B.xp_of(dy)
    dy = xp.ascontiguousarray(dy)
    N, C, ho, wo = dy.shape
    H, W = in_hw
    P = acc_dtype(dy.dtype)
    rph, oh, ah = _axis(H, ho, P, xp)[4:]
    rpw, ow, aw = _axis(W, wo, P, xp)[4:]
    dx = xp.empty((N, C, H, W), dtype=out_dtype or dy.dtype)
    k = EC.kernel("resize.cu", f"eng::bilinear_bwd<{EC.ctype(dy.dtype)},{EC.ctype(dx.dtype)},{EC.ctype(P)}>")
    k(EC.plane_grid(H * W, N * C, 4), (EC.THREADS,), (dy, dx, rph, oh, ah, rpw, ow, aw) + EC.i32(H, W, ho, wo))
    return dx
