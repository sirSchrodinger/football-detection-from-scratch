"""The pitch-line role loss and its gradient in two kernel passes over the logits (kernels/loss.cu).

Same definition and derivatives as course/pitchlines/loss.role_loss (weighted cross-entropy with an ignore label
+ dice_w x the mean soft Dice over the classes 1..K-1); the tests check value and gradient against it (float32)
and against central differences (float64). `scale` multiplies the returned gradient (mixed precision's loss
scale); the value is not scaled. The value comes back as a 0-d device array: reading it is the caller's single
host synchronisation per step.
"""
import numpy as np

from course import backend as B
from course.engine import cuda as EC


def role_loss(z, y, weight, ignore=255, dice_w=0.5, scale=1.0, out=None):
    """z (N, K, H, W) float32/float64 logits, y (N, H, W) int labels -> (L, scale * dL/dz)."""
    xp = B.xp_of(z)
    z = xp.ascontiguousarray(z)
    N, K, H, W = z.shape
    HW = H * W
    yi = xp.ascontiguousarray(y, dtype=np.int32)
    w = xp.asarray(np.asarray(B.to_numpy(weight), dtype=z.dtype))
    acc = xp.zeros(2 + 2 * K, dtype=np.float64)
    T = EC.ctype(z.dtype)
    grid = EC.plane_grid(HW, N, 4)
    EC.kernel("loss.cu", f"eng::role_loss_sums<{T},{K}>")(grid, (EC.THREADS,), (z, yi, w, acc) + EC.i32(HW, ignore))
    g = out if out is not None else xp.empty_like(z)
    st = z.dtype.type
    EC.kernel("loss.cu", f"eng::role_loss_grad<{T},{K}>")(
        grid, (EC.THREADS,), (z, yi, w, acc, g, st(scale), st(dice_w)) + EC.i32(HW, ignore))
    S, ce_num = acc[0], acc[1]
    inter, den = acc[2:2 + K], acc[2 + K:]
    dice = 1 - (2 * inter + 1) / (den + 1)
    L = -ce_num / S + dice_w * dice[1:].mean()
    return L, g
