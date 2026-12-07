"""im2col / col2im and small numerically-stable helpers.

im2col builds the (N, C, kh, kw, Ho, Wo) tensor of sliding windows with kh*kw
strided slices instead of index arrays: for 3x3 kernels that is 9 cheap copies,
and the identical code runs on NumPy and CuPy. col2im is its exact adjoint
(scatter-add of the same slices), which is what makes conv/pool backward exact.
"""
from course import backend as B


def conv_out_size(size, k, stride, pad):
    return (size + 2 * pad - k) // stride + 1


def im2col(x, kh, kw, stride=1, pad=0):
    """x (N,C,H,W) -> cols (N,C,kh,kw,Ho,Wo)."""
    xp = B.xp_of(x)
    N, C, H, W = x.shape
    Ho, Wo = conv_out_size(H, kh, stride, pad), conv_out_size(W, kw, stride, pad)
    if Ho <= 0 or Wo <= 0:
        raise ValueError(f"window {kh}x{kw} s{stride} p{pad} does not fit {H}x{W}")
    if pad:
        x = xp.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols = xp.empty((N, C, kh, kw, Ho, Wo), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j] = x[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride]
    return cols


def col2im(cols, x_shape, stride=1, pad=0):
    """Adjoint of im2col: cols (N,C,kh,kw,Ho,Wo) -> (N,C,H,W), overlaps summed."""
    xp = B.xp_of(cols)
    N, C, kh, kw, Ho, Wo = cols.shape
    _, _, H, W = x_shape
    out = xp.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=cols.dtype)
    for i in range(kh):
        for j in range(kw):
            out[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride] += cols[:, :, i, j]
    if pad:
        out = out[:, :, pad:pad + H, pad:pad + W]
    return out


def sigmoid(z):
    """Numerically stable logistic function."""
    xp = B.xp_of(z)
    e = xp.exp(-xp.abs(z))
    return xp.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def softplus(z):
    """log(1 + exp(z)) without overflow."""
    xp = B.xp_of(z)
    return xp.maximum(z, 0) + xp.log1p(xp.exp(-xp.abs(z)))


def log_softmax(z, axis=-1):
    xp = B.xp_of(z)
    m = z.max(axis=axis, keepdims=True)
    s = z - m
    return s - xp.log(xp.exp(s).sum(axis=axis, keepdims=True))


def logsumexp(z, axis=-1, keepdims=False):
    xp = B.xp_of(z)
    m = z.max(axis=axis, keepdims=True)
    out = m + xp.log(xp.exp(z - m).sum(axis=axis, keepdims=True))
    return out if keepdims else out.squeeze(axis)
