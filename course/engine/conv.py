"""Convolution by implicit GEMM (kernels/conv.cu): forward, backward-data and backward-weight without an im2col
matrix in memory.

Map (cross-correlation, NCHW, weight W (F, C, kh, kw), stride s, zero padding p):
    Y[n,f,y,x] = sum_{c,i,j} W[f,c,i,j] Xpad[n,c,s*y+i,s*x+j] (+ b[f])
Derivatives, written as the kernels compute them (A = the virtual im2col matrix, rows = output pixels m,
columns k = (c, i, j); WK = W as a K x F matrix):
    Y  = A WK                            forward
    dW = dY^T A   (reduction over every output pixel of the batch; blocks add partial tiles atomically)
    db = sum over n, y, x of dY
    dX[n,c,y,x] = sum_{f,i,j} W[f,c,i,j] dY[n,f,(y+p-i)/s,(x+p-j)/s]   over the exact divisions in range,
         i.e. a convolution of dY with the flipped, channel-transposed weight Wt[c,f,i',j'] = W[f,c,kh-1-i',kw-1-j']
         and padding kh-1-p, the "transposed" mode of the same kernel (for s = 2, three quarters of its taps
         land between pixels and read zeros).
These are the same derivatives as course/nn/layers.Conv2d's (dW = dY2^T cols2, dX = col2im(dY2 W2)); the tests
check the kernels against that code (float32) and against central differences (float64).

Precision: the tensors' storage type T (float16: tensor cores with float32 accumulators; float32 / float64: CUDA
cores). The weight is passed as WK in T; the bias and dW are in the accumulation type (float32, or float64).

Kernels: conv_fwd_pipe / conv_wgrad_pipe (default, PIPE) issue the next tile's loads before the current tile's
multiply-accumulate; conv_fwd / conv_wgrad are the single-buffered originals; both are checked the same way.
"""
import os

import numpy as np

from course import backend as B
from course.engine import acc_dtype
from course.engine import cuda as EC

# HALISAHA_ENGINE_CONV=fp32: float16 tensors convolved by the float32 CUDA-core kernels (cast in, cast out), a
# switch for isolating the tensor-core path when a check fails
CONV_FP32 = os.environ.get("HALISAHA_ENGINE_CONV") == "fp32"
# HALISAHA_ENGINE_TAB=1 (or conv.TAB = True): the A tile loaded through a per-tile table of the taps' offsets
# instead of decoding (c, i, j) per element (kernels/conv.cu tap_fill / load_tab); not for the stride-2 transposed mode
TAB = os.environ.get("HALISAHA_ENGINE_TAB") == "1"
# The pipelined kernels (the next tile's loads in flight during the current tile's multiply-accumulate,
# double-buffered shared tiles; kernels/conv.cu conv_fwd_pipe, conv_wgrad_pipe) are the default since 1 Oct: line
# network step 0.201 -> 0.158 s, the same checks passed. HALISAHA_ENGINE_PIPE=0 (or conv.PIPE = False): the
# single-buffered kernels conv_fwd / conv_wgrad.
PIPE = os.environ.get("HALISAHA_ENGINE_PIPE", "1") != "0"

BM, NT = 64, 128          # pixels per output tile, threads per block (kernels/conv.cu)
BKK, BP = 64, 32          # weight-gradient tile: k columns, pixels per chunk
TARGET_BLOCKS = 34 * 8    # weight-gradient blocks to keep the RTX 4060 Ti's 34 SMs busy


def out_size(n, k, s, p):
    return (n + 2 * p - k) // s + 1


def _tile(c):
    """32 or 64 channels per tile, whichever pads c less (ties: 64)."""
    w32, w64 = -(-c // 32) * 32 - c, -(-c // 64) * 64 - c
    return 32 if w32 < w64 else 64


def weight_matrix(W, transposed, dtype):
    """WK (K, F) = W reshaped for the forward GEMM; transposed=True: (F kh kw, C), the flipped weight of dX."""
    xp = B.xp_of(W)
    F, C, kh, kw = W.shape
    if transposed:
        m = W[:, :, ::-1, ::-1].transpose(0, 2, 3, 1).reshape(F * kh * kw, C)
    else:
        m = W.reshape(F, C * kh * kw).T
    return xp.ascontiguousarray(m, dtype=dtype)


def _launch_fwd(src, wk, kh, kw, cout, out_hw, stride, pad, out, transposed, bias):
    xp = B.xp_of(src)
    N, Cin, Hin, Win = src.shape
    Ho, Wo = out_hw
    bn = _tile(cout)
    name = (f"eng::conv_fwd{'_pipe' if PIPE else ''}<{EC.ctype(src.dtype)},{EC.ctype(out.dtype)},{kh},{kw},"
            f"{'true' if transposed else 'false'},{bn}>")
    k = EC.kernel("conv.cu", name)
    M = N * Ho * Wo
    grid = (-(-M // BM), -(-cout // bn))
    adt = acc_dtype(src.dtype)
    b = xp.ascontiguousarray(bias, dtype=adt) if bias is not None else xp.zeros(1, adt)
    k(grid, (NT,), (src, wk, b, np.int32(bias is not None), out) +
      EC.i32(N, Cin, Hin, Win, cout, Ho, Wo, stride, pad, TAB))
    return out


def forward(x, W, stride=1, pad=0, bias=None, out_dtype=None, wk=None):
    """Y (N, F, Ho, Wo) = conv(x, W) + bias. x (N, C, H, W) float16/32/64 on CuPy; out_dtype: x's dtype (default)
    or float32 for float16 inputs; wk: a prepared weight_matrix(W, False, x.dtype)."""
    xp = B.xp_of(x)
    x = xp.ascontiguousarray(x)
    if CONV_FP32 and x.dtype == np.float16:
        return forward(x.astype(np.float32), W, stride, pad, bias, np.float32).astype(out_dtype or np.float16)
    F, C, kh, kw = W.shape
    N, _, H, Wd = x.shape
    Ho, Wo = out_size(H, kh, stride, pad), out_size(Wd, kw, stride, pad)
    if wk is None:
        wk = weight_matrix(W, False, x.dtype)
    out = xp.empty((N, F, Ho, Wo), dtype=out_dtype or x.dtype)
    return _launch_fwd(x, wk, kh, kw, F, (Ho, Wo), stride, pad, out, False, bias)


def backward_data(dy, W, x_shape, stride=1, pad=0, wkt=None):
    """dX (x_shape) of the convolution, from dY (N, F, Ho, Wo) in dY's dtype; wkt: weight_matrix(W, True, dtype)."""
    xp = B.xp_of(dy)
    dy = xp.ascontiguousarray(dy)
    if CONV_FP32 and dy.dtype == np.float16:
        return backward_data(dy.astype(np.float32), W, x_shape, stride, pad).astype(np.float16)
    F, C, kh, kw = W.shape
    if wkt is None:
        wkt = weight_matrix(W, True, dy.dtype)
    out = xp.empty(tuple(x_shape), dtype=dy.dtype)
    return _launch_fwd(dy, wkt, kh, kw, C, x_shape[2:], stride, pad, out, True, None)


def backward_weight(x, dy, w_shape, stride=1, pad=0, dw=None):
    """dW (F, C, kh, kw) += dY^T A, accumulated in the accumulation type into dw (a new zero array if None)."""
    xp = B.xp_of(x)
    if CONV_FP32 and x.dtype == np.float16:
        x, dy = x.astype(np.float32), dy.astype(np.float32)
    x, dy = xp.ascontiguousarray(x), xp.ascontiguousarray(dy, dtype=x.dtype)
    F, C, kh, kw = w_shape
    N, _, H, Wd = x.shape
    Ho, Wo = dy.shape[2:]
    adt = acc_dtype(x.dtype)
    target = dw
    if dw is None or dw.dtype != adt or not dw.flags.c_contiguous:
        target = xp.zeros(w_shape, dtype=adt)
    bf = 32 if (PIPE and x.dtype == np.float64) else _tile(F)  # the pipelined float64 tiles: 32 rows (shared memory)
    K = C * kh * kw
    gx, gy = -(-K // BKK), -(-F // bf)
    nchunks = -(-(N * Ho * Wo) // BP)
    gz = int(max(1, min(nchunks, TARGET_BLOCKS // (gx * gy))))
    k = EC.kernel("conv.cu", f"eng::conv_wgrad{'_pipe' if PIPE else ''}<{EC.ctype(x.dtype)},{kh},{kw},{bf}>")
    k((gx, gy, gz), (NT,), (x, dy, target) + EC.i32(N, C, H, Wd, F, Ho, Wo, stride, pad, TAB))
    if dw is None:
        return target
    if target is not dw:
        dw += target.astype(dw.dtype)
    return dw


class WeightCache:
    """The float16 weight matrices of a conv layer, rebuilt when the optimiser has stepped (engine.optim.VERSION)
    or the master weight was replaced. Float32/float64 runs (the checks) never cache: a gradient check edits the
    weight in place between calls."""

    def __init__(self):
        self.key, self.wk, self.wkt = None, None, None

    def get(self, W, dtype, transposed):
        from course.engine import optim
        if np.dtype(dtype) != np.float16:
            return weight_matrix(W, transposed, dtype)
        key = (optim.VERSION, id(W), W.data.ptr if hasattr(W, "data") else 0)
        if key != self.key:
            self.key, self.wk, self.wkt = key, None, None
        if transposed:
            if self.wkt is None:
                self.wkt = weight_matrix(W, True, dtype)
            return self.wkt
        if self.wk is None:
            self.wk = weight_matrix(W, False, dtype)
        return self.wk


def layer_forward(layer, x, out_dtype=None):
    """A conv layer's forward on the engine (course/nn Conv2d or course/pitchlines LeanConv2d: W, b, stride, pad):
    caches the input for the backward pass."""
    if not hasattr(layer, "_wc"):
        layer._wc = WeightCache()
    W = layer.W.data
    b = layer.b.data if getattr(layer, "b", None) is not None else None
    wk = layer._wc.get(W, x.dtype, False)
    y = forward(x, W, layer.stride, layer.pad, bias=b, out_dtype=out_dtype, wk=wk)
    layer._eng_x = x
    return y


def layer_backward(layer, dout, need_dx=True):
    """The conv layer's backward on the engine: dW and db added into the parameters' grads, dX returned (None
    when need_dx is False: the first layer of a network needs no input gradient)."""
    x = layer._eng_x
    layer._eng_x = None
    xp = B.xp_of(dout)
    if dout.dtype != x.dtype:
        dout = dout.astype(x.dtype)
    W = layer.W.data
    if getattr(layer, "b", None) is not None:
        layer.b.grad += dout.sum(axis=(0, 2, 3), dtype=acc_dtype(dout.dtype)).astype(layer.b.grad.dtype)
    backward_weight(x, dout, W.shape, layer.stride, layer.pad, dw=layer.W.grad)
    if not need_dx:
        return None
    wkt = layer._wc.get(W, dout.dtype, True)
    return backward_data(xp.ascontiguousarray(dout), W, x.shape, layer.stride, layer.pad, wkt=wkt)


def emulate_a(src, kh, kw, stride, pad, out_hw, transposed):
    """NumPy emulation of the kernels' A-tile loader (kernels/conv.cu load_a), element by element over k and
    vectorised over the output pixels: the (M, K) matrix the kernels multiply, for checking their index
    arithmetic on the CPU (tests/test_engine_index.py). src: x (direct mode) or dY (transposed mode)."""
    N, Cin, Hin, Win = src.shape
    Ho, Wo = out_hw
    n, y, x = np.meshgrid(np.arange(N), np.arange(Ho), np.arange(Wo), indexing="ij")
    n, y, x = n.ravel(), y.ravel(), x.ravel()
    K = Cin * kh * kw
    A = np.zeros((n.size, K), dtype=src.dtype)
    for k in range(K):
        c, r = divmod(k, kh * kw)
        i, j = divmod(r, kw)
        if not transposed:
            yy, xx = y * stride + i - pad, x * stride + j - pad
            ok = np.ones(n.size, bool)
        else:
            qy, qx = y + i - (kh - 1 - pad), x + j - (kw - 1 - pad)
            ok = (qy >= 0) & (qx >= 0) & (qy % stride == 0) & (qx % stride == 0)
            yy, xx = qy // stride, qx // stride
        ok &= (yy >= 0) & (yy < Hin) & (xx >= 0) & (xx < Win)
        A[ok, k] = src[n[ok], c, yy[ok], xx[ok]]
    return A
