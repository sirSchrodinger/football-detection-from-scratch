"""The course's training engine on the GPU: our own CUDA kernels for the operations that dominate a training
step, behind the same layers (course/nn, course/pitchlines) and the same hand-written backward passes.

    from course import engine
    engine.enable()            # layers on CuPy arrays take the kernels below; NumPy and the reference stay as they were

Policy (one for every model):
  layout     NCHW everywhere, as the rest of course/: the implicit-GEMM convolution reads its A tile as runs of
             consecutive pixels of one channel (coalesced 128-byte loads along W) and writes its output tile the
             same way, so NHWC buys nothing for these kernels, while every other layer, the reference code and the
             gradient checks are NCHW. (cuDNN goes the other way: in the PyTorch reference's profile of 1 Oct, 14 % of
             the GPU kernel time is its NCHW <-> NHWC conversions; train/pitchlines/profile_torch.py.)
  precision  mixed: activations and their gradients stored in float16, every product accumulated in float32
             (tensor cores, WMMA 16x16x16), batch-norm statistics, the loss and the logits in float32, parameters
             kept in float32 ("master weights") with float16 copies made once per optimiser step; gradients are
             scaled by a dynamic loss scale (engine.optim.FlatAdamW) so that float16 does not flush them to zero.
             CuPy has no bfloat16 dtype: bfloat16 would be uint16 storage plus __nv_bfloat16 in every kernel (the
             kernels are templates over the storage type, cuda_bf16.h and WMMA support it on sm_80+), and no CuPy
             elementwise operation could touch those arrays any more; float16 with loss scaling needs neither.
  reference  every kernel is a template also instantiated for float32 and float64 (CUDA cores, the same tiles and
             index arithmetic): float64 is what the gradient checks run, float32 is compared with the reference
             im2col / CuPy code (tests/test_engine.py).

Kernels (course/engine/kernels/*.cu, each documented at its top):
  conv.cu    convolution forward, backward-data and backward-weight as implicit GEMMs (no im2col in memory),
             software-pipelined: the next tile's loads in flight while the tensor cores work on the current one
  bn.cu      batch norm statistics; normalise + affine + (residual / second branch) + activation in one pass;
             its backward in two passes (per-channel sums, then the input gradients)
  resize.cu  bilinear resize (PyTorch's align_corners=False) and its adjoint as a gather (no atomics)
  loss.cu    the pitch-line role loss (weighted CE with ignore + soft Dice) and its gradient in two passes
  optim.cu   global gradient norm, then clipping + loss-scale removal + AdamW in one pass over a flat buffer
  infer.cu   inference only (infer.py): NHWC float16 implicit-GEMM convolution on the tensor cores (mma.sync,
             cp.async pipeline) with the folded batch norm, bias, residual or upsampled residual and activation in
             its epilogue; the detector heads in one pass; max-pool; YUV 4:2:0 -> the normalised input
  decode.cu  the detector decoding on the device (peaks, top-K, boxes, NMS, clipping), bit for bit as the Python rule

Plans (plan.py): a forward pass of the kernels of infer.py recorded launch by launch (the HOOK of cuda.Kernel), with
the cubins NVRTC produced and the weights, for the product's C runtime to replay; anything that is not one of our
kernels is refused.
"""
import numpy as np

from course import backend as B

ENABLED = False


def enable(on=True):
    """Route the layers' CuPy arrays through the engine's kernels (False: back to the reference code)."""
    global ENABLED
    ENABLED = bool(on)


def active(x):
    """True when x is a CuPy array and the engine is on, or x is a float16 CuPy array (they exist only in engine
    mode: mixed precision)."""
    if x is None or B.xp_of(x) is np:
        return False
    return ENABLED or x.dtype == np.float16


def acc_dtype(dtype):
    """The accumulation type of a storage type: float64 for float64, else float32."""
    return np.float64 if np.dtype(dtype) == np.float64 else np.float32


def fuse(model):
    """Mark every batch norm followed by an activation inside a Sequential (course/nn) so that, on the engine, the
    batch norm applies the activation in its own pass and the activation module passes its input through. The
    reference path ignores the marks, so the model computes the same function either way."""
    from course.nn.layers import BatchNorm, ReLU, SiLU
    from course.nn.module import Sequential

    def walk(m):
        if isinstance(m, Sequential):
            L = m.layers
            for i in range(len(L) - 1):
                if isinstance(L[i], BatchNorm) and isinstance(L[i + 1], (SiLU, ReLU)):
                    L[i].fuse_act = L[i + 1].kind
                    L[i + 1].fused_into_bn = True
        for _, c in m.named_children():
            walk(c)
    walk(model)
    return model
