"""The motion channel of method 4 (docs/methods/motion_channel.md, docs/prereg/A1-L2-hareket-kanali.md): a fourth
input channel next to RGB that tells the network where the picture changed within a second.

Three-frame difference. With Y the grey level in [0, 1] (BT.601 luma of 0-255 RGB, divided by 255) of the frame
at t and of the context frames at t - 1 s and t + 1 s (data_tools/extract_context.py),

    D = min(|Y_t - Y_{t-1s}|, |Y_t - Y_{t+1s}|)        per pixel, in [0, 1].

A pixel is bright in D only when the frame at t differs from BOTH neighbours: where a player stands at t and has
moved away in either direction. The plain two-frame difference |Y_t - Y_{t-1s}| would also light up the place the
player left (a "ghost" where he was a second earlier); the minimum removes it (the three-frame difference of
video surveillance). D is stored as uint8 (round(255 D))
next to an export (data_tools/export_motion.py) and fed to the network as D in [0, 1] (decode.to_input).

Stem. The first convolution of an RGB model has weight W (h, 3, 3, 3), drawn from its own seed with He scaling
for fan_in 3 * 3 * 3 = 27. A model with in_ch = 4 draws exactly that weight (same seed, same fan_in) and then
appends zero columns for the extra channel(s): widen_conv. At that start the 4-channel model computes the RGB
model's function bit for bit, whatever D holds (tests/test_motion.py), and only training moves the new weights.

Channel drop. During training the motion channel of a sample is set to zero with probability DROP_P (a
standing player, a goalkeeper and a camera without context frames give D = 0 too; the network should not
rely on D alone). The draws come from their own generator, default_rng([seed, step, DROP_TAG]), never from the
batch generator default_rng([seed, step]) of data.batch_at: the arms of the ablation see the same crops.
"""
import numpy as np

from course import backend as B

LUMA = np.array([0.299, 0.587, 0.114], np.float32)   # ITU-R BT.601
DROP_P = 0.1
DROP_TAG = 0x4D4F54                                    # "MOT": the channel-drop stream of a step
N_EXTRA = 1                                            # extra input channels of a motion model (D)


def grey(rgb):
    """(H, W, 3) uint8 or float 0-255 RGB -> (H, W) float32 grey level in [0, 1]."""
    return (np.asarray(rgb, np.float32) @ LUMA) / np.float32(255.0)


def frame_diff(cur, prev, nxt):
    """The three-frame difference D = min(|Y_t - Y_prev|, |Y_t - Y_next|) of three (H, W, 3) RGB frames of one
    camera, (H, W) float32 in [0, 1]."""
    yc, yp, yn = grey(cur), grey(prev), grey(nxt)
    if not (yc.shape == yp.shape == yn.shape):
        raise ValueError(f"frame sizes differ: {yc.shape}, {yp.shape}, {yn.shape}")
    return np.minimum(np.abs(yc - yp), np.abs(yc - yn))


def to_uint8(d):
    """D in [0, 1] -> uint8 0-255 (what an export stores)."""
    return np.clip(np.rint(np.asarray(d, np.float32) * 255.0), 0, 255).astype(np.uint8)


def drop_mask(seed, step, n, p=DROP_P):
    """(n,) bool: the samples of step `step` whose motion channel is dropped, from the stream
    default_rng([seed, step, DROP_TAG]) (independent of the batch stream)."""
    if p <= 0:
        return np.zeros(n, bool)
    return np.random.default_rng([seed, step, DROP_TAG]).random(n) < p


def drop_channels(x, seed, step, p=DROP_P, first=3):
    """A copy of the batch x (N, C, H, W) with channels first: zeroed for the drop_mask samples, and the mask."""
    m = drop_mask(seed, step, x.shape[0], p)
    if not m.any():
        return x, m
    x = x.copy()
    x[m, first:] = 0
    return x, m


def widen_conv(conv, in_ch):
    """Append zero input channels to a course/nn Conv2d (weight (F, C, kh, kw) -> (F, in_ch, kh, kw)): the old
    columns keep their values, the new ones start at 0. Returns the layer."""
    W = conv.W.data
    F, C, kh, kw = W.shape
    if in_ch < C:
        raise ValueError(f"cannot narrow a {C}-channel convolution to {in_ch}")
    if in_ch == C:
        return conv
    xp = B.xp_of(W)
    conv.W.data = xp.concatenate([W, xp.zeros((F, in_ch - C, kh, kw), dtype=W.dtype)], axis=1)
    conv.W.grad = xp.zeros_like(conv.W.data)
    conv.__dict__.pop("_wc", None)          # the engine's weight-matrix cache of the old shape
    conv._cache = None
    return conv
