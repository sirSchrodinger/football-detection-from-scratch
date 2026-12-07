"""Horizontal-flip test-time augmentation for method 4 (docs/methods/flip_tta_capacity.md §1-§4): the network is
run on the input and on its mirror image, the mirror's output is turned back into the input's frame, and the two
are averaged before decoding (CenterNet, Zhou et al. 2019, §4 and Table 1; no box fusion).

The input is mirrored after padding (decode.pad_to), so its width W_p is a multiple of the stride R and an output
cell i maps exactly onto cell w - 1 - i (w = W_p / R): a continuous x becomes W_p - x, the same rule as the
training augmentation (course/centernet/data.py sample_crop: x -> size - x). Turning the mirror's raw output o'
back, per channel (model.py's order):
  HEAT, KP_HEAT  logits: only the spatial flip (a probability does not change under a mirror)
  OFF x          dx = 1 - dx'      (the centre (i + dx) R maps to W_p - (i' + dx') R with i = w - 1 - i')
  OFF y          dy = dy'
  SIZE           unchanged         (height and aspect do not change)
  KP             head (x, y) = (-x', y'); foot A = (-x'_B, y'_B); foot B = (-x'_A, y'_A): an x relative to the
                 centre changes sign, and A (the foot further left) is the mirror's B
  KP_OFF x       1 - x', y unchanged (the sub-cell offset of a head/foot peak, as OFF)
Averaging: the three heat channels as probabilities, the logit of the mean of the two sigmoids (logit_mean, stable
for any logits); every other channel is the plain mean. The result is a raw output in float64 that decode() reads
like the network's own, so the decoder does not change.

Inference only: nothing here is trained through, so there is no backward pass and no gradient check (the method
note says why); the tests (course/tests/test_flip.py) check the involution, the channel map, the averaging and a
mirror-equivariant oracle network whose flip-averaged detections must equal its plain ones.
"""
import numpy as np

from course.centernet.model import HEAT, KP, KP_HEAT, KP_OFF, OFF
from course.nn.functional import softplus

PROB_CHANNELS = (HEAT, KP_HEAT.start, KP_HEAT.start + 1)   # averaged as probabilities, the rest as values


def flip_input(x):
    """(N, C, H, W) -> the mirror image along W (a contiguous NumPy copy)."""
    return np.ascontiguousarray(np.asarray(x)[..., ::-1])


def unflip(out_f):
    """The raw output (N, 15, h, w) of the network on a mirrored input -> the same predictions in the frame of the
    unmirrored input, float64 (module docstring). unflip(unflip(o)) == o."""
    o = np.array(np.asarray(out_f)[..., ::-1], dtype=np.float64)
    o[:, OFF.start] = 1.0 - o[:, OFF.start]
    o[:, KP_OFF.start] = 1.0 - o[:, KP_OFF.start]
    k = o[:, KP].copy()                    # (N, 6, h, w): head x, y, foot A x, y, foot B x, y
    o[:, KP.start + 0], o[:, KP.start + 1] = -k[:, 0], k[:, 1]
    o[:, KP.start + 2], o[:, KP.start + 3] = -k[:, 4], k[:, 5]   # A <- the mirror's B
    o[:, KP.start + 4], o[:, KP.start + 5] = -k[:, 2], k[:, 3]   # B <- the mirror's A
    return o


def logit_mean(a, b):
    """logit((sigmoid(a) + sigmoid(b)) / 2) without overflow: log sigmoid(z) = -softplus(-z) and
    log(1 - sigmoid(z)) = -softplus(z), so with p the mean probability,
    log p - log(1 - p) = logaddexp(-sp(-a), -sp(-b)) - logaddexp(-sp(a), -sp(b)) (the two log 2 cancel)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.logaddexp(-softplus(-a), -softplus(-b)) - np.logaddexp(-softplus(a), -softplus(b))


def merge(out, out_f):
    """The flip-averaged raw output (float64) from the network's output on the input (out) and on its mirror
    (out_f), both (N, 15, h, w) NumPy."""
    a = np.asarray(out, np.float64)
    b = unflip(out_f)
    if a.shape != b.shape:
        raise ValueError(f"outputs {a.shape} and {b.shape} differ")
    m = (a + b) / 2
    for c in PROB_CHANNELS:
        m[:, c] = logit_mean(a[:, c], b[:, c])
    return m
