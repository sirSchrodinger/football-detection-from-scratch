"""P2: the camera's zero-label size prior in method 4's decoding (docs/methods/prior_decode.md). No training.

Every detection of the decoder (course/centernet/decode.py, after its last box NMS) has a box height h (frame
pixels) and a foot point (x, y) = ((x1 + x2) / 2, y2). The camera's prior (course/geometry/prior_sources.py, P1)
gives log h_p(x, y) there. With the disagreement r = log h - log h_p:

  shrinkage   log h' = w log h + (1 - w) log h_p = log h - (1 - w) r       (inverse-variance weight w)
              the box keeps its centre; its width scales with its height (decode.py: w = KAPPA h e^{t_r})
  rescoring   score' = score * LR(r) / LR(0) = score * exp(-(r^2 / 2) (1 / sigma_1^2 - 1 / sigma_0^2)),
              LR(r) = N(r; 0, sigma_1) / N(r; 0, sigma_0), N(r; 0, s) the normal density; sigma_1 the spread of r
              for a true player (network error and prior error together), sigma_0 the spread for a false
              detection (its height follows the prior loosely). Dividing by the constant LR(0) = sigma_0 / sigma_1
              keeps every run's order and AP and keeps the scores in (0, score]: on the same scale as the
              undecoded run's, which the venue permutation test needs when it merges two runs' tables
              (prior_decode.md §3). sigma_0 <= sigma_1 would reward disagreement: refused here, switched off by
              the tool (course/tools/p2_prior_decode.params_of).

From the error scales (prior_decode.md §2-§3): sigma_n the network's log-height error, sigma_p the prior's, rho
their correlation, tau the spread of a false detection's height about the camera's height law:
  w = (sigma_p^2 - rho sigma_n sigma_p) / (sigma_n^2 + sigma_p^2 - 2 rho sigma_n sigma_p), clipped to [0, 1]
  sigma_1^2 = sigma_n^2 + sigma_p^2 - 2 rho sigma_n sigma_p,   sigma_0^2 = tau^2 + sigma_p^2
sigma_p -> infinity gives w -> 1 and LR -> 1. The two identities are exact, not limits, in the code: w == 1
leaves the boxes as they are (no exp(log h) round trip) and sigma_1 == sigma_0 == inf leaves the scores; a
detection on a camera without a prior is left as it is. Keypoints are left as they are (they are image evidence:
snapped heat-map peaks).
"""
import math

import numpy as np

INF = float("inf")


def foot_points(boxes):
    """(x, y) of the bottom centre of (n, 4) boxes [x1, y1, x2, y2]."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    return (b[:, 0] + b[:, 2]) / 2, b[:, 3]


def disagreement(boxes, prior):
    """r = log h - log h_p(foot point) for (n, 4) boxes, float64."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    x, y = foot_points(b)
    return np.log(b[:, 3] - b[:, 1]) - prior.log_h(x, y)


def shrink_weight(sigma_n, sigma_p, rho=0.0):
    """The minimum-variance weight of the network's log height (prior_decode.md §2), in [0, 1]; sigma_p = inf: 1."""
    if math.isinf(sigma_p):
        return 1.0
    a, c = sigma_n * sigma_n, sigma_p * sigma_p
    cov = rho * sigma_n * sigma_p
    den = a + c - 2 * cov
    if den <= 0:
        return 1.0
    return float(min(1.0, max(0.0, (c - cov) / den)))


def scales(sigma_n, sigma_p, tau, rho=0.0):
    """(w, sigma_1, sigma_0) from the error scales (module docstring)."""
    if math.isinf(sigma_p):
        return 1.0, INF, INF
    s1 = math.sqrt(sigma_n * sigma_n + sigma_p * sigma_p - 2 * rho * sigma_n * sigma_p)
    s0 = math.sqrt(tau * tau + sigma_p * sigma_p)
    return shrink_weight(sigma_n, sigma_p, rho), s1, s0


def log_lr(r, sigma_1, sigma_0):
    """log N(r; 0, sigma_1) - log N(r; 0, sigma_0) = log(sigma_0 / sigma_1) - r^2 / 2 (1 / sigma_1^2 - 1 / sigma_0^2);
    exactly 0 when both are infinite."""
    r = np.asarray(r, np.float64)
    if math.isinf(sigma_1) and math.isinf(sigma_0):
        return np.zeros_like(r)
    if math.isinf(sigma_1) or math.isinf(sigma_0):
        raise ValueError("sigma_1 and sigma_0 are both finite or both infinite")
    return math.log(sigma_0 / sigma_1) - 0.5 * r * r * (1.0 / (sigma_1 * sigma_1) - 1.0 / (sigma_0 * sigma_0))


def log_rescore(r, sigma_1, sigma_0):
    """log(LR(r) / LR(0)) = -r^2 / 2 (1 / sigma_1^2 - 1 / sigma_0^2), the log of the score factor; <= 0 for
    sigma_0 > sigma_1, exactly 0 when both are infinite; sigma_0 < sigma_1 (finite) refused."""
    r = np.asarray(r, np.float64)
    if math.isinf(sigma_1) and math.isinf(sigma_0):
        return np.zeros_like(r)
    if math.isinf(sigma_1) or math.isinf(sigma_0):
        raise ValueError("sigma_1 and sigma_0 are both finite or both infinite")
    if sigma_0 < sigma_1:
        raise ValueError(f"sigma_0 {sigma_0} < sigma_1 {sigma_1}: the factor would reward disagreement")
    return -0.5 * r * r * (1.0 / (sigma_1 * sigma_1) - 1.0 / (sigma_0 * sigma_0))


def apply(boxes, scores, prior, w=1.0, sigma_1=INF, sigma_0=INF):
    """(boxes', scores', r) for one frame's detections and its camera's prior (None: unchanged, r all nan).
    w == 1: the boxes are returned as given (the same array); sigma_1 == sigma_0 == inf: the scores likewise."""
    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    if prior is None or len(boxes) == 0:
        return boxes, scores, np.full(len(boxes), np.nan)
    r = disagreement(boxes, prior)
    out_b = boxes
    if w != 1.0:
        b = np.asarray(boxes, np.float64).reshape(-1, 4)
        h = b[:, 3] - b[:, 1]
        k = np.exp(-(1.0 - w) * r)                   # h' / h = exp(log h' - log h)
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        hw, hh = (b[:, 2] - b[:, 0]) * k / 2, h * k / 2
        out_b = np.stack([cx - hw, cy - hh, cx + hw, cy + hh], 1).astype(boxes.dtype, copy=False)
    out_s = scores
    if not (math.isinf(sigma_1) and math.isinf(sigma_0)):
        out_s = (np.asarray(scores, np.float64) * np.exp(log_rescore(r, sigma_1, sigma_0))).astype(scores.dtype,
                                                                                                   copy=False)
    return out_b, out_s, r


class PriorDecode:
    """The decoder hook (decode.detect_from_outputs(post=...)): one camera's prior and the three numbers."""

    def __init__(self, prior, w=1.0, sigma_1=INF, sigma_0=INF):
        self.prior, self.w, self.sigma_1, self.sigma_0 = prior, float(w), float(sigma_1), float(sigma_0)

    def __call__(self, det, W=None, H=None):
        b, s, _ = apply(det["boxes"], det["scores"], self.prior, self.w, self.sigma_1, self.sigma_0)
        if b is det["boxes"] and s is det["scores"]:
            return det
        return dict(det, boxes=b, scores=s)
