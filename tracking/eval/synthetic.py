"""Synthetic detector: detections made from ground-truth boxes with controlled errors.

It measures a tracker on its own. With a real detector, tracking errors cannot
be told apart from detection errors, and detection quality cannot be dialled
up or down; here every error source has its own knob (DetectorNoise):

- Misses. Per player, a two-state Markov chain over frames (seen / missed,
  a Gilbert-Elliott channel) with stationary miss probability ``miss`` and
  mean burst length L = ``miss_burst`` frames:
      P(missed -> seen) = 1/L,   P(seen -> missed) = miss / (L (1 - miss)).
  Real misses come in bursts (occlusion, motion blur). Bursts of L = 1 have
  length exactly 1; independent misses would be L = 1 / (1 - miss).
- Occlusion. occ = the largest fraction of the box covered by the box of a
  player in front of it (lower box bottom edge = closer to the camera). A
  player with occ >= ``occl_drop`` is not detected at all (hidden), and the
  score of the others drops by ``occl_score * occ``.
- Jitter, proportional to the box size and independent between frames:
  centre x += N(0, (j w)^2), centre y += N(0, (j h)^2), w *= 1 + N(0, j^2),
  h *= 1 + N(0, j^2), j = ``jitter`` (sizes kept above 30 %).
- Scores: N(score_mean - occl_score * occ, score_noise^2), clipped to [0.01, 0.99].
- Duplicates. With probability ``dup_rate`` a detected player also gets a second
  box on its upper body (height x U(0.5, 0.8), same top edge, own jitter) with
  score x U(0.4, 0.9): the torso box that NMS sometimes lets through.
- False positives: clutter objects born at a Poisson rate fp / fp_life per
  frame, each living a geometric number of frames with mean ``fp_life``, so
  ``fp`` of them are visible per frame on average (the process is started in
  its stationary state). Each has a player-like size (a random GT box of its
  birth frame, scaled by U(0.8, 1.2)), a start position uniform over the area
  the GT boxes cover, a slow random walk (0.02 of its height per frame), a
  base score N(fp_score, fp_score_std^2) and per-frame score noise.

Not modelled (see docs/tracking_v0.md): persistent person-like distractors
(referees, substitutes, spectators), boxes merged over two players, detector
errors that are correlated between frames, and camera effects.

Each error source draws from its own random stream spawned from ``seed``, so a
given (GT, noise, seed) always gives the same detections, and changing one knob
(say the jitter) leaves the others' draws (say which boxes are missed) as they were.
"""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class DetectorNoise:
    miss: float = 0.1            # stationary probability that a player is missed
    miss_burst: float = 5.0      # mean length of a miss burst, frames
    jitter: float = 0.05         # box noise std, fraction of the box size
    fp: float = 0.0              # mean number of false positives per frame
    fp_life: float = 5.0         # mean lifetime of a false positive, frames
    fp_score: float = 0.3        # mean base score of a false positive
    fp_score_std: float = 0.15
    score_mean: float = 0.85     # score of a fully visible player ...
    score_noise: float = 0.1     # ... and its per-frame noise
    occl_score: float = 0.5      # score drop per unit of occlusion
    occl_drop: float = 0.7       # occlusion at which a player is not detected
    dup_rate: float = 0.02       # probability of a duplicate (torso) box

    def as_dict(self):
        return asdict(self)


def occlusion(boxes):
    """For boxes (n, 4) [x, y, w, h] of one frame: the largest fraction of each box
    covered by one box whose bottom edge is lower in the image (closer to the camera)."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = x1 + b[:, 2], y1 + b[:, 3]
    iw = np.clip(np.minimum(x2[:, None], x2[None]) - np.maximum(x1[:, None], x1[None]), 0, None)
    ih = np.clip(np.minimum(y2[:, None], y2[None]) - np.maximum(y1[:, None], y1[None]), 0, None)
    cover = iw * ih / np.maximum(b[:, 2] * b[:, 3], 1e-9)[:, None]
    in_front = y2[None, :] > y2[:, None]
    return np.where(in_front, cover, 0.0).max(axis=1, initial=0.0)


def _markov_misses(rng, n_frames, n_ids, miss, burst):
    """(n_frames, n_ids) bool: missed, per id a Gilbert-Elliott chain (see module docstring)."""
    if miss <= 0:
        return np.zeros((n_frames, n_ids), dtype=bool)
    if miss >= 1:
        return np.ones((n_frames, n_ids), dtype=bool)
    burst = max(float(burst), miss / (1 - miss))       # keeps P(seen -> missed) <= 1
    p_end, p_start = 1.0 / burst, miss / (burst * (1 - miss))
    u = rng.random((n_frames, n_ids))
    out = np.empty((n_frames, n_ids), dtype=bool)
    state = u[0] < miss                                 # stationary start
    out[0] = state
    for f in range(1, n_frames):
        state = np.where(state, u[f] >= p_end, u[f] < p_start)
        out[f] = state
    return out


def _jitter(rng, cx, cy, w, h, j):
    e = rng.normal(size=(len(cx), 4))
    return (cx + j * w * e[:, 0], cy + j * h * e[:, 1],
            w * np.maximum(0.3, 1 + j * e[:, 2]), h * np.maximum(0.3, 1 + j * e[:, 3]))


def synthesize(gt, noise=DetectorNoise(), seed=0):
    """Detections for a GT sequence.

    gt: rows [frame, id, x, y, w, h, ...]. Returns (dets, source, stats):
    dets (N, 6) [frame, x, y, w, h, score] sorted by frame; source (N,) the GT id
    of a true detection, minus the GT id for a duplicate, 0 for a false
    positive; stats: realised counts."""
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    r_miss, r_box, r_score, r_dup, r_fp = streams
    gt = np.asarray(gt, dtype=float)[:, :6]
    gt = gt[np.lexsort((gt[:, 1], gt[:, 0]))]
    frames, fi = np.unique(gt[:, 0].astype(np.int64), return_inverse=True)
    ids, ii = np.unique(gt[:, 1].astype(np.int64), return_inverse=True)
    n = len(gt)
    lo = np.searchsorted(fi, np.arange(len(frames)), "left")
    hi = np.searchsorted(fi, np.arange(len(frames)), "right")

    occ = np.zeros(n)
    for a, b in zip(lo, hi):
        occ[a:b] = occlusion(gt[a:b, 2:6])
    missed = _markov_misses(r_miss, len(frames), len(ids), noise.miss, noise.miss_burst)[fi, ii]
    hidden = occ >= noise.occl_drop
    seen = ~missed & ~hidden

    x, y, w, h = gt[:, 2], gt[:, 3], gt[:, 4], gt[:, 5]
    cx, cy, dw, dh = _jitter(r_box, x + w / 2, y + h / 2, w, h, noise.jitter)
    score = np.clip(noise.score_mean - noise.occl_score * occ + noise.score_noise * r_score.normal(size=n), 0.01, 0.99)
    parts = [np.c_[gt[:, 0], cx - dw / 2, cy - dh / 2, dw, dh, score][seen]]
    source = [gt[seen, 1].astype(np.int64)]

    # duplicates: upper-body boxes of detected players
    dup = seen & (r_dup.random(n) < noise.dup_rate)
    k = int(dup.sum())
    if k:
        uw, uh = r_dup.uniform(0.9, 1.1, k) * w[dup], r_dup.uniform(0.5, 0.8, k) * h[dup]
        ucx, ucy, uw, uh = _jitter(r_dup, x[dup] + w[dup] / 2, y[dup] + uh / 2, uw, uh, noise.jitter)
        us = np.clip(score[dup] * r_dup.uniform(0.4, 0.9, k), 0.01, 0.99)
        parts.append(np.c_[gt[dup, 0], ucx - uw / 2, ucy - uh / 2, uw, uh, us])
        source.append(-gt[dup, 1].astype(np.int64))

    # false positives: stationary birth-death process of clutter objects
    n_fp_rows = 0
    if noise.fp > 0:
        f0, f1 = int(frames[0]), int(frames[-1])
        burn = int(np.ceil(10 * noise.fp_life))
        births = r_fp.poisson(noise.fp / noise.fp_life, size=f1 - f0 + 1 + burn)
        start = np.repeat(np.arange(f0 - burn, f1 + 1), births)
        life = r_fp.geometric(1.0 / noise.fp_life, size=len(start)) if noise.fp_life > 1 else np.ones(len(start), int)
        end = np.minimum(start + life - 1, f1)
        keep = end >= f0
        start, life = start[keep], (end - start + 1)[keep]
        m = len(start)
        if m:
            # size from a random GT box of the birth frame (clamped into the sequence)
            bf = np.searchsorted(frames, np.clip(start, f0, f1))
            bf = np.minimum(bf, len(frames) - 1)
            pick = lo[bf] + (r_fp.random(m) * (hi[bf] - lo[bf])).astype(np.int64)
            fw = w[pick] * r_fp.uniform(0.8, 1.2, m)
            fh = h[pick] * r_fp.uniform(0.8, 1.2, m)
            xmin, ymin = x.min(), y.min()
            xmax, ymax = (x + w).max(), (y + h).max()
            fcx = r_fp.uniform(xmin + fw / 2, np.maximum(xmin + fw / 2, xmax - fw / 2))
            fcy = r_fp.uniform(ymin + fh / 2, np.maximum(ymin + fh / 2, ymax - fh / 2))
            base = r_fp.normal(noise.fp_score, noise.fp_score_std, m)
            obj = np.repeat(np.arange(m), life)
            age = np.arange(len(obj)) - np.repeat(np.cumsum(life) - life, life)
            fr = start[obj] + age
            step = r_fp.normal(0, 0.02, (len(obj), 2)) * fh[obj, None]
            step[age == 0] = 0.0
            walk = np.cumsum(step, axis=0)
            walk -= np.repeat(walk[np.cumsum(life) - life], life, axis=0)   # restart the walk per object
            vis = fr >= f0
            obj, fr, walk = obj[vis], fr[vis], walk[vis]
            jcx, jcy, jw, jh = _jitter(r_fp, fcx[obj] + walk[:, 0], fcy[obj] + walk[:, 1], fw[obj], fh[obj], noise.jitter)
            js = np.clip(base[obj] + noise.score_noise * r_fp.normal(size=len(obj)), 0.01, 0.99)
            parts.append(np.c_[fr, jcx - jw / 2, jcy - jh / 2, jw, jh, js])
            source.append(np.zeros(len(obj), dtype=np.int64))
            n_fp_rows = len(obj)

    dets = np.concatenate(parts)
    source = np.concatenate(source)
    order = np.argsort(dets[:, 0], kind="stable")
    stats = {"gt": n, "detected": int(seen.sum()), "missed": int(missed.sum()),
             "hidden": int((hidden & ~missed).sum()), "duplicates": k, "false_positives": n_fp_rows,
             "frames": len(frames)}
    return dets[order], source[order], stats
