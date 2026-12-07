"""ByteTrack-style online tracker for players (tracking by detection).

Written from the ByteTrack paper (Zhang et al., "ByteTrack: Multi-Object
Tracking by Associating Every Detection Box", ECCV 2022); no code is copied.
The idea: keep the low-score detections instead of throwing them away, but
only let them continue tracks that already exist. A partly hidden player gets
a low score from the detector; using that box keeps the player's track alive
through the occlusion, while low-score clutter never starts a track.

Per frame, given detections [x, y, w, h, score] (pixels, top-left corner):

1. Predict every track one frame ahead with the Kalman filter (kalman.py).
   Lost tracks keep drifting with their last velocity, at constant size.
2. Split the detections: high (score >= high_thresh), low (low_thresh <=
   score < high_thresh); the rest is dropped.
3. Stage 1: high detections against active and lost tracks.
4. Stage 2: low detections against the active tracks still unmatched (a low
   box neither revives a lost track nor starts a new one).
5. Stage 3: remaining high detections against tentative tracks.
6. Life cycle:
   - birth: a high detection left over with score >= new_track_thresh starts a
     tentative track (no id yet);
   - confirmation: a tentative track matched in min_hits consecutive frames
     becomes active and receives the next id (1, 2, 3, ... in order of
     confirmation, so ids have no gaps). In the first frame of a sequence
     detections are confirmed at once, as in ByteTrack (there is no history to
     wait for);
   - a tentative track that misses a frame is deleted;
   - an active track that is not matched becomes lost; it is still predicted
     and can be re-found in stage 1 with its old id;
   - death: a lost track is deleted after more than max_lost frames without
     a match;
   - duplicates: an active or tentative track and a lost track whose boxes
     overlap with IoU > dup_iou are one player counted twice; the younger of
     the two is deleted.
7. Output: the active tracks matched in this frame, with the Kalman-filtered
   box (output_box="filtered") or the matched detection ("detection").

Association: the similarity of a track and a detection is the IoU of the
predicted box and the detection box, optionally buffered (boxes.py), and in
stages 1 and 3 optionally multiplied by the detection score (fuse_score). With
a gate tau, the matches maximise sum(sim - tau) over one-to-one pairs with
sim > tau: the Hungarian algorithm (tracking/solve/assign.py) on the
weights max(sim - tau, 0). Up to a constant this equals minimising
sum(1 - sim) over the matched pairs plus (1 - tau)/2 for every box left
unmatched, i.e. the cost-limited assignment used by the SORT family.

    tracker = ByteTracker()                  # or ByteTracker(TrackerConfig(...))
    for dets in frames:                      # dets: (M, 5) [x, y, w, h, score]
        tracks = tracker.update(dets)        # (K, 6) [id, x, y, w, h, score]

State is kept as stacked arrays (one row per track), so a frame costs a fixed
number of NumPy calls; the result is deterministic.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np
from tracking.solve.assign import linear_sum_assignment

from tracking.track.boxes import buffered_iou, cxcywh_to_xywh, xywh_to_cxcywh
from tracking.track.kalman import BoxKalmanFilter

TENTATIVE, ACTIVE, LOST = 0, 1, 2


@dataclass(frozen=True)
class TrackerConfig:
    """Thresholds (scores in [0, 1], IoU gates, frames at 25 fps) and the
    Kalman noise scales (fractions of the box size, see kalman.py).

    The defaults were chosen on the SoccerTrack v2 validation matches with the
    synthetic detector (docs/tracking_v0.md: coordinate descent from ByteTrack's
    MOT17 settings, then a pre-registered check that kept ByteTrack's second
    stage). The score thresholds depend on how a detector's scores are
    calibrated and must be re-tuned for every real detector; iou_low was not
    exercised by the tuning and is ByteTrack's value."""
    high_thresh: float = 0.4        # stage-1 detections (ByteTrack: 0.5)
    low_thresh: float = 0.1         # below: dropped; between low and high: stage 2
    new_track_thresh: float = 0.8   # minimum score to start a track (ByteTrack: 0.6)
    iou_high: float = 0.1           # stage-1 gate on IoU * score (ByteTrack: 0.2)
    iou_low: float = 0.5            # stage-2 gate (active tracks, low detections)
    iou_tentative: float = 0.3      # stage-3 gate (tentative tracks, high detections)
    buffer: float = 0.2             # IoU buffer, fraction of the box size added on each side (ByteTrack: 0)
    fuse_score: bool = True         # stages 1 and 3: similarity = IoU * score
    min_hits: int = 3               # consecutive matches to confirm a track (ByteTrack: 2)
    max_lost: int = 60              # frames a lost track waits to be re-found (ByteTrack: 30)
    dup_iou: float = 0.85           # active/lost overlap treated as one player
    confirm_first_frame: bool = True
    output_box: str = "filtered"    # "filtered" (Kalman) or "detection"
    std_acc: float = 0.005          # centre acceleration std / h (GT second differences: 0.02)
    std_acc_size: float = 0.02      # size acceleration std / h
    std_meas: float = 0.1           # detection error std / box side
    std_vel0: float = 0.1           # initial velocity std / h

    def as_dict(self):
        return asdict(self)


def match(sim, gate):
    """One-to-one (rows, cols) maximising sum(sim - gate) over pairs with sim > gate."""
    empty = np.zeros(0, dtype=np.int64)
    if sim.size == 0:
        return empty, empty
    w = np.where(sim > gate, sim - gate, 0.0)
    rows, cols = linear_sum_assignment(w, maximize=True)
    ok = w[rows, cols] > 0
    return rows[ok].astype(np.int64), cols[ok].astype(np.int64)


class ByteTracker:
    """Online tracker; call :meth:`update` once per frame, in order."""

    def __init__(self, config=None, **overrides):
        cfg = config or TrackerConfig()
        self.cfg = replace(cfg, **overrides) if overrides else cfg
        if self.cfg.output_box not in ("filtered", "detection"):
            raise ValueError(f"output_box must be 'filtered' or 'detection', not {self.cfg.output_box!r}")
        self.kf = BoxKalmanFilter(self.cfg.std_acc, self.cfg.std_acc_size, self.cfg.std_meas, self.cfg.std_vel0)
        self.reset()

    def reset(self):
        self.frame = -1                          # index of the last processed frame
        self.next_id = 1
        self.mean = np.zeros((0, 8))
        self.cov = np.zeros((0, 8, 8))
        self.state = np.zeros(0, dtype=np.int8)
        self.track_id = np.zeros(0, dtype=np.int64)   # 0 while tentative
        self.hits = np.zeros(0, dtype=np.int64)       # frames matched (consecutive while tentative)
        self.missed = np.zeros(0, dtype=np.int64)     # frames since the last match
        self.born = np.zeros(0, dtype=np.int64)
        self.score = np.zeros(0)
        self.det = np.zeros((0, 4))                   # last matched detection, cx cy w h

    def __len__(self):
        return len(self.state)

    # ------------------------------------------------------------------ per frame
    def update(self, detections):
        """Process one frame. detections: (M, 5) [x, y, w, h, score].
        Returns (K, 6) [id, x, y, w, h, score] for the active tracks matched in
        this frame, sorted by id."""
        cfg = self.cfg
        self.frame += 1
        d = np.asarray(detections, dtype=float).reshape(-1, 5)
        d = d[d[:, 4] >= cfg.low_thresh]
        z, s = xywh_to_cxcywh(d[:, :4]), d[:, 4]
        high = np.flatnonzero(s >= cfg.high_thresh)
        low = np.flatnonzero(s < cfg.high_thresh)

        if len(self.state):
            self.mean[self.state == LOST, 6:8] = 0.0      # lost: keep the size, drift with the centre velocity
            self.mean, self.cov = self.kf.predict(self.mean, self.cov)

        n = len(self.state)
        pool = np.flatnonzero(self.state != TENTATIVE)
        t1, d1 = self._associate(pool, high, z, s, cfg.iou_high, cfg.fuse_score)
        taken_t = np.zeros(n, dtype=bool)
        taken_t[t1] = True
        taken_d = np.zeros(len(s), dtype=bool)
        taken_d[d1] = True
        rest_active = pool[~taken_t[pool] & (self.state[pool] == ACTIVE)]
        t2, d2 = self._associate(rest_active, low, z, s, cfg.iou_low, False)
        tentative = np.flatnonzero(self.state == TENTATIVE)
        high_left = high[~taken_d[high]]
        t3, d3 = self._associate(tentative, high_left, z, s, cfg.iou_tentative, cfg.fuse_score)
        taken_d[d3] = True
        high_left = high_left[~taken_d[high_left]]

        matched_t = np.concatenate([t1, t2, t3])
        matched_d = np.concatenate([d1, d2, d3])
        if len(matched_t):
            self.mean[matched_t], self.cov[matched_t] = self.kf.update(
                self.mean[matched_t], self.cov[matched_t], z[matched_d])
            self.hits[matched_t] += 1
            self.score[matched_t] = s[matched_d]
            self.det[matched_t] = z[matched_d]
        unmatched = np.ones(n, dtype=bool)
        unmatched[matched_t] = False
        self.missed[unmatched] += 1
        self.missed[matched_t] = 0

        self.state[t1] = ACTIVE                          # includes lost tracks re-found in stage 1
        self.state[t2] = ACTIVE
        self._confirm(t3[self.hits[t3] >= cfg.min_hits])
        self.state[unmatched & (self.state == ACTIVE)] = LOST
        dead = (unmatched & (self.state == TENTATIVE)) | ((self.state == LOST) & (self.missed > cfg.max_lost))
        self._keep(~dead)

        new = high_left[s[high_left] >= cfg.new_track_thresh]
        self._birth(z[new], s[new])
        self._remove_duplicates()
        return self._output()

    # -------------------------------------------------------------------- helpers
    def _associate(self, tracks, dets, z, s, gate, fuse):
        empty = np.zeros(0, dtype=np.int64)
        if len(tracks) == 0 or len(dets) == 0:
            return empty, empty
        sim = buffered_iou(self.mean[tracks, :4], z[dets], self.cfg.buffer)
        if fuse:
            sim = sim * s[dets][None, :]
        r, c = match(sim, gate)
        return tracks[r], dets[c]

    def _confirm(self, idx):
        if len(idx) == 0:
            return
        self.state[idx] = ACTIVE
        self.track_id[idx] = np.arange(self.next_id, self.next_id + len(idx))
        self.next_id += len(idx)

    def _keep(self, mask):
        for name in ("mean", "cov", "state", "track_id", "hits", "missed", "born", "score", "det"):
            setattr(self, name, getattr(self, name)[mask])

    def _birth(self, z, s):
        n = len(z)
        if n == 0:
            return
        mean, cov = self.kf.initiate(z)
        self.mean = np.concatenate([self.mean, mean])
        self.cov = np.concatenate([self.cov, cov])
        self.state = np.concatenate([self.state, np.full(n, TENTATIVE, dtype=np.int8)])
        self.track_id = np.concatenate([self.track_id, np.zeros(n, dtype=np.int64)])
        self.hits = np.concatenate([self.hits, np.ones(n, dtype=np.int64)])
        self.missed = np.concatenate([self.missed, np.zeros(n, dtype=np.int64)])
        self.born = np.concatenate([self.born, np.full(n, self.frame, dtype=np.int64)])
        self.score = np.concatenate([self.score, s])
        self.det = np.concatenate([self.det, z])
        if self.cfg.min_hits <= 1 or (self.frame == 0 and self.cfg.confirm_first_frame):
            self._confirm(np.arange(len(self.state) - n, len(self.state)))

    def _remove_duplicates(self):
        current = np.flatnonzero(self.state != LOST)
        lost = np.flatnonzero(self.state == LOST)
        if len(current) == 0 or len(lost) == 0:
            return
        i, j = np.nonzero(buffered_iou(self.mean[current, :4], self.mean[lost, :4]) > self.cfg.dup_iou)
        if len(i) == 0:
            return
        older_current = self.born[current[i]] < self.born[lost[j]]
        drop = np.where(older_current, lost[j], current[i])
        keep = np.ones(len(self.state), dtype=bool)
        keep[drop] = False
        self._keep(keep)

    def _output(self):
        idx = np.flatnonzero((self.state == ACTIVE) & (self.missed == 0))
        idx = idx[np.argsort(self.track_id[idx])]
        box = self.mean[idx, :4] if self.cfg.output_box == "filtered" else self.det[idx]
        xywh = cxcywh_to_xywh(box)
        xywh[:, 2:] = np.maximum(xywh[:, 2:], 1.0)
        return np.concatenate([self.track_id[idx, None].astype(float), xywh, self.score[idx, None]], axis=1)


def track_sequence(detections, config=None, frames=None):
    """Run a fresh tracker over a whole sequence.

    detections: (N, 6) rows [frame, x, y, w, h, score]. frames: the frame
    numbers to process, in order (default: every frame from the first to the
    last detection); a frame without detections still ages the tracks.
    Returns (K, 7) MOT rows [frame, id, x, y, w, h, score]."""
    detections = np.asarray(detections, dtype=float).reshape(-1, 6)
    detections = detections[np.argsort(detections[:, 0], kind="stable")]
    if frames is None:
        if len(detections) == 0:
            return np.zeros((0, 7))
        frames = np.arange(int(detections[0, 0]), int(detections[-1, 0]) + 1)
    frames = np.asarray(frames)
    lo = np.searchsorted(detections[:, 0], frames, "left")
    hi = np.searchsorted(detections[:, 0], frames, "right")
    tracker = ByteTracker(config)
    out = []
    for f, a, b in zip(frames, lo, hi):
        res = tracker.update(detections[a:b, 1:6])
        if len(res):
            out.append(np.concatenate([np.full((len(res), 1), float(f)), res], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 7))
