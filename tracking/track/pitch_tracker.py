"""Tracker v1: players tracked on the pitch plane (docs/system_v2.md §5.5).

The v0 tracker (tracker.py) filters boxes in panorama pixels: a far player moves fewer pixels than a near one,
the lens bends straight runs, and its time constants count frames. v1 tracks the feet on the ground, in metres
and seconds, with the same ByteTrack life cycle:

- State (px, py, vx, vy) per track (pitch_kalman.py), predicted by the time since the last update, so the
  detections may come every picture, every 2nd or 5th, or unevenly. The acceleration noise is physical
  (m^2/s^3 or m/s^2) and does not depend on the rate.
- Measurement: the box's foot point through the camera model (ground.py); its error grows with the box and
  turns with the camera's Jacobian.
- Association: for track i and detection j, with the innovation's covariance S_ij = H P_i H^T + R_j,

      c_ij = d2_ij + log det S_ij - 2 w_s log(score_j),   d2_ij = nu^T S_ij^-1 nu,

  which is minus twice the log-likelihood of the pair up to a constant (a track that has been lost a while
  has a large S and pays for it in log det S), plus a term for the detection's score (w_s = score_weight,
  stages 1 and 3 only, as ByteTrack fuses the score). A pair may match when d2_ij <= gate_d2 and
  c_ij < cost_max; the matches maximise sum(cost_max - c_ij) over one-to-one pairs (our Hungarian,
  tracking/solve/assign.py). This is the likelihood-ratio test of global-nearest-neighbour data association:
  cost_max = 2 log(P_D / (2 pi lambda)) for a detection probability P_D and a density lambda (per m^2) of
  detections that belong to no track.
- Stages as ByteTrack (Zhang et al., ECCV 2022): high-score detections against active and lost tracks
  (cost_high), low-score detections against the active tracks left (cost_low), then the high ones left
  against tentative tracks (cost_tentative).
- Life cycle as v0: birth from a high detection >= new_track_thresh, confirmation after min_hits
  consecutive matches (ids 1, 2, 3, ... at confirmation; the first frame confirms at once), a tentative track
  that misses an update dies, an active one becomes lost and can be re-found in stage 1, a lost one dies
  after max_lost_s seconds. A lost track's velocity may decay (lost_damp_s): a hidden player does not keep
  running in a straight line. An active or tentative track and a lost track closer than dup_m metres are
  one player counted twice; the younger is deleted.
- Output: the active tracks matched in this update, as image boxes (the filtered ground point projected
  back, with the track's smoothed box size; or the matched detection) for the MOT metrics, and their
  ground state [id, px, py, vx, vy] for everything downstream (`last_ground`).

Appearance (W4's embedding, or tracking.track.colour's kit-colour vector) enters the same cost as one more term when
it exists.

Region (optional): the pitch as a box (x0, x1, y0, y1) in the ground frame, metres. region_drop_m >= 0 drops the
detections whose ground point is more than that far outside it (spectators, staff, the next pitch: not measurements at
all); region_birth_m >= 0 lets a track start only inside the region widened by that much (a player who steps out for a
throw-in is still followed, nobody new starts out there). Both default to off.

    tracker = PitchTracker(camera)               # or PitchTracker(camera, PitchTrackerConfig(...))
    for t, dets in frames:                       # t seconds; dets (M, 5) [x, y, w, h, score] image px
        boxes = tracker.update(dets, t)          # (K, 6) [id, x, y, w, h, score]
        ground = tracker.last_ground             # (K, 5) [id, px, py, vx, vy]
    tracker.update_motion(t, measure)            # a picture without detections: velocities from motion vectors

Deterministic: the same input gives the same output.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np
from tracking.solve.assign import linear_sum_assignment

from tracking.track.ground import boxes_from_ground, measurements
from tracking.track.pitch_kalman import PitchKalman
from tracking.track import stream as _stream

TENTATIVE, ACTIVE, LOST = 0, 1, 2


@dataclass(frozen=True)
class PitchTrackerConfig:
    """Scores in [0, 1]; association costs in units of -2 log-likelihood; times in seconds; distances in metres;
    meas_u, meas_v are fractions of the box width and height."""
    high_thresh: float = 0.4        # stage-1 detections
    low_thresh: float = 0.1         # below: dropped; between low and high: stage 2
    new_track_thresh: float = 0.8   # minimum score to start a track
    gate_d2: float = 13.8           # squared Mahalanobis gate (chi-square, 2 dof, 99.9 %)
    cost_high: float = 8.0          # stage 1: active and lost tracks, high detections
    cost_low: float = 4.0           # stage 2: active tracks left, low detections
    cost_tentative: float = 6.0     # stage 3: tentative tracks, high detections left
    score_weight: float = 1.0       # stages 1 and 3: cost -= 2 w log(score)
    min_hits: int = 3               # consecutive matches to confirm a track
    max_lost_s: float = 2.4         # seconds a lost track waits to be re-found
    dup_m: float = 0.3              # active/lost tracks this close are one player
    motion: str = "cwna"            # "cwna" (acc = q, m^2/s^3) or "dwna" (acc = sigma_a, m/s^2)
    acc: float = 4.0
    vel0: float = 3.0               # initial velocity std, m/s
    lost_damp_s: float = 0.0        # a lost track's velocity decays as exp(-t / lost_damp_s); 0: no decay
    meas_u: float = 0.05            # foot point std across / box width
    meas_v: float = 0.08            # foot point std down / box height
    size_alpha: float = 0.3         # output box size: wh <- wh + size_alpha (wh_det - wh) at every match
    output_box: str = "filtered"    # "filtered" (ground state projected back) or "detection"
    confirm_first_frame: bool = True
    fps: float = 25.0               # default time step when update() is given no time
    app_weight: float = 0.0         # appearance: cost += app_weight (1 - cos(track, detection)); 0: off (v1 as before)
    app_momentum: float = 0.9       # a track's embedding: e <- normalise(m e + (1 - m) e_det) at every match
    region_drop_m: float = -1.0     # needs a region: detections more than this outside it are dropped; < 0: off
    region_birth_m: float = -1.0    # needs a region: tracks start only inside it widened by this; < 0: off
    app_pow: float = 1.0            # appearance cost = app_weight (1 - cos)^app_pow: > 1 punishes a clearly different look more
    app_crowd_m: float = -1.0       # a detection with another one closer than this (m) is "in a crowd"; < 0: off
    app_crowd_gain: float = 1.0     # the appearance cost of a detection in a crowd is multiplied by this
    app_crowd_freeze: bool = False  # a detection in a crowd does not update its track's appearance

    def as_dict(self):
        return asdict(self)


def match(cost, valid, cost_max):
    """One-to-one (rows, cols) maximising sum(cost_max - cost) over valid pairs with cost < cost_max."""
    empty = np.zeros(0, dtype=np.int64)
    if cost.size == 0:
        return empty, empty
    w = np.where(valid & (cost < cost_max), cost_max - cost, 0.0)
    rows, cols = linear_sum_assignment(w, maximize=True)
    ok = w[rows, cols] > 0
    return rows[ok].astype(np.int64), cols[ok].astype(np.int64)


class PitchTracker:
    """Online tracker on the pitch plane; call :meth:`update` once per update, in time order."""

    _FIELDS = ("mean", "cov", "state", "track_id", "hits", "t_seen", "born", "score", "det", "wh", "row")

    def __init__(self, camera, config=None, region=None, **overrides):
        cfg = config or PitchTrackerConfig()
        self.cfg = replace(cfg, **overrides) if overrides else cfg
        if self.cfg.output_box not in ("filtered", "detection"):
            raise ValueError(f"output_box must be 'filtered' or 'detection', not {self.cfg.output_box!r}")
        if region is not None:
            region = tuple(float(v) for v in region)
            if len(region) != 4 or region[0] >= region[1] or region[2] >= region[3]:
                raise ValueError(f"region must be (x0, x1, y0, y1) with x0 < x1 and y0 < y1, not {region!r}")
        self.region = region
        self.camera = camera
        self.kf = PitchKalman(self.cfg.acc, self.cfg.motion, self.cfg.vel0)
        self.reset()

    def reset(self):
        self.t = None                                   # time of the last update, s
        self.n_updates = 0
        self.next_id = 1
        self.mean = np.zeros((0, 4))
        self.cov = np.zeros((0, 4, 4))
        self.state = np.zeros(0, dtype=np.int8)
        self.track_id = np.zeros(0, dtype=np.int64)     # 0 while tentative
        self.hits = np.zeros(0, dtype=np.int64)         # consecutive matches while tentative, then all matches
        self.t_seen = np.zeros(0)                       # time of the last match
        self.born = np.zeros(0, dtype=np.int64)         # update index of the birth
        self.score = np.zeros(0)
        self.det = np.zeros((0, 4))                     # last matched detection box, x y w h
        self.wh = np.zeros((0, 2))                      # smoothed box size
        self.row = np.zeros(0, dtype=np.int64)          # caller's index of the last matched detection (-1: none given)
        self.last_rows = np.zeros(0, dtype=np.int64)    # self.row of the tracks in the last output
        self._crowd = None                              # this update's mask of detections in a crowd (app_crowd_m >= 0)
        self.emb = None                                 # (n, D) unit appearance vectors, only with app_weight > 0
        self._e = None                                  # this update's unit detection embeddings (app_weight > 0)
        self.last_ground = np.zeros((0, 5))

    def __len__(self):
        return len(self.state)

    # ------------------------------------------------------------------------------------------- per update
    def update(self, detections, t=None, emb=None, points=None):
        """One update at time t (s; default: the previous time + 1/fps). detections: (M, 5) [x, y, w, h,
        score] in image px; emb (M, D) their appearance vectors (needed with app_weight > 0); points (M, 2) image
        points measured instead of the boxes' bottom centres. Returns (K, 6) [id, x, y, w, h, score] for the active
        tracks matched now, sorted by id; their ground states are in self.last_ground."""
        d = np.asarray(detections, dtype=float).reshape(-1, 5)
        keep = d[:, 4] >= self.cfg.low_thresh
        d = d[keep]
        pts = None if points is None else np.asarray(points, dtype=float).reshape(-1, 2)[keep]
        z, R, ok = measurements(self.camera, d[:, :4], self.cfg.meas_u, self.cfg.meas_v, points=pts)
        e = None if emb is None else np.asarray(emb, dtype=float)
        if e is not None:
            e = (e if e.ndim == 2 else e.reshape(len(keep), -1))[keep][ok]
        return self.update_ground(z[ok], R[ok], d[ok, :4], d[ok, 4], t, emb=e)

    def update_ground(self, z, R, boxes, scores, t=None, emb=None, index=None):
        """update() with the detections already on the ground: z (M, 2), R (M, 2, 2), their image boxes
        (M, 4) and scores (M,) (track_sequence_pitch maps a whole sequence at once); emb (M, D) as in update();
        index (M,) integers the caller wants back for the matched detections (`last_rows`)."""
        cfg = self.cfg
        first = self.t is None
        self._predict_to(t)
        keep = scores >= cfg.low_thresh
        if self.region is not None and cfg.region_drop_m >= 0:
            keep &= self._inside(z, cfg.region_drop_m)
        z, R, boxes, s = z[keep], R[keep], boxes[keep], scores[keep]
        idx = np.full(len(s), -1, dtype=np.int64) if index is None else np.asarray(index, dtype=np.int64)[keep]
        self._crowd = None
        if cfg.app_crowd_m >= 0 and len(z) > 1:
            dd = np.hypot(z[:, None, 0] - z[None, :, 0], z[:, None, 1] - z[None, :, 1])
            np.fill_diagonal(dd, np.inf)
            self._crowd = dd.min(1) < cfg.app_crowd_m
        e = None
        if cfg.app_weight > 0:
            if emb is None:
                raise ValueError("app_weight > 0 needs the detections' embeddings")
            e = np.asarray(emb, dtype=float)
            e = (e if e.ndim == 2 else e.reshape(len(keep), -1))[keep]
            e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)
            if self.emb is None:
                self.emb = np.zeros((len(self.state), e.shape[1]))
        self._e = e
        high = np.flatnonzero(s >= cfg.high_thresh)
        low = np.flatnonzero(s < cfg.high_thresh)

        n = len(self.state)
        pool = np.flatnonzero(self.state != TENTATIVE)
        t1, d1 = self._associate(pool, high, z, R, s, cfg.cost_high, True)
        taken_t = np.zeros(n, dtype=bool)
        taken_t[t1] = True
        taken_d = np.zeros(len(s), dtype=bool)
        taken_d[d1] = True
        rest_active = pool[~taken_t[pool] & (self.state[pool] == ACTIVE)]
        t2, d2 = self._associate(rest_active, low, z, R, s, cfg.cost_low, False)
        tentative = np.flatnonzero(self.state == TENTATIVE)
        high_left = high[~taken_d[high]]
        t3, d3 = self._associate(tentative, high_left, z, R, s, cfg.cost_tentative, True)
        taken_d[d3] = True
        high_left = high_left[~taken_d[high_left]]

        matched_t = np.concatenate([t1, t2, t3])
        matched_d = np.concatenate([d1, d2, d3])
        if len(matched_t):
            self.mean[matched_t], self.cov[matched_t] = self.kf.update(
                self.mean[matched_t], self.cov[matched_t], z[matched_d], R[matched_d])
            self.hits[matched_t] += 1
            self.t_seen[matched_t] = self.t
            self.score[matched_t] = s[matched_d]
            self.det[matched_t] = boxes[matched_d]
            self.row[matched_t] = idx[matched_d]
            self.wh[matched_t] += cfg.size_alpha * (boxes[matched_d, 2:4] - self.wh[matched_t])
            if e is not None:
                mt, md = matched_t, matched_d
                if self._crowd is not None and cfg.app_crowd_freeze:
                    free = ~self._crowd[md]
                    mt, md = mt[free], md[free]
                m = cfg.app_momentum * self.emb[mt] + (1 - cfg.app_momentum) * e[md]
                self.emb[mt] = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
        unmatched = np.ones(n, dtype=bool)
        unmatched[matched_t] = False

        self.state[t1] = ACTIVE                       # includes lost tracks re-found in stage 1
        self.state[t2] = ACTIVE
        self._confirm(t3[self.hits[t3] >= cfg.min_hits])
        self.state[unmatched & (self.state == ACTIVE)] = LOST
        dead = (unmatched & (self.state == TENTATIVE)) | (
            (self.state == LOST) & (self.t - self.t_seen > cfg.max_lost_s + 1e-9))
        self._keep(~dead)

        new = high_left[s[high_left] >= cfg.new_track_thresh]
        if self.region is not None and cfg.region_birth_m >= 0 and len(new):
            new = new[self._inside(z[new], cfg.region_birth_m)]
        self._birth(z[new], R[new], boxes[new], s[new], first, None if e is None else e[new], idx[new])
        self._remove_duplicates()
        self.n_updates += 1
        return self._output()

    def update_motion(self, t, measure):
        """An update without detections at time t (s): every track is predicted to t, and the active tracks'
        velocities are corrected with measured image motion (motion vectors, motion.py). measure(boxes) takes
        the active tracks' predicted image boxes (K, 4) and returns velocities (K, 2) m/s, their covariances
        (K, 2, 2) and a mask (K,) of the valid ones. No track is born, matched, lost or ended here. Returns the
        number of tracks corrected."""
        self._predict_to(t)
        act = np.flatnonzero(self.state == ACTIVE)
        if len(act) == 0:
            return 0
        boxes = boxes_from_ground(self.camera, self.mean[act, :2], self.wh[act])
        v, Rv, ok = measure(boxes)
        idx = act[ok]
        if len(idx):
            self.mean[idx], self.cov[idx] = self.kf.update_velocity(self.mean[idx], self.cov[idx], v[ok], Rv[ok])
        return int(len(idx))

    # ---------------------------------------------------------------------------------------------- helpers
    def _predict_to(self, t):
        """Move every track to time t (default: the previous time + 1/fps); a lost track's velocity decays."""
        cfg = self.cfg
        if t is None:
            t = 0.0 if self.t is None else self.t + 1.0 / cfg.fps
        dt = 0.0 if self.t is None else float(t) - self.t
        if dt < 0:
            raise ValueError(f"time went backwards: {t} after {self.t}")
        self.t = float(t)
        if len(self.state) and dt > 0:
            if cfg.lost_damp_s > 0:
                lost = self.state == LOST
                f = np.exp(-dt / cfg.lost_damp_s)
                self.mean[lost, 2:] *= f
                self.cov[np.ix_(lost, [2, 3], [0, 1, 2, 3])] *= f
                self.cov[np.ix_(lost, [0, 1, 2, 3], [2, 3])] *= f
            self.mean, self.cov = self.kf.predict(self.mean, self.cov, dt)

    def _inside(self, z, margin):
        """Mask of the ground points z (M, 2) inside the region widened by margin metres."""
        x0, x1, y0, y1 = self.region
        return ((z[:, 0] >= x0 - margin) & (z[:, 0] <= x1 + margin)
                & (z[:, 1] >= y0 - margin) & (z[:, 1] <= y1 + margin))

    def _associate(self, tracks, dets, z, R, s, cost_max, with_score):
        empty = np.zeros(0, dtype=np.int64)
        if len(tracks) == 0 or len(dets) == 0:
            return empty, empty
        d2, logdet = self.kf.distances(self.mean[tracks], self.cov[tracks], z[dets], R[dets])
        cost = d2 + logdet
        if with_score and self.cfg.score_weight:
            cost = cost - 2.0 * self.cfg.score_weight * np.log(np.maximum(s[dets], 1e-6))[None, :]
        if self._e is not None:
            u = np.maximum(1.0 - self.emb[tracks] @ self._e[dets].T, 0.0)
            if self.cfg.app_pow != 1.0:
                u = u ** self.cfg.app_pow
            w = self.cfg.app_weight
            if self._crowd is not None and self.cfg.app_crowd_gain != 1.0:
                w = w * np.where(self._crowd[dets], self.cfg.app_crowd_gain, 1.0)[None, :]
            cost = cost + w * u
        r, c = match(cost, d2 <= self.cfg.gate_d2, cost_max)
        return tracks[r], dets[c]

    def _confirm(self, idx):
        if len(idx) == 0:
            return
        self.state[idx] = ACTIVE
        self.track_id[idx] = np.arange(self.next_id, self.next_id + len(idx))
        self.next_id += len(idx)

    def _keep(self, mask):
        for name in self._FIELDS:
            setattr(self, name, getattr(self, name)[mask])
        if self.emb is not None:
            self.emb = self.emb[mask]

    def _birth(self, z, R, boxes, s, first, e=None, idx=None):
        n = len(z)
        if n == 0:
            return
        self.row = np.concatenate([self.row, np.full(n, -1, dtype=np.int64) if idx is None else idx])
        if self.emb is not None:
            self.emb = np.concatenate([self.emb, e])
        mean, cov = self.kf.initiate(z, R)
        self.mean = np.concatenate([self.mean, mean])
        self.cov = np.concatenate([self.cov, cov])
        self.state = np.concatenate([self.state, np.full(n, TENTATIVE, dtype=np.int8)])
        self.track_id = np.concatenate([self.track_id, np.zeros(n, dtype=np.int64)])
        self.hits = np.concatenate([self.hits, np.ones(n, dtype=np.int64)])
        self.t_seen = np.concatenate([self.t_seen, np.full(n, self.t)])
        self.born = np.concatenate([self.born, np.full(n, self.n_updates, dtype=np.int64)])
        self.score = np.concatenate([self.score, s])
        self.det = np.concatenate([self.det, boxes])
        self.wh = np.concatenate([self.wh, boxes[:, 2:4]])
        if self.cfg.min_hits <= 1 or (first and self.cfg.confirm_first_frame):
            self._confirm(np.arange(len(self.state) - n, len(self.state)))

    def _remove_duplicates(self):
        current = np.flatnonzero(self.state != LOST)
        lost = np.flatnonzero(self.state == LOST)
        if len(current) == 0 or len(lost) == 0 or self.cfg.dup_m <= 0:
            return
        dist = np.hypot(*(self.mean[current, None, :2] - self.mean[None, lost, :2]).transpose(2, 0, 1))
        i, j = np.nonzero(dist < self.cfg.dup_m)
        if len(i) == 0:
            return
        older_current = self.born[current[i]] < self.born[lost[j]]
        drop = np.where(older_current, lost[j], current[i])
        keep = np.ones(len(self.state), dtype=bool)
        keep[drop] = False
        self._keep(keep)

    def _output(self):
        idx = np.flatnonzero((self.state == ACTIVE) & (self.t_seen == self.t))
        idx = idx[np.argsort(self.track_id[idx])]
        ids = self.track_id[idx, None].astype(float)
        self.last_ground = np.concatenate([ids, self.mean[idx]], axis=1)
        self.last_rows = self.row[idx]
        if self.cfg.output_box == "filtered":
            box = boxes_from_ground(self.camera, self.mean[idx, :2], self.wh[idx])
        else:
            box = self.det[idx].copy()
        box[:, 2:] = np.maximum(box[:, 2:], 1.0)
        return np.concatenate([ids, box, self.score[idx, None]], axis=1)


def track_sequence_pitch(detections, camera, config=None, frames=None, fps=25.0, with_ground=False, points=None,
                         emb=None, region=None, with_index=False):
    """Run a fresh pitch tracker over a whole sequence.

    detections: (N, 6) rows [frame, x, y, w, h, score] (image px). frames: the frame numbers to process, in
    order (default: every frame from the first to the last detection); frame f is at time f / fps, and a frame
    without detections still ages the tracks. points (N, 2): image points measured instead of the boxes' bottom
    centres (a detector's own ground point); emb (N, D): the detections' appearance vectors (app_weight > 0);
    region (x0, x1, y0, y1): the pitch in the ground frame (region_drop_m, region_birth_m). All default to None, the
    tracker as before. Returns (K, 7) MOT rows [frame, id, x, y, w, h, score], and
    with with_ground also (K, 6) rows [frame, id, px, py, vx, vy]; with with_index also (K,) integers, for every
    returned row the index (into the `detections` argument as given) of the detection it was matched to."""
    cfg = config or PitchTrackerConfig()
    detections = np.asarray(detections, dtype=float).reshape(-1, 6)
    order = np.argsort(detections[:, 0], kind="stable")
    detections = detections[order]
    keep = detections[:, 5] >= cfg.low_thresh
    detections = detections[keep]
    src = order[keep]
    if points is not None:
        points = np.asarray(points, dtype=float).reshape(-1, 2)[order][keep]
    lean = emb is not None and _stream.on()              # HS_STREAM (R168b): the appearance rows are widened a picture at a time, not as a whole
    if emb is not None:
        if lean:
            emb_src = emb if (isinstance(emb, np.ndarray) and emb.ndim == 2 and len(emb) == len(order)) else np.asarray(emb, dtype=float).reshape(len(order), -1)
        else:
            emb = np.asarray(emb, dtype=float).reshape(len(order), -1)[order][keep]
    if frames is None:
        if len(detections) == 0:
            if with_index:
                return np.zeros((0, 7)), np.zeros((0, 6)), np.zeros(0, dtype=np.int64)
            return (np.zeros((0, 7)), np.zeros((0, 6))) if with_ground else np.zeros((0, 7))
        frames = np.arange(int(detections[0, 0]), int(detections[-1, 0]) + 1)
    frames = np.asarray(frames)
    z, R, ok = measurements(camera, detections[:, 1:5], cfg.meas_u, cfg.meas_v, points=points)
    detections, z, R, src = detections[ok], z[ok], R[ok], src[ok]
    if emb is not None and not lean:
        emb = emb[ok]
    lo = np.searchsorted(detections[:, 0], frames, "left")
    hi = np.searchsorted(detections[:, 0], frames, "right")
    tracker = PitchTracker(camera, cfg, region=region)
    out, ground, back = [], [], []
    for f, a, b in zip(frames, lo, hi):
        e = None if emb is None else (np.asarray(emb_src[src[a:b]], dtype=float) if lean else emb[a:b])
        res = tracker.update_ground(z[a:b], R[a:b], detections[a:b, 1:5], detections[a:b, 5], float(f) / fps,
                                    emb=e, index=src[a:b])
        if len(res):
            col = np.full((len(res), 1), float(f))
            out.append(np.concatenate([col, res], axis=1))
            ground.append(np.concatenate([col, tracker.last_ground], axis=1))
            back.append(tracker.last_rows)
    rows = np.concatenate(out) if out else np.zeros((0, 7))
    if with_index:
        return (rows, (np.concatenate(ground) if ground else np.zeros((0, 6))),
                np.concatenate(back) if back else np.zeros(0, dtype=np.int64))
    if with_ground:
        return rows, (np.concatenate(ground) if ground else np.zeros((0, 6)))
    return rows
