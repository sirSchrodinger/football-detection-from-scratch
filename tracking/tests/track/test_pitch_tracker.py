"""Tracker v1 on the pitch plane: the filter, the measurement model and the tracker (tracking/track/pitch_*.py,
ground.py). Synthetic scenes only: players on known paths seen through a known camera."""
import numpy as np
import pytest

from tracking.track import TrackerConfig, track_sequence
from tracking.track.ground import (PlaneCamera, boxes_from_ground, foot_points, ground_jacobian, measurements,
                                   project_ground)
from tracking.track.pitch_kalman import PitchKalman, inv2
from tracking.track.pitch_tracker import PitchTracker, PitchTrackerConfig, track_sequence_pitch


class AffineCamera:
    """ground(px) = A px + b: a camera whose Jacobian is known exactly."""

    def __init__(self, A, b):
        self.A, self.b = np.asarray(A, float), np.asarray(b, float)
        self.Ainv = np.linalg.inv(self.A)

    def ground(self, px):
        return np.asarray(px, float).reshape(-1, 2) @ self.A.T + self.b

    def project(self, P):
        return (np.asarray(P, float).reshape(-1, 3)[:, :2] - self.b) @ self.Ainv.T


class PerspectiveCamera:
    """A plane homography (a tilted camera over the pitch): far rows cover more metres per pixel."""

    def __init__(self):
        self.H = np.array([[0.05, 0.0, -50.0], [0.0, 0.08, -20.0], [0.0, 0.0012, 1.0]])   # px -> ground
        self.Hinv = np.linalg.inv(self.H)

    def ground(self, px):
        q = np.c_[np.asarray(px, float).reshape(-1, 2), np.ones(len(np.asarray(px).reshape(-1, 2)))] @ self.H.T
        return q[:, :2] / q[:, 2:3]

    def project(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        q = np.c_[P[:, :2], np.ones(len(P))] @ self.Hinv.T
        return q[:, :2] / q[:, 2:3]


# --------------------------------------------------------------------------------------------- the filter
def test_inv2_matches_numpy():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 2, 2))
    S = A @ A.transpose(0, 2, 1) + 0.1 * np.eye(2)
    inv, det = inv2(S)
    assert np.allclose(inv, np.linalg.inv(S))
    assert np.allclose(det, np.linalg.det(S))


def test_cwna_is_rate_consistent_and_dwna_is_not():
    """Two steps of dt give the covariance of one step of 2 dt for the continuous model (the property that lets
    one setting serve every detection rate); the piecewise-constant model fails the same check."""
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 4, 4))
    P0 = A @ A.transpose(0, 2, 1) + np.eye(4)
    x0 = rng.normal(size=(3, 4))
    kf = PitchKalman(acc=3.0, motion="cwna")
    m1, P1 = kf.predict(*kf.predict(x0, P0, 0.04), 0.04)
    m2, P2 = kf.predict(x0, P0, 0.08)
    assert np.allclose(m1, m2) and np.allclose(P1, P2)
    kd = PitchKalman(acc=3.0, motion="dwna")
    _, D1 = kd.predict(*kd.predict(x0, P0, 0.04), 0.04)
    _, D2 = kd.predict(x0, P0, 0.08)
    assert not np.allclose(D1, D2)


def test_dwna_noise_formula():
    Q = PitchKalman(acc=2.0, motion="dwna").process_noise(np.array([0.5]))[0]
    dt, s2 = 0.5, 4.0
    assert np.isclose(Q[0, 0], s2 * dt ** 4 / 4) and np.isclose(Q[0, 2], s2 * dt ** 3 / 2)
    assert np.isclose(Q[2, 2], s2 * dt ** 2) and Q[0, 1] == 0 and Q[0, 3] == 0


def test_update_is_the_kalman_update():
    """Against the textbook form with explicit inverses; the covariance stays symmetric and shrinks."""
    rng = np.random.default_rng(2)
    kf = PitchKalman()
    A = rng.normal(size=(5, 4, 4))
    P = A @ A.transpose(0, 2, 1) + np.eye(4)
    x = rng.normal(size=(5, 4))
    B = rng.normal(size=(5, 2, 2))
    R = B @ B.transpose(0, 2, 1) + 0.1 * np.eye(2)
    z = rng.normal(size=(5, 2))
    m, C = kf.update(x, P, z, R)
    H = np.c_[np.eye(2), np.zeros((2, 2))]
    for i in range(5):
        S = H @ P[i] @ H.T + R[i]
        K = P[i] @ H.T @ np.linalg.inv(S)
        assert np.allclose(m[i], x[i] + K @ (z[i] - H @ x[i]))
        assert np.allclose(C[i], (np.eye(4) - K @ H) @ P[i])
        assert np.allclose(C[i], C[i].T)
        assert np.trace(C[i][:2, :2]) < np.trace(P[i][:2, :2])


def test_distances_match_a_direct_computation():
    rng = np.random.default_rng(3)
    kf = PitchKalman()
    mean, cov = kf.initiate(rng.normal(size=(4, 2)), np.broadcast_to(0.2 * np.eye(2), (4, 2, 2)))
    z = rng.normal(size=(3, 2))
    R = np.broadcast_to(np.diag([0.1, 0.3]), (3, 2, 2))
    d2, logdet = kf.distances(mean, cov, z, R)
    for i in range(4):
        for j in range(3):
            S = cov[i, :2, :2] + R[j]
            nu = z[j] - mean[i, :2]
            assert np.isclose(d2[i, j], nu @ np.linalg.inv(S) @ nu)
            assert np.isclose(logdet[i, j], np.log(np.linalg.det(S)))


# ------------------------------------------------------------------------------------- measurement model
def test_jacobian_and_noise_of_an_affine_camera():
    A = np.array([[0.05, 0.01], [0.0, 0.2]])
    cam = AffineCamera(A, [3.0, -1.0])
    boxes = np.array([[100.0, 50.0, 20.0, 60.0], [300.0, 10.0, 10.0, 30.0]])
    J = ground_jacobian(cam, foot_points(boxes))
    assert np.allclose(J, A)
    z, R, ok = measurements(cam, boxes, 0.1, 0.2)
    assert ok.all()
    assert np.allclose(z, cam.ground(foot_points(boxes)))
    for k, (w, h) in enumerate(boxes[:, 2:]):
        assert np.allclose(R[k], A @ np.diag([(0.1 * w) ** 2, (0.2 * h) ** 2]) @ A.T)


def test_far_rows_get_a_larger_depth_error():
    """Through a perspective camera the same box error is more metres far away (the reason R is per box)."""
    cam = PerspectiveCamera()
    near = np.array([[600.0, 600.0, 30.0, 80.0]])
    far = np.array([[600.0, 100.0, 30.0, 80.0]])
    _, Rn, _ = measurements(cam, near, 0.05, 0.05)
    _, Rf, _ = measurements(cam, far, 0.05, 0.05)
    assert Rf[0, 1, 1] > 2 * Rn[0, 1, 1]


def test_boxes_round_trip_through_the_ground():
    cam = PerspectiveCamera()
    boxes = np.array([[500.0, 300.0, 24.0, 70.0], [800.0, 120.0, 12.0, 40.0]])
    z, _, _ = measurements(cam, boxes, 0.05, 0.05)
    back = boxes_from_ground(cam, z, boxes[:, 2:])
    assert np.allclose(back, boxes, atol=1e-6)
    assert np.allclose(project_ground(cam, z), foot_points(boxes), atol=1e-6)


# ------------------------------------------------------------------------------------------------ tracker
def scene(n_frames=125, fps=25.0, cam=None, seed=0, jitter=0.0):
    """Four players running straight and curved paths at 2-6 m/s; boxes 0.5 x 1.8 m drawn through cam."""
    cam = cam or PlaneCamera(20.0)
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames) / fps
    paths = [np.c_[-10 + 5 * t, 0 * t], np.c_[10 - 4 * t, 3 + 0 * t],
             np.c_[5 * np.cos(0.4 * t), 10 + 5 * np.sin(0.4 * t)], np.c_[0 * t - 20, -5 + 2 * t]]
    rows = []
    for pid, p in enumerate(paths, 1):
        feet = project_ground(cam, p)
        h = 1.8 * 20.0 * np.ones(n_frames)
        w = 0.5 * 20.0 * np.ones(n_frames)
        fx = feet[:, 0] + jitter * w * rng.normal(size=n_frames)
        fy = feet[:, 1] + jitter * h * rng.normal(size=n_frames)
        for f in range(n_frames):
            rows.append([f, pid, fx[f] - w[f] / 2, fy[f] - h[f], w[f], h[f]])
    return np.array(rows), cam


def dets_of(gt, score=0.9):
    return np.c_[gt[:, 0], gt[:, 2:6], np.full(len(gt), score)]


def id_map(gt, out):
    """{gt id: set of tracker ids that output a box within 1 px of its boxes}."""
    res = {}
    for f, i, x, y, w, h in gt:
        o = out[(out[:, 0] == f)]
        if not len(o):
            continue
        d = np.abs(o[:, 2:4] - [x, y]).max(1)
        k = np.argmin(d)
        if d[k] < 1.0:
            res.setdefault(int(i), set()).add(int(o[k, 1]))
    return res


def test_perfect_detections_one_id_per_player():
    gt, cam = scene()
    out = track_sequence_pitch(dets_of(gt), cam, PitchTrackerConfig(output_box="detection"))
    ids = id_map(gt, out)
    assert sorted(ids) == [1, 2, 3, 4]
    assert all(len(v) == 1 for v in ids.values())
    assert len(np.unique(out[:, 1])) == 4


def test_ground_output_follows_the_players():
    gt, cam = scene(jitter=0.03, seed=5)
    rows, ground = track_sequence_pitch(dets_of(gt), cam, PitchTrackerConfig(), with_ground=True)
    assert len(rows) == len(ground) and np.array_equal(rows[:, :2], ground[:, :2])
    # player 1 runs at 5 m/s along x: the filtered speed of its track settles there
    last = ground[ground[:, 0] == ground[:, 0].max()]
    speeds = np.hypot(last[:, 4], last[:, 5])
    assert np.any(np.abs(speeds - 5.0) < 0.5)


def test_a_one_second_gap_keeps_the_identity():
    """Player 1 unseen for 25 frames (1 s) while running at 5 m/s: re-found with its id by the prediction."""
    gt, cam = scene()
    gap = (gt[:, 1] == 1) & (gt[:, 0] >= 40) & (gt[:, 0] < 65)
    out = track_sequence_pitch(dets_of(gt[~gap]), cam, PitchTrackerConfig(output_box="detection"),
                               frames=np.arange(125))
    ids = id_map(gt[~gap], out)
    assert ids[1] == {min(ids[1])} and len(ids[1]) == 1
    # with no time to wait (max_lost_s below the gap) the same player comes back under a new id
    out2 = track_sequence_pitch(dets_of(gt[~gap]), cam, PitchTrackerConfig(output_box="detection", max_lost_s=0.5),
                                frames=np.arange(125))
    assert len(id_map(gt[~gap], out2)[1]) == 2


def test_low_rate_keeps_identities_where_box_overlap_cannot():
    """Every 5th frame (5 per second): a 5 m/s player moves 1 m (20 px at 20 px/m, twice his box width) between
    updates, so box IoU has nothing to match; the pitch tracker keeps all four ids, v0 loses the fast two."""
    gt, cam = scene(n_frames=250)
    keep = gt[:, 0] % 5 == 0
    frames = np.arange(0, 250, 5)
    out = track_sequence_pitch(dets_of(gt[keep]), cam, PitchTrackerConfig(output_box="detection"), frames=frames)
    ids = id_map(gt[keep], out)
    assert all(len(v) == 1 for v in ids.values()) and len(ids) == 4
    assert len(out) >= 0.95 * keep.sum()
    # v0 (box IoU, velocity in pixels per update) cannot follow the two fast players: they drop out of its output
    v0 = track_sequence(dets_of(gt[keep]), TrackerConfig(output_box="detection", max_lost=12), frames=frames)
    fast = np.isin(gt[keep][:, 1], (1, 2)).sum()
    assert len(v0) < len(out) - 0.8 * fast


def test_low_scores_continue_but_never_start_tracks():
    gt, cam = scene(n_frames=40)
    d = dets_of(gt)
    d[gt[:, 1] == 2, 5] = 0.2                       # player 2 always low
    d[(gt[:, 1] == 1) & (gt[:, 0] >= 10), 5] = 0.2  # player 1 low after frame 10
    out = track_sequence_pitch(d, cam, PitchTrackerConfig(output_box="detection", confirm_first_frame=False))
    ids = id_map(gt, out)
    assert 2 not in ids                             # never started
    assert len(ids[1]) == 1                         # started while high, continued while low
    f1 = out[out[:, 1] == min(ids[1]), 0]
    assert f1.max() == 39


def test_deterministic_and_time_must_not_go_back():
    gt, cam = scene(jitter=0.05, seed=3)
    a = track_sequence_pitch(dets_of(gt), cam)
    b = track_sequence_pitch(dets_of(gt), cam)
    assert np.array_equal(a, b)
    tr = PitchTracker(cam)
    tr.update(np.zeros((0, 5)), 1.0)
    with pytest.raises(ValueError):
        tr.update(np.zeros((0, 5)), 0.5)


def test_association_is_needed_for_identities():
    """The negative control: a gate that admits nothing makes every update a new birth (no id survives), so
    the identity tests above do test the association."""
    gt, cam = scene(n_frames=30)
    out = track_sequence_pitch(dets_of(gt), cam, PitchTrackerConfig(output_box="detection", gate_d2=0.0, min_hits=1, dup_m=0.0))
    assert len(np.unique(out[:, 1])) >= 4 * 29


def test_crossing_players_on_a_perspective_camera():
    """Two players cross at different speeds seen by a tilted camera; motion on the ground separates them."""
    cam = PerspectiveCamera()
    t = np.arange(100) / 25.0
    p1 = np.c_[-6 + 3 * t, 20 + 0 * t]
    p2 = np.c_[6 - 3 * t, 20.6 + 0 * t]
    rows = []
    for pid, p in ((1, p1), (2, p2)):
        feet = project_ground(cam, p)
        for f in range(100):
            rows.append([f, pid, feet[f, 0] - 6, feet[f, 1] - 30, 12, 30])
    gt = np.array(rows)
    out = track_sequence_pitch(dets_of(gt), cam, PitchTrackerConfig(output_box="detection"))
    ids = id_map(gt, out)
    assert ids[1] != ids[2] and all(len(v) == 1 for v in ids.values())


# ------------------------------------------------------------- measured points and appearance (both off by default)
def test_measured_points_default_to_the_box_foot():
    """points = the boxes' own bottom centres gives the default run exactly; points moved by a constant 0.5 m on the
    ground move the ground output (the points are what is measured)."""
    gt, cam = scene(jitter=0.04, seed=7)
    d = dets_of(gt)
    a, ga = track_sequence_pitch(d, cam, PitchTrackerConfig(), with_ground=True)
    b, gb = track_sequence_pitch(d, cam, PitchTrackerConfig(), with_ground=True, points=foot_points(d[:, 1:5]))
    assert np.array_equal(a, b) and np.array_equal(ga, gb)
    shifted = foot_points(d[:, 1:5]) + [0.0, 10.0]           # 10 px = 0.5 m at 20 px/m
    c, gc = track_sequence_pitch(d, cam, PitchTrackerConfig(), with_ground=True, points=shifted)
    assert np.allclose(np.median(gc[:, 3] - ga[:, 3]), 0.5, atol=0.05)


def bounce_scene():
    """Two players run at each other along one line at 3 m/s, are both unseen for 0.8 s around their meeting, and
    turn back there instead of crossing: constant velocity predicts each one where the other reappears."""
    t = np.arange(0, 3.0, 0.04)
    x1 = np.where(t <= 1.0, -3.3 + 3 * t, -0.3 - 3 * (t - 1.0))
    p = {1: np.c_[x1, 0 * t], 2: np.c_[-x1, 0 * t]}
    rows = []
    for pid, path in p.items():
        for f, (x, y) in enumerate(path):
            if 0.8 < t[f] < 1.6 or f % 5:
                continue                                       # unseen around the meeting; 5 updates a second
            rows.append([f, pid, x * 20 - 5, y * 20 - 36, 10, 36])
    return np.array(rows), PlaneCamera(20.0)


def test_appearance_off_changes_nothing_and_on_keeps_ids_motion_swaps():
    gt, cam = bounce_scene()
    d = dets_of(gt)
    emb = np.where(gt[:, 1:2] == 1, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    frames = np.arange(0, 75, 5)
    base = dict(output_box="detection", gate_d2=60.0, cost_high=60.0, min_hits=1)
    off = track_sequence_pitch(d, cam, PitchTrackerConfig(**base), frames=frames)
    off_e = track_sequence_pitch(d, cam, PitchTrackerConfig(**base), frames=frames, emb=emb)
    assert np.array_equal(off, off_e)                          # embeddings are ignored with app_weight 0
    ids_off = id_map(gt, off)
    assert len(ids_off[1]) == 2 and ids_off[1] == ids_off[2]   # the negative control: motion alone swaps them
    on = track_sequence_pitch(d, cam, PitchTrackerConfig(**base, app_weight=60.0), frames=frames, emb=emb)
    ids_on = id_map(gt, on)
    assert ids_on[1] != ids_on[2] and all(len(v) == 1 for v in ids_on.values())
    with pytest.raises(ValueError):
        track_sequence_pitch(d, cam, PitchTrackerConfig(**base, app_weight=1.0), frames=frames)


# ---------------------------------------------------------------------------------------------------- region
def region_scene():
    """The four players of scene() plus a bystander standing 35 m out on x (outside a +-30 m pitch), and a fifth
    player who runs out of the pitch at 6 m/s along the touchline's extension."""
    gt, cam = scene()
    extra = []
    n = int(gt[:, 0].max()) + 1
    t = np.arange(n) / 25.0
    for pid, path in ((5, np.c_[35 + 0 * t, 8 + 0 * t]), (6, np.c_[24 + 6 * t, -12 + 0 * t])):
        feet = project_ground(cam, path)
        for f in range(n):
            extra.append([f, pid, feet[f, 0] - 5, feet[f, 1] - 36, 10, 36])
    return np.vstack([gt, np.array(extra)]), cam


def ids_near(out, cam, x_min):
    """Tracker ids whose ground output is at x >= x_min at some time."""
    g = foot_points(out[:, 2:6])
    xy = cam.ground(g)[:, :2]
    return set(out[xy[:, 0] >= x_min, 1].astype(int))


def test_region_is_off_by_default_and_by_negative_margins():
    gt, cam = region_scene()
    d = dets_of(gt)
    a = track_sequence_pitch(d, cam, PitchTrackerConfig(output_box="detection"))
    b = track_sequence_pitch(d, cam, PitchTrackerConfig(output_box="detection"), region=(-30, 30, -20, 20))
    c = track_sequence_pitch(d, cam, PitchTrackerConfig(output_box="detection", region_drop_m=2.0))     # no region given
    assert np.array_equal(a, b) and np.array_equal(a, c)
    assert len(np.unique(a[:, 1])) == 6


def test_region_drop_removes_the_bystander_and_the_runner_outside():
    gt, cam = region_scene()
    d = dets_of(gt)
    reg = (-30, 30, -20, 20)
    out = track_sequence_pitch(d, cam, PitchTrackerConfig(output_box="detection", region_drop_m=2.0), region=reg)
    far = cam.ground(foot_points(out[:, 2:6]))[:, :2]
    assert far[:, 0].max() <= 32.0 + 0.2                                    # nothing is output beyond region + margin
    assert len(np.unique(out[:, 1])) == 5                                   # the four players and the runner while he is in
    assert 35.0 > far[:, 0].max() and not ids_near(out, cam, 33.0)         # the bystander at x = 35 never appears


def test_region_birth_keeps_following_a_player_who_leaves_but_starts_nobody_outside():
    gt, cam = region_scene()
    d = dets_of(gt)
    reg = (-30, 30, -20, 20)
    out = track_sequence_pitch(d, cam, PitchTrackerConfig(output_box="detection", region_birth_m=2.0), region=reg)
    ids_out = ids_near(out, cam, 33.0)
    assert len(ids_out) == 1                                                # only the runner, who started inside
    assert 5 not in id_map(gt, out) or len(id_map(gt, out)[5]) == 0         # the bystander never got an id
    assert len(id_map(gt, out)[6]) == 1                                     # and the runner keeps one identity outside


def test_region_must_be_a_proper_box():
    cam = PlaneCamera(20.0)
    with pytest.raises(ValueError):
        PitchTracker(cam, PitchTrackerConfig(), region=(10, -10, 0, 1))
    with pytest.raises(ValueError):
        PitchTracker(cam, PitchTrackerConfig(), region=(0, 1, 2))


# ------------------------------------------------------------------------------------ identity-study options
def test_matched_detection_indices_come_back_in_the_callers_order():
    gt, cam = scene(n_frames=30)
    d = dets_of(gt)
    cfg = PitchTrackerConfig(output_box="detection")
    out, ground, idx = track_sequence_pitch(d, cam, cfg, with_ground=True, with_index=True)
    assert len(idx) == len(out) == len(ground) > 0
    assert np.array_equal(d[idx, 0], out[:, 0]) and np.allclose(d[idx, 1:5], out[:, 2:6])
    perm = np.random.default_rng(0).permutation(len(d))                      # the index refers to the rows as given
    out2, _, idx2 = track_sequence_pitch(d[perm], cam, cfg, with_ground=True, with_index=True)
    assert np.allclose(d[perm][idx2, 1:5], out2[:, 2:6])         # (ids may differ: births follow the row order)
    assert np.array_equal(track_sequence_pitch(d, cam, cfg), out)            # the plain call is unchanged


def test_appearance_power_and_crowd_options_default_to_the_old_behaviour():
    gt, cam = bounce_scene()
    d = dets_of(gt)
    emb = np.where(gt[:, 1:2] == 1, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    frames = np.arange(0, 75, 5)
    base = dict(output_box="detection", gate_d2=60.0, cost_high=60.0, min_hits=1, app_weight=60.0)
    a = track_sequence_pitch(d, cam, PitchTrackerConfig(**base), frames=frames, emb=emb)
    b = track_sequence_pitch(d, cam, PitchTrackerConfig(**base, app_pow=1.0, app_crowd_m=-1.0, app_crowd_gain=1.0,
                                                        app_crowd_freeze=False), frames=frames, emb=emb)
    assert np.array_equal(a, b)
    c = track_sequence_pitch(d, cam, PitchTrackerConfig(**base, app_pow=2.0, app_crowd_m=3.0, app_crowd_gain=0.5,
                                                        app_crowd_freeze=True), frames=frames, emb=emb)
    ids = id_map(gt, c)
    assert ids[1] != ids[2] and all(len(v) == 1 for v in ids.values())


def test_crowd_freeze_keeps_the_prototype_of_a_track_in_a_crowd_and_lets_a_free_one_learn():
    cam = AffineCamera(0.1 * np.eye(2), [0.0, 0.0])
    dets = np.array([[100, 100, 10, 30, 0.9], [105, 100, 10, 30, 0.9], [600, 100, 10, 30, 0.9]])    # two 0.5 m apart, one alone
    e0 = np.eye(3)
    e1 = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])

    def run(freeze):
        cfg = PitchTrackerConfig(app_weight=5.0, app_momentum=0.5, app_crowd_m=1.0, app_crowd_freeze=freeze, min_hits=1,
                                 gate_d2=60.0, cost_high=60.0, output_box="detection")
        tr = PitchTracker(cam, cfg)
        tr.update(dets, 0.0, emb=e0)
        tr.update(dets, 0.2, emb=e1)
        return tr

    frozen, free = run(True), run(False)
    assert len(frozen) == len(free) == 3
    assert np.allclose(frozen.emb[:2], e0[:2]) and not np.allclose(free.emb[:2], e0[:2])      # the crowd pair is frozen
    assert not np.allclose(frozen.emb[2], e0[2]) and np.allclose(frozen.emb[2], free.emb[2])  # the loner always learns
