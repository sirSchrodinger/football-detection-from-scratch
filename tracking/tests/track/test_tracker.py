"""Tests for tracking.track.tracker on hand-made scenes (boxes in pixels, 25 fps).

Players are 20 x 50 px boxes, like SoccerTrack v2 players at mid distance."""
import numpy as np
import pytest

from tracking.track import ByteTracker, TrackerConfig, track_sequence
from tracking.track.tracker import match

W, H = 20.0, 50.0
# The mechanisms are tested under fixed, explicit thresholds (ByteTrack-like), so the
# tests do not change meaning when the tuned defaults in TrackerConfig change.
BASE = TrackerConfig(high_thresh=0.6, low_thresh=0.1, new_track_thresh=0.7, iou_high=0.2, iou_low=0.5,
                     iou_tentative=0.3, buffer=0.0, fuse_score=False, min_hits=2, max_lost=30, dup_iou=0.85,
                     confirm_first_frame=True, output_box="filtered", std_acc=0.02, std_acc_size=0.02,
                     std_meas=0.05, std_vel0=0.1)


def det(x, y, score=0.9, w=W, h=H):
    """Detection row [x, y, w, h, score] for a box with top-left corner (x, y)."""
    return [x, y, w, h, score]


def run(frames, **overrides):
    """frames: list of lists of detection rows -> list of (K, 6) outputs."""
    tr = ByteTracker(BASE, **overrides)
    return [tr.update(np.array(f, dtype=float).reshape(-1, 5)) for f in frames]


def ids(out):
    return [int(i) for i in out[:, 0]]


def test_match_maximises_margin_and_respects_gate():
    sim = np.array([[0.9, 0.8], [0.85, 0.1]])
    r, c = match(sim, 0.2)                    # (0,1) + (1,0) = 0.6 + 0.65 beats (0,0) alone = 0.7
    assert sorted(zip(r.tolist(), c.tolist())) == [(0, 1), (1, 0)]
    r, c = match(sim, 0.86)                   # only (0,0) clears the gate
    assert list(zip(r.tolist(), c.tolist())) == [(0, 0)]
    r, c = match(np.zeros((0, 3)), 0.2)
    assert len(r) == 0 and len(c) == 0


def test_two_players_keep_their_ids():
    frames = [[det(100 + 3 * k, 200 + k), det(900 - 2 * k, 400)] for k in range(100)]
    outs = run(frames)
    assert all(len(o) == 2 for o in outs)
    first = {tuple(o[0, 1:3].round()) for o in outs[:1]}
    assert first == {(100.0, 200.0)}
    for k, o in enumerate(outs):
        assert ids(o) == [1, 2]
        # filtered boxes follow the true ones
        assert o[0, 1:5] == pytest.approx([100 + 3 * k, 200 + k, W, H], abs=0.5 if k > 5 else 3)


def test_birth_needs_consecutive_hits():
    frames = [[], [det(100, 100)], [det(101, 100)], [det(102, 100)]]
    outs = run(frames)                        # frame 0 is empty, so no first-frame shortcut
    assert [len(o) for o in outs] == [0, 0, 1, 1]
    assert ids(outs[2]) == [1]
    outs = run(frames, min_hits=3)
    assert [len(o) for o in outs] == [0, 0, 0, 1]


def test_first_frame_is_confirmed_at_once():
    frames = [[det(100, 100)], [det(101, 100)]]
    assert [len(o) for o in run(frames)] == [1, 1]
    assert [len(o) for o in run(frames, confirm_first_frame=False)] == [0, 1]


def test_single_frame_blip_never_becomes_a_track_and_uses_no_id():
    frames = [[]] * 5 + [[det(500, 500)]] + [[]] * 3 + [[det(100, 100)], [det(101, 100)]]
    outs = run(frames)
    assert all(len(o) == 0 for o in outs[:10])
    assert ids(outs[10]) == [1]               # the blip consumed no id


def test_low_scores_continue_a_track_but_never_start_one():
    player = [[det(100 + 2 * k, 100, 0.9)] for k in range(10)]
    player += [[det(100 + 2 * k, 100, 0.3)] for k in range(10, 30)]     # occluded: low scores
    outs = run(player)
    assert all(ids(o) == [1] for o in outs)
    only_low = [[det(100 + 2 * k, 100, 0.3)] for k in range(30)]
    assert all(len(o) == 0 for o in run(only_low))


def test_scores_below_low_thresh_are_dropped_and_track_is_refound():
    frames = [[det(100 + 2 * k, 100, 0.9)] for k in range(10)]
    frames += [[det(100 + 2 * k, 100, 0.05)] for k in range(10, 15)]    # below low_thresh
    frames += [[det(100 + 2 * k, 100, 0.9)] for k in range(15, 25)]
    outs = run(frames)
    assert [len(o) for o in outs[10:15]] == [0] * 5
    assert all(ids(o) == [1] for o in outs[15:])


def test_prediction_bridges_a_gap():
    # 4 px/frame; after 12 missing frames the player is 52 px (2.6 widths) from its last box
    frames = [[det(100 + 4 * k, 100)] for k in range(20)]
    frames += [[] for _ in range(20, 32)]
    frames += [[det(100 + 4 * k, 100)] for k in range(32, 40)]
    outs = run(frames)
    assert all(ids(o) == [1] for o in outs[32:])
    # negative control: with no velocity (and no process noise) the track freezes where
    # it was last seen, and the player comes back from the gap under another id
    static = run(frames, std_vel0=0.0, std_acc=0.0)
    assert len(static[19]) == 1 and len(static[33]) == 1
    assert ids(static[33]) != ids(static[19])


def test_track_dies_after_max_lost():
    frames = [[det(100, 100)] for _ in range(10)] + [[] for _ in range(12)] + [[det(100, 100)] for _ in range(5)]
    assert ids(run(frames, max_lost=15)[-1]) == [1]
    assert ids(run(frames, max_lost=10)[-1]) == [2]


def test_crossing_players_keep_ids():
    # A goes right, B goes left on the same line; they overlap for ~10 frames
    frames = [[det(100 + 4 * k, 300), det(300 - 4 * k, 300)] for k in range(50)]
    outs = run(frames)
    for k, o in enumerate(outs):
        a, b = 100 + 4 * k, 300 - 4 * k
        row = {int(r[0]): r for r in o}
        assert set(row) == {1, 2}
        if a != b:
            assert row[1][1] == pytest.approx(a, abs=2) and row[2][1] == pytest.approx(b, abs=2)


def test_isolated_duplicate_box_does_not_create_a_track():
    frames = [[det(100 + 2 * k, 100)] for k in range(20)]
    frames[10] = frames[10] + [det(100 + 2 * 10 + 4, 100 + 6, 0.8, W, H * 0.7)]   # partial duplicate
    outs = run(frames)
    assert all(ids(o) == [1] for o in outs)


def test_deterministic():
    rng = np.random.default_rng(0)
    rows = []
    for f in range(60):
        for p in range(8):
            x, y = 100 + 60 * p + 2 * f, 100 + 10 * p
            if rng.random() < 0.9:
                rows.append([f, x + rng.normal(0, 2), y + rng.normal(0, 2), W, H, rng.uniform(0.2, 1.0)])
        rows.append([f, *rng.uniform(0, 600, 2), W, H, rng.uniform(0.1, 0.8)])
    rows = np.array(rows)
    a = track_sequence(rows, BASE)
    b = track_sequence(rows, BASE)
    assert np.array_equal(track_sequence(rows), track_sequence(rows))      # the defaults too
    assert a.shape == b.shape and np.array_equal(a, b)
    assert len(np.unique(a[:, 1])) >= 8


def test_track_sequence_ages_tracks_on_empty_frames():
    rows = np.array([[f, 100.0, 100.0, W, H, 0.9] for f in list(range(10)) + list(range(50, 55))])
    out = track_sequence(rows, BASE)                        # max_lost 30
    assert set(out[out[:, 0] >= 50, 1].astype(int)) == {2}   # 40 empty frames > max_lost -> new id
    out = track_sequence(rows, TrackerConfig(**{**BASE.as_dict(), "max_lost": 45}))
    assert set(out[:, 1].astype(int)) == {1}


def test_output_box_modes():
    frames = [[det(100 + 3 * k + (1.5 if k % 2 else -1.5), 100)] for k in range(30)]
    filt = run(frames)[-1][0, 1]
    raw = run(frames, output_box="detection")[-1][0, 1]
    assert raw == pytest.approx(100 + 3 * 29 + 1.5)
    assert abs(filt - (100 + 3 * 29)) < abs(raw - (100 + 3 * 29))      # smoothing pulls toward the true path
    with pytest.raises(ValueError):
        ByteTracker(output_box="median")


def test_real_players_with_perfect_detections():
    """Integration check on SoccerTrack v2 (skipped without the data): GT boxes of
    500 frames as detections -> identities kept almost everywhere."""
    from tracking.eval.mot import evaluate, read_mot
    from tracking.paths import data_root
    path = data_root() / "external" / "soccertrack_v2" / "mot" / "117093.txt"
    if not path.is_file():
        pytest.skip("SoccerTrack v2 MOT ground truth not available")
    gt = read_mot(path)
    gt = gt[gt[:, 0] < 500, :6]
    dets = np.c_[gt[:, 0], gt[:, 2:6], np.full(len(gt), 0.9)]
    r = evaluate(gt, track_sequence(dets, BASE))
    assert r["recall"] > 0.99 and r["precision"] > 0.99
    assert r["IDF1"] > 0.95 and r["IDSW"] <= 3 and r["pred_ids"] <= 24
