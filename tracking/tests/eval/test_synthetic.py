"""Tests for tracking.eval.synthetic: every knob does what its docstring says."""
import numpy as np
import pytest

from tracking.eval.synthetic import DetectorNoise, occlusion, synthesize

N_PLAYERS, N_FRAMES = 20, 3000


def spread_gt():
    """Players far apart (no occlusion), drifting slowly: 20 x 3000 boxes of 20 x 50 px."""
    f = np.repeat(np.arange(N_FRAMES), N_PLAYERS)
    i = np.tile(np.arange(1, N_PLAYERS + 1), N_FRAMES)
    x = 100.0 * i + 0.01 * f
    y = 200.0 + 0.005 * f
    return np.c_[f, i, x, y, np.full(len(f), 20.0), np.full(len(f), 50.0)]


CLEAN = dict(miss=0.0, jitter=0.0, fp=0.0, dup_rate=0.0, score_noise=0.0)


def test_deterministic_and_seed_dependent():
    gt = spread_gt()[: 20 * 300]
    a = synthesize(gt, DetectorNoise(miss=0.2, fp=3.0), seed=1)
    b = synthesize(gt, DetectorNoise(miss=0.2, fp=3.0), seed=1)
    c = synthesize(gt, DetectorNoise(miss=0.2, fp=3.0), seed=2)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert a[0].shape != c[0].shape or not np.array_equal(a[0], c[0])


def test_clean_detector_returns_the_gt():
    gt = spread_gt()[: 20 * 100]
    dets, source, stats = synthesize(gt, DetectorNoise(**CLEAN), 0)
    assert len(dets) == len(gt) and stats["detected"] == len(gt)
    order = np.lexsort((source, dets[:, 0]))
    assert dets[order, 1:5] == pytest.approx(gt[:, 2:6])
    assert source[order] == pytest.approx(gt[:, 1])
    assert np.all(dets[:, 5] == pytest.approx(0.85))


@pytest.mark.parametrize("miss,burst", [(0.1, 5.0), (0.25, 5.0), (0.25, 15.0), (0.1, 1.0)])
def test_miss_rate_and_burst_length(miss, burst):
    gt = spread_gt()
    dets, source, stats = synthesize(gt, DetectorNoise(**dict(CLEAN, miss=miss, miss_burst=burst)), 0)
    assert stats["missed"] / stats["gt"] == pytest.approx(miss, abs=0.02)
    # mean length of the runs of missed frames per player
    runs = []
    for pid in range(1, N_PLAYERS + 1):
        seen = np.zeros(N_FRAMES, dtype=bool)
        seen[dets[source == pid, 0].astype(int)] = True
        m = np.r_[False, ~seen, False].astype(int)
        starts, ends = np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)
        runs += list(ends - starts)
    assert np.mean(runs) == pytest.approx(burst, rel=0.12)


def test_jitter_is_proportional_to_size():
    gt = spread_gt()
    gt[:, 4:6] *= np.where(gt[:, 1:2] % 2 == 0, 2.0, 1.0)      # even players twice as big
    dets, source, _ = synthesize(gt, DetectorNoise(**dict(CLEAN, jitter=0.1)), 0)
    order = np.lexsort((source, dets[:, 0]))
    d = dets[order]
    cx_err = (d[:, 1] + d[:, 3] / 2) - (gt[:, 2] + gt[:, 4] / 2)
    assert np.std(cx_err / gt[:, 4]) == pytest.approx(0.1, rel=0.03)
    assert np.std(d[:, 4] / gt[:, 5] - 1) == pytest.approx(0.1, rel=0.03)
    big = gt[:, 1] % 2 == 0
    assert np.std(cx_err[big]) == pytest.approx(2 * np.std(cx_err[~big]), rel=0.05)


def test_false_positive_rate_and_lifetime():
    gt = spread_gt()
    dets, source, stats = synthesize(gt, DetectorNoise(**dict(CLEAN, fp=5.0, fp_life=5.0)), 0)
    fp = source == 0
    assert stats["false_positives"] / N_FRAMES == pytest.approx(5.0, rel=0.05)
    assert np.mean(dets[fp, 5]) == pytest.approx(0.3, abs=0.03)
    assert stats["detected"] == stats["gt"]                    # clutter does not touch the players


def test_duplicates_are_upper_body_boxes_with_lower_scores():
    gt = spread_gt()
    dets, source, stats = synthesize(gt, DetectorNoise(**dict(CLEAN, dup_rate=0.05)), 0)
    assert stats["duplicates"] / stats["gt"] == pytest.approx(0.05, rel=0.1)
    dup = source < 0
    assert np.all(dets[dup, 4] < 0.8 * 50 + 1e-9) and np.all(dets[dup, 4] >= 0.5 * 50 - 1e-9)
    assert np.all(dets[dup, 5] < 0.85)


def test_occlusion_hides_the_player_behind():
    # player 2 stands behind player 1 (bottom edge higher in the image), 64 % covered
    front, behind = [100.0, 100.0, 20.0, 50.0], [104.0, 90.0, 20.0, 50.0]
    assert occlusion(np.array([front, behind])) == pytest.approx([0.0, 16 * 40 / 1000])
    gt = np.array([[f, 1, *front] for f in range(10)] + [[f, 2, *behind] for f in range(10)])
    dets, source, stats = synthesize(gt, DetectorNoise(**dict(CLEAN, occl_drop=0.6)), 0)
    assert set(source.tolist()) == {1} and stats["hidden"] == 10
    dets, source, _ = synthesize(gt, DetectorNoise(**dict(CLEAN, occl_drop=0.7)), 0)
    assert set(source.tolist()) == {1, 2}
    assert dets[source == 2, 5] == pytest.approx(np.full(10, 0.85 - 0.5 * 0.64))


def test_changing_one_knob_keeps_the_other_draws():
    gt = spread_gt()[: 20 * 500]
    a = synthesize(gt, DetectorNoise(miss=0.2, jitter=0.02), 3)
    b = synthesize(gt, DetectorNoise(miss=0.2, jitter=0.10), 3)
    key = lambda d, s: set(zip(d[s > 0, 0].astype(int).tolist(), s[s > 0].tolist()))
    assert key(a[0], a[1]) == key(b[0], b[1])                  # the same boxes are missed
