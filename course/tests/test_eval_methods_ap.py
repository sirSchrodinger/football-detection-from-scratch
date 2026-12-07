"""course/tools/eval_methods.py's AP against hand-computed cases and against course/eval/ap.py: the weighted
(bootstrap) AP with unit weights is coco_map / average_precision, with integer weights it is the AP of the
frames repeated that often; sizes, thresholds, ignore regions and empty cases."""
import numpy as np
import pytest

from course.eval import average_precision, coco_map
from course.tools import eval_methods as em


def gt_of(boxes, ignore=None, venues=None):
    boxes = [np.asarray(b, float).reshape(-1, 4) for b in boxes]
    ignore = [np.zeros(len(b), bool) for b in boxes] if ignore is None else [np.asarray(i, bool) for i in ignore]
    frames = [f"f{k}" for k in range(len(boxes))]
    return {"frames": frames, "venues": venues or ["v"] * len(frames), "boxes": boxes, "ignore": ignore, "path": "-"}


def point(dets, gt, keys=em.POINT_KEYS):
    tabs = em.tables(dets, gt)
    return {k: float(v[0]) for k, v in em.metric_rows(tabs, np.ones((1, len(gt["frames"]))), keys).items()}


def test_hand_computed_ap50_coco101_and_voc():
    """Two GTs; ranked detections TP (0.9), FP (0.8), TP (0.7). PR: (0.5, 1), (0.5, 0.5), (1, 2/3).
    VOC all-point: 0.5 * 1 + 0.5 * 2/3. COCO 101-point: recall points 0.00-0.50 (51) read precision 1,
    0.51-1.00 (50) read the envelope 2/3: (51 + 50 * 2/3) / 101."""
    gt = gt_of([[[0, 0, 10, 10], [20, 0, 30, 10]]])
    dets = [(np.array([[0, 0, 10, 10], [50, 50, 60, 60], [20, 0, 30, 10]], float), np.array([0.9, 0.8, 0.7]))]
    p = point(dets, gt)
    assert p["AP50_voc"] == pytest.approx(0.5 + 0.5 * 2 / 3, abs=1e-12)
    assert p["AP50"] == pytest.approx((51 + 50 * 2 / 3) / 101, abs=1e-12)
    assert p["recall50"] == 1.0


def test_map_over_thresholds_hand_computed():
    """One GT [0,0,8,8], one detection [0,0,8,5]: IoU 40/64 = 0.625, a TP at 0.5, 0.55, 0.6 and a miss from
    0.65 on: AP[.5:.95] = 3/10, AP50 = 1, AP75 = 0."""
    gt = gt_of([[[0, 0, 8, 8]]])
    p = point([(np.array([[0, 0, 8, 5]], float), np.array([0.9]))], gt)
    assert p["AP50"] == 1.0 and p["AP75"] == 0.0 and p["mAP"] == pytest.approx(0.3, abs=1e-12)


def test_sizes_by_height_with_the_coco_rule():
    """GT heights 30 (small), 60 (medium), 120 (large), each found; one unmatched detection of height 30 ranked
    first: small AP50 = 0.5 (PR: (0, 0), (1, 0.5)), medium and large 1 (the stray small box is outside their
    range and dropped), all heights: precision 0, 1/2, 2/3, 3/4 at recall 0, 1/3, 2/3, 1."""
    g = [[0, 0, 10, 30], [100, 0, 120, 60], [200, 0, 240, 120]]
    gt = gt_of([g])
    dets = [(np.array(g + [[400, 0, 410, 30]], float), np.array([0.5, 0.6, 0.7, 0.95]))]
    p = point(dets, gt)
    assert p["small_AP50"] == pytest.approx(0.5, abs=1e-12)
    assert p["medium_AP50"] == 1.0 and p["large_AP50"] == 1.0
    assert p["AP50"] == pytest.approx(0.75, abs=1e-12)   # the envelope is 3/4 at every recall point


def test_ignore_region_is_neither_tp_nor_fp():
    gt = gt_of([[[0, 0, 10, 10], [40, 0, 50, 10]]], ignore=[[False, True]])
    dets = [(np.array([[40, 0, 50, 10], [0, 0, 10, 10]], float), np.array([0.9, 0.5]))]
    p = point(dets, gt)
    assert p["AP50"] == 1.0 and p["recall50"] == 1.0


def test_empty_and_degenerate_cases():
    gt = gt_of([[[0, 0, 10, 30]], np.zeros((0, 4))])
    none = [(np.zeros((0, 4)), np.zeros(0))] * 2
    p = point(none, gt)
    assert p["AP50"] == 0.0 and p["mAP"] == 0.0 and p["recall50"] == 0.0
    assert np.isnan(p["medium_AP50"]) and np.isnan(p["large_mAP"])   # no labelled box of that height: undefined
    nobody = gt_of([np.zeros((0, 4))])
    q = point([(np.array([[0, 0, 5, 5]], float), np.array([0.3]))], nobody)
    assert all(np.isnan(v) for v in q.values())                      # no GT at all: every metric undefined
    all_ignored = gt_of([[[0, 0, 10, 10]]], ignore=[[True]])
    assert np.isnan(point([(np.array([[0, 0, 10, 10]], float), np.array([1.0]))], all_ignored)["AP50"])


def random_case(rng, n_frames=12):
    gts, dets = [], []
    for _ in range(n_frames):
        m = rng.integers(0, 6)
        xy = rng.uniform(0, 500, (m, 2))
        wh = rng.uniform(8, 120, (m, 2))
        g = np.c_[xy, xy + wh]
        keep = rng.random(m) < 0.8
        jit = rng.normal(0, 0.12, (m, 4)) * np.c_[wh, wh]
        b = (g + jit)[keep]
        fp = rng.uniform(0, 500, (rng.integers(0, 5), 2))
        b = np.r_[b, np.c_[fp, fp + rng.uniform(8, 60, (len(fp), 2))]]
        b[:, 2:] = np.maximum(b[:, 2:], b[:, :2] + 1)
        gts.append(g)
        dets.append((b, rng.random(len(b))))
    return dets, gts


def test_unit_weights_reproduce_course_eval():
    """Point metrics equal course/eval/ap.py (coco_map, average_precision) on random scenes, sizes included."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        dets, gts = random_case(rng)
        gt = gt_of(gts)
        p = point(dets, gt)
        ref = coco_map(dets, gts)
        assert p["AP50"] == pytest.approx(ref["AP50"], abs=1e-12)
        assert p["AP75"] == pytest.approx(ref["AP75"], abs=1e-12)
        assert p["mAP"] == pytest.approx(ref["mAP"], abs=1e-12)
        assert p["AP50_voc"] == pytest.approx(average_precision(dets, gts), abs=1e-12)
        for s, rng_s in em.SIZES.items():
            r = coco_map(dets, gts, size_range=rng_s)
            for a, b in ((p[f"{s}_AP50"], r["AP50"]), (p[f"{s}_mAP"], r["mAP"])):
                assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, abs=1e-12)


def test_integer_weights_equal_repeated_frames():
    """A bootstrap row (frame counts) gives the AP of the frames repeated that often (scores continuous, so
    no ties across frames)."""
    rng = np.random.default_rng(11)
    dets, gts = random_case(rng, 15)
    gt = gt_of(gts)
    tabs = em.tables(dets, gt)
    W = em.frame_weights(len(gts), 6, rng)
    got = em.metric_rows(tabs, W, ("AP50", "mAP", "AP50_voc", "small_AP50"))
    for r in range(len(W)):
        idx = [k for k in range(len(gts)) for _ in range(int(W[r, k]))]
        d, g = [dets[k] for k in idx], [gts[k] for k in idx]
        ref = coco_map(d, g)
        assert got["AP50"][r] == pytest.approx(ref["AP50"], abs=1e-12)
        assert got["mAP"][r] == pytest.approx(ref["mAP"], abs=1e-12)
        assert got["AP50_voc"][r] == pytest.approx(average_precision(d, g), abs=1e-12)
        s = coco_map(d, g, size_range=em.SIZES["small"])["AP50"]
        assert (np.isnan(s) and np.isnan(got["small_AP50"][r])) or got["small_AP50"][r] == pytest.approx(s, abs=1e-12)


def test_a_wrong_ap_is_caught():
    """Negative control: two GTs, ranked FP (0.9), TP (0.8), TP (0.7): PR (0, 0), (0.5, 1/2), (1, 2/3). With the
    right-monotone envelope AP = 2/3; without it (raw precision per recall step) 0.5 * 1/2 + 0.5 * 2/3 = 7/12,
    so the hand-computed checks above would catch a missing envelope (the difference is 1/12)."""
    gt = gt_of([[[0, 0, 10, 10], [20, 0, 30, 10]]])
    dets = [(np.array([[50, 50, 60, 60], [0, 0, 10, 10], [20, 0, 30, 10]], float), np.array([0.9, 0.8, 0.7]))]
    tab = em.match_table(dets, gt, 0.5)
    good = em.weighted_ap(tab, np.ones((1, 1)), "all_point")[0]
    prec, rec, _ = em.weighted_pr(tab, np.ones((1, 1)))
    broken = float(np.sum(np.diff(np.r_[0.0, rec[0]]) * prec[0]))
    assert good == pytest.approx(2 / 3, abs=1e-12) and broken == pytest.approx(7 / 12, abs=1e-12)
    assert abs(good - broken) > 0.08
