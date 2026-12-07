"""Method-3 proposals (course/proposals/windows.py, blobs.py): the grid's IoU guarantee, the prior's clamping,
the blob re-anchoring rules on hand-made blobs, and method 1 end to end on a synthetic video."""
import math

import numpy as np
import pytest

from course.eval.boxes import box_iou
from course.hog.prior import CameraPrior
from course.proposals import blobs as BL
from course.proposals.windows import Clamped, foot_grid, geometry_windows, prior_box, valid_rows

W, H = 480, 270
KAPPA = 0.43


def linear_prior(h_top=16.0, h_bottom=90.0):
    """A camera whose log height is linear in the row: log h = a + b y~ (exactly representable)."""
    b = math.log(h_bottom / h_top)
    a = math.log(h_top) + b / 2
    return CameraPrior([a, b, 0, 0, 0, 0], W, H, 0.1)


def iou_guarantee(fx, fy):
    """(1 - fx/2)(1 - fy/2) / (2 - (1 - fx/2)(1 - fy/2)): design m3 §2.2."""
    q = (1 - fx / 2) * (1 - fy / 2)
    return q / (2 - q)


@pytest.mark.parametrize("fx,fy", [(0.25, 0.125), (0.5, 0.25)])
def test_every_prior_sized_player_has_a_window_at_the_guaranteed_iou(fx, fy):
    p = linear_prior()
    boxes, _ = geometry_windows(p, W, H, fx, fy, KAPPA)
    rng = np.random.default_rng(0)
    y = rng.uniform(40, H, 400)
    x = rng.uniform(40, W - 40, 400)
    gt = prior_box(x, y, p.h(x, y), KAPPA)
    best = box_iou(gt, boxes.astype(np.float64)).max(1)
    # the bound assumes a constant size over one grid step; the prior changes by a few % per step here
    assert best.min() >= iou_guarantee(fx, fy) - 0.03
    if fx == 0.25:
        assert best.min() >= 0.66 and np.median(best) > 0.8


def test_three_scales_keep_the_feet():
    p = linear_prior()
    boxes, sc = geometry_windows(p, W, H, kappa=KAPPA)
    n = len(boxes) // 3
    for k, s in enumerate((-0.15, 0.0, 0.15)):
        b = boxes[sc == k].astype(np.float64)
        assert len(b) == n
        np.testing.assert_allclose(b[:, 3], boxes[sc == 1][:, 3], atol=1e-3)                  # same foot rows
        h_ratio = (b[:, 3] - b[:, 1]) / (boxes[sc == 1][:, 3] - boxes[sc == 1][:, 1])
        np.testing.assert_allclose(h_ratio, math.exp(s), rtol=1e-5)


def test_grid_spacing_follows_the_prior():
    p = linear_prior()
    x, y = foot_grid(p, W, H, 0.25, 0.125, KAPPA)
    rows = np.unique(y)
    gaps = np.diff(rows)
    assert (gaps <= 0.125 * p.h(np.zeros(len(gaps)), rows[1:]) + 1.0).all()     # <= f_y h_p (1 px quantisation)
    r = rows[len(rows) // 2]
    cols = np.sort(x[y == r])
    assert (np.diff(cols) <= 0.25 * KAPPA * p.h(cols[1:], np.full(len(cols) - 1, r)) + 1.0).all()


def test_clamped_prior_is_constant_outside_its_samples_and_drops_tiny_rows():
    g = np.array([3.0, 4.0, 0.0, -6.0, 0.0, -3.0])          # turns over inside the frame
    raw = CameraPrior(g, W, H, 0.1)
    c = Clamped(raw, (100, 380), (60, 200))
    assert c.h(10, 250) == pytest.approx(float(raw.h(100, 200)))
    assert c.h(240, 120) == pytest.approx(float(raw.h(240, 120)))
    lo, hi = valid_rows(c, W, H)
    assert lo >= 60 - 0.1 * H - 1 and hi == H
    b, _ = geometry_windows(c, W, H, kappa=KAPPA)
    assert ((b[:, 3] - b[:, 1]) >= 12.0 * math.exp(-0.15) - 1e-3).all()


# ---------------------------------------------------------------- blob re-anchoring

def label_map(rects, shape=(H, W)):
    lab = np.zeros(shape, np.int32)
    for k, (x1, y1, x2, y2) in enumerate(rects, 1):
        lab[y1:y2, x1:x2] = k
    return lab


def blob_props(rects, prior, f=1):
    from course.bgmodel.morphology import blob_boxes
    lab = label_map(rects)
    boxes, areas = blob_boxes(lab, len(rects))
    return BL.blob_proposals(boxes, areas, lab, np.arange(1, len(rects) + 1), f, prior, KAPPA)


def test_a_player_shaped_blob_keeps_its_box_and_gets_prior_boxes_at_three_foot_rows():
    p = linear_prior()
    yb, xb = 200, 240
    h = float(p.h(xb, yb))
    r = (int(xb - KAPPA * h / 2), int(yb - h), int(xb + KAPPA * h / 2), yb)
    out, src = blob_props([r], p)
    assert (src == BL.SRC_BLOB).sum() == 1 and (src == BL.SRC_PRIOR).sum() == 3
    feet = sorted(out[src == BL.SRC_PRIOR][:, 3])
    np.testing.assert_allclose(feet, sorted(yb - np.array([0.0, 0.1, 0.2]) * h), atol=1.0)


def test_a_shadow_stretched_blob_is_replaced_by_prior_boxes():
    p = linear_prior()
    yb, xb = 230, 240
    h = float(p.h(xb, yb))
    r = (int(xb - KAPPA * h / 2), int(yb - 2.2 * h), int(xb + KAPPA * h / 2), yb)     # log(2.2) > 3 x 0.1
    out, src = blob_props([r], p)
    assert (src == BL.SRC_BLOB).sum() == 0 and (src == BL.SRC_PRIOR).sum() == 3


def test_merged_players_are_split_at_their_columns():
    p = linear_prior()
    yb = 220
    h = float(p.h(240, yb))
    w = KAPPA * h
    a = (int(200 - w / 2), int(yb - h), int(200 + w / 2), yb)
    b = (int(200 + 1.6 * w - w / 2), int(yb - h), int(200 + 1.6 * w + w / 2), yb)
    lab = label_map([a, b])
    lab[lab > 0] = 1                                        # touching at the waist: one blob
    lab[int(yb - h / 2) - 2:int(yb - h / 2) + 1, a[2]:b[0]] = 1
    from course.bgmodel.morphology import blob_boxes
    boxes, areas = blob_boxes(lab, 1)
    out, src = BL.blob_proposals(boxes, areas, lab, np.array([1]), 1, p, KAPPA)
    split = out[src == BL.SRC_SPLIT]
    centres = np.unique(np.round((split[:, 0] + split[:, 2]) / 2))
    assert len(centres) == 2
    truth = np.array([200.0, 200 + 1.6 * w])
    assert np.abs(np.sort(centres) - truth).max() < 0.35 * w
    gt = np.array([a, b], float)
    assert (box_iou(gt, split.astype(np.float64)).max(1) >= 0.5).all()


def test_fragments_are_dropped_and_no_prior_keeps_raw_blobs():
    p = linear_prior()
    out, src = blob_props([(100, 150, 104, 154)], p)       # 16 px against a ~1,000 px prior box
    assert len(out) == 0
    out, src = blob_props([(100, 150, 104, 154)], None)
    assert len(out) == 1 and src[0] == BL.SRC_BLOB


def test_column_peaks_take_flat_tops_at_their_middle_and_skip_ramps():
    h = np.r_[np.zeros(5), np.ones(5) * 3, np.zeros(3), np.ones(5) * 2, np.zeros(5)]
    assert BL.column_peaks(h, 3, 3) == [7, 15]
    ramp = np.r_[np.arange(10.0), 10, 10, 10, np.arange(10.0)[::-1]]
    assert BL.column_peaks(ramp, 3, 2) == [11]


# ---------------------------------------------------------------- method 1 end to end

def test_background_model_finds_a_moving_player_and_its_proposals_cover_it():
    rng = np.random.default_rng(0)
    Hs, Ws = 90, 160
    bg = np.zeros((Hs, Ws, 3), np.float32)
    bg[..., 1] = 120 + 20 * np.sin(np.arange(Ws) / 7.0)[None, :]
    bg[..., 0], bg[..., 2] = 40, 50
    frames = []
    for t in range(24):
        f = bg + rng.normal(0, 3, bg.shape)
        x0 = 10 + 5 * t
        f[40:72, x0:x0 + 12] = (220, 30, 30)              # a 32 px tall red "player" running right
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    stack = np.stack(frames)
    gmm, trace = BL.fit_background(stack, K=3, iters=8)
    assert trace[-1] >= trace[0]
    mask, diff = BL.foreground(gmm, stack[12])
    boxes, areas, labels, ids = BL.find_blobs(mask, min_area=20)
    truth = np.array([[70.0, 40.0, 82.0, 72.0]])
    assert len(boxes) >= 1 and box_iou(truth, boxes).max() > 0.7
    assert diff.dtype == np.float16 and float(diff[50, 75]) > float(diff[10, 10])
    g = np.zeros(6)
    g[0] = math.log(32.0)                                  # a constant prior of 32 px
    out, _ = BL.blob_proposals(boxes, areas, labels, ids, 1, CameraPrior(g, Ws, Hs, 0.1), 0.375)
    assert box_iou(truth, out.astype(np.float64)).max() > 0.7
