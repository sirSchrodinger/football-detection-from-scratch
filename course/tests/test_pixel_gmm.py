"""Background model on synthetic video with known ground truth:
EM monotonicity, recovered background, detection IoU, online adaptation,
and connected-component labelling."""
import numpy as np

from course import backend as B
from course.bgmodel import PixelGMM, connected_components, detect_from_mask
from course.eval import box_iou

H, W = 48, 64


def synthetic_video(T=120, seed=0):
    """Static textured background + sensor noise + a bright 8x14 'player'
    moving left to right; returns frames (T,H,W,3) uint8 and GT boxes."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    bg = np.stack([60 + 40 * np.sin(xx / 7.0), 110 + 30 * np.cos(yy / 5.0),
                   50 + 0.5 * xx], -1)
    frames, boxes = [], []
    for t in range(T):
        f = bg + rng.normal(0, 3, bg.shape)
        x0 = int((t * 3) % (W - 8))
        y0 = 20 + int(4 * np.sin(t / 9))
        f[y0:y0 + 14, x0:x0 + 8] = [230, 60, 200] + rng.normal(0, 3, (14, 8, 3))
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
        boxes.append([x0, y0, x0 + 8, y0 + 14])
    return B.asarray(np.stack(frames)), np.asarray(boxes, float), bg


def test_em_loglik_non_decreasing_and_background_recovered():
    frames, _, bg = synthetic_video()
    model = PixelGMM(K=3)
    trace = model.fit(frames, iters=12, seed=1, chunk_pixels=1000)
    diffs = np.diff(trace[1:])
    assert (diffs >= -1e-3 * abs(trace[-1])).all(), trace
    est = B.to_numpy(model.background_image())
    err = np.abs(est - bg).mean()
    assert err < 4.0, f"mean abs background error {err:.2f}"


def test_detects_moving_player():
    frames, gt, _ = synthetic_video()
    model = PixelGMM(K=3)
    model.fit(frames[:100], iters=10, seed=1)
    ious = []
    for t in range(100, 120):
        mask = model.foreground(frames[t])
        boxes, scores = detect_from_mask(mask, min_area=20, open_r=1, close_r=1)
        assert len(boxes) >= 1
        best = boxes[np.argmax(scores)] if len(boxes) == 1 else boxes[np.argmax(box_iou(boxes, gt[t:t + 1])[:, 0])]
        ious.append(box_iou(best[None], gt[t:t + 1])[0, 0])
    assert np.mean(ious) > 0.7, ious


def test_false_positive_rate_on_empty_frames():
    frames, _, _ = synthetic_video()
    model = PixelGMM(K=3)
    model.fit(frames[:100], iters=10, seed=1)
    rng = np.random.default_rng(5)
    _, _, bg = synthetic_video(T=1)
    clean = np.clip(bg + rng.normal(0, 3, bg.shape), 0, 255).astype(np.uint8)
    fg_rate = float(B.to_numpy(model.foreground(B.asarray(clean))).mean())
    assert fg_rate < 0.01, fg_rate


def test_online_update_absorbs_illumination_step():
    frames, _, bg = synthetic_video()
    model = PixelGMM(K=3, alpha=0.05)
    model.fit(frames[:100], iters=10, seed=1)
    rng = np.random.default_rng(7)
    brighter = lambda: B.asarray(np.clip(bg + 25 + rng.normal(0, 3, bg.shape), 0, 255).astype(np.uint8))
    first = float(B.to_numpy(model.update(brighter())).mean())
    for _ in range(150):
        last = float(B.to_numpy(model.update(brighter())).mean())
    assert first > 0.5 and last < 0.05, (first, last)


def test_connected_components_counts_and_labels():
    m = np.zeros((10, 12), bool)
    m[1:3, 1:4] = True           # blob A
    m[5:9, 6:8] = True           # blob B
    m[9, 11] = True              # single pixel
    m[3, 4] = True               # touches A diagonally -> same blob (8-connectivity)
    lab, n = connected_components(B.asarray(m))
    lab = B.to_numpy(lab)
    assert n == 3
    assert lab[1, 1] == lab[3, 4] != lab[6, 6]
    assert set(np.unique(lab)) == {0, 1, 2, 3}
