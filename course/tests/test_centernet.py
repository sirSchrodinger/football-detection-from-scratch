"""Method 4 (course/centernet): gradients vs finite differences, negative controls that must fail,
targets, decoding and the whole pyramid path with perfect outputs (positive controls: AP 1.0)."""
import json

import numpy as np
import pytest

from course import backend as B
from course.centernet import loss as CL
from course.centernet.data import TRAIN_H, Dataset, make_batch, sample_crop
from course.centernet.decode import SCALES, VALID, decode, detect_frame
from course.centernet.model import H_ANCHOR, HEAT, KAPPA, KP, KP_HEAT, KP_OFF, N_OUT, OFF, R, SIZE, CenterNet
from course.centernet.targets import OCC2_WEIGHT, batch_targets, image_targets
from course.eval.ap import coco_map
from course.gradcheck import all_ok, check_loss, check_module
from course.io.resize import crop_resize, resize
from course.nn import losses as L
from course.nn.functional import sigmoid


def assert_ok(rows):
    assert all_ok(rows), "\n".join(str(r) for r in rows)


BOXES = np.array([[8, 6, 20, 34], [12, 10, 22, 36], [40, 20, 52, 50], [60, 2, 70, 26]], float)
POSE = np.array([[[14, 7, 2], [11, 33, 2], [17, 33, 2]],
                 [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                 [[46, 21, 2], [49, 49, 1], [0, 0, 0]],
                 [[64, 3, 2], [67, 25, 2], [62, 25, 2]]], float)


def targets_for_test(pose=True, occ=(0, 0, 1, 2), ignore=(False, False, False, False), grid=(16, 24)):
    t = image_targets(BOXES, np.array(ignore), np.array(occ), POSE if pose else None, *grid)
    t2 = image_targets(BOXES[:2] + [4, 4, 4, 4], None, None, None, *grid)
    return batch_targets([t, t2])


def dev(T):
    return {k: (B.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in T.items()}


# ---------------------------------------------------------------- losses


def test_penalty_reduced_focal_gradient():
    T = targets_for_test()
    Y = B.asarray(T["heat"].astype(np.float64))
    z = B.asarray(np.random.default_rng(0).standard_normal(Y.shape) * 2)
    assert_ok(check_loss(L.penalty_reduced_focal, z, Y, n_samples=200, normalizer=3.0))
    mask = B.asarray(T["heat_mask"].astype(np.float64))
    assert float(mask.min()) == 0.0  # the test exercises the ignore mask
    assert_ok(check_loss(L.penalty_reduced_focal, z, Y, mask=mask, n_samples=200, normalizer=3.0))
    _, g = L.penalty_reduced_focal(z, Y, mask=mask)
    assert float(abs(g[mask == 0]).max()) == 0.0


def focal_without_modulating_grad(z, Y, mask=None, a=2.0, b=4.0, normalizer=1.0):
    """Broken on purpose: (1 - p)^a and p^a treated as constants in the gradient."""
    xp = B.xp_of(z)
    p = sigmoid(z)
    loss, _ = L.penalty_reduced_focal(z, Y, mask, a, b, normalizer)
    grad = xp.where(Y >= 1, (1 - p) ** a * -(1 - p), (1 - Y) ** b * p ** a * p)
    return loss, grad / normalizer


def test_focal_negative_control():
    T = targets_for_test()
    Y = B.asarray(T["heat"].astype(np.float64))
    z = B.asarray(np.random.default_rng(1).standard_normal(Y.shape) * 2)
    assert not all_ok(check_loss(focal_without_modulating_grad, z, Y, n_samples=200))


def test_weighted_l1_gradient_and_control():
    rng = np.random.default_rng(2)
    t = B.asarray(rng.standard_normal((9, 2)))
    d = rng.choice([-1, 1], (9, 2)) * rng.uniform(0.05, 1.0, (9, 2))   # |p - t| away from the kink
    w = B.asarray(rng.uniform(0.2, 2, (9, 2)))
    assert_ok(check_loss(L.weighted_l1, t + B.asarray(d), t, w, normalizer=4.0))

    def no_weight_in_grad(p, t, w, normalizer=1.0):
        loss, g = L.weighted_l1(p, t, w, normalizer)
        return loss, B.xp_of(p).sign(p - t) / normalizer

    assert not all_ok(check_loss(no_weight_in_grad, t + B.asarray(d), t, w, normalizer=4.0))


def loss_fn(out, T):
    total, _, dout = CL.centernet_loss(out, T)
    return total, dout


def test_centernet_loss_gradient():
    T = dev(targets_for_test())
    assert T["kpcells"].shape[0] == 8 and T["cells"].shape[0] == 6
    out = B.asarray(np.random.default_rng(3).standard_normal((2, N_OUT, 16, 24)))
    assert_ok(check_loss(loss_fn, out, T, n_samples=400))
    total, parts, _ = CL.centernet_loss(out, T)
    assert set(parts) == {"heat", "off", "size", "kp", "kpheat", "kpoff"}
    assert abs(float(total) - (parts["heat"] + parts["off"] + parts["size"] + parts["kp"] + parts["kpheat"]
                              + parts["kpoff"])) < 1e-9


def test_centernet_loss_shared_cell_accumulates():
    """Two players with one centre cell: an assigning scatter loses a gradient; the check must see it."""
    boxes = np.array([[8, 6, 20, 34], [9, 8, 19, 32]], float)       # same centre cell (3, 5)
    t = image_targets(boxes, None, None, None, 10, 8)
    assert len({tuple(c) for c in t["cells"]}) == 1
    T = dev(batch_targets([t]))
    out = B.asarray(np.random.default_rng(4).standard_normal((1, N_OUT, 10, 8)))
    n_all = out.size                                     # every entry, so the shared cell is checked
    assert_ok(check_loss(loss_fn, out, T, n_samples=n_all))
    real = CL.scatter_add

    def assign(xp, target, index, values):
        target[index] = values

    CL.scatter_add = assign
    try:
        idx = [(0, c, 5, 3) for c in range(OFF.start, SIZE.stop)]
        rows = check_loss(loss_fn, out, T, n_samples=n_all)
        _, _, dout = CL.centernet_loss(out, T)
    finally:
        CL.scatter_add = real
    _, _, good = CL.centernet_loss(out, T)
    assert any(abs(float(dout[i]) - float(good[i])) > 1e-6 for i in idx)
    assert not all_ok(rows)


# ---------------------------------------------------------------- the network


@pytest.mark.parametrize("levels,skip", [(2, False), (3, True)])
def test_centernet_module_gradient(levels, skip):
    # 32 x 32, not 16: at 16 the stride-16 stage is 1 x 1 and its BatchNorm normalises two values per
    # channel (batch 2), a nearly degenerate map on which central differences break down (29 Sep: 3 of
    # 4 seeds fail at 16, all pass at 32)
    m = CenterNet(c=4, head_c=4, levels=levels, skip=skip, seed=1)
    x = B.asarray(np.random.default_rng(5).standard_normal((2, 3, 32, 32)))
    assert_ok(check_module(m, x, n_samples=30))


class SkipGradientLost(CenterNet):
    def backward(self, dout):  # the skip connection's gradient is dropped
        du, i = None, 0
        for hd, k in zip(self.heads, (1, 4, 10)):
            g = hd.backward(dout[:, i:i + k])
            du = g if du is None else du + g
            i += k
        du = self.fuse.backward(du)
        df8 = self.up.backward(du)
        df8 = df8 + self.deep.backward(self.deep_up.backward(df8))
        return self.stem.backward(self.down.backward(df8))


class DeepGradientLost(CenterNet):
    def backward(self, dout):  # the stride-16 branch's gradient does not reach the stride-8 input
        du, i = None, 0
        for hd, k in zip(self.heads, (1, 4, 10)):
            g = hd.backward(dout[:, i:i + k])
            du = g if du is None else du + g
            i += k
        du = self.fuse.backward(du)
        df8 = self.up.backward(du)
        self.deep.backward(self.deep_up.backward(df8))
        return self.stem.backward(self.down.backward(df8) + du)


@pytest.mark.parametrize("cls", [SkipGradientLost, DeepGradientLost])
def test_centernet_wiring_negative_control(cls):
    m = cls(c=4, head_c=4, levels=3, skip=True, seed=1)
    x = B.asarray(np.random.default_rng(6).standard_normal((2, 3, 32, 32)))
    assert not all_ok(check_module(m, x, n_samples=30))


def test_heat_bias_starts_at_prior():
    m = CenterNet(c=8, head_c=8)
    out = m.forward(B.asarray(np.zeros((1, 3, 32, 32), np.float32)))
    assert out.shape == (1, N_OUT, 8, 8)
    for ch in (HEAT, KP_HEAT.start, KP_HEAT.start + 1):
        assert abs(float(sigmoid(out[:, ch]).mean()) - 0.01) < 0.01


def test_input_size_must_fit_the_strides():
    with pytest.raises(ValueError):
        CenterNet(c=4, head_c=4, levels=3).forward(B.asarray(np.zeros((1, 3, 24, 32))))


# ---------------------------------------------------------------- targets


def test_targets_centres_masks_and_weights():
    t = image_targets(BOXES, np.array([False, False, False, False]), np.array([0, 0, 1, 2]), POSE, 16, 24)
    cells = [tuple(c) for c in t["cells"]]
    for (x1, y1, x2, y2), (j, i) in zip(BOXES, cells):
        assert (j, i) == (int((y1 + y2) / 2 // R), int((x1 + x2) / 2 // R))
    for k, (j, i) in enumerate(cells[:3]):
        assert t["heat"][j, i] == 1.0 and t["heat_mask"][j, i] == 1.0
    j3, i3 = cells[3]                                          # occ 2: masked, no positive, half weight
    assert t["heat"][j3, i3] < 1.0 and t["heat_mask"][j3, i3] == 0.0 and t["w"][3] == OCC2_WEIGHT
    assert t["n_pos"] == 3
    np.testing.assert_allclose(t["size"][0], [np.log(28 / H_ANCHOR), np.log(12 / (KAPPA * 28))], rtol=1e-6)
    np.testing.assert_allclose(t["off"][0], [14 / R - 3, 20 / R - 5], atol=1e-6)
    # feet ordered by image x; a single foot goes to the side of the centre it is on
    kp3 = t["kp"][3] * 24 + np.array([65, 14, 65, 14, 65, 14])
    np.testing.assert_allclose(kp3, [64, 3, 62, 25, 67, 25], atol=1e-4)
    np.testing.assert_array_equal(t["kp_w"][2], [1, 1, 0, 0, 1, 1])  # foot at x 49 > centre 46
    assert not t["kp_w"][1].any()
    assert not t["kpheat_mask"].any()          # player 1 has no points: no head/foot negatives


def test_targets_ignore():
    t = image_targets(BOXES, np.array([False, True, False, False]), None, None, 16, 24)
    assert len(t["cells"]) == 3 and t["n_pos"] == 3
    j, i = int(23 / R), int(17 / R)
    assert t["heat"][j, i] < 1.0
    assert t["heat_mask"][2, 3] == 0.0 or t["heat"][2, 3] == 1.0


# ---------------------------------------------------------------- decoding: positive controls


def ideal_output(T, n, grid, spread=None):
    """Raw outputs that decode exactly to the targets' boxes (and points). As a trained network's smooth
    regression maps would, every cell inside a player's box (spread: within that many cells of its
    centre instead) carries the box of the player whose centre is nearest, so all cells of a bump above
    the candidate threshold decode to the same box."""
    out = np.full((n, N_OUT, *grid), -9.0)
    heat = np.clip(T["heat"], 1e-4, 1 - 1e-4)
    out[:, HEAT] = np.log(heat / (1 - heat))
    objs = []
    for (b, j, i), off, size, kp in zip(T["cells"], T["off"], T["size"], T["kp"]):
        h = H_ANCHOR * np.exp(size[0]) / R
        w = KAPPA * h * np.exp(size[1])
        half = (h / 2, w / 2) if spread is None else (spread + 0.5, spread + 0.5)
        objs.append((b, j + off[1], i + off[0], size, kp, half))
    for b in range(n):
        own = [o for o in objs if o[0] == b]
        for jj in range(grid[0]):
            for ii in range(grid[1]):
                near = [o for o in own if abs(o[1] - (jj + 0.5)) <= o[5][0] and abs(o[2] - (ii + 0.5)) <= o[5][1]]
                if not near:
                    continue
                _, cy, cx, size, kp, _ = min(near, key=lambda o: (o[1] - jj - 0.5) ** 2 + (o[2] - ii - 0.5) ** 2)
                out[b, OFF, jj, ii] = (cx - ii, cy - jj)
                out[b, SIZE, jj, ii], out[b, KP, jj, ii] = size, kp
    for (b, j, i), off, size, kp in zip(T["cells"], T["off"], T["size"], T["kp"]):
        out[b, OFF, j, i], out[b, SIZE, j, i], out[b, KP, j, i] = off, size, kp
    kh = np.clip(T["kpheat"], 1e-4, 1 - 1e-4)
    out[:, KP_HEAT] = np.log(kh / (1 - kh)) - 30 * (T["kpheat"] < 1)
    for (b, ch, j, i), o in zip(T["kpcells"], T["kpoff"]):
        out[b, KP_OFF, j, i] = o
    return out


def test_decode_roundtrip_boxes_points_and_ap():
    T = targets_for_test(occ=(0, 0, 1, 0))
    res = decode(B.asarray(ideal_output(T, 2, (16, 24))), thr=0.5)
    gts = [BOXES, BOXES[:2] + 4]
    for r, g in zip(res, gts):
        assert len(r["boxes"]) == len(g)
        order = np.lexsort((r["boxes"][:, 1], r["boxes"][:, 0]))
        np.testing.assert_allclose(r["boxes"][order], g[np.lexsort((g[:, 1], g[:, 0]))], atol=1e-3)
    m = coco_map([(r["boxes"], r["scores"]) for r in res], gts)
    assert m["mAP"] == pytest.approx(1.0) and m["AP50"] == pytest.approx(1.0)
    # the labelled head of player 0 decodes back (from the regression, then snapped to its peak)
    k0 = res[0]["kps"][np.argmin(np.abs(res[0]["boxes"][:, 0] - 8))]
    np.testing.assert_allclose(k0[0], [14, 7], atol=1e-3)


def test_ap_positive_control_gt_as_predictions():
    gts = [BOXES, BOXES[:2]]
    m = coco_map([(g, np.ones(len(g))) for g in gts], gts)
    assert m["mAP"] == 1.0


class PerfectModel:
    """Stands in for the network in detect_frame: returns the ideal output for the frame's boxes at
    the scale being run (the scales are consumed in detect_frame's order)."""
    multiple = 8

    def __init__(self, boxes, W, H, scales):
        self.boxes, self.W, self.H, self.scales = boxes, W, H, sorted(scales, reverse=True)
        self.k = 0

    def forward(self, x):
        s = self.scales[self.k]
        self.k += 1
        ow, oh = int(round(self.W * s)), int(round(self.H * s))
        b = self.boxes * [ow / self.W, oh / self.H, ow / self.W, oh / self.H]
        grid = (x.shape[2] // R, x.shape[3] // R)
        T = batch_targets([image_targets(b, None, None, None, *grid)])
        return B.asarray(ideal_output(T, 1, grid))

    def eval(self):
        return self


def test_pyramid_keeps_each_player_once_at_a_valid_scale():
    W, H = 640, 360
    boxes = np.array([[20, 30, 30, 55], [100, 50, 140, 150], [300, 20, 380, 220], [500, 200, 516, 238]], float)
    frame = np.zeros((H, W, 3), np.uint8)
    d = detect_frame(PerfectModel(boxes, W, H, SCALES), frame, thr=0.5)
    assert len(d["boxes"]) == len(boxes)
    m = coco_map([(d["boxes"], d["scores"])], [boxes])
    assert m["AP50"] == pytest.approx(1.0) and m["mAP"] > 0.95


# ---------------------------------------------------------------- resampling and crops


def test_resize_constant_and_area():
    img = np.full((40, 60, 3), 77, np.uint8)
    assert np.allclose(resize(img, 17, 11), 77)
    ramp = np.tile(np.arange(8, dtype=np.float32), (4, 1))
    np.testing.assert_allclose(resize(ramp, 4, 2), np.tile([0.5, 2.5, 4.5, 6.5], (2, 1)), atol=1e-5)


def test_crop_resize_geometry():
    img = np.zeros((100, 200, 3), np.float32)
    img[40:44, 120:124] = 255                              # a 4x4 block centred at (122, 42)
    for args in [(100, 30, 64, 32, 128, 64), (90, 20, 96, 48, 40, 20)]:  # up- and downsampling
        out, (x0, y0, sx, sy) = crop_resize(img, *args)
        v = out[..., 0]
        cy = ((np.arange(v.shape[0]) + 0.5)[:, None] * v).sum() / v.sum()
        cx = ((np.arange(v.shape[1]) + 0.5)[None, :] * v).sum() / v.sum()
        assert abs(cx / sx + x0 - 122) < 0.3 and abs(cy / sy + y0 - 42) < 0.3
    out, _ = crop_resize(img, -50, -50, 60, 60, 30, 30)    # mostly outside the image: fill
    assert np.allclose(out[:10, :10], 114)


@pytest.fixture
def tiny_dataset(tmp_path):
    rng = np.random.default_rng(7)
    items = []
    (tmp_path / "images").mkdir()
    for k in range(3):
        np.save(tmp_path / "images" / f"f{k}.npy", rng.integers(0, 255, (180, 320, 3), dtype=np.uint8))
        items.append({"file": f"images/f{k}.npy", "id": f"f{k}", "part": "train" if k < 2 else "val",
                      "width": 320, "height": 180,
                      "boxes": [[40, 40, 60, 90], [150, 60, 180, 140], [250, 10, 256, 24]],
                      "occ": [0, 1, 0], "ignore": [False, False, True]})
    (tmp_path / "index.json").write_text(json.dumps({"source": "test", "items": items}))
    return tmp_path


def test_crops_and_batch(tiny_dataset):
    ds = Dataset(tiny_dataset, ["train"])
    assert len(ds) == 2
    rng = np.random.default_rng(8)
    x, T = make_batch(ds, rng, 6, 64)
    assert x.shape == (6, 3, 64, 64) and x.dtype == np.float32
    assert T["heat"].shape == (6, 16, 16)
    for _ in range(40):
        crop, b, ign, occ, _ = sample_crop(ds, 0, rng, 64)
        h = b[:, 3] - b[:, 1]
        assert ign[2]                                      # ignored in the index: always ignored
        assert np.all(ign[(h < VALID[0]) | (h >= VALID[1])])
        assert crop.shape == (64, 64, 3) and 0 <= crop.min() and crop.max() <= 255
    # anchored crops bring a player into the trained height range
    hs = []
    for _ in range(60):
        _, b, ign, _, _ = sample_crop(ds, 0, rng, 64)
        hs += list((b[:, 3] - b[:, 1])[~ign])
    assert hs and np.mean([TRAIN_H[0] - 1 <= v <= TRAIN_H[1] + 1 for v in hs]) > 0.5


def test_levels_match_block_means_and_crops_line_up(tiny_dataset, monkeypatch):
    """Crops cut from coarser levels (f = 1, 2, 4, 8) must show the same place as the boxes say."""
    import course.centernet.data as D
    ds = Dataset(tiny_dataset, ["train"])
    img = np.asarray(ds.image(0))
    np.testing.assert_array_equal(ds.level(0, 2), D.half(img))
    ref = img[:180 // 4 * 4, :320 // 4 * 4].reshape(45, 4, 80, 4, 3).astype(float).mean(axis=(1, 3))
    assert np.abs(ds.level(0, 4).astype(float) - ref).max() <= 1.0
    monkeypatch.setattr(D, "JIT", 0.0)
    monkeypatch.setattr(D, "P_GREY", 0.0)
    monkeypatch.setattr(D, "P_RANDOM", 0.0)
    big = np.zeros((900, 1400, 3), np.uint8)
    boxes = [[100, 40, 124, 100], [500, 60, 580, 260], [900, 100, 1060, 500]]   # 60, 200, 400 px tall
    for x1, y1, x2, y2 in boxes:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        big[cy - 12:cy + 12, cx - 6:cx + 6] = 255             # a bright mark centred on each box
    np.save(tiny_dataset / "images" / "f0.npy", big)
    ds.items[0] = dict(ds.items[0], width=1400, height=900, boxes=boxes, occ=[0, 0, 0], ignore=[False] * 3)
    ds._cache.clear()
    ds._bytes = 0
    h0 = np.array([60.0, 200.0, 400.0])
    rng = np.random.default_rng(9)
    seen, checked = set(), 0
    for _ in range(120):
        crop, b, ign, _, _ = D.sample_crop(ds, 0, rng, 64)
        s_ = float((b[0, 3] - b[0, 1]) / h0[0])
        f = 1
        while f * 2 <= min(D.MAX_LEVEL, 1 / s_):
            f *= 2
        for k in range(3):
            cxb, cyb = (b[k, 0] + b[k, 2]) / 2, (b[k, 1] + b[k, 3]) / 2
            if not (17 < cxb < 47 and 17 < cyb < 47):          # the whole mark inside the crop
                continue
            near = np.zeros((64, 64))                            # the mark and its blur, nothing else
            near[int(round(cyb)) - 16:int(round(cyb)) + 16, int(round(cxb)) - 16:int(round(cxb)) + 16] = 1
            v = crop[..., 0] * near
            if v.max() < 128:
                continue
            cx = ((np.arange(64) + 0.5)[None, :] * v).sum() / v.sum()
            cy = ((np.arange(64) + 0.5)[:, None] * v).sum() / v.sum()
            assert abs(cx - cxb) < 0.6 and abs(cy - cyb) < 0.6, (k, s_, f, cx, cxb, cy, cyb)
            seen.add(f)
            checked += 1
    assert checked >= 20 and seen == {1, 2, 4, 8}, (checked, seen)
    assert seen >= {1, 2, 4, 8}, seen


# ---------------------------------------------------------------- coarse pose labels (29 Sep)


@pytest.mark.parametrize("h,sigma", [(28.0, 1.0), (40.0, 1.0), (100.0, 2.0), (200.0, 4.0)])
def test_keypoint_sigma_is_max_of_one_cell_and_8_percent_of_height(h, sigma):
    """sigma = max(1 output cell, 0.08 h / R): as tolerant as a coarse tap on a head or a shoe."""
    w = 0.43 * h
    cx, cy = 200.0, 202.0 + h / 2
    box = np.array([[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]])
    hx, hy = 202.0, 202.0                           # the head, in the middle of cell (50, 50)
    pose = np.array([[[hx, hy, 2], [cx - 5, cy + h / 2 - 2, 2], [cx + 5, cy + h / 2 - 2, 2]]])
    t = image_targets(box, None, None, pose, 150, 110)
    assert t["kpheat"][0, 50, 50] == 1.0
    for dj, di in ((0, 1), (1, 0), (0, -2)):
        d2 = dj * dj + di * di
        assert t["kpheat"][0, 50 + dj, 50 + di] == pytest.approx(np.exp(-d2 / (2 * sigma * sigma)), rel=1e-5)


def test_weighted_smooth_l1_gradient_and_control():
    rng = np.random.default_rng(12)
    t = B.asarray(rng.standard_normal((12, 2)))
    d = rng.choice([-1, 1], (12, 2)) * rng.choice([0.02, 0.06, 0.15, 0.4], (12, 2))   # |d| != beta
    w = B.asarray(rng.uniform(0.2, 2, (12, 2)))
    assert_ok(check_loss(L.weighted_smooth_l1, t + B.asarray(d), t, w, beta=0.1, normalizer=3.0))

    def l1_gradient(p, t, w, beta=1.0, normalizer=1.0):   # broken on purpose: the L1 slope inside beta too
        loss, _ = L.weighted_smooth_l1(p, t, w, beta, normalizer)
        return loss, w * B.xp_of(p).sign(p - t) / normalizer

    assert not all_ok(check_loss(l1_gradient, t + B.asarray(d), t, w, beta=0.1, normalizer=3.0))
    # inside beta it is quadratic: half the pull of L1 at half of beta
    l_in, _ = L.weighted_smooth_l1(B.asarray([0.05]), B.asarray([0.0]), B.asarray([1.0]), beta=0.1)
    assert float(l_in) == pytest.approx(0.0125)


def posed_results(shift=(0.0, 0.0), swap_feet=False, det_shift=0.0):
    """Two labelled players and detections that repeat their boxes; the predicted points are the
    labels moved by shift (in units of each player's height), the feet optionally swapped."""
    from course.centernet.evaluate import pck  # noqa: F401  (imported by the tests below)
    boxes = np.array([[100, 50, 130, 120], [300, 40, 350, 200]], float)
    pose = []
    for x1, y1, x2, y2 in boxes:
        cx = (x1 + x2) / 2
        pose.append([[cx, y1 + 3, 2], [cx - 6, y2 - 2, 2], [cx + 6, y2 - 2, 1]])
    item = {"boxes": boxes.tolist(), "ignore": [False, False], "pose": pose + [None]}
    item["boxes"].append([500, 50, 530, 120])           # a third player without points
    item["ignore"].append(False)
    kps = []
    for (x1, y1, x2, y2), p in zip(boxes, pose):
        h = y2 - y1
        q = np.array([pt[:2] for pt in p], float) + np.array(shift) * h
        if swap_feet:
            q[[1, 2]] = q[[2, 1]]
        kps.append(q)
    kps.append(np.zeros((3, 2)))
    dboxes = np.array(item["boxes"], float) + [det_shift, 0, det_shift, 0]
    det = {"boxes": dboxes, "scores": np.array([0.9, 0.8, 0.7]), "kps": np.array(kps)}
    return [(item, det)]


def test_pck_counts_points_within_a_share_of_the_height():
    from course.centernet.evaluate import pck
    good = pck(posed_results())
    assert good["players_posed"] == 2 and good["players_matched"] == 2 and good["points"] == {"head": 2, "feet": 4}
    for a in ("0.1", "0.2"):
        assert good[f"pck@{a}h"] == {"head": 1.0, "feet": 1.0, "all": 1.0}
    assert pck(posed_results(swap_feet=True))["pck@0.1h"]["feet"] == 1.0   # the feet are an unordered pair
    mid = pck(posed_results(shift=(0.15, 0.0)))
    assert mid["pck@0.2h"]["all"] == 1.0 and mid["pck@0.1h"]["all"] == 0.0


def test_pck_negative_control_a_pose_shifted_by_03h_fails():
    from course.centernet.evaluate import pck
    for shift in ((0.3, 0.0), (0.0, 0.3), (-0.3, 0.0), (0.0, -0.3)):
        bad = pck(posed_results(shift=shift))
        assert bad["pck@0.2h"] == {"head": 0.0, "feet": 0.0, "all": 0.0}, shift
        assert bad["pck@0.1h"]["all"] == 0.0


def test_pck_needs_a_matching_detection():
    from course.centernet.evaluate import pck
    far = pck(posed_results(det_shift=400.0))
    assert far["players_posed"] == 2 and far["players_matched"] == 0 and np.isnan(far["pck@0.2h"]["all"])
    assert pck([({"boxes": [[0, 0, 10, 30]], "ignore": [False]}, {"boxes": np.zeros((0, 4)),
                                                                   "scores": np.zeros(0), "kps": np.zeros((0, 3, 2))})]) is None



# ---------------------------------------------------------------- crowds: centres on adjacent cells (29 Sep)


def adjacent_players():
    """Three players side by side and diagonal, centres on adjacent stride-4 cells, box IoU <= 0.5."""
    boxes = np.array([[36.5, 20.0, 48.5, 60.0], [40.5, 21.0, 52.5, 61.0], [44.5, 24.0, 56.5, 66.0]])
    t = image_targets(boxes, None, None, None, 16, 24)
    cells = [tuple(c) for c in t["cells"]]
    assert cells == [(10, 10), (10, 11), (11, 12)]                     # neighbours: (0,1) and (1,1) apart
    out = ideal_output(batch_targets([t]), 1, (16, 24), spread=0)
    heat = np.full((16, 24), 1e-4)
    for (j, i), p in zip(cells, (0.97, 0.96, 0.95)):                   # the heats a trained net gives them
        heat[j, i] = p
    heat[9, 10] = heat[10, 12] = 0.2                                    # some bump around them
    out[0, HEAT] = np.log(heat / (1 - heat))
    return boxes, out


def test_maxpool_peaks_alone_lose_adjacent_players():
    boxes, out = adjacent_players()
    old = decode(B.asarray(out), thr=0.05, cell_thr=None, nms_iou=None)[0]
    assert len(old["boxes"]) == 1                                       # the 0.96 and 0.95 centres are lost


def test_adjacent_players_are_all_found():
    from course.centernet.decode import CELL_THR, NMS_IOU
    boxes, out = adjacent_players()
    d = decode(B.asarray(out), thr=0.05, cell_thr=CELL_THR, nms_iou=NMS_IOU)[0]
    assert len(d["boxes"]) == 3
    m = coco_map([(d["boxes"], d["scores"])], [boxes])
    assert m["AP50"] == pytest.approx(1.0) and m["mAP"] == pytest.approx(1.0)


def test_one_player_with_many_high_cells_gives_one_box():
    """A tall player's bump puts several cells above the candidate threshold; NMS keeps one box."""
    from course.centernet.decode import CELL_THR
    box = np.array([[30.0, 8.0, 54.0, 60.0]])                           # 52 px: sigma_y 1.2 cells
    T = batch_targets([image_targets(box, None, None, None, 16, 24)])
    out = ideal_output(T, 1, (16, 24))
    p = 1 / (1 + np.exp(-out[0, HEAT]))
    assert (p >= CELL_THR).sum() >= 3
    d = decode(B.asarray(out), thr=0.05)[0]
    assert len(d["boxes"]) == 1
    np.testing.assert_allclose(d["boxes"][0], box[0], atol=1e-3)


def test_tuning_picks_the_decoder_thresholds_that_keep_adjacent_players():
    """On images whose only difficulty is adjacent centres, tuning rejects the settings that lose them."""
    from course.centernet.evaluate import tune

    class Outs:  # stands in for a dataset: one image, and a model whose outputs are the adjacent case
        def __init__(self):
            boxes, self.out = adjacent_players()
            self.items = [{"boxes": boxes.tolist(), "ignore": [False] * 3, "width": 96, "height": 64}]

        def __len__(self):
            return 1

        def image(self, k):
            return np.zeros((64, 96, 3), np.uint8)

    ds = Outs()

    class Model:
        multiple = 8

        def forward(self, x):
            return B.asarray(ds.out)

        def eval(self):
            return self

        def train(self):
            return self

    best, rows = tune(Model(), ds, scales=(1.0,), grid={"cell_thr": (0.2, 0.99), "nms_iou": (0.5, 0.6)})
    ap = {(r["cell_thr"], r["nms_iou"]): r["AP50"] for r in rows}
    assert ap[(0.99, 0.6)] < 1.0 and ap[(0.2, 0.6)] == pytest.approx(1.0)
    assert best["cell_thr"] == 0.2



def test_tuning_without_labelled_boxes_keeps_the_defaults():
    from course.centernet.decode import CELL_THR, NMS_IOU
    from course.centernet.evaluate import tune

    class Empty:
        items = [{"boxes": [], "ignore": [], "width": 96, "height": 64}]

        def __len__(self):
            return 1

        def image(self, k):
            return np.zeros((64, 96, 3), np.uint8)

    class Model:
        multiple = 8

        def forward(self, x):
            return B.asarray(np.full((1, N_OUT, 16, 24), -9.0))

        def eval(self):
            return self

        def train(self):
            return self

    best, _ = tune(Model(), Empty(), scales=(1.0,), grid={"cell_thr": (0.2, 0.5), "nms_iou": (0.5,)})
    assert best["cell_thr"] == CELL_THR and best["nms_iou"] == NMS_IOU and "untuned" in best
