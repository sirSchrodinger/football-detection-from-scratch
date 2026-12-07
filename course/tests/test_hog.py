"""Method 2 features and windows: HOG against hand-computed values and the literal definition, the
invariances the design implies, strips and row ranges, the one-convolution scoring against explicit
descriptors, training crops against scan windows, the geometry mask, and the mining rules."""
import math

import numpy as np

from course.eval.boxes import box_iou
from course.hog import features as Fe
from course.hog.mining import crop_at, mine_frame, positive_crops, random_negative_crops
from course.hog.prior import CameraPrior, fit, features as prior_features
from course.hog.scan import (geometry_mask, level_image, level_rows, levels, pyramid, score_windows, templates,
                             window_boxes, window_grid)

rng = np.random.default_rng(0)


def grey(a):
    """(H, W) -> (H, W, 3) with equal channels."""
    return np.repeat(np.asarray(a, np.float32)[..., None], 3, axis=-1)


def literal_cells(m, th, eta=Fe.ETA, nb=Fe.NBINS):
    """Design §2.3 written out: every pixel adds m times the product of its 1-D weights to 8 entries."""
    H, W = m.shape
    out = np.zeros((H // eta, W // eta, nb))
    for y in range(H):
        for x in range(W):
            xi, ze, tau = (x + 0.5) / eta - 0.5, (y + 0.5) / eta - 0.5, th[y, x] / (np.pi / nb) - 0.5
            i0, j0, k0 = math.floor(xi), math.floor(ze), math.floor(tau)
            a, b, c = xi - i0, ze - j0, tau - k0
            for dj, wy in ((0, 1 - b), (1, b)):
                for di, wx in ((0, 1 - a), (1, a)):
                    for dk, wk in ((0, 1 - c), (1, c)):
                        jj, ii = j0 + dj, i0 + di
                        if 0 <= jj < H // eta and 0 <= ii < W // eta:
                            out[jj, ii, (k0 + dk) % nb] += m[y, x] * wy * wx * wk
    return out


def test_vertical_edge_votes_bins_0_and_8():
    """A vertical step of 10 between columns 7 and 8: columns 7 and 8 have g = (10, 0), theta = 0, which
    lies half-way between the centres of bin 0 (10 deg) and bin 8 (170 deg). Along x the two columns give
    cells 1 and 2 total weight 0.625 + 0.375 = 1 each; along y an inner cell row collects tent weight 4
    from 8 pixel rows, a border row 3.5. So bins 0 and 8 hold 10 * 4 / 2 = 20 (inner rows) or 17.5."""
    img = np.zeros((16, 16))
    img[:, 8:] = 10
    m, th = Fe.gradients(grey(img))
    assert np.allclose(m[:, 7:9], 10) and np.all(m[:, :7] == 0) and np.all(m[:, 9:] == 0)
    C = Fe.cell_histograms(m, th)
    rows = np.array([17.5, 20.0, 20.0, 17.5])
    for i in (1, 2):
        np.testing.assert_allclose(C[:, i, 0], rows, rtol=1e-6)
        np.testing.assert_allclose(C[:, i, 8], rows, rtol=1e-6)
    assert np.abs(C[:, :, 1:8]).max() == 0 and np.abs(C[:, [0, 3]]).max() == 0


def test_horizontal_edge_votes_bin_4():
    img = np.zeros((16, 16))
    img[8:] = 10                                    # g = (0, 10): theta = 90 deg, the centre of bin 4
    C = Fe.cell_histograms(*Fe.gradients(grey(img)))
    np.testing.assert_allclose(C[1, :, 4], [35.0, 40.0, 40.0, 35.0], rtol=1e-5)   # no orientation split
    assert C[..., [0, 1, 2, 3, 5, 6, 7, 8]].max() < 1e-5 * C.max()


def test_one_pixel_trilinear_weights_by_hand():
    """One pixel of magnitude 1 at x = 5, y = 6 with theta = 35 deg: xi = 0.875 (cells 0/1, weights
    0.125/0.875), zeta = 1.125 (cells 1/2, 0.875/0.125), tau = 1.25 (bins 1/2, 0.75/0.25)."""
    m = np.zeros((16, 16), np.float32)
    th = np.zeros((16, 16), np.float32)
    m[6, 5], th[6, 5] = 1.0, np.deg2rad(35.0)
    C = Fe.cell_histograms(m, th)
    want = {(1, 0, 1): 0.08203125, (1, 0, 2): 0.02734375, (1, 1, 1): 0.57421875, (1, 1, 2): 0.19140625,
            (2, 0, 1): 0.01171875, (2, 0, 2): 0.00390625, (2, 1, 1): 0.08203125, (2, 1, 2): 0.02734375}
    E = np.zeros_like(C)
    for k, v in want.items():
        E[k] = v
    np.testing.assert_allclose(C, E, atol=1e-6)
    assert abs(sum(want.values()) - 1) < 1e-12          # an interior pixel contributes exactly m


def test_orientation_wraps_around():
    """theta = 5 deg sits between bin 8 (170 = -10 deg) and bin 0 (10 deg): 0.25 to bin 8, 0.75 to bin 0."""
    m = np.zeros((16, 16), np.float32)
    th = np.zeros((16, 16), np.float32)
    m[6, 6], th[6, 6] = 1.0, np.deg2rad(5.0)             # an interior pixel: every vote lands in the grid
    C = Fe.cell_histograms(m, th).sum(axis=(0, 1))
    assert abs(C[8] - 0.25) < 1e-6 and abs(C[0] - 0.75) < 1e-6 and abs(C.sum() - 1) < 1e-6


def test_votes_equal_the_literal_definition():
    for shape in ((23, 30), (16, 20), (13, 9)):          # sizes that are and are not multiples of eta
        m, th = Fe.gradients(rng.uniform(0, 255, shape + (3,)))
        ref = literal_cells(m.astype(np.float64), th.astype(np.float64))
        np.testing.assert_allclose(Fe.cell_histograms(m, th), ref, rtol=2e-5, atol=1e-3)


def test_l2hys_by_hand():
    """v = (10, 1, 1, 0, ...): L2 gives (10, 1, 1)/sqrt(102); 10/sqrt(102) is clipped to 0.2; the
    renormalisation divides by sqrt(0.2^2 + 2/102)."""
    v = np.zeros(36)
    v[:3] = [10, 1, 1]
    out = Fe.l2hys(v, eps=0.0, eps2=0.0)
    d = math.sqrt(0.04 + 2 / 102)
    np.testing.assert_allclose(out[:3], [0.2 / d, 1 / math.sqrt(102) / d, 1 / math.sqrt(102) / d], rtol=1e-12)
    assert np.all(out[3:] == 0)
    flat = np.full(36, 3.0)                              # nothing above 0.2 after L2: plain L2 normalisation
    np.testing.assert_allclose(Fe.l2hys(flat, 0.0, 0.0), flat / np.linalg.norm(flat), rtol=1e-12)
    np.testing.assert_allclose(Fe.l2hys(v, eps=1.0, eps2=0.0)[:3],                   # eps in the first map only
                               np.minimum(v[:3] / math.sqrt(103), 0.2) / np.linalg.norm(np.minimum(v[:3] / math.sqrt(103), 0.2)))


def hog(img, eps=0.0):
    return Fe.hog_blocks(np.asarray(img, np.float32), eps)


def test_invariances():
    img = rng.uniform(20, 200, (40, 36, 3))
    ref = hog(img)
    np.testing.assert_allclose(hog(img + 30.0), ref, atol=1e-5)          # brightness: gradients unchanged
    np.testing.assert_allclose(hog(255.0 - img), ref, atol=1e-5)         # negative: unsigned orientation
    np.testing.assert_allclose(hog(img[..., [2, 0, 1]]), ref, atol=1e-5)  # channel order: max-norm channel
    np.testing.assert_allclose(hog(0.3 * img), ref, atol=1e-5)           # contrast, with eps = 0
    np.testing.assert_allclose(hog(0.3 * img, eps=1e-2), hog(img, eps=1e-2), atol=1e-3)  # ~ with small eps
    shifted = np.zeros((40, 40, 3))
    shifted[:, 4:] = img                                                  # one cell to the right
    np.testing.assert_allclose(hog(shifted)[:, 2:], ref[:, 1:], atol=1e-5)


def test_mirror_is_a_permutation_of_the_descriptor():
    crops = rng.uniform(0, 255, (3, Fe.CROP_H, Fe.CROP_W, 3)).astype(np.float32)
    X = Fe.crop_descriptors(crops, eps=1.0)
    Xm = Fe.crop_descriptors(crops[:, :, ::-1].copy(), eps=1.0)
    np.testing.assert_allclose(Fe.flip_descriptors(X), Xm, atol=1e-5)
    np.testing.assert_array_equal(Fe.flip_descriptors(Fe.flip_descriptors(X)), X)
    assert X.shape == (3, Fe.DIM) == (3, 3780)


def test_strips_and_row_ranges_give_the_same_cells():
    img = rng.uniform(0, 255, (93, 70, 3)).astype(np.float32)
    one = Fe.hog_cells(img, max_pixels=10 ** 9)
    np.testing.assert_array_equal(Fe.hog_cells(img, max_pixels=200), one)
    np.testing.assert_array_equal(Fe.hog_cells(img, rows=(5, 17), max_pixels=300), one[5:17])
    F = Fe.hog_blocks(img, 5.0)
    np.testing.assert_allclose(Fe.hog_blocks(img, 5.0, rows=(3, 12)), F[3:12], atol=1e-7)


def test_scores_are_descriptors_dot_templates():
    F = Fe.hog_blocks(rng.uniform(0, 255, (100, 64, 3)).astype(np.float32), 5.0)
    models = [(rng.standard_normal(Fe.DIM), 0.5), (rng.standard_normal(Fe.DIM), -1.0)]
    S = score_windows(F, *templates(models))
    nwy, nwx = S.shape[1:]
    assert (nwy, nwx) == window_grid((100, 64)) == (100 // 4 - 15, 64 // 4 - 7)
    j, i = np.meshgrid(np.arange(nwy), np.arange(nwx), indexing="ij")
    X = Fe.window_descriptors(F, j.ravel(), i.ravel()).astype(np.float64)
    for m, (w, b) in enumerate(models):
        np.testing.assert_allclose(S[m].ravel(), X @ w + b, atol=1e-4)


def test_training_crop_is_the_scan_window():
    """At level scale 1 the crop of a window's canonical box holds exactly the pixels the scan reads,
    so a positive's descriptor is the one the scan computes for that window."""
    img = rng.uniform(0, 255, (120, 100, 3)).astype(np.float32)
    F = Fe.hog_blocks(img, 5.0)
    kappa = 0.43
    for j, i in ((4, 3), (7, 10)):
        x1, y1, x2, y2 = window_boxes(j, i, 1.0, 1.0, kappa)
        np.testing.assert_allclose([x1, y1, x2, y2], [4 * i + 16 - 24 * kappa, 4 * j + Fe.TOP,
                                                      4 * i + 16 + 24 * kappa, 4 * j + Fe.TOP + Fe.H0])
        crop = crop_at(img, (x1 + x2) / 2, y1, y2 - y1)
        np.testing.assert_allclose(Fe.crop_descriptors(crop[None], 5.0)[0],
                                   Fe.window_descriptors(F, [j], [i])[0], atol=1e-6)


def test_pyramid_covers_the_height_range():
    s = pyramid(24.0, 350.0, 10)
    assert s[0] == 2.0 and Fe.H0 / s[-1] >= 350.0 > Fe.H0 / s[-2]
    np.testing.assert_allclose(np.diff(np.log2(s)), -0.1)
    assert pyramid(12.0, 100.0, 5)[0] == 2.0                     # upsampling capped at 2x


def test_geometry_mask_keeps_three_scales_per_foot_point():
    prior = CameraPrior([math.log(48.0), 0, 0, 0, 0, 0], 640, 480)   # every foot point: 48 px
    for dlog, kept in ((0.0, True), (0.15, True), (-0.15, True), (0.075, False), (0.3, False)):
        sy = 1.0 / math.exp(dlog)                                # this level's window is 48 e^dlog px tall
        mask = geometry_mask(prior, 5, 6, sy, sy, per_octave=10)
        assert mask.all() if kept else not mask.any(), dlog


def test_level_rows_equal_the_full_resize():
    frame = rng.uniform(0, 255, (123, 171, 3)).astype(np.float32)
    for s in (2.0, 1.3, 1.0, 0.7, 0.45, 0.21):                   # up, none, bilinear only, 2x and 4x block means
        img = level_image(frame, s)[0]
        for a, b in ((0, 9), (5, 17), (img.shape[0] - 7, img.shape[0])):
            np.testing.assert_allclose(level_rows(frame, s, a, b), img[a:b], atol=1e-4, rtol=0)


def test_geometry_scan_scores_the_pyramid_windows_it_keeps():
    """The prior only removes windows: every kept window gets the score the full pyramid gives it, and
    the kept set is a small part of the pyramid."""
    frame = rng.uniform(0, 255, (160, 220, 3)).astype(np.float32)
    prior = CameraPrior([math.log(40.0), 1.0, 0.2, 0, 0, 0], 220, 160)      # taller towards the bottom
    scales = pyramid(24.0, 100.0, 10)
    Wt, b = templates([(rng.standard_normal(Fe.DIM), 0.0)])
    kept = total = 0
    for li, sx, sy, F, j0, mask in levels(frame, scales, 5.0, prior, 10):
        full = score_windows(Fe.hog_blocks(level_image(frame, scales[li])[0], 5.0), Wt, b)[0]
        S = score_windows(F, Wt, b)[0]
        assert S.shape == mask.shape
        np.testing.assert_allclose(S[mask], full[j0:j0 + len(mask)][mask], atol=1e-4)
        kept += int(mask.sum())
    for s in scales:
        img = level_image(frame, s)[0]
        total += int(np.prod(window_grid(img.shape)))
    assert 0 < kept < 0.5 * total, (kept, total)


def test_prior_fit_recovers_a_camera_despite_outliers():
    r = np.random.default_rng(3)
    W, H, g = 1920, 1080, np.array([math.log(70), 0.9, 0.1, 0.3, -0.2, 0.15])
    x, y = r.uniform(0, W, 60), r.uniform(0.3 * H, H, 60)
    h = np.exp(prior_features(x, y, W, H) @ g + r.normal(0, 0.05, 60))
    h[:9] *= 2.5                                                 # 15 % gross outliers (crouching, merged)
    g_fit, s = fit(x, y, h, W, H)
    xx, yy = np.meshgrid(np.linspace(0, W, 7), np.linspace(0.35 * H, H, 7))
    P = prior_features(xx, yy, W, H)
    err = np.abs(P @ (g_fit - g))
    ols = np.linalg.lstsq(prior_features(x, y, W, H), np.log(h), rcond=None)[0]
    err_ols = np.abs(P @ (ols - g))
    # the outliers pull least squares by 0.1-0.5 in log h; the Huber fit stays near the truth
    # (its worst grid corner is limited by 60 noisy points for 6 coefficients, ~0.05 even without outliers)
    assert np.median(err) < 0.04 < np.median(err_ols) and err.max() < 0.5 * err_ols.max(), \
        (np.median(err), err.max(), err_ols.max())
    assert 0.03 < s < 0.08, s                                    # the inliers' noise is 0.05


def synthetic_frame():
    """A 200 x 300 frame of noise with three bright people: a player, an occ-2 player, a spectator
    (ignored)."""
    r = np.random.default_rng(7)
    frame = r.uniform(60, 90, (200, 300, 3)).astype(np.float32)
    boxes = np.array([[40, 60, 62, 110], [150, 70, 170, 118], [240, 20, 260, 70]], float)
    for x1, y1, x2, y2 in boxes.astype(int):
        frame[y1:y2, x1:x2] = 220
    return frame, boxes, np.array([0, 2, 0]), np.array([False, False, True])


def test_positive_crop_puts_the_player_on_the_canonical_box():
    frame, boxes, occ, ign = synthetic_frame()
    crops, rows = positive_crops(frame, boxes, occ, ign, np.random.default_rng(0), n_jitter=0)
    assert rows.tolist() == [[0, 0]]                             # the occ-2 and the ignored box are no positives
    bright = crops[0].mean(-1) > 150
    ys, xs = np.nonzero(bright)
    top, bottom = Fe.TOP + Fe.MARGIN, Fe.TOP + Fe.MARGIN + Fe.H0
    assert abs(ys.min() - top) <= 1.5 and abs(ys.max() + 1 - bottom) <= 1.5     # crop_resize rounds the region
    assert abs((xs.min() + xs.max() + 1) / 2 - Fe.CROP_W / 2) <= 1


def person_filter(frame, boxes):
    """A template that scores windows like the player's highest (its own descriptor), shifted so every
    window is inside the margin (score > -1): the people are then the hardest windows."""
    crops, _ = positive_crops(frame, boxes[:1], [0], [False], np.random.default_rng(0), n_jitter=0)
    return Fe.crop_descriptors(crops, 1.0)[0].astype(np.float64), 5.0


def test_negatives_never_touch_a_person_or_an_ignore_region():
    frame, boxes, occ, ign = synthetic_frame()
    crops, nb = random_negative_crops(frame, boxes, 200, np.random.default_rng(1), (20.0, 120.0), 0.43)
    assert len(nb) > 50 and box_iou(nb, boxes).max() < 0.3
    out = mine_frame(frame, person_filter(frame, boxes), pyramid(20.0, 120.0, 5), 1.0, 0.43, boxes, cap=40)
    assert 0 < len(out["scores"]) <= 40
    assert box_iou(out["boxes"], boxes).max() < 0.3 and out["max_iou"].max() < 0.3
    iou = box_iou(out["boxes"], out["boxes"])
    assert (iou - np.eye(len(iou))).max() <= 0.7                 # de-duplicated by NMS at 0.7


def test_negative_control_mining_filter(monkeypatch):
    """Negative control: without the IoU filter the same run mines the people (the player, the occ-2
    player and the ignored spectator score highest), so the test above can fail."""
    import course.hog.mining as Mi
    frame, boxes, occ, ign = synthetic_frame()
    monkeypatch.setattr(Mi, "NEG_IOU", 2.0)
    out = Mi.mine_frame(frame, person_filter(frame, boxes), pyramid(20.0, 120.0, 5), 1.0, 0.43, boxes, cap=40)
    hit = box_iou(out["boxes"], boxes).max(axis=0)
    assert (hit >= 0.5).all(), hit                               # every one of the three people is mined
