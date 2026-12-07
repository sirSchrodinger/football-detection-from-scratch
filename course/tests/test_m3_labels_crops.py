"""Method-3 labels (course/proposals/labels.py) and crops (course/proposals/crops.py)."""
import numpy as np

from course import backend as B
from course.io.resize import crop_resize
from course.proposals import labels as LB
from course.proposals.crops import FILL, INNER, Levels, crop_regions, make_crops, sample
from course.proposals.model import CROP_H, CROP_W

GT = np.array([[100, 100, 120, 150],      # visible player
               [200, 100, 220, 150],      # occ-2 player
               [300, 100, 340, 180]], float)  # ignore region (a person off the pitch)
OCC = np.array([0, 2, 0])
IGN = np.array([False, False, True])


def shifted(b, dx):
    return b + np.array([dx, 0, dx, 0], float)


def test_iou_bands():
    props = np.array([GT[0], shifted(GT[0], 3), shifted(GT[0], 8), shifted(GT[0], 15), [500, 500, 520, 550]], float)
    lab, match, best = LB.assign(props, GT, OCC, IGN)
    # IoU: 1, 17/23 = 0.74, 12/28 = 0.43, 5/35 = 0.14, 0
    assert lab.tolist() == [1, 1, -1, 0, 0]
    assert match.tolist()[:2] == [0, 0] and (match[2:] == -1).all()
    np.testing.assert_allclose(best[:4], [1, 17 / 23, 12 / 28, 5 / 35], atol=1e-6)


def test_occ2_players_and_ignore_regions_are_never_negatives_nor_positives():
    props = np.array([GT[1], shifted(GT[1], 8), GT[2], [310, 140, 330, 175]], float)
    lab, _, _ = LB.assign(props, GT, OCC, IGN)
    assert lab.tolist() == [-1, -1, -1, -1]   # on the occ-2 player, near it, the ignore box, inside it
    # negative control: the same proposals with every box a visible player get labels of their own
    lab2, _, _ = LB.assign(props, GT, None, None)
    assert lab2.tolist() != [-1, -1, -1, -1] and 1 in lab2.tolist()


def test_a_visible_match_wins_over_a_nearby_occ2_player():
    gt = np.array([[100, 100, 120, 150], [104, 100, 124, 150]], float)
    lab, match, _ = LB.assign(np.array([[101, 100, 121, 150]], float), gt, np.array([0, 2]), None)
    assert lab[0] == 1 and match[0] == 0


def test_no_ground_truth_means_background():
    lab, match, best = LB.assign(np.array([[0, 0, 10, 20]], float), np.zeros((0, 4)))
    assert lab.tolist() == [0] and match.tolist() == [-1]


# ---------------------------------------------------------------- crops

def ramp(H=240, W=320):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.stack([x, y, x + y], -1)


def test_regions_have_the_input_aspect_and_put_the_box_in_the_middle_48_rows():
    r = B.to_numpy(crop_regions(np.array([[10.0, 20.0, 30.0, 68.0]])))[0]
    h, w = r[3] - r[1], r[2] - r[0]
    assert abs(h - 48 * CROP_H / INNER) < 1e-9 and abs(w - h / 2) < 1e-9
    assert abs((r[1] + r[3]) / 2 - 44.0) < 1e-9 and abs((r[0] + r[2]) / 2 - 20.0) < 1e-9


def test_bilinear_on_a_ramp_is_exact_when_enlarging():
    img = ramp()
    region = np.array([[40.0, 30.0, 56.0, 62.0]])          # 16 x 32 px -> 32 x 64: level 0, bilinear
    c = B.to_numpy(sample(Levels(img), region))[0]
    ys = 30 + (np.arange(CROP_H) + 0.5) * 32 / CROP_H - 0.5
    xs = 40 + (np.arange(CROP_W) + 0.5) * 16 / CROP_W - 0.5
    np.testing.assert_allclose(c[..., 0], np.broadcast_to(xs[None, :], (CROP_H, CROP_W)), atol=1e-4)
    np.testing.assert_allclose(c[..., 1], np.broadcast_to(ys[:, None], (CROP_H, CROP_W)), atol=1e-4)


def test_shrinking_reads_block_means_as_crop_resize_does():
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 255, (256, 320, 3)).astype(np.float32)
    region = np.array([[64.0, 32.0, 192.0, 288.0]])         # 128 x 256 px -> 32 x 64: 4x shrink, level 2
    c = B.to_numpy(sample(Levels(img), region))[0]
    ref, _ = crop_resize(np.pad(img, ((0, 64), (0, 0), (0, 0))), 64, 32, 128, 256, CROP_W, CROP_H)
    np.testing.assert_allclose(c[:48], ref[:48], atol=1e-3)  # rows inside the frame (224 of 256 px)


def test_outside_the_frame_is_grey_and_flip_mirrors():
    img = ramp()
    r = np.array([[-40.0, -10.0, -8.0, 54.0]])
    c = B.to_numpy(sample(Levels(img), r))[0]
    assert (c[:, :CROP_W // 2 - 1] == FILL).all()
    box = np.array([[60.0, 40.0, 80.0, 88.0]])
    a = B.to_numpy(make_crops(Levels(img), box))
    b = B.to_numpy(make_crops(Levels(img), box, flip=np.array([True])))
    np.testing.assert_allclose(a[..., ::-1], b, atol=1e-6)


def test_extra_channel_follows_the_same_region():
    img = ramp()
    m = np.zeros((120, 160), np.float32)
    m[30:60, 40:60] = 3.0                                   # at half resolution: frame x 80-120, y 60-120
    # region x 80-120, y 30-110: its top three eighths lie above the marked block
    x = B.to_numpy(make_crops(Levels(img), np.array([[90.0, 40.0, 110.0, 100.0]]), Levels(m, unit=2.0)))
    assert x.shape == (1, 4, CROP_H, CROP_W)
    centre = x[0, 3, CROP_H // 2 - 4:CROP_H // 2 + 4, CROP_W // 2 - 2:CROP_W // 2 + 2]
    corner = x[0, 3, :4, :4]
    assert np.allclose(centre, 2.0) and np.allclose(corner, -1.0)


def test_targets_round_trip_through_the_decoding():
    from course.proposals.loss import decode_rcnn
    P = np.array([[10.0, 20.0, 30.0, 70.0], [5.0, 5.0, 9.0, 15.0]])
    G = np.array([[12.0, 18.0, 33.0, 72.0], [4.0, 6.0, 10.0, 16.0]])
    np.testing.assert_allclose(decode_rcnn(P, LB.rcnn_targets(P, G)), G, atol=1e-12)
