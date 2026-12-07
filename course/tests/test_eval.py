"""IoU, NMS and AP against hand-computed cases."""
import numpy as np

from course.eval import average_precision, box_iou, coco_map, nms, recall_at


def test_iou_known_values():
    a = np.array([[0, 0, 2, 2]], float)
    b = np.array([[1, 0, 3, 2], [0, 0, 2, 2], [5, 5, 6, 6], [0, 0, 1, 1]], float)
    np.testing.assert_allclose(box_iou(a, b)[0], [2 / 6, 1.0, 0.0, 0.25])


def test_nms_keeps_best_of_overlapping_cluster():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [0, 0, 9, 10]], float)
    scores = np.array([0.9, 0.8, 0.7, 0.95])
    assert list(nms(boxes, scores, 0.5)) == [3, 2]
    assert list(nms(boxes, scores, 0.95)) == [3, 0, 1, 2]


def test_ap_perfect_and_empty():
    gts = [np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)]
    perfect = [(gts[0].copy(), np.array([0.9, 0.8]))]
    assert average_precision(perfect, gts) == 1.0
    assert average_precision([(np.zeros((0, 4)), np.zeros(0))], gts) == 0.0


def test_ap_hand_computed():
    """Two GTs. Ranked detections: TP (0.9), FP (0.8), TP (0.7).
    PR points: (0.5, 1.0), (0.5, 0.5), (1.0, 0.667). All-point AP with the
    right-monotone envelope = 0.5*1.0 + 0.5*0.667 = 0.8333."""
    gts = [np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)]
    dets = [(np.array([[0, 0, 10, 10], [50, 50, 60, 60], [20, 0, 30, 10]], float),
             np.array([0.9, 0.8, 0.7]))]
    assert abs(average_precision(dets, gts) - (0.5 + 0.5 * 2 / 3)) < 1e-12


def test_duplicate_detection_is_false_positive():
    gts = [np.array([[0, 0, 10, 10]], float)]
    dets = [(np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float), np.array([0.9, 0.8]))]
    assert average_precision(dets, gts) == 1.0         # FP ranked below the only TP
    dets = [(np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float), np.array([0.8, 0.9]))]
    assert average_precision(dets, gts) == 1.0         # order within duplicates irrelevant


def test_ignore_region_neither_tp_nor_fp():
    gts = [np.array([[0, 0, 10, 10], [40, 0, 50, 10]], float)]
    ign = [np.array([False, True])]                    # second person is a spectator
    dets = [(np.array([[40, 0, 50, 10], [0, 0, 10, 10]], float), np.array([0.9, 0.5]))]
    assert average_precision(dets, gts, gt_ignore=ign) == 1.0
    assert average_precision(dets, gts) == 1.0


def test_size_range_uses_height():
    gts = [np.array([[0, 0, 10, 20], [30, 0, 40, 100]], float)]      # heights 20 and 100
    dets = [(np.array([[30, 0, 40, 100]], float), np.array([0.9]))]
    assert average_precision(dets, gts, size_range=(0, 50)) == 0.0   # small GT missed
    assert average_precision(dets, gts, size_range=(50, 1e9)) == 1.0
    assert recall_at(dets, gts) == 0.5


def test_coco_map_monotone_in_threshold():
    rng = np.random.default_rng(0)
    g = rng.uniform(0, 100, (20, 2))
    gts = [np.c_[g, g + 20]]
    jit = rng.normal(0, 2.5, (20, 4))
    dets = [(gts[0] + jit, rng.uniform(0.5, 1, 20))]
    r = coco_map(dets, gts)
    aps = [r["per_threshold"][t] for t in sorted(r["per_threshold"])]
    assert all(a >= b - 1e-12 for a, b in zip(aps, aps[1:]))
    assert r["AP50"] > r["AP75"] >= 0
