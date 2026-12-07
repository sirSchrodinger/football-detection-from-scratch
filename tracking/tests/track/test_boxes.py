"""Tests for tracking.track.boxes."""
import numpy as np
import pytest

from tracking.track.boxes import buffered_iou, cxcywh_to_xywh, cxcywh_to_xyxy, iou_xyxy, xywh_to_cxcywh


def test_conversions_roundtrip():
    b = np.array([[10.0, 20.0, 30.0, 60.0], [0.0, 0.0, 1.0, 2.0]])
    c = xywh_to_cxcywh(b)
    assert c[0] == pytest.approx([25.0, 50.0, 30.0, 60.0])
    assert cxcywh_to_xywh(c) == pytest.approx(b)
    assert cxcywh_to_xyxy(c)[0] == pytest.approx([10.0, 20.0, 40.0, 80.0])


def test_iou_hand_values():
    a = np.array([[0.0, 0.0, 10.0, 10.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0], [10.0, 0.0, 20.0, 10.0], [2.0, 2.0, 4.0, 4.0]])
    assert iou_xyxy(a, b)[0] == pytest.approx([1.0, 50 / 150, 0.0, 4 / 100])


def test_buffer_rescues_small_fast_boxes():
    # a 20 px wide box that moved 24 px: no overlap, but overlap once both are buffered
    a = np.array([[100.0, 100.0, 20.0, 50.0]])      # cx cy w h
    b = np.array([[124.0, 100.0, 20.0, 50.0]])
    assert buffered_iou(a, b, 0.0)[0, 0] == 0.0
    # buffer 0.3: both 32 px wide, centres 24 apart -> overlap 8 px of 32 + 32 - 8
    assert buffered_iou(a, b, 0.3)[0, 0] == pytest.approx(8 / 56)
    assert buffered_iou(a, a, 0.3)[0, 0] == pytest.approx(1.0)


def test_degenerate_boxes_have_zero_iou():
    a = np.array([[100.0, 100.0, -5.0, -5.0]])      # a nonsense prediction never matches
    b = np.array([[100.0, 100.0, 20.0, 50.0]])
    assert buffered_iou(a, b)[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert iou_xyxy(np.zeros((0, 4)), b).shape == (0, 1)
