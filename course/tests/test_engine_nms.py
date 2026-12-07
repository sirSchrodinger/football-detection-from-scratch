"""course/engine/nms.py (kernels/nms.cu): the GPU greedy NMS keeps exactly the boxes of the NumPy float32 rule
(nms_reference, the product decoder's arithmetic) on random boxes with ties; the kernel fed boxes in their input order
instead of by score (a broken variant) must disagree.
Runs only with CuPy, a GPU and HALISAHA_TEST_CUPY=1."""
import os

import numpy as np
import pytest

from course import backend as B

GPU = os.environ.get("HALISAHA_TEST_CUPY") == "1" and B.cupy_available()
pytestmark = pytest.mark.skipif(not GPU, reason="set HALISAHA_TEST_CUPY=1 on a CUDA machine")


def random_boxes(rng, n):
    c = rng.uniform(0, 300, (n, 2)).astype(np.float32)
    wh = rng.uniform(5, 60, (n, 2)).astype(np.float32)
    boxes = np.concatenate([c - wh / 2, c + wh / 2], 1).astype(np.float32)
    scores = rng.random(n).astype(np.float32)
    scores[: n // 4] = scores[0]  # ties: both keep them in input order
    return boxes, scores


def test_nms_kernel_matches_numpy_and_course():
    from course.engine.nms import nms, nms_reference
    rng = np.random.default_rng(0)
    for trial in range(30):
        boxes, scores = random_boxes(rng, int(rng.integers(1, 1000)))
        for thr in (0.3, 0.5, 0.7):
            ref = nms_reference(boxes, scores, thr)
            got = nms(boxes, scores, thr)
            assert np.array_equal(got, ref), (trial, thr)
    assert len(nms(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), 0.5)) == 0


def test_nms_negative_control():
    """The kernel run on the boxes in input order (the sort left out) keeps a different set."""
    import cupy
    from course.engine import cuda as EC
    from course.engine.nms import nms_reference
    boxes, scores = random_boxes(np.random.default_rng(1), 300)
    keep = cupy.empty(300, dtype=cupy.uint8)
    EC.kernel("nms.cu", "eng::nms_sorted")((1,), (256,), (cupy.asarray(boxes), np.int32(300), np.float32(0.5), keep))
    unsorted = np.flatnonzero(B.to_numpy(keep))
    assert not np.array_equal(np.sort(unsorted), np.sort(nms_reference(boxes, scores, 0.5)))
