"""Method-3 training batches (course/tools/train_m3.py): the 1 : 3 sampling with its caps, near-miss and mined
backgrounds, the flip's box mirroring, on the synthetic frames of test_m3_eval_e2e."""
import numpy as np
import pytest

from course.proposals.labels import rcnn_targets
from course.tests.test_m3_eval_e2e import make_dataset
from course.tools import train_m3 as T


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    data, props = make_dataset(tmp_path_factory.mktemp("m3train"))
    return T.Frames(data, props), T.Frames(data, props, neg_iou=0.5)


def test_mirror_flips_the_sign_of_t_x_only():
    P = np.array([[10.0, 20.0, 30.0, 70.0], [0.0, 0.0, 8.0, 20.0]])
    G = np.array([[13.0, 18.0, 31.0, 72.0], [1.0, 2.0, 10.0, 19.0]])
    a, b = rcnn_targets(P, G), rcnn_targets(P, T.mirror(P, G))
    np.testing.assert_allclose(b[:, 0], -a[:, 0], atol=1e-12)
    np.testing.assert_allclose(b[:, 1:], a[:, 1:], atol=1e-12)


def test_batches_are_one_quarter_players(frames):
    fr = frames[0]
    rng = np.random.default_rng(0)
    pos = []
    for _ in range(10):
        x, y, t, P, G = T.make_batch(fr, rng, 64, 4, False)
        assert x.shape[1:] == (3, 64, 32) and len(x) == len(y) == len(P)
        pos.append((y == 1).mean())
        assert (np.abs(t[y == 0]) == 0).all()
    assert 0.18 <= np.mean(pos) <= 0.3


def test_player_draws_are_capped(frames):
    fr = frames[0]
    k = next(k for k in range(len(fr.items)) if fr.pos_by_gt[k])
    pos, neg = T.draw_frame(fr, k, 40, 10, np.random.default_rng(1), cap=2)
    match = fr.match[k][pos]
    assert np.bincount(match).max() <= 2 and len(neg) == 10


def test_near_misses_and_mined_backgrounds(frames):
    fr = frames[1]                                          # no grey zone: IoU [0.3, 0.5) are backgrounds too
    k = next(k for k in range(len(fr.items)) if len(fr.near[k]))
    _, neg = T.draw_frame(fr, k, 0, 40, np.random.default_rng(2), near=0.5)
    assert np.isin(neg[:20], fr.near[k]).all() and (fr.label[k][neg] == 0).all()
    assert (fr.label[k][frames[0].neg[k]] == 0).all()          # every grey-zone-rule background stays one
    fr.hard = [np.array([int(fr.neg[j][0])]) for j in range(len(fr.items))]
    _, neg = T.draw_frame(fr, k, 0, 40, np.random.default_rng(3))
    assert (neg[:20] == fr.hard[k][0]).all()
    fr.hard = None
