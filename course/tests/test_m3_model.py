"""Method 3's network (course/proposals/model.py): parameter counts, the hand-wired backward of the two heads vs
central finite differences (float64), and a negative control for the wiring."""
import numpy as np

from course import backend as B
from course.gradcheck import all_ok, check_module
from course.proposals.model import CROP_H, CROP_W, M3Net
from course.tools.bench import m3_classifier


def assert_ok(rows):
    assert all_ok(rows), "\n".join(str(r) for r in rows)


def randn(*shape, seed=0):
    return B.asarray(np.random.default_rng(seed).standard_normal(shape))


def test_parameter_counts_match_the_benchmark():
    m = M3Net()
    assert m.classifier_params() == 23826 == m3_classifier().num_params()
    assert m.num_params() == 23826 + 520 + 4100
    assert M3Net(in_ch=4).num_params() == 23826 + 520 + 4100 + 16 * 9


def test_output_layout_and_sensible_zero():
    m = M3Net(seed=1)
    x = np.random.default_rng(0).standard_normal((64, 3, CROP_H, CROP_W)).astype(np.float32)
    out = B.to_numpy(m.forward(B.asarray(x)))
    assert out.shape == (64, 6)
    assert out[:, 2:].std() < 0.3               # the box head starts near "no correction" (targets have unit sd)


# A 64 x 32 crop passes ~6 x 10^4 ReLU and max-pool decisions, so a +-eps step on a first-layer
# weight crosses one of them now and then; the wiring is checked on 16 x 8 crops (box head Linear(64, 4)),
# every layer on its own in test_gradcheck_layers.py.
SMALL = (16, 8)


def test_gradients_of_both_heads():
    assert_ok(check_module(M3Net(seed=2, crop=SMALL), randn(3, 3, *SMALL), n_samples=20))
    assert_ok(check_module(M3Net(in_ch=4, seed=3, crop=SMALL), randn(2, 4, *SMALL, seed=1), n_samples=20))


class BoxHeadNotBackpropagated(M3Net):
    """Broken on purpose: the box head's gradient never reaches the shared trunk."""

    def backward(self, dout):
        df = self.gap.backward(self.cls.backward(dout[:, :2]))
        self.box_conv.backward(self.flat.backward(self.box.backward(dout[:, 2:])))
        return self.trunk.backward(df)


def test_wiring_negative_control():
    assert not all_ok(check_module(BoxHeadNotBackpropagated(seed=2, crop=SMALL), randn(3, 3, *SMALL), n_samples=20))
