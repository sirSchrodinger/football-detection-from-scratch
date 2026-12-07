"""course/engine/plan.py's state buffers (change-based inference keeps references and activations between calls):
a forward that reads and writes a state array traces when the array is declared as state, its record replays from
the state the traced call started from to the same outputs and the same final state, two calls replayed in sequence
carry the state like two real calls, and the same forward without the declaration is refused (the array is no
known buffer). Runs only with CuPy, a GPU and HALISAHA_TEST_CUPY=1."""
import os

import numpy as np
import pytest

from course import backend as B

GPU = os.environ.get("HALISAHA_TEST_CUPY") == "1" and B.cupy_available()
pytestmark = pytest.mark.skipif(not GPU, reason="set HALISAHA_TEST_CUPY=1 on a CUDA machine")


class _Conv:
    def __init__(self, W, b, stride, pad, act, cin):
        self.W64 = np.asarray(W, np.float64)
        self.b64 = None if b is None else np.asarray(b, np.float64)
        self.F, _, self.kh, self.kw = self.W64.shape
        self.cin, self.stride, self.pad, self.act = cin, stride, pad, act


def _toy():
    """acc <- relu(conv3x3(x) + acc) in place (state), y <- conv1x1(acc) (output): every block of a 24 x 32 map."""
    import cupy
    from course.engine import infer as EI
    from course.engine import ragged as R
    rng = np.random.default_rng(0)
    L1 = R.RConv.fp16(_Conv(rng.normal(size=(8, 8, 3, 3)) * 0.2, rng.normal(size=8) * 0.1, 1, 1, 2, 8))
    L2 = R.RConv.fp16(_Conv(rng.normal(size=(8, 8, 1, 1)) * 0.3, None, 1, 0, 0, 8))
    H, W = 24, 32
    slots = np.zeros((1, R.RSLOT_N), np.int32)
    slots[0, [R.RS_H, R.RS_WD, R.RS_HO, R.RS_WO]] = [H, W, H, W]
    blocks = np.array([(by << 10) | bx for by in range(H // 8) for bx in range(W // 8)], np.uint32)
    weights = {"w1": cupy.asarray(L1.wmat.view(np.uint8).ravel()), "b1": cupy.asarray(L1.b),
               "m1": cupy.asarray(L1.m), "w2": cupy.asarray(L2.wmat.view(np.uint8).ravel()),
               "b2": cupy.asarray(L2.b), "m2": cupy.asarray(L2.m), "slots": cupy.asarray(slots),
               "blocks": cupy.asarray(blocks), "count": cupy.asarray(np.array([len(blocks)], np.int32))}

    def run(inputs, acc):
        nxt = EI.empty((2,), np.int32)
        EI.fill_u32(nxt, 0)
        y = EI.empty((H, W, 8), np.float16)
        L1.launch(inputs["x"], acc, acc, weights["w1"], weights["b1"], weights["m1"], weights["slots"],
                  weights["blocks"], weights["count"], nxt[0:1], 8, True, "fp16", 0)
        L2.launch(acc, acc, y, weights["w2"], weights["b2"], weights["m2"], weights["slots"], weights["blocks"],
                  weights["count"], nxt[1:2], 8, False, "fp16", 0)
        return {"y": y}
    return run, list(weights.items()), (H, W)


def test_state_traces_replays_and_carries():
    import cupy
    from course.engine import plan as EP
    run, weights, (H, W) = _toy()
    rng = np.random.default_rng(1)
    xs = [cupy.asarray(rng.normal(size=(H, W, 8)).astype(np.float16)) for _ in range(2)]
    acc = cupy.asarray(rng.normal(size=(H, W, 8)).astype(np.float16))
    acc0 = acc.copy()
    p = EP.trace(lambda i: run(i, acc), {"x": xs[0]}, weights, "toy_state", state=[("acc", acc)])
    assert p.check["replay_bit_exact"] and p.check["state"] == ["acc"]
    assert [e["role"] for e in p.ext] == ["in", "out", "state"]
    # the traced call moved acc on; two real calls from acc0 against two replays carrying the state
    real = acc0.copy()
    y1 = run({"x": xs[0]}, real)["y"].copy()
    y2 = run({"x": xs[1]}, real)["y"].copy()
    r1 = p.replay({"x": xs[0]}, state={"acc": acc0})
    r2 = p.replay({"x": xs[1]}, state={"acc": r1["state:acc"]})
    for a, b in ((y1, r1["y"]), (y2, r2["y"]), (real, r2["state:acc"])):
        assert bool(cupy.array_equal(a.view(np.uint16), b.view(np.uint16)))
    assert not bool(cupy.array_equal(y1.view(np.uint16), y2.view(np.uint16)))
    txt = (EP.write(os.environ.get("TMPDIR", "/tmp") + "/plan_state_test", [p]) / "plan.txt").read_text()
    assert " acc state " in txt


def test_undeclared_state_is_refused():
    import cupy
    from course.engine import plan as EP
    run, weights, (H, W) = _toy()
    rng = np.random.default_rng(2)
    x = cupy.asarray(rng.normal(size=(H, W, 8)).astype(np.float16))
    acc = cupy.asarray(rng.normal(size=(H, W, 8)).astype(np.float16))
    with pytest.raises(EP.Refused):
        EP.trace(lambda i: run(i, acc), {"x": x}, weights, "toy_nostate")
