"""course/engine/plan.py: a traced forward replays bit for bit from its record, the files hold what the record
holds, and what has no plan form is refused (each refusal checked on a forward that commits it, and the same
forward without it passes). Runs only with CuPy, a GPU and HALISAHA_TEST_CUPY=1."""
import os

import numpy as np
import pytest

from course import backend as B

GPU = os.environ.get("HALISAHA_TEST_CUPY") == "1" and B.cupy_available()
pytestmark = pytest.mark.skipif(not GPU, reason="set HALISAHA_TEST_CUPY=1 on a CUDA machine")


def _net():
    from course.engine import infer as EI
    rng = np.random.default_rng(0)
    c1 = EI.Conv(rng.normal(size=(64, 3, 7, 7)) * 0.1, rng.normal(size=64), 2, 3, "relu", cin=4, name="c1")
    c2 = EI.Conv(rng.normal(size=(64, 64, 3, 3)) * 0.05, rng.normal(size=64), 1, 1, "relu", name="c2")
    c3 = EI.Conv(rng.normal(size=(128, 64, 1, 1)) * 0.1, None, 2, 0, None, name="c3")
    return [c1, c2, c3]


def _run_with(convs, extra=None):
    from course.engine import infer as EI

    def run(inputs):
        y = convs[0](inputs["x"])
        y = EI.maxpool3s2(y)
        y = convs[1](y, res=y)
        z = convs[2](y)
        if extra is not None:
            z = extra(z)
        return {"z": z}
    return run


def _inputs():
    import cupy
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 40, 56, 4)).astype(np.float16)
    x[..., 3] = 0
    return {"x": cupy.asarray(x)}


def _weights(convs):
    w = []
    for c in convs:
        w += c.weights()
    return w


def test_trace_replays_bit_exact(tmp_path):
    from course.engine import plan as EP
    convs = _net()
    p = EP.trace(_run_with(convs), _inputs(), _weights(convs), "toy")
    assert p.check["replay_bit_exact"] and len(p.launches) == 4
    assert p.arena > 0 and p.audit["captured_kernel_nodes"] == 4
    d = EP.write(tmp_path / "plan", [p])
    txt = (d / "plan.txt").read_text().splitlines()
    assert txt[0] == "hsplan 1" and sum(1 for t in txt if t.startswith("launch ")) == 4
    assert (d / "weights.bin").stat().st_size == p.wbytes
    # replay from the blob written to disk
    import cupy
    blob = cupy.asarray(np.frombuffer((d / "weights.bin").read_bytes(), np.uint8))
    got = p.replay(_inputs(), blob=blob)
    assert EP._same_bits(got["z"], p.outputs["z"])


def test_refuses_a_cupy_operation():
    from course.engine import plan as EP
    convs = _net()
    with pytest.raises(EP.Refused, match="outside infer.empty"):
        EP.trace(_run_with(convs, extra=lambda z: z * 2), _inputs(), _weights(convs), "toy")


def test_refuses_an_in_place_kernel_not_ours():
    """z *= 2 allocates nothing: only the captured graph shows the foreign kernel."""
    from course.engine import plan as EP
    convs = _net()

    def inplace(z):
        z *= 2
        return z
    with pytest.raises(EP.Refused, match="not one of ours|not one of our"):
        EP.trace(_run_with(convs, extra=inplace), _inputs(), _weights(convs), "toy")


def test_refuses_a_python_scalar_argument():
    from course.engine import infer as EI
    from course.engine import plan as EP
    convs = _net()

    def bad(z):
        y = EI.empty((4,), np.uint32)
        EI.kernel("eng::fill_u32")((1, 1, 1), (32, 1, 1), (y, 7, np.int32(4)))
        return z
    with pytest.raises(EP.Refused, match="neither an array nor a NumPy scalar"):
        EP.trace(_run_with(convs, extra=bad), _inputs(), _weights(convs), "toy")


def test_refuses_an_unregistered_weight():
    """A weight the caller did not list is a pointer outside every known buffer."""
    from course.engine import plan as EP
    convs = _net()
    w = _weights(convs)[1:]
    with pytest.raises(EP.Refused, match="outside every"):
        EP.trace(_run_with(convs), _inputs(), w, "toy")
