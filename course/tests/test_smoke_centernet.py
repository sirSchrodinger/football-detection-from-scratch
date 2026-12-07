"""course/tools/smoke_centernet.py: passes on a working backend, and aborts (exit 1, reason given)
when the "device" is a broken stand-in: an assigning scatter, a convolution that drops its bias
gradient, an optimiser step that does nothing. The stand-in is NumPy with one function replaced
while the device side runs, so the checks are exercised without a GPU."""
import json

import numpy as np
import pytest

from course.centernet import loss as CL
from course.nn import layers
from course.optim import AdamW
from course.tools import smoke_centernet as S


@pytest.fixture
def data(tmp_path):
    rng = np.random.default_rng(3)
    (tmp_path / "images").mkdir()
    items = []
    for k in range(3):
        img = rng.integers(60, 140, (180, 320, 3), dtype=np.uint8)
        boxes = [[40, 40, 60, 90], [150, 60, 180, 140], [230, 30, 250, 80]]
        for x1, y1, x2, y2 in boxes:
            img[y1:y2, x1:x2] = rng.integers(170, 255, (y2 - y1, x2 - x1, 3))   # something to fit
        np.save(tmp_path / "images" / f"f{k}.npy", img)
        items.append({"file": f"images/f{k}.npy", "id": f"f{k}", "part": "train", "width": 320, "height": 180,
                      "boxes": boxes, "occ": [0, 0, 0], "ignore": [False] * 3})
    (tmp_path / "index.json").write_text(json.dumps({"source": "test", "items": items}))
    return tmp_path


def patched(obj, name, fn):
    """A hook: obj.name replaced by fn while the smoke test's device side runs."""
    class Hook:
        def __enter__(self):
            self.real = getattr(obj, name)
            setattr(obj, name, fn)

        def __exit__(self, *exc):
            setattr(obj, name, self.real)
            return False
    return Hook


def assign(xp, target, index, values):
    target[index] = values             # the bug: repeated indices keep one value instead of the sum


def run(data, tmp_path, hook=None, timing=False):
    out = tmp_path / "smoke.json"
    argv = ["--data", str(data), "--out", str(out), "--device", "numpy", "--batch", "4", "--crop", "64"]
    code = S.main(argv + ([] if timing else ["--no-timing"]), hook=hook)
    return code, json.loads(out.read_text())


def test_passes_on_a_working_backend(data, tmp_path):
    code, rep = run(data, tmp_path, timing=True)
    assert code == 0 and rep["failed"] is None, rep["failed"]
    assert rep["parity_float64"]["worst_err"] == 0.0 and rep["parity_float32"]["worst_err"] == 0.0
    assert rep["fit"]["ratio"] < S.FALL
    assert rep["timing"]["sec_per_step"] > 0 and len(rep["timing"]["steps"]) == S.N_TIME
    assert rep["batch_images"] == 4 and rep["shared_cell_players"] == 2


def test_assigning_scatter_aborts(data, tmp_path):
    code, rep = run(data, tmp_path, patched(CL, "scatter_add", assign))
    assert code == 1 and rep["failed"].startswith("scatter"), rep["failed"]


def test_assigning_scatter_is_seen_by_the_model_parity_too(data, tmp_path, monkeypatch):
    """With the primitive check passing, the shared-cell image still exposes the scatter in parity."""
    monkeypatch.setattr(S, "scatter_check", lambda device: 0.0)
    code, rep = run(data, tmp_path, patched(CL, "scatter_add", assign))
    assert code == 1 and rep["failed"].startswith("parity float64"), rep["failed"]
    assert rep["parity_float64"]["worst"].startswith(("dout", "grad")), rep["parity_float64"]["worst"]


def test_dropped_bias_gradient_aborts(data, tmp_path):
    real = layers.Conv2d.backward

    def broken(self, dout):
        if self.b is None:
            return real(self, dout)
        keep = self.b.grad.copy()
        dx = real(self, dout)
        self.b.grad[...] = keep                      # the bias gradient never arrives
        return dx

    code, rep = run(data, tmp_path, patched(layers.Conv2d, "backward", broken))
    assert code == 1 and rep["failed"].startswith("parity float64") and ".b" in rep["parity_float64"]["worst"]


def test_optimiser_that_does_nothing_aborts(data, tmp_path):
    code, rep = run(data, tmp_path, patched(AdamW, "step", lambda self: None))
    assert code == 1 and "did not fall" in rep["failed"], rep["failed"]
    assert rep["parity_float64"]["worst_err"] == 0.0     # parity itself was fine


def test_a_crash_gives_its_first_line_as_the_reason(data, tmp_path):
    """29 Sep 22:14: CuPy could not find the CUDA headers inside the scatter; the reason must be the
    exception's own first line, not only "see the log"."""
    def no_headers(*a, **k):
        raise RuntimeError("Failed to find CUDA headers. Please install CUDA toolkit headers\n(more lines)")

    code, rep = run(data, tmp_path, patched(S, "scatter_check", no_headers))
    assert code == 1
    assert rep["failed"] == "RuntimeError: Failed to find CUDA headers. Please install CUDA toolkit headers"
    assert "Traceback" in rep["traceback"]
