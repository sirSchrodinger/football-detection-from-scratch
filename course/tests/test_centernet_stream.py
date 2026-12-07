"""Method 4's batch stream and label-efficiency subsets: batches made by forked workers are the ones made in
process (per-step generators), the stream does not depend on the number of workers, and the frame subsets are
nested, of the planned sizes, and deterministic."""
import json

import numpy as np
import pytest

from course.centernet.data import BatchStream, Dataset, batch_at, keep_frames
from course.tools.frame_subsets import build, draw


def make_export(tmp_path, n=6):
    rng = np.random.default_rng(0)
    (tmp_path / "images").mkdir()
    items = []
    for k in range(n):
        np.save(tmp_path / "images" / f"f{k}.npy", rng.integers(0, 255, (120, 200, 3), dtype=np.uint8))
        boxes = [[20 + 10 * k, 30, 40 + 10 * k, 80], [100, 20, 125, 90]]
        items.append({"file": f"images/f{k}.npy", "id": f"f{k}", "frame_id": f"f{k}", "part": "train" if k < 5 else "eval",
                      "width": 200, "height": 120, "boxes": boxes, "occ": [0, 0], "ignore": [False, False]})
    (tmp_path / "index.json").write_text(json.dumps({"items": items}))
    return tmp_path


def same(a, b):
    xa, Ta = a
    xb, Tb = b
    assert np.array_equal(xa, xb)
    assert set(Ta) == set(Tb)
    for k in Ta:
        assert np.array_equal(np.asarray(Ta[k]), np.asarray(Tb[k])), k


def test_stream_is_the_same_with_and_without_workers(tmp_path):
    root = make_export(tmp_path)
    ref = [batch_at(Dataset(root, ["train"]), 7, s, 3, 64) for s in range(7)]
    for workers in (0, 2, 3):
        st = BatchStream(Dataset(root, ["train"]), 7, 3, 64, workers=workers, ahead=2, tmp=tmp_path / "stream")
        got = [st.next() for _ in range(7)]
        st.close()
        for a, b in zip(ref, got):
            same(a, b)
        assert not (tmp_path / "stream").exists() or not any((tmp_path / "stream").iterdir())
    other = batch_at(Dataset(root, ["train"]), 8, 0, 3, 64)
    assert not np.array_equal(other[0], ref[0][0])  # negative control: another seed, another batch


def test_stream_reports_a_dead_worker(tmp_path):
    """A worker that fails (here: an image file is missing) must stop the consumer with an error, not hang it."""
    root = make_export(tmp_path)
    for k in range(5):
        (root / "images" / f"f{k}.npy").unlink()
    st = BatchStream(Dataset(root, ["train"]), 7, 3, 64, workers=2, tmp=tmp_path / "stream")
    with pytest.raises(RuntimeError):
        st.next()
    st.close()


def test_keep_frames(tmp_path):
    root = make_export(tmp_path)
    ds = keep_frames(Dataset(root, ["train"]), ["f1", "f3", "f9"])
    assert [it["id"] for it in ds.items] == ["f1", "f3"]
    with pytest.raises(ValueError):
        keep_frames(Dataset(root, ["train"]), ["nope"])


def test_subsets_nested_sized_and_frozen(tmp_path):
    ids = [f"frame{k:03d}" for k in range(111)]
    order, subs = draw(ids, 485, (10, 25, 50, 100))
    assert [len(subs[k]) for k in ("10", "25", "50", "100")] == [12, 28, 56, 111]
    assert set(subs["10"]) <= set(subs["25"]) <= set(subs["50"]) <= set(subs["100"]) == set(ids)
    assert draw(ids, 485, (10, 25, 50, 100)) == (order, subs)
    assert draw(ids, 486, (10,))[1]["10"] != subs["10"]
    root = make_export(tmp_path)
    b = build(root / "index.json", "train", 485, (40, 100))
    assert b["n_frames"] == 5 and b["sizes"] == {"40": 2, "100": 5} and len(b["sha1"]) == 40
