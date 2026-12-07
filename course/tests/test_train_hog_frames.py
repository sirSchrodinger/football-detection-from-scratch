"""train_hog.py --frames: method 2 trains on one frozen label-efficiency subset (the file method 4's --frames
reads); only the train part is cut, select and eval stay whole, and without the flag nothing changes."""
import json

import numpy as np
import pytest

from course.tools import train_hog
from course.tools.frame_subsets import build


def make_export(root, n_train=8):
    rng = np.random.default_rng(0)
    (root / "images").mkdir(parents=True)
    items = []
    parts = ["train"] * n_train + ["select"] * 2 + ["eval"] * 2
    for k, part in enumerate(parts):
        np.save(root / "images" / f"f{k}.npy", rng.integers(0, 255, (120, 200, 3), dtype=np.uint8))
        items.append({"file": f"images/f{k}.npy", "id": f"f{k}", "frame_id": f"f{k}", "part": part, "width": 200,
                      "height": 120, "boxes": [[20, 30, 40, 80]], "occ": [0], "ignore": [False]})
    (root / "index.json").write_text(json.dumps({"items": items}))
    return root


def args_for(data, out, *extra):
    return train_hog.build_parser().parse_args(["--data", str(data), "--out", str(out), *extra])


@pytest.fixture
def export(tmp_path):
    root = make_export(tmp_path / "export")
    sub = build(root / "index.json", "train", 485, (25, 50, 100))
    (tmp_path / "subsets.json").write_text(json.dumps(sub))
    return root, tmp_path / "subsets.json", sub


def ids(ds):
    return [it["id"] for it in ds.items]


def test_default_is_every_train_frame(export, tmp_path):
    root, _, _ = export
    a = args_for(root, tmp_path / "run0")
    assert a.frames == "" and a.frames_key == "100"
    run = train_hog.Run(a)
    assert ids(run.dataset("train")) == [f"f{k}" for k in range(8)]
    assert ids(run.dataset("select")) == ["f8", "f9"]


@pytest.mark.parametrize("key", ["25", "50", "100"])
def test_frames_cuts_train_only(export, tmp_path, key):
    root, path, sub = export
    run = train_hog.Run(args_for(root, tmp_path / f"run{key}", "--frames", str(path), "--frames-key", key))
    got = ids(run.dataset("train"))
    assert set(got) == set(sub["subsets"][key]) and len(got) == sub["sizes"][key]
    assert got == [i for i in [f"f{k}" for k in range(8)] if i in set(sub["subsets"][key])]   # index order kept
    assert ids(run.dataset("select")) == ["f8", "f9"] and ids(run.dataset("eval")) == ["f10", "f11"]


def test_negative_control_another_key_is_another_set(export, tmp_path):
    root, path, sub = export
    a = ids(train_hog.Run(args_for(root, tmp_path / "ra", "--frames", str(path), "--frames-key", "25")).dataset("train"))
    b = ids(train_hog.Run(args_for(root, tmp_path / "rb", "--frames", str(path), "--frames-key", "50")).dataset("train"))
    assert set(a) < set(b)                      # nested, and really different
    with pytest.raises(KeyError):
        train_hog.Run(args_for(root, tmp_path / "rc", "--frames", str(path), "--frames-key", "10")).dataset("train")
