"""course/provenance.py and its hook in course/tools/train_centernet.py: a run records its data, code and --init,
its own checkpoint is accepted as --init, and a checkpoint of the product, of a foreign repository, without a
course config, changed after its run, put into a run directory before the run, or of an unlisted run before
11 Oct is refused (negative controls)."""
import json
import re

import numpy as np
import pytest

from course import provenance as P
from course.tools import train_centernet as T


@pytest.fixture
def data(tmp_path):
    rng = np.random.default_rng(5)
    d = tmp_path / "data"
    (d / "images").mkdir(parents=True)
    items = []
    for k in range(2):
        img = rng.integers(60, 140, (96, 128, 3), dtype=np.uint8)
        boxes = [[20, 20, 32, 50], [70, 30, 84, 70]]
        for x1, y1, x2, y2 in boxes:
            img[y1:y2, x1:x2] = 220
        np.save(d / "images" / f"f{k}.npy", img)
        items.append({"file": f"images/f{k}.npy", "id": f"f{k}", "part": "train", "width": 128, "height": 96,
                      "boxes": boxes, "occ": [0, 0], "ignore": [False, False]})
    (d / "index.json").write_text(json.dumps({"source": "test", "items": items}))
    return d


def copy(src, dst):
    dst.write_bytes(src.read_bytes())


def train(data, out, *extra):
    T.main(["--data", str(data), "--out", str(out), "--steps", "2", "--batch", "2", "--crop", "64", "--c", "8",
            "--head-c", "4", "--warmup", "1", "--log-every", "1", "--xp", "numpy", *extra])
    return json.loads((out / "config.json").read_text())


def test_git_commit_of_this_checkout():
    g = P.git_commit()
    assert g["commit"] is not None and re.fullmatch(r"[0-9a-f]{40}", g["commit"])


def test_code_hash_sees_an_edit(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    h1 = P.code_sha256(tmp_path)
    (tmp_path / "a.py").write_text("x = 2\n")
    assert P.code_sha256(tmp_path) != h1


def test_a_run_records_its_provenance_and_its_checkpoints(data, tmp_path):
    cfg = train(data, tmp_path / "run1")
    prov = cfg["provenance"]
    assert prov["trainer"] == "course.tools.train_centernet"
    assert prov["data_index_sha256"] == P.sha256_file(data / "index.json")
    assert prov["commit"] == P.git_commit()["commit"] and prov["init"] is None
    assert set(prov["checkpoints"]) == {"best.npz", "last.npz"}
    for name, h in prov["checkpoints"].items():
        assert h == P.sha256_file(tmp_path / "run1" / name)


def test_own_checkpoint_is_accepted_and_chained(data, tmp_path):
    train(data, tmp_path / "run1")
    cfg = train(data, tmp_path / "run2", "--init", str(tmp_path / "run1" / "last.npz"))
    init = cfg["provenance"]["init"]
    assert init["sha256"] == P.sha256_file(tmp_path / "run1" / "last.npz")
    assert init["legacy"] is False and init["commit"] == P.git_commit()["commit"]
    assert init["data_index_sha256"] == P.sha256_file(data / "index.json")


def legacy_run(data, tmp_path):
    """A run directory as a run before 11 Oct left it: a course config without "provenance"."""
    train(data, tmp_path / "run1")
    old = tmp_path / "old"
    old.mkdir()
    copy(tmp_path / "run1" / "last.npz", old / "last.npz")
    cfg = json.loads((tmp_path / "run1" / "config.json").read_text())
    del cfg["provenance"]
    (old / "config.json").write_text(json.dumps(cfg))
    return old / "last.npz"


def test_legacy_run_is_accepted_only_when_listed(data, tmp_path, monkeypatch):
    ck = legacy_run(data, tmp_path)
    with pytest.raises(P.ForeignCheckpoint, match="not a 1-3 Oct baseline"):
        P.check_init(ck)                                    # negative control: an unlisted old run
    with pytest.raises(SystemExit, match="not a 1-3 Oct baseline"):
        train(data, tmp_path / "run2", "--init", str(ck))
    rec = P.check_init(ck, allow_unlisted_legacy=True)
    assert rec["legacy"] is True and rec["legacy_kind"] == "unlisted, allowed"
    cfg = train(data, tmp_path / "run3", "--init", str(ck), "--init-unlisted-legacy")
    assert cfg["provenance"]["init"]["legacy_kind"] == "unlisted, allowed"
    listed = tmp_path / "legacy.json"
    listed.write_text(json.dumps({"checkpoints": {P.sha256_file(ck): ["m4_fast/s485/ft/last.npz"]}}))
    monkeypatch.setattr(P, "LEGACY", listed)
    rec = P.check_init(ck)
    assert rec["legacy"] is True and rec["legacy_kind"] == "listed"




def test_a_file_put_into_the_run_directory_before_the_run_is_refused(data, tmp_path):
    """A reused --out: a foreign .npz there before the run, and an old best.npz the run (no validation, so it never
    saves best.npz) leaves untouched, are not recorded as the run's; the run's own last.npz is."""
    out = tmp_path / "run1"
    out.mkdir()
    np.savez(out / "foreign.npz", w=np.zeros(3))
    np.savez(out / "best.npz", w=np.ones(3))
    cfg = train(data, out)
    assert set(cfg["provenance"]["checkpoints"]) == {"last.npz"}
    for name in ("foreign.npz", "best.npz"):
        with pytest.raises(P.ForeignCheckpoint, match="recorded no hash"):
            P.check_init(out / name)
    assert P.check_init(out / "last.npz")["sha256"] == P.sha256_file(out / "last.npz")


def test_an_old_checkpoint_rewritten_by_the_run_is_recorded(data, tmp_path):
    """The same name rewritten by the run (last.npz of a reused directory) is the run's: recorded with its new hash."""
    out = tmp_path / "run1"
    out.mkdir()
    np.savez(out / "last.npz", w=np.zeros(3))
    old = P.sha256_file(out / "last.npz")
    cfg = train(data, out)
    assert cfg["provenance"]["checkpoints"]["last.npz"] == P.sha256_file(out / "last.npz") != old


def test_init_through_a_symlink_builds_from_the_verified_config(data, tmp_path):
    """--init through a link whose own directory holds another config.json: the model is built from the config
    next to the resolved file, the one check_init verified (c = 8), not the one beside the link (c = 4)."""
    train(data, tmp_path / "run1")
    d = tmp_path / "linkdir"
    d.mkdir()
    (d / "last.npz").symlink_to(tmp_path / "run1" / "last.npz")
    cfg = json.loads((tmp_path / "run1" / "config.json").read_text())
    cfg["model"]["c"] = 4
    (d / "config.json").write_text(json.dumps(cfg))
    rec = P.check_init(d / "last.npz")
    assert rec["path"] == str((tmp_path / "run1" / "last.npz").resolve())
    out = train(data, tmp_path / "run2", "--init", str(d / "last.npz"))
    assert out["model"]["c"] == 8


def test_changed_checkpoint_is_refused(data, tmp_path):
    train(data, tmp_path / "run1")
    ck = tmp_path / "run1" / "last.npz"
    with np.load(ck) as f:
        sd = {k: f[k].copy() for k in f.files}
    k0 = sorted(sd)[0]
    sd[k0] = sd[k0] + 1e-3                      # the same model shape, other weights
    np.savez(ck, **sd)
    with pytest.raises(P.ForeignCheckpoint, match="is not the"):
        P.check_init(ck)
    with pytest.raises(SystemExit, match="is not the"):
        train(data, tmp_path / "run2", "--init", str(ck))


def test_unrecorded_file_of_a_new_run_is_refused(data, tmp_path):
    train(data, tmp_path / "run1")
    copy(tmp_path / "run1" / "last.npz", tmp_path / "run1" / "other.npz")
    with pytest.raises(P.ForeignCheckpoint, match="recorded no hash"):
        P.check_init(tmp_path / "run1" / "other.npz")


def test_product_checkpoint_is_refused(data, tmp_path):
    """A checkpoint inside another git checkout (the product repository) is refused even with a course-looking
    config.json next to it; inside a course checkout the same files are accepted."""
    train(data, tmp_path / "run1")
    for repo, ok in (("product", False), ("course_clone", True)):
        r = tmp_path / repo
        (r / ".git").mkdir(parents=True)
        if ok:
            (r / "course" / "tools").mkdir(parents=True)
            (r / "course" / "tools" / "train_centernet.py").write_text("")
        run = r / "models" / "m"
        run.mkdir(parents=True)
        for f in ("last.npz", "config.json"):
            copy(tmp_path / "run1" / f, run / f)
        if ok:
            assert P.check_init(run / "last.npz")["sha256"] == P.sha256_file(run / "last.npz")
        else:
            with pytest.raises(P.ForeignCheckpoint, match="not this course"):
                P.check_init(run / "last.npz")
            with pytest.raises(SystemExit, match="not this course"):
                train(data, tmp_path / "run_p", "--init", str(run / "last.npz"))


def test_symlink_into_the_product_is_refused(data, tmp_path):
    train(data, tmp_path / "run1")
    r = tmp_path / "product"
    (r / ".git").mkdir(parents=True)
    (r / "w").mkdir()
    for f in ("last.npz", "config.json"):
        copy(tmp_path / "run1" / f, r / "w" / f)
    link = tmp_path / "looks_local"
    link.mkdir()
    (link / "last.npz").symlink_to(r / "w" / "last.npz")
    with pytest.raises(P.ForeignCheckpoint, match="not this course"):
        P.check_init(link / "last.npz")


@pytest.mark.parametrize("cfg", [None, {"weights": "x"}, {"model": {"c": 8}, "args": {"data": "d", "steps": 1}},
                                 {"model": {"c": 8, "head_c": 4, "levels": 2}, "args": {"lr": 1}}])
def test_without_a_course_config_is_refused(data, tmp_path, cfg):
    train(data, tmp_path / "run1")
    d = tmp_path / "bare"
    d.mkdir()
    copy(tmp_path / "run1" / "last.npz", d / "w.npz")
    if cfg is not None:
        (d / "config.json").write_text(json.dumps(cfg))
    why = "no config.json" if cfg is None else "not a course trainer's"     # refused for this reason, not a later one
    with pytest.raises(P.ForeignCheckpoint, match=why):
        P.check_init(d / "w.npz", allow_unlisted_legacy=True)


def test_not_an_npz_is_refused(tmp_path):
    (tmp_path / "w.pth").write_bytes(b"x")
    with pytest.raises(P.ForeignCheckpoint, match="not an .npz"):
        P.check_init(tmp_path / "w.pth")
    with pytest.raises(P.ForeignCheckpoint, match="not an .npz"):
        P.check_init(tmp_path / "missing.npz")


def test_best_npz_is_refused_as_init_unless_flagged(data, tmp_path):
    """best.npz was chosen on a validation part; a chain run -> best.npz -> run would carry that choice into a run
    that is meant to choose nothing (E1b review). last.npz of the same run is accepted (negative control)."""
    train(data, tmp_path / "run1")
    assert (tmp_path / "run1" / "best.npz").is_file()
    with pytest.raises(SystemExit) as e:
        train(data, tmp_path / "run2", "--init", str(tmp_path / "run1" / "best.npz"))
    assert "best.npz" in str(e.value) and "validation" in str(e.value)
    ok = train(data, tmp_path / "run3", "--init", str(tmp_path / "run1" / "last.npz"))
    assert ok["provenance"]["init"]["selected_on_val"] is False
    flagged = train(data, tmp_path / "run4", "--init", str(tmp_path / "run1" / "best.npz"), "--init-unlisted-legacy")
    assert flagged["provenance"]["init"]["selected_on_val"] is True
