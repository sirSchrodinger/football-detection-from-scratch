"""Provenance of a course checkpoint: which data, which starting weights and which code made it
(docs/methods/data_guards.md, section 3). Standard library only.

course/tools/train_centernet.py writes config["provenance"] = run_provenance(...) when a run starts and adds
config["provenance"]["checkpoints"] = {file name: sha256} when it ends, for the .npz files the run itself wrote: a
file already in --out when the run started and not rewritten by it is left out (snapshot), so it cannot borrow the
run's record. A run's --init goes through check_init first, which refuses a checkpoint that is not a course run's:
  - a file that is not an .npz, or lies (after symlinks) inside a git checkout that is not this course
    repository (the product repository, or any other: no course/tools/train_centernet.py at its top);
  - one without a course trainer's config.json next to it ("model" with c / head_c / levels, "args" with
    data / steps);
  - one whose run recorded checkpoint hashes but not this file's, or a different hash (changed after the run);
  - one of a run before 11 Oct (a config.json without "provenance") whose hash is not in LEGACY
    (course/legacy_checkpoints.json: the 54 checkpoints of the 1-3 Oct baselines), unless the caller allows
    unlisted legacy checkpoints (--init-unlisted-legacy), which is then recorded.
The trainer builds the model from the config next to the resolved file, the one check_init read.

Nothing here changes a checkpoint: the .npz files of a run are bit for bit what they were without it.
"""
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINER = "course.tools.train_centernet"
COURSE_MARK = Path("course") / "tools" / "train_centernet.py"
MODEL_KEYS = ("c", "head_c", "levels")
ARGS_KEYS = ("data", "steps")
LEGACY = Path(__file__).resolve().parent / "legacy_checkpoints.json"


class ForeignCheckpoint(ValueError):
    """--init names a checkpoint that is not a course run's."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_dir(repo):
    g = Path(repo) / ".git"
    if g.is_file():                                   # a worktree: "gitdir: <path>"
        line = g.read_text().strip()
        if line.startswith("gitdir:"):
            p = Path(line.split(":", 1)[1].strip())
            return p if p.is_absolute() else (Path(repo) / p).resolve()
    return g if g.is_dir() else None


def git_commit(repo=REPO):
    """{"commit": 40-hex or None, "ref": branch ref or None}, read from .git without running git (course/ may not
    import subprocess). A worktree's refs live in the common directory named by its commondir file."""
    gd = _git_dir(repo)
    if gd is None:
        return {"commit": None, "ref": None}
    head = (gd / "HEAD").read_text().strip()
    if not head.startswith("ref:"):
        return {"commit": head, "ref": None}
    ref = head.split(":", 1)[1].strip()
    common = gd
    if (gd / "commondir").is_file():
        c = Path((gd / "commondir").read_text().strip())
        common = c if c.is_absolute() else (gd / c).resolve()
    for base in (gd, common):
        if (base / ref).is_file():
            return {"commit": (base / ref).read_text().strip(), "ref": ref}
    packed = common / "packed-refs"
    if packed.is_file():
        for line in packed.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return {"commit": parts[0], "ref": ref}
    return {"commit": None, "ref": ref}


def code_sha256(root=REPO / "course"):
    """One hash over the course/ sources (relative path and bytes of every .py, in sorted order): it tells an
    uncommitted edit apart from the commit, which git_commit alone cannot."""
    h = hashlib.sha256()
    root = Path(root)
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(str(p.relative_to(root)).encode() + b"\0")
        h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


def foreign_repo(path):
    """The top of the git checkout holding `path` when that checkout is not a course repository, else None."""
    for d in Path(path).resolve().parents:
        if (d / ".git").exists():
            return None if (d / COURSE_MARK).is_file() else d
    return None


def legacy_hashes(path=None):
    """{sha256: [paths]} of the checkpoints of the 1-3 Oct baselines (LEGACY unless `path`)."""
    return json.loads(Path(path or LEGACY).read_text(encoding="utf-8"))["checkpoints"]


def check_init(path, allow_unlisted_legacy=False):
    """The provenance record of an --init checkpoint, or ForeignCheckpoint (see the module docstring)."""
    p = Path(path)
    if p.suffix != ".npz" or not p.is_file():
        raise ForeignCheckpoint(f"--init {p}: not an .npz file")
    selected = p.name == "best.npz"      # the checkpoint a run chose on a validation part (--select best)
    other = foreign_repo(p)
    if other is not None:
        raise ForeignCheckpoint(f"--init {p}: inside the repository {other}, which is not this course's")
    real = p.resolve()
    cfg_path = real.parent / "config.json"
    if not cfg_path.is_file():
        raise ForeignCheckpoint(f"--init {p}: no config.json next to it, so no course run wrote it")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ForeignCheckpoint(f"--init {p}: config.json is not JSON ({e})") from None
    model, args = cfg.get("model"), cfg.get("args")
    if not (isinstance(model, dict) and all(k in model for k in MODEL_KEYS)
            and isinstance(args, dict) and all(k in args for k in ARGS_KEYS)):
        raise ForeignCheckpoint(f"--init {p}: config.json is not a course trainer's (model {MODEL_KEYS}, "
                                f"args {ARGS_KEYS})")
    sha = sha256_file(real)
    prov = cfg.get("provenance")
    legacy = None
    if prov is not None:
        recorded = (prov.get("checkpoints") or {}).get(real.name)
        if recorded is None:
            raise ForeignCheckpoint(f"--init {p}: its run recorded no hash for {real.name} (unfinished run, or a "
                                    f"file put there before or after it)")
        if recorded != sha:
            raise ForeignCheckpoint(f"--init {p}: sha256 {sha[:16]} is not the {recorded[:16]} its run recorded")
    elif sha in legacy_hashes():
        legacy = "listed"
    elif allow_unlisted_legacy:
        legacy = "unlisted, allowed"
    else:
        raise ForeignCheckpoint(f"--init {p}: a run without provenance (before 11 Oct) and sha256 {sha[:16]} is "
                                f"not a 1-3 Oct baseline checkpoint ({LEGACY.name}); --init-unlisted-legacy to "
                                f"use it anyway")
    if selected and not allow_unlisted_legacy:     # after the provenance checks: their refusals come first
        raise ForeignCheckpoint(f"--init {p}: best.npz is the checkpoint a run chose on a validation part, and a run "
                                f"of the 11 Oct protocol chooses none; start from a last-step file (last.npz, "
                                f"ema_*.npz, last_bn.npz), or --init-unlisted-legacy to use it anyway (recorded)")
    return {"path": str(real), "sha256": sha, "config_sha256": sha256_file(cfg_path),
            "legacy": prov is None, "legacy_kind": legacy, "selected_on_val": selected,
            "commit": prov.get("commit") if prov else None,
            "data_index_sha256": prov.get("data_index_sha256") if prov else None}


def run_provenance(data_root, frames_file="", init=None):
    """What a run records when it starts: trainer, commit, code hash, data index hash, subset file hash, --init."""
    idx = Path(data_root) / "index.json"
    g = git_commit()
    return {"trainer": TRAINER, "commit": g["commit"], "ref": g["ref"], "code_sha256": code_sha256(),
            "data_index": str(idx.resolve()), "data_index_sha256": sha256_file(idx) if idx.is_file() else None,
            "frames_sha256": sha256_file(frames_file) if frames_file else None, "init": init}


def _rewrite(config_path, fn):
    path = Path(config_path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    fn(cfg)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1))
    os.replace(tmp, path)


def stamp(config_path, prov):
    """config["provenance"] = prov (the file rewritten in place, atomically)."""
    _rewrite(config_path, lambda cfg: cfg.__setitem__("provenance", prov))


def snapshot(run_dir):
    """{name: (mtime_ns, size, inode)} of the .npz files in run_dir: what was there before a run wrote anything."""
    return {p.name: _stat(p) for p in Path(run_dir).glob("*.npz")}


def _stat(p):
    st = p.stat()
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def record_checkpoints(config_path, run_dir, before):
    """config["provenance"]["checkpoints"] = {name: sha256} of the .npz files in run_dir that this run wrote: new
    since `before` (snapshot(run_dir) at the start of the run) or rewritten (another mtime, size or inode). A file
    left untouched since the start is not this run's and is not recorded, so check_init refuses it."""
    sums = {p.name: sha256_file(p) for p in sorted(Path(run_dir).glob("*.npz")) if before.get(p.name) != _stat(p)}
    _rewrite(config_path, lambda cfg: cfg.setdefault("provenance", {}).__setitem__("checkpoints", sums))
    return sums
