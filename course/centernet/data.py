"""Training crops for the CenterNet detector, with scale normalisation (SNIP, Singh & Davis 2018).

The data comes from data_tools/export_centernet_data.py: <root>/index.json and one .npy per image
(H, W, 3 uint8 RGB), read with numpy.load(mmap_mode="r"). An index item holds
    file, id, part, width, height, boxes [[x1, y1, x2, y2]], occ [0|1|2], ignore [bool], pose (optional:
    per box null or [[hx, hy, hv], [fx, fy, fv], [fx, fy, fv]])
where `ignore` marks boxes that are no player target at all (off the pitch line, or cut by a tile
edge in the export).

Each crop is CROP x CROP pixels of the image at a scale s:
  - usually (1 - P_RANDOM) it is anchored on a random trained player, whose height becomes
    uniform in TRAIN_H after scaling, and the player lands at a random place in the crop's middle;
  - otherwise the crop is placed anywhere (backgrounds, spectators, crowds), at the scale of a
    random player of the image (or at a random scale when there is none).
Boxes whose scaled height is outside VALID (the heights the network is trained on; the decoder's
pyramid only keeps those), or less than MIN_INSIDE inside the crop, are ignored, not negatives.
Augmentation: horizontal flip (the pose follows), brightness and contrast x U(1 - JIT, 1 + JIT),
and grey with probability P_GREY (night cameras switch to infrared grey).

Motion channel (Dataset(..., motion=<data_tools/export_motion.py dir>), course/centernet/motion.py): the crop,
scale and flip apply to it too, the brightness, contrast and grey changes do not.

Width weights (Dataset(..., width_weights=<data_tools/box_sources.py side file>), docs/methods/box_width.md): a
weight per box of every item, {"items": {id: [w, ...]}}; make_batch passes the item's to image_targets (rw), whose
batch then carries "w_r". The crops and every draw from rng are unchanged; without the file nothing changes. A
file with an "export_sha256" must match this export's index.json, otherwise it is refused; a file without one is
accepted (the item ids and box counts are still checked) with a warning on stderr.
"""
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from course.centernet.decode import VALID, to_input
from course.centernet.model import R
from course.centernet.targets import batch_targets, image_targets
from course.io.resize import crop_resize

CROP = 256
TRAIN_H = (28.0, 64.0)
MIN_INSIDE = 0.5
P_RANDOM = 0.2
S_RANGE = (0.12, 2.5)
JIT = 0.25
P_GREY = 0.15


def half(img):
    """2 x 2 block mean of a uint8 image (the last odd row/column dropped), uint8."""
    H, W = (img.shape[0] // 2) * 2, (img.shape[1] // 2) * 2
    a = np.asarray(img[:H, :W], np.uint16)
    s = a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]
    return ((s + 2) // 4).astype(np.uint8)


class Dataset:
    """Items of some parts of an export. level(k, f) is image k averaged over f x f blocks (f a power
    of two), cached in memory until CACHE_MB is used, so that a crop is cut from the level at most 2x
    larger than it needs and resampling stays cheap."""
    CACHE_MB = 1500      # the host runs other jobs too (29 Sep: ~7 GB free of 30)

    def __init__(self, root, parts=None, cache_mb=None, motion=None, width_weights=None):
        self.root = Path(root)
        idx = json.loads((self.root / "index.json").read_text())
        self.info = {k: v for k, v in idx.items() if k != "items"}
        self.items = [it for it in idx["items"] if parts is None or it["part"] in parts]
        if not self.items:
            raise ValueError(f"{root}: no items in parts {parts}")
        self.cache_bytes = int((self.CACHE_MB if cache_mb is None else cache_mb) * 2 ** 20)
        self._cache, self._bytes = {}, 0
        # motion: a data_tools/export_motion.py directory, {id: (H, W) uint8 D}; an item without one gets D = 0
        self.motion, self._mfiles = None, {}
        if motion:
            self.motion = Path(motion)
            midx = json.loads((self.motion / "index.json").read_text())
            self._mfiles = {i: v["file"] for i, v in midx["items"].items()}
            self.motion_info = {"root": str(self.motion), "kind": midx.get("kind"),
                                "items": len(self.items),
                                "missing": sum(it["id"] not in self._mfiles for it in self.items)}
        # width weights: {id: (n,) float} for every item with boxes; a box count that differs is refused, and so is
        # a side file whose export_sha256 (data_tools/box_sources.py) is not this export's index.json
        self.width_weights = None
        if width_weights:
            wf = json.loads(Path(width_weights).read_text())
            want = wf.get("export_sha256")
            if want is None:   # nothing ties this file to this export: say so (stderr, so that `-W ignore` keeps it)
                print(f"WARNING: {width_weights} has no export_sha256: it cannot be checked against "
                      f"{self.root / 'index.json'} (only the item ids and box counts are)", file=sys.stderr)
            else:
                got = hashlib.sha256((self.root / "index.json").read_bytes()).hexdigest()
                if got != want:
                    raise ValueError(f"{width_weights}: written for an export with index.json sha256 {want[:16]}..., "
                                     f"{self.root / 'index.json'} has {got[:16]}...")
            ww = wf["items"]
            self.width_weights = {}
            for it in self.items:
                n = len(it["boxes"])
                w = ww.get(it["id"])
                if w is None and n:
                    raise ValueError(f"{width_weights}: no width weights for item {it['id']} ({n} boxes)")
                w = np.asarray(w if w is not None else [], np.float64)
                if len(w) != n:
                    raise ValueError(f"{width_weights}: item {it['id']} has {n} boxes, {len(w)} width weights")
                self.width_weights[it["id"]] = w

    def __len__(self):
        return len(self.items)

    def image(self, k):
        return np.load(self.root / self.items[k]["file"], mmap_mode="r")

    def motion_image(self, k):
        """(H, W) uint8 motion channel of item k (zeros when the export has none for it)."""
        f = self._mfiles.get(self.items[k]["id"])
        if f is None:
            it = self.items[k]
            return np.zeros((it["height"], it["width"]), np.uint8)
        return np.load(self.motion / f, mmap_mode="r")

    def frame(self, k):
        """What the network sees of item k, whole: RGB, or RGB + D (H, W, 4) uint8 with a motion export."""
        if self.motion is None:
            return self.image(k)
        return np.concatenate([np.asarray(self.image(k)), np.asarray(self.motion_image(k))[..., None]], axis=2)

    def level(self, k, f, motion=False):
        if f == 1:
            return self.motion_image(k) if motion else self.image(k)
        key = ("m", k, f) if motion else (k, f)
        img = self._cache.get(key)
        if img is None:
            img = half(self.level(k, f // 2, motion))
            if self._bytes + img.nbytes <= self.cache_bytes:
                self._cache[key] = img
                self._bytes += img.nbytes
        return img

    def arrays(self, k):
        it = self.items[k]
        boxes = np.asarray(it["boxes"], np.float64).reshape(-1, 4)
        n = len(boxes)
        ignore = np.asarray(it.get("ignore") or [False] * n, bool)
        occ = np.asarray(it.get("occ") or [0] * n, int)
        pose = None
        if it.get("pose") and any(p is not None for p in it["pose"]):
            pose = np.zeros((n, 3, 3))
            for b, p in enumerate(it["pose"]):
                if p is not None:
                    pose[b] = np.asarray(p, float).reshape(3, 3)
        return boxes, ignore, occ, pose


MAX_LEVEL = 8


def sample_crop(ds, k_img, rng, size=CROP):
    """(crop (size, size, 3) float32 0-255, boxes, ignore, occ, pose) in crop pixels, for image k_img. With a
    motion export the crop is (size, size, 4): the motion channel cut from the same window and flipped with it,
    without the photometric changes, and with no extra draw from rng (the RGB crops stay those of an RGB run)."""
    boxes, ign, occ, pose = ds.arrays(k_img)
    it = ds.items[k_img]
    H, W = it["height"], it["width"]
    h = boxes[:, 3] - boxes[:, 1]
    cand = np.nonzero(~ign & (occ < 2) & (h > 4))[0]
    if len(cand) and rng.random() >= P_RANDOM:
        k = int(rng.choice(cand))
        s = float(np.clip(rng.uniform(*TRAIN_H) / h[k], *S_RANGE))
        win = size / s
        cx, cy = (boxes[k, 0] + boxes[k, 2]) / 2, (boxes[k, 1] + boxes[k, 3]) / 2
        ox, oy = cx - win * rng.uniform(0.2, 0.8), cy - win * rng.uniform(0.2, 0.8)
    else:
        if len(cand):
            s = float(np.clip(rng.uniform(*TRAIN_H) / h[int(rng.choice(cand))], *S_RANGE))
        else:
            s = float(math.exp(rng.uniform(math.log(0.25), math.log(1.0))))
        win = size / s
        ox = rng.uniform(-0.1 * win, max(-0.1 * win, W - 0.9 * win))
        oy = rng.uniform(-0.1 * win, max(-0.1 * win, H - 0.9 * win))
    f = 1
    while f * 2 <= min(MAX_LEVEL, 1 / s):     # the level at most 2x larger than the crop needs
        f *= 2
    crop, (x0, y0, sx, sy) = crop_resize(ds.level(k_img, f), ox / f, oy / f, win / f, win / f, size, size)
    dm = None
    if getattr(ds, "motion", None) is not None:  # the same window of the motion channel; outside the image D = 0
        dm, _ = crop_resize(ds.level(k_img, f, motion=True), ox / f, oy / f, win / f, win / f, size, size, fill=0.0)
    sx, sy, x0, y0 = sx / f, sy / f, x0 * f, y0 * f     # now: crop = (original - x0) * s
    b = (boxes - [x0, y0, x0, y0]) * [sx, sy, sx, sy]
    bh = b[:, 3] - b[:, 1]
    area = np.maximum((b[:, 2] - b[:, 0]) * bh, 1e-9)
    iw = np.clip(np.minimum(b[:, 2], size) - np.maximum(b[:, 0], 0), 0, None)
    ih = np.clip(np.minimum(b[:, 3], size) - np.maximum(b[:, 1], 0), 0, None)
    inside = iw * ih / area
    ignore = ign | (bh < VALID[0]) | (bh >= VALID[1]) | (inside < MIN_INSIDE)
    p = None
    if pose is not None:
        p = pose.copy()
        p[:, :, 0] = (p[:, :, 0] - x0) * sx
        p[:, :, 1] = (p[:, :, 1] - y0) * sy
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
        b = np.stack([size - b[:, 2], b[:, 1], size - b[:, 0], b[:, 3]], 1)
        if p is not None:
            p[:, :, 0] = size - p[:, :, 0]
        if dm is not None:
            dm = dm[:, ::-1]
    crop = crop * rng.uniform(1 - JIT, 1 + JIT)       # brightness, contrast and grey: RGB only, never D
    m = crop.mean()
    crop = (crop - m) * rng.uniform(1 - JIT, 1 + JIT) + m
    if rng.random() < P_GREY:
        crop = np.repeat(crop.mean(axis=2, keepdims=True), 3, axis=2)
    crop = np.clip(crop, 0, 255).astype(np.float32)
    if dm is not None:
        crop = np.concatenate([crop, np.clip(dm, 0, 255).astype(np.float32)[..., None]], axis=2)
    return crop, b, ignore, occ, p


def make_batch(ds, rng, batch, size=CROP):
    """(x (batch, 3 or 4, size, size) float32, batch targets as NumPy arrays)."""
    xs, per = [], []
    g = size // R
    ww = getattr(ds, "width_weights", None)
    for _ in range(batch):
        k = int(rng.integers(len(ds)))
        crop, b, ign, occ, pose = sample_crop(ds, k, rng, size)
        xs.append(to_input(crop))
        per.append(image_targets(b, ign, occ, pose, g, g) if ww is None else
                   image_targets(b, ign, occ, pose, g, g, rw=ww[ds.items[k]["id"]]))
    return np.stack(xs), batch_targets(per)


# ------------------------------------------------------------------------------ the batch stream
def batch_at(ds, seed, step, batch, size=CROP, tag=None):
    """The batch of training step `step`: make_batch with its own generator, seeded by (seed, step). The stream
    of batches is then the same whichever process makes a batch and however many processes make them.
    tag: a third seed word, for a second stream of the same run (the pseudo-labelled images of self-training,
    course/tools/train_centernet.py --pseudo): seeded by (seed, step, tag), so it never repeats the labelled
    stream's draws; None (the default) is the generator above, bit for bit."""
    return make_batch(ds, np.random.default_rng([seed, step] if tag is None else [seed, step, tag]), batch, size)


def _write_batch(path, x, T):
    """One batch (x, targets T) as a single file of plain NumPy-format records (numpy.lib.format: a header, then the
    raw bytes), one after the other: first the names ("x", "T_<key>", ...), then each array. The same records as
    np.savez writes into its zip, without the zip, its CRC32 and its copies (a 32 x 3 x 256 x 256 batch, 11 Oct:
    write + read ~45 ms with np.savez / np.load, ~24 ms here; the arrays read back are the same bits). No pickles."""
    arrays = {"x": np.asanyarray(x), **{"T_" + k: np.asarray(v) for k, v in T.items()}}
    with open(path, "wb") as f:
        np.lib.format.write_array(f, np.array(list(arrays)), allow_pickle=False)
        for a in arrays.values():
            if not (a.flags.c_contiguous or a.flags.f_contiguous):
                # make_batch's x is a strided stack of transposed crops: ndarray.tofile writes such an array element
                # by element (~106 ms for x, 11 Oct). Its C-ordered copy has the same header and the same bytes.
                a = np.ascontiguousarray(a)
            np.lib.format.write_array(f, a, allow_pickle=False)


def _read_batch(path):
    """(x, T) from a _write_batch file: the arrays as written (dtype, shape, order, bytes); T["n_pos"] stays a 0-d
    array (BatchStream.next makes it an int)."""
    with open(path, "rb") as f:
        names = np.lib.format.read_array(f, allow_pickle=False).tolist()
        arrays = {n: np.lib.format.read_array(f, allow_pickle=False) for n in names}
    x = arrays.pop("x")
    return x, {k[2:]: v for k, v in arrays.items()}


class BatchStream:
    """Batches of steps start, start + 1, ... in order, each batch_at(seed, step).

    workers = 0: made in this process when asked for. workers > 0: made ahead by that many processes forked with
    os.fork (course/ may not import multiprocessing; course/tools/train_hog.py's fork_map does the same). Worker r
    makes the steps start + r, start + r + workers, ... and hands each batch over as a <step>.batch file in `tmp`
    (_write_batch; written under another name, <step>.part.batch, then renamed, so a <step>.batch file that exists
    is complete; until 11 Oct the file was an np.savez .npz with the same arrays); the consumer reads a step's
    file and deletes it. A worker keeps at most `ahead` of its batches waiting, stops when its parent is gone (a
    killed run leaves no worker behind, and the worker removes its waiting files), and never touches the GPU. The
    batches are identical to workers = 0 (tests/test_centernet_stream.py). Each worker keeps its own level cache,
    capped at worker_cache_mb. close() stops the workers and removes the files. tag: batch_at's (None: as before; a
tagged stream's directory name ends in _t<tag>, after the same course_stream_<pid>_ prefix)."""

    def __init__(self, ds, seed, batch, size=CROP, workers=0, start=0, ahead=2, tmp=None, worker_cache_mb=256,
                 poll=0.002, tag=None):
        self.ds, self.seed, self.batch, self.size, self.step = ds, seed, batch, size, start
        self.tag = tag
        self.workers, self.ahead, self.poll, self.pids = workers, ahead, poll, []
        if workers <= 0:
            return
        shm = Path("/dev/shm")
        base = Path(tmp) if tmp else (shm if shm.is_dir() and os.access(shm, os.W_OK) else Path("."))
        self.tmp = base / (f"course_stream_{os.getpid()}_{seed}_{start}" + ("" if tag is None else f"_t{tag}"))
        self.tmp.mkdir(parents=True, exist_ok=True)
        ds.cache_bytes = min(ds.cache_bytes, int(worker_cache_mb * 2 ** 20))
        parent = os.getpid()
        for r in range(workers):
            pid = os.fork()
            if pid == 0:
                code = 0
                try:
                    self._serve(start + r, parent)
                except BaseException:
                    traceback.print_exc()
                    code = 1
                finally:
                    os._exit(code)
            self.pids.append(pid)

    def _path(self, step):
        return self.tmp / f"{step}.batch"

    def _serve(self, s, parent):
        mine = []
        try:
            while os.getppid() == parent:
                if len(mine) >= self.ahead and self._path(mine[0]).exists():
                    time.sleep(self.poll * 5)   # the consumer has not taken this worker's oldest batch yet
                    continue
                mine = [m for m in mine if self._path(m).exists()]
                x, T = batch_at(self.ds, self.seed, s, self.batch, self.size, self.tag)
                part = self.tmp / f"{s}.part.batch"
                _write_batch(part, x, T)
                os.replace(part, self._path(s))
                mine.append(s)
                s += self.workers
        finally:
            for m in mine:  # the parent is gone (or this worker failed): no batch of it stays behind
                if self._path(m).exists():
                    self._path(m).unlink()

    def _check(self):
        for pid in self.pids:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                self.pids.remove(pid)
                self.close()
                raise RuntimeError(f"batch worker {pid} ended (status {status}); see its traceback above")

    def next(self):
        if self.workers <= 0:
            out = batch_at(self.ds, self.seed, self.step, self.batch, self.size, self.tag)
            self.step += 1
            return out
        p = self._path(self.step)
        while not p.exists():
            self._check()
            time.sleep(self.poll)
        x, T = _read_batch(p)
        p.unlink()
        T["n_pos"] = int(T["n_pos"])
        self.step += 1
        return x, T

    def close(self):
        for pid in self.pids:
            try:
                os.kill(pid, 15)        # SIGTERM
                os.waitpid(pid, 0)
            except (ProcessLookupError, ChildProcessError):
                pass
        self.pids = []
        if self.workers > 0 and self.tmp.is_dir():
            for f in self.tmp.glob("*.batch"):     # waiting batches and a half-written .part.batch
                f.unlink()
            self.tmp.rmdir()
        self.workers = 0


def keep_frames(ds, frame_ids):
    """Restrict a Dataset to the items of the given frames (a label-efficiency subset); returns ds."""
    keep = set(frame_ids)
    ds.items = [it for it in ds.items if (it.get("frame_id") or it["id"]) in keep]
    if not ds.items:
        raise ValueError("no item of the given frames in this dataset")
    ds._cache, ds._bytes = {}, 0
    return ds
