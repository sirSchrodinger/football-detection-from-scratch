"""The batch stream's hand-over file (course/centernet/data._write_batch / _read_batch, 11 Oct): plain NumPy-format
records instead of an np.savez zip. The arrays that come back must be the bits np.savez + np.load gave (dtype,
shape, memory order, bytes), so that a run with the new file sees the batches of a run with the old one.

  - round trip of every kind of array a batch holds (and some it does not), against the old .npz round trip
  - make_batch batches (RGB, and RGB + motion channel, with poses) through both carriers: the same bits
  - BatchStream with 1, 2, 3 workers and start > 0 equals workers = 0, with and without the motion channel
  - a half-written .part.batch is never read; a writer without the rename is (the check can fail)
  - close() and a killed parent leave no batch file; a failing writer stops next() with a RuntimeError
  - negative controls: a writer that turns x into float16 or shifts a target array fails these checks"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from course.centernet import data as D


def rec(a, layout=True):
    """What must survive the hand-over: dtype, shape, memory order and the bytes. layout=False: dtype, shape and
    the C-order bytes only (make_batch's x is a strided stack of transposed crops; any file hands it over
    C-ordered, the old .npz too, so a stream with workers equals workers = 0 in value, not in strides)."""
    a = np.asarray(a)
    if not layout:
        return a.dtype.str, a.shape, a.tobytes(order="C")
    return a.dtype.str, a.shape, a.flags.c_contiguous, a.flags.f_contiguous, a.tobytes(order="A")


def old_write(path, x, T):   # the carrier until 11 Oct (BatchStream._serve), kept here as the reference
    np.savez(path, x=x, **{"T_" + k: np.asarray(v) for k, v in T.items()})


def old_read(path):          # BatchStream.next until 11 Oct, without the int(n_pos)
    with np.load(path) as z:
        x = z["x"]
        T = {k[2:]: z[k] for k in z.files if k.startswith("T_")}
    return x, T


def same_bits(a, b, layout=True):
    # The comparison is done outside the assert: with CI=true pytest writes the full diff of two byte strings of
    # several MB, which takes longer than all the other tests together.
    xa, Ta = a
    xb, Tb = b
    same = rec(xa, layout) == rec(xb, layout)
    assert same, "x"
    assert list(Ta) == list(Tb)
    for k in Ta:
        assert type(Ta[k]) is type(Tb[k]), k
        same = rec(Ta[k], layout) == rec(Tb[k], layout)
        assert same, k


def export(root, n=5, H=120, W=200, motion=False, seed=0):
    """A tiny export with poses on some boxes (so the keypoint targets are not empty), and its motion dir."""
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True)
    items = []
    for k in range(n):
        np.save(root / "images" / f"f{k}.npy", rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
        boxes = [[20 + 10 * k, 30, 40 + 10 * k, 80], [100, 20, 125, 90], [150, 40, 170, 100]]
        pose = [[[30 + 10 * k, 35, 2], [25 + 10 * k, 78, 2], [36 + 10 * k, 78, 1]], None, None]
        items.append({"file": f"images/f{k}.npy", "id": f"f{k}", "part": "train", "width": W, "height": H,
                      "boxes": boxes, "occ": [0, 1, 0], "ignore": [False, False, k == 2], "pose": pose})
    (root / "index.json").write_text(json.dumps({"items": items}))
    if not motion:
        return root, None
    mroot = root.parent / (root.name + "_motion")
    mroot.mkdir()
    for it in items[:-1]:        # the last item has no motion file: D = 0 there
        np.save(mroot / f"{it['id']}.npy", rng.integers(0, 256, (H, W), dtype=np.uint8))
    (mroot / "index.json").write_text(json.dumps({"kind": "test", "items": {it["id"]: {"file": f"{it['id']}.npy"}
                                                                           for it in items[:-1]}}))
    return root, mroot


def dataset(tmp_path, motion):
    root, mroot = export(tmp_path / ("m" if motion else "r"), motion=motion)
    return lambda: D.Dataset(root, ["train"], motion=mroot)


# ------------------------------------------------------------------------------ the file itself
def odd_arrays():
    rng = np.random.default_rng(3)
    f64 = rng.normal(size=(5, 7))
    return {
        "f32": rng.normal(size=(4, 3, 8, 8)).astype(np.float32),
        "f64": f64,
        "i32": rng.integers(-9, 9, (6, 2)).astype(np.int32),
        "i64": rng.integers(-9, 9, (6, 3)),
        "bool": rng.random((4, 5)) < 0.5,
        "n_pos": np.asarray(17),
        "zero_d_float": np.asarray(np.float32(2.5)),
        "empty": np.zeros((0, 3), np.int64),
        "empty_f32": np.zeros((0,), np.float32),
        "fortran": np.asfortranarray(f64),
        "strided": f64[::2, ::3],
        "big_endian": np.arange(6, dtype=">i4"),
    }


@pytest.mark.parametrize("channels", [3, 4])
def test_round_trip_is_the_old_npz_round_trip(tmp_path, channels):
    x = np.random.default_rng(channels).normal(size=(3, channels, 16, 16)).astype(np.float32)
    T = odd_arrays()
    D._write_batch(tmp_path / "a.batch", x, T)
    got = D._read_batch(tmp_path / "a.batch")
    old_write(tmp_path / "a.npz", x, T)
    same_bits(got, old_read(tmp_path / "a.npz"))
    xr, Tr = got
    assert rec(xr) == rec(x)
    for k, v in T.items():      # and the arrays as written (a strided view comes back C-ordered, as with np.savez)
        v = np.ascontiguousarray(v) if not (v.flags.c_contiguous or v.flags.f_contiguous) else v
        assert rec(Tr[k]) == rec(v), k
    assert Tr["fortran"].flags.f_contiguous and not Tr["fortran"].flags.c_contiguous
    assert Tr["n_pos"].shape == () and Tr["n_pos"].dtype == np.int64
    raw = (tmp_path / "a.batch").read_bytes()
    assert raw[:6] == b"\x93NUMPY" and b"PK\x03\x04" not in raw[:4]      # NumPy records, no zip


def test_strided_arrays_give_the_file_plain_write_array_gives(tmp_path):
    """_write_batch copies a strided array to C order before writing (ndarray.tofile is element by element on it):
    the file is byte for byte the one numpy.lib.format.write_array writes from the strided array itself."""
    x = np.random.default_rng(5).normal(size=(4, 16, 16, 3)).astype(np.float32).transpose(0, 3, 1, 2)
    T = odd_arrays()
    assert not (x.flags.c_contiguous or x.flags.f_contiguous)
    D._write_batch(tmp_path / "a.batch", x, T)
    arrays = {"x": x, **{"T_" + k: np.asarray(v) for k, v in T.items()}}
    with open(tmp_path / "b.batch", "wb") as f:
        np.lib.format.write_array(f, np.array(list(arrays)), allow_pickle=False)
        for a in arrays.values():
            np.lib.format.write_array(f, a, allow_pickle=False)
    assert (tmp_path / "a.batch").read_bytes() == (tmp_path / "b.batch").read_bytes()


def test_round_trip_refuses_pickles_and_truncation(tmp_path):
    with pytest.raises(ValueError):
        D._write_batch(tmp_path / "o.batch", np.zeros(2, np.float32), {"obj": np.array([{}, 1], dtype=object)})
    x = np.ones((2, 3, 8, 8), np.float32)
    D._write_batch(tmp_path / "t.batch", x, {"n_pos": 2, "heat": np.ones((2, 1, 4, 4), np.float32)})
    raw = (tmp_path / "t.batch").read_bytes()
    for cut in (len(raw) // 2, len(raw) - 1, 40):
        (tmp_path / "h.batch").write_bytes(raw[:cut])
        with pytest.raises(ValueError):      # a half file fails loudly, never returns short arrays
            D._read_batch(tmp_path / "h.batch")


@pytest.mark.parametrize("motion", [False, True])
def test_make_batch_through_both_carriers_is_the_same(tmp_path, motion):
    ds = dataset(tmp_path, motion)()
    n_kp = 0
    for step in range(6):
        x, T = D.batch_at(ds, 485, step, 4, 64)
        assert x.shape == (4, 4 if motion else 3, 64, 64)
        D._write_batch(tmp_path / f"{step}.batch", x, T)
        old_write(tmp_path / f"{step}.npz", x, T)
        same_bits(D._read_batch(tmp_path / f"{step}.batch"), old_read(tmp_path / f"{step}.npz"))
        n_kp += len(T["kp"])
    assert n_kp > 0     # the keypoint rows were exercised, not only empty arrays


# ------------------------------------------------------------------------------ the stream
@pytest.mark.parametrize("motion", [False, True])
def test_stream_with_workers_is_workers_0(tmp_path, motion):
    make = dataset(tmp_path, motion)
    for start in (0, 5):
        ref = [D.batch_at(make(), 7, s, 3, 64) for s in range(start, start + 8)]
        st0 = D.BatchStream(make(), 7, 3, 64, workers=0, start=start)
        for a in ref:
            same_bits(a, st0.next())          # workers = 0 is batch_at itself, strides and all
        for workers in (1, 2, 3):
            st = D.BatchStream(make(), 7, 3, 64, workers=workers, start=start, ahead=2, tmp=tmp_path / "s")
            got = [st.next() for _ in range(8)]
            st.close()
            for a, b in zip(ref, got):
                assert type(b[1]["n_pos"]) is int
                same_bits(a, b, layout=False)
            assert not (tmp_path / "s").exists() or not any((tmp_path / "s").iterdir())


def corrupt_x(path, x, T):
    ORIG(path, x.astype(np.float16), T)


def corrupt_T(path, x, T):
    ORIG(path, x, dict(T, cells=np.roll(np.asarray(T["cells"]), 1, axis=0)))


ORIG = D._write_batch


@pytest.mark.parametrize("bad", [corrupt_x, corrupt_T])
def test_negative_control_a_corrupt_writer_fails(tmp_path, monkeypatch, bad):
    make = dataset(tmp_path, True)
    ref = [D.batch_at(make(), 7, s, 3, 64) for s in range(4)]
    x, T = ref[0]
    T0 = {k: np.asarray(v) for k, v in T.items()}
    ORIG(tmp_path / "g.batch", x, T)
    same_bits(D._read_batch(tmp_path / "g.batch"), (x, T0), layout=False)     # the honest writer passes
    old_write(tmp_path / "c.npz", x, T)
    bad(tmp_path / "c.batch", x, T)
    with pytest.raises(AssertionError):
        same_bits(D._read_batch(tmp_path / "c.batch"), (x, T0), layout=False)
    with pytest.raises(AssertionError):
        same_bits(D._read_batch(tmp_path / "c.batch"), old_read(tmp_path / "c.npz"))
    monkeypatch.setattr(D, "_write_batch", bad)
    st = D.BatchStream(make(), 7, 3, 64, workers=2, tmp=tmp_path / "s")
    got = [st.next() for _ in range(4)]
    st.close()
    with pytest.raises(AssertionError):
        for a, b in zip(ref, got):
            same_bits(a, b, layout=False)


def test_half_written_file_is_never_read(tmp_path, monkeypatch):
    """The worker writes half of step 0's file under its .part name, waits, then completes it: next() waits for
    the renamed file and returns the right batch. With the same slow writer aimed at the final name (no rename),
    next() does read the half file and fails: the check can tell the two apart."""
    make = dataset(tmp_path, False)
    ref = D.batch_at(make(), 7, 0, 3, 64)
    seen = tmp_path / "seen"

    def slow(path, x, T, final=False):
        ORIG(path, x, T)
        raw = path.read_bytes()
        target = path.with_name(path.name.replace(".part", "")) if final else path
        target.write_bytes(raw[:len(raw) // 2])
        (seen / path.name).write_bytes(b"")
        time.sleep(0.8)
        target.write_bytes(raw)

    seen.mkdir()
    monkeypatch.setattr(D, "_write_batch", slow)
    st = D.BatchStream(make(), 7, 3, 64, workers=1, ahead=1, tmp=tmp_path / "s")
    t0 = time.time()
    got = st.next()
    waited = time.time() - t0
    st.close()
    same_bits(ref, got, layout=False)
    assert (seen / "0.part.batch").exists() and waited >= 0.7

    monkeypatch.setattr(D, "_write_batch", lambda p, x, T: slow(p, x, T, final=True))
    st = D.BatchStream(make(), 7, 3, 64, workers=1, ahead=1, tmp=tmp_path / "s2")
    with pytest.raises(ValueError):
        st.next()
    st.close()


def test_close_and_a_killed_parent_leave_no_batch_file(tmp_path):
    make = dataset(tmp_path, False)
    st = D.BatchStream(make(), 7, 3, 64, workers=3, ahead=2, tmp=tmp_path / "s")
    st.next()
    deadline = time.time() + 20
    while len(list(st.tmp.glob("*.batch"))) < 3 and time.time() < deadline:
        time.sleep(0.01)
    assert len(list(st.tmp.glob("*.batch"))) >= 3      # positive control: the workers' batches are there
    tmp = st.tmp
    st.close()
    assert not tmp.exists()

    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:     # a training run that is killed without close()
        try:
            os.close(r)
            s = D.BatchStream(make(), 7, 3, 64, workers=3, ahead=2, tmp=tmp_path / "k")
            s.next()
            os.write(w, str(s.tmp).encode())
            time.sleep(60)
        finally:
            os._exit(0)
    os.close(w)
    got = os.read(r, 4096).decode()
    os.close(r)
    assert got, "the child run failed before its first batch"
    kdir = Path(got)
    deadline = time.time() + 20
    while len(list(kdir.glob("*.batch"))) < 3 and time.time() < deadline:
        time.sleep(0.01)
    assert len(list(kdir.glob("*.batch"))) >= 3        # positive control: files while the parent lives
    os.kill(pid, 9)     # SIGKILL: no finally, no close()
    os.waitpid(pid, 0)
    deadline = time.time() + 30
    while list(kdir.glob("*")) and time.time() < deadline:
        time.sleep(0.05)
    assert not list(kdir.glob("*")), sorted(p.name for p in kdir.glob("*"))


def test_a_failing_writer_stops_next_with_an_error(tmp_path, monkeypatch):
    def boom(path, x, T):
        raise OSError("disk full (test)")
    monkeypatch.setattr(D, "_write_batch", boom)
    st = D.BatchStream(dataset(tmp_path, False)(), 7, 3, 64, workers=2, tmp=tmp_path / "s")
    t0 = time.time()
    with pytest.raises(RuntimeError, match="batch worker"):
        st.next()
    assert time.time() - t0 < 30
    st.close()
    assert not (tmp_path / "s").exists() or not any((tmp_path / "s").iterdir())
