"""The motion channel of method 4 (course/centernet/motion.py, docs/methods/motion_channel.md).

D itself has no derivative (it is input), so the checks are:
  - D = min(|Y_t - Y_prev|, |Y_t - Y_next|): values by hand, the range, the ghost of the two-frame difference gone
  - the stem with 4 and 5 input channels against central differences (float64, several seeds and shapes), and a
    deliberately broken backward (the D column's gradient dropped) the checker must reject
  - zero start: an in_ch = 4/5 model holds the RGB model's weights bit for bit and computes its function bit for
    bit whatever D holds; with a nonzero D column, or the zero column put in front of RGB, it does not
  - the batches: with a motion export the RGB pixels and targets of every step are the RGB run's bits; the channel
    drop draws from its own stream and never moves the batch stream
  - augmentation: D is cut from the same window and flipped with RGB (D = red channel: equal pixel for pixel),
    no brightness/contrast/grey reaches it, outside the image it is 0
  - train_centernet: 100 steps with D = 0 everywhere, or with every sample's D dropped (--motion-drop 1), keep
    the D column at 0 and, with gradient clipping off, give the RGB run's weights bit for bit (with clipping:
    equal up to the float rounding of the global norm); with a real D they do not
  - course/tools/recipe_check.py: a run is accepted as a recipe's run only when nothing but its name differs
The GPU part (engine convolutions with C_in = 4/5, the float16 zero-start equality) runs only with CuPy, a GPU and
HALISAHA_TEST_CUPY=1, as tests/test_engine.py."""
import json
import os

import numpy as np
import pytest

from course import backend as B
from course import nn
from course.centernet import data as D
from course.centernet import motion as M
from course.centernet.model import CenterNet
from course.gradcheck import all_ok, check_module

GPU = os.environ.get("HALISAHA_TEST_CUPY") == "1" and B.cupy_available()
gpu = pytest.mark.skipif(not GPU, reason="set HALISAHA_TEST_CUPY=1 on a CUDA machine")


@pytest.fixture(autouse=True)
def on_numpy():
    old = B.name()
    B.use("numpy")
    yield
    B.use(old)


def bits(a):
    return np.ascontiguousarray(B.to_numpy(a)).view(np.uint8).tobytes()


def assert_ok(rows):
    assert all_ok(rows), "\n".join(str(r) for r in rows)


# ------------------------------------------------------------------------------ D
def test_grey_is_bt601_over_255():
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]], np.uint8)
    assert np.allclose(M.grey(rgb), [[0.299, 0.587, 0.114, 1.0]], atol=1e-6)


def test_three_frame_difference_by_hand_and_no_ghost():
    """A bright 2x2 block at column 2 at t, at column 0 a second before, at column 4 a second after: D is high
    only where the block is at t. The two-frame difference |Y_t - Y_prev| also lights the place it left."""
    def frame(col):
        f = np.full((4, 8, 3), 50, np.uint8)
        f[1:3, col:col + 2] = 250
        return f
    prev, cur, nxt = frame(0), frame(2), frame(4)
    d = M.frame_diff(cur, prev, nxt)
    assert d.dtype == np.float32 and d.min() >= 0 and d.max() <= 1
    want = np.zeros((4, 8), np.float32)
    want[1:3, 2:4] = 200 / 255
    assert np.allclose(d, want, atol=1e-6)
    two = np.abs(M.grey(cur) - M.grey(prev))
    assert two[1:3, 0:2].min() > 0.7          # the ghost the minimum removes
    assert np.allclose(M.frame_diff(cur, cur, cur), 0)
    with pytest.raises(ValueError):
        M.frame_diff(cur, prev[:, :4], nxt)


def test_uint8_roundtrip():
    d = np.array([0.0, 0.5, 1.0, 0.0019, 0.0021], np.float32)
    assert M.to_uint8(d).tolist() == [0, 128, 255, 0, 1]


# ------------------------------------------------------------------------------ gradients
def widened(in_ch, seed, c_out=6, stride=2):
    conv = nn.Conv2d(3, c_out, 3, stride, 1, bias=False, seed=seed)
    M.widen_conv(conv, in_ch)
    rng = np.random.default_rng(seed + 100)   # a nonzero D column, so its path is exercised in both directions
    conv.W.data[:, 3:] = rng.standard_normal(conv.W.data[:, 3:].shape).astype(conv.W.data.dtype) * 0.3
    return conv


SHAPES = [(4, 0, (2, 4, 8, 8)), (4, 1, (3, 4, 9, 7)), (5, 2, (2, 5, 8, 10)), (5, 3, (1, 5, 12, 12))]


@pytest.mark.parametrize("in_ch,seed,shape", SHAPES)
def test_stem_conv_gradient(in_ch, seed, shape):
    x = B.asarray(np.random.default_rng(seed).standard_normal(shape))
    assert_ok(check_module(widened(in_ch, seed), x))


@pytest.mark.parametrize("in_ch,seed,shape", SHAPES[::2])
def test_stem_block_gradient(in_ch, seed, shape):
    """conv-BN-SiLU x 3, the stem of the method-4 network, with the widened first convolution."""
    m = CenterNet(c=8, head_c=4, seed=seed, in_ch=in_ch)
    m.stem[0].W.data[:, 3:] = np.random.default_rng(seed).standard_normal(m.stem[0].W.data[:, 3:].shape) * 0.3
    x = B.asarray(np.random.default_rng(seed + 7).standard_normal(shape))
    assert_ok(check_module(m.stem, x, n_samples=30))


@pytest.mark.parametrize("in_ch,seed,shape", [(4, 1, (2, 4, 32, 32)), (5, 2, (2, 5, 32, 48))])
def test_whole_network_gradient(in_ch, seed, shape):
    m = CenterNet(c=4, head_c=4, seed=seed, in_ch=in_ch)
    m.stem[0].W.data[:, 3:] = np.random.default_rng(seed).standard_normal(m.stem[0].W.data[:, 3:].shape) * 0.3
    x = B.asarray(np.random.default_rng(seed + 9).standard_normal(shape))
    assert_ok(check_module(m, x, n_samples=30))


class DropsMotionGrad(nn.Conv2d):
    """Broken on purpose: the D column gets no gradient (as if the channel were treated as a constant)."""
    def backward(self, dout):
        dx = super().backward(dout)
        self.W.grad[:, 3:] = 0
        return dx


class MotionGradFromRed(nn.Conv2d):
    """Broken on purpose: the D column's gradient is copied from the red column's (a channel-index slip)."""
    def backward(self, dout):
        dx = super().backward(dout)
        self.W.grad[:, 3] = self.W.grad[:, 0]
        return dx


@pytest.mark.parametrize("cls", [DropsMotionGrad, MotionGradFromRed])
def test_checker_catches_a_broken_motion_column(cls):
    conv = cls(4, 6, 3, 2, 1, bias=False, seed=4)
    x = B.asarray(np.random.default_rng(4).standard_normal((2, 4, 8, 8)))
    assert not all_ok(check_module(conv, x)), f"{cls.__name__}: bug went undetected"


# ------------------------------------------------------------------------------ zero start
def params(m):
    return {k: B.to_numpy(p.data) for k, p in m.named_parameters()}


@pytest.mark.parametrize("seed,levels,skip", [(0, 2, False), (3, 3, True), (485, 2, False)])
@pytest.mark.parametrize("in_ch", [4, 5])
def test_zero_start_is_the_rgb_model_bit_for_bit(seed, levels, skip, in_ch):
    rgb = CenterNet(c=8, head_c=4, levels=levels, skip=skip, seed=seed)
    mot = CenterNet(c=8, head_c=4, levels=levels, skip=skip, seed=seed, in_ch=in_ch)
    a, b = params(rgb), params(mot)
    assert a.keys() == b.keys()
    for k in a:
        if k == "stem.layers.0.W" or k.endswith("stem.0.W"):
            continue
        assert bits(a[k]) == bits(b[k]), k
    W3, W4 = B.to_numpy(rgb.stem[0].W.data), B.to_numpy(mot.stem[0].W.data)
    assert W4.shape == (W3.shape[0], in_ch, 3, 3)
    assert bits(W4[:, :3]) == bits(W3) and not W4[:, 3:].any()
    assert mot.config["in_ch"] == in_ch and "in_ch" not in rgb.config
    x = np.random.default_rng(seed).standard_normal((2, in_ch, 32, 32)).astype(np.float32)
    x[:, 3:] = np.abs(x[:, 3:])                      # some D, nonzero everywhere
    ya, yb = rgb.forward(B.asarray(x[:, :3])), mot.forward(B.asarray(x))
    assert np.array_equal(B.to_numpy(ya), B.to_numpy(yb))
    # the other direction: a nonzero D column, or the zero column in front of RGB, is a different function
    mot.stem[0].W.data[:, 3:] = 0.01
    assert not np.array_equal(B.to_numpy(mot.forward(B.asarray(x))), B.to_numpy(ya))
    wrong = CenterNet(c=8, head_c=4, levels=levels, skip=skip, seed=seed)
    Wr = B.to_numpy(wrong.stem[0].W.data)
    wrong.stem[0].W.data = np.concatenate([np.zeros_like(Wr[:, :in_ch - 3]), Wr], axis=1)
    wrong.stem[0].W.grad = np.zeros_like(wrong.stem[0].W.data)
    assert not np.array_equal(B.to_numpy(wrong.forward(B.asarray(x))), B.to_numpy(ya))


def test_widen_a_loaded_rgb_model_equals_a_new_motion_model(tmp_path):
    rgb = CenterNet(c=8, head_c=4, seed=7)
    rgb.save(tmp_path / "rgb.npz")
    m = CenterNet(c=8, head_c=4, seed=7)
    m.load(tmp_path / "rgb.npz")
    m.widen(4)
    new = CenterNet(c=8, head_c=4, seed=7, in_ch=4)
    a, b = params(m), params(new)
    assert all(bits(a[k]) == bits(b[k]) for k in a) and m.config == new.config and m.in_ch == 4


# ------------------------------------------------------------------------------ batches and augmentation
def export(root, rng, n=3, H=180, W=320, motion=None):
    """A tiny export (index.json + images) and, with motion = "random" / "zero" / "square" / "red", its motion
    dir."""
    (root / "images").mkdir(parents=True)
    items, mitems = [], {}
    for k in range(n):
        img = rng.integers(60, 140, (H, W, 3), dtype=np.uint8)
        boxes = [[40, 40, 60, 90], [150, 60, 180, 140], [230, 30, 250, 80]]
        for x1, y1, x2, y2 in boxes:
            img[y1:y2, x1:x2] = rng.integers(170, 255, (y2 - y1, x2 - x1, 3))
        np.save(root / "images" / f"f{k}.npy", img)
        items.append({"file": f"images/f{k}.npy", "id": f"f{k}", "part": "train" if k < n - 1 else "val",
                      "width": W, "height": H, "boxes": boxes, "occ": [0, 0, 0], "ignore": [False] * 3})
    (root / "index.json").write_text(json.dumps({"source": "test", "items": items}))
    if motion is None:
        return root, None
    mroot = root.parent / (root.name + "_motion")
    mroot.mkdir()
    for it in items:
        if motion == "zero":
            d = np.zeros((H, W), np.uint8)
        elif motion == "random":
            d = rng.integers(0, 256, (H, W), dtype=np.uint8)
        elif motion == "red":   # D = the image's red channel: a crop's D must equal its red channel
            d = np.ascontiguousarray(np.load(root / it["file"])[..., 0])
        else:   # "square": D = 255 exactly where the image's red channel is bright
            d = np.where(np.load(root / it["file"])[..., 0] >= 170, 255, 0).astype(np.uint8)
        np.save(mroot / f"{it['id']}.npy", d)
        mitems[it["id"]] = {"file": f"{it['id']}.npy"}
    (mroot / "index.json").write_text(json.dumps({"kind": "test", "items": mitems}))
    return root, mroot


def test_batches_keep_the_rgb_bits_and_targets(tmp_path):
    root, mroot = export(tmp_path / "d", np.random.default_rng(1), motion="random")
    rgb = D.Dataset(root, ["train"])
    mot = D.Dataset(root, ["train"], motion=mroot)
    for step in range(12):
        xa, Ta = D.batch_at(rgb, 485, step, 4, 64)
        xb, Tb = D.batch_at(mot, 485, step, 4, 64)
        assert xa.shape == (4, 3, 64, 64) and xb.shape == (4, 4, 64, 64)
        assert bits(xa) == bits(np.ascontiguousarray(xb[:, :3]))
        assert Ta.keys() == Tb.keys() and all(bits(np.asarray(Ta[k])) == bits(np.asarray(Tb[k])) for k in Ta)
        assert 0 <= xb[:, 3].min() and xb[:, 3].max() <= 1
        xd, mask = M.drop_channels(xb, 485, step, 0.5)
        assert bits(np.ascontiguousarray(xd[:, :3])) == bits(np.ascontiguousarray(xb[:, :3]))
        assert not xd[mask, 3:].any() and bits(xd[~mask]) == bits(xb[~mask])
        xc, _ = D.batch_at(mot, 485, step, 4, 64)    # the drop drew nothing from the batch stream
        assert bits(xc) == bits(xb)
    m = np.concatenate([M.drop_mask(485, s, 32) for s in range(1000)])
    assert abs(m.mean() - M.DROP_P) < 0.01           # 32000 draws: SD of the mean 0.0017
    m5 = np.concatenate([M.drop_mask(485, s, 32, 0.5) for s in range(1000)])
    assert abs(m5.mean() - 0.5) < 0.01                # p is used, not the default (SD of the mean 0.0028)
    assert not M.drop_mask(485, 0, 32, 0.0).any()
    assert bits(M.drop_mask(485, 3, 32)) == bits(M.drop_mask(485, 3, 32))
    assert bits(M.drop_mask(485, 3, 32)) != bits(M.drop_mask(486, 3, 32))


def test_motion_crop_follows_rgb_geometry_not_photometry(tmp_path):
    root, mroot = export(tmp_path / "d", np.random.default_rng(2), motion="square")
    ds = D.Dataset(root, ["train"], motion=mroot)
    rng = np.random.default_rng(0)
    flips = 0
    for _ in range(40):
        crop, b, ign, occ, p = D.sample_crop(ds, int(rng.integers(len(ds))), rng, 64)
        assert crop.shape == (64, 64, 4)
        d = crop[..., 3]
        assert d.min() >= 0 and d.max() <= 255
        # D is not scaled by brightness/contrast: where it is fully inside a square it stays 255 (up to resampling)
        if (d > 254.0).any():
            assert d.max() <= 255.0 + 1e-3
        # every player box that is fully inside the crop has D in its middle (the same window and flip)
        for (x1, y1, x2, y2), g in zip(b, ign):
            if g or x1 < 0 or y1 < 0 or x2 > 64 or y2 > 64 or (x2 - x1) < 4 or (y2 - y1) < 4:
                continue
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            assert d[cy, cx] > 200, (x1, y1, x2, y2, d[cy, cx])
            flips += 1
    assert flips > 0
    # outside the image: RGB is the fill colour, D is 0
    it = ds.items[0]
    crop, _ = D.crop_resize(ds.level(0, 1, motion=True), -100, -100, 64, 64, 64, 64, fill=0.0)
    assert not crop.any() and it["width"] == 320


def test_motion_crop_is_the_rgb_window_pixel_for_pixel(tmp_path, monkeypatch):
    """With D = the red channel and the photometric changes off (JIT = 0, P_GREY = 0) and one fill for both, every
    crop's D equals its red channel: the same window, level, resampling and flip. A window shifted by a pixel or
    a flip missing breaks it (the 3-pixel-shifted comparison below fails, so the images have the structure)."""
    root, mroot = export(tmp_path / "d", np.random.default_rng(9), motion="red")
    monkeypatch.setattr(D, "JIT", 0.0)
    monkeypatch.setattr(D, "P_GREY", 0.0)
    plain = D.crop_resize
    monkeypatch.setattr(D, "crop_resize", lambda *a, fill=114.0, **k: plain(*a, fill=0.0, **k))
    ds = D.Dataset(root, ["train"], motion=mroot)
    levels, level = set(), ds.level
    ds.level = lambda k, f, motion=False: (levels.add(f), level(k, f, motion))[1]
    rng = np.random.default_rng(0)
    worst, shifted = 0.0, []
    for _ in range(60):
        crop, *_ = D.sample_crop(ds, int(rng.integers(len(ds))), rng, 64)
        worst = max(worst, float(np.abs(crop[..., 3] - crop[..., 0]).max()))
        shifted.append(float(np.abs(crop[:, 3:, 3] - crop[:, :-3, 0]).max()))
    assert worst <= 1e-4, worst
    assert max(levels) >= 2 and min(shifted) > 1.0, (levels, min(shifted))


def test_zero_motion_stays_zero_in_every_crop(tmp_path):
    """D = 0 everywhere: no crop may show motion, also where the window leaves the image (RGB fill 114 there) and
    whatever brightness/contrast the RGB got (a contrast change around the mean would lift zeros)."""
    root, mroot = export(tmp_path / "d", np.random.default_rng(8), motion="zero")
    ds = D.Dataset(root, ["train"], motion=mroot)
    for step in range(30):
        x, _ = D.batch_at(ds, 485, step, 4, 64)
        assert not x[:, 3].any(), step


def test_frame_and_input_have_four_channels(tmp_path):
    from course.centernet.decode import to_input
    root, mroot = export(tmp_path / "d", np.random.default_rng(3), motion="random")
    ds = D.Dataset(root, ["val"], motion=mroot)
    f = ds.frame(0)
    assert f.shape == (180, 320, 4) and f.dtype == np.uint8
    x = to_input(f)
    assert x.shape == (4, 180, 320)
    assert bits(x[:3]) == bits(to_input(np.asarray(ds.image(0))))
    assert np.allclose(x[3], f[..., 3] / 255.0)
    plain = D.Dataset(root, ["val"])
    assert plain.frame(0).shape == (180, 320, 3)


def test_missing_motion_is_zero(tmp_path):
    root, mroot = export(tmp_path / "d", np.random.default_rng(4), motion="random")
    idx = json.loads((mroot / "index.json").read_text())
    del idx["items"]["f0"]
    (mroot / "index.json").write_text(json.dumps(idx))
    ds = D.Dataset(root, ["train"], motion=mroot)
    assert ds.motion_info["missing"] == 1 and not ds.motion_image(0).any()


# ------------------------------------------------------------------------------ train_centernet
def train(data, out, steps, *extra):
    from course.tools import train_centernet as T
    B.use("numpy")
    T.main(["--data", str(data), "--parts", "train", "--val-parts", "", "--out", str(out), "--steps", str(steps),
            "--batch", "2", "--crop", "64", "--c", "8", "--head-c", "4", "--warmup", "5", "--log-every", "50",
            "--xp", "numpy", "--workers", "0", "--select", "none", *extra])
    return out


def npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def max_rel(a, b, k0):
    """Largest relative difference of the RGB model a's tensors from the motion model b's (b's stem without D)."""
    return max(float(np.abs(a[k] - (b[k][:, :3] if k == k0 else b[k])).max() / (np.abs(a[k]).max() + 1e-30))
               for k in a)


def blas_keeps_bits():
    """Does a zero input channel leave the bits of the test network's first convolution (3 -> 4 filters) alone on this
    machine? With OpenBLAS' AVX-512 kernels yes; with its AVX2 kernels the weight gradient groups its sum differently."""
    rng = np.random.default_rng(0)
    rgb, wide = nn.Conv2d(3, 4, 3, 2, 1), nn.Conv2d(4, 4, 3, 2, 1)
    wide.W.data[:] = 0
    wide.W.data[:, :3] = rgb.W.data
    x = rng.random((2, 3, 64, 64), dtype=np.float32)
    y, y4 = rgb.forward(x), wide.forward(np.concatenate([x, np.zeros_like(x[:, :1])], 1))
    d = rng.normal(size=y.shape).astype(np.float32)
    for m in (rgb, wide):
        m.W.grad[:] = 0
        m.backward(d)
    return bits(y) == bits(y4) and bits(rgb.W.grad) == bits(wide.W.grad[:, :3])


def assert_same_run(a, b, k0):
    """b (4 channels, D = 0) is a (RGB): the same bits where the BLAS allows it, else rounding only (measured with the
    AVX2 kernels on 24 Dec: 2.8e-6 after 100 steps). The D column is exactly 0 on every machine."""
    assert not b[k0][:, 3:].any()
    if blas_keeps_bits():
        assert all(bits(a[k]) == bits(b[k]) for k in a if k != k0)
        assert bits(a[k0]) == bits(np.ascontiguousarray(b[k0][:, :3]))
    else:
        assert max_rel(a, b, k0) < 5e-5


@pytest.mark.parametrize("data_seed", [5, 10, 11])
def test_100_steps_with_zero_motion_are_the_rgb_run_bit_for_bit(tmp_path, monkeypatch, data_seed):
    """With D = 0 the D column stays exactly 0. With clipping switched off every other weight is the RGB run's,
    bit for bit (see assert_same_run); with the runs' clipping (10) the global norm's float sum may group the stem's squares
    differently (its tensor now has zeros between the filters' RGB values), so only near equality is asserted
    there (docs/methods/motion_channel.md §3; measured 11 Oct: 0, 1.4e-6, 2.8e-7 on these three exports)."""
    from course.tools import train_centernet as T
    root, zero = export(tmp_path / "d", np.random.default_rng(data_seed), motion="zero")
    _, rand = export(tmp_path / "e", np.random.default_rng(data_seed), motion="random")
    a = npz(train(root, tmp_path / "rgb", 100) / "last.npz")
    b = npz(train(root, tmp_path / "zero", 100, "--motion", str(zero)) / "last.npz")
    c = npz(train(tmp_path / "e", tmp_path / "rand", 100, "--motion", str(rand)) / "last.npz")
    k0 = [k for k in a if a[k].ndim == 4 and a[k].shape[1] == 3 and k.startswith("stem")]
    assert len(k0) == 1
    k0 = k0[0]
    assert not b[k0][:, 3:].any() and max_rel(a, b, k0) < 1e-4
    monkeypatch.setattr(T, "CLIP", 1e30)
    a0 = npz(train(root, tmp_path / "rgb0", 100) / "last.npz")
    b0 = npz(train(root, tmp_path / "zero0", 100, "--motion", str(zero)) / "last.npz")
    assert_same_run(a0, b0, k0)
    # the other direction: with a real D the column learns and the rest of the network moves with it
    assert np.abs(c[k0][:, 3:]).max() > 1e-4
    assert sum(bits(a[k]) != bits(c[k]) for k in a if k != k0) > len(a) // 2
    assert max_rel(a, c, k0) > 1e-3      # so the tolerance above can't hide a real difference
    cfg = json.loads((tmp_path / "zero" / "config.json").read_text())
    assert cfg["model"]["in_ch"] == 4 and cfg["motion"]["drop"] == M.DROP_P
    assert "motion" not in json.loads((tmp_path / "rgb" / "config.json").read_text())


def test_motion_drop_p_reaches_the_training(tmp_path, monkeypatch):
    """--motion-drop 1 zeroes D in every sample: 20 steps (clipping off, see above) are the RGB run's bits and
    the D column stays 0; --motion-drop 0 with the same D lets it learn."""
    from course.tools import train_centernet as T
    monkeypatch.setattr(T, "CLIP", 1e30)
    root, rand = export(tmp_path / "d", np.random.default_rng(10), motion="random")
    a = npz(train(root, tmp_path / "rgb", 20) / "last.npz")
    b = npz(train(root, tmp_path / "all", 20, "--motion", str(rand), "--motion-drop", "1.0") / "last.npz")
    c = npz(train(root, tmp_path / "none", 20, "--motion", str(rand), "--motion-drop", "0.0") / "last.npz")
    k0 = next(k for k in a if a[k].ndim == 4 and a[k].shape[1] == 3 and k.startswith("stem"))
    assert_same_run(a, b, k0)
    assert np.abs(c[k0][:, 3:]).max() > 1e-4
    assert json.loads((tmp_path / "all" / "config.json").read_text())["motion"]["drop"] == 1.0


def test_init_from_rgb_checkpoint_widens(tmp_path):
    root, mroot = export(tmp_path / "d", np.random.default_rng(6), motion="random")
    train(root, tmp_path / "rgb", 3)
    train(root, tmp_path / "ft", 3, "--motion", str(mroot), "--init", str(tmp_path / "rgb" / "last.npz"))
    assert json.loads((tmp_path / "ft" / "config.json").read_text())["model"]["in_ch"] == 4
    with pytest.raises(SystemExit):   # a motion checkpoint without --motion
        train(root, tmp_path / "bad", 3, "--init", str(tmp_path / "ft" / "last.npz"))


def test_recipe_check_accepts_only_the_recipes_run(tmp_path, capsys):
    """course/tools/recipe_check.py: the run's own name (out, progress, prereg, the init directory) may differ;
    every recipe flag, the data, the model and the channel count may not, nor a flag the run's config lacks."""
    from course.tools import recipe_check as RC
    root, mroot = export(tmp_path / "d", np.random.default_rng(11), motion="random")
    train(root, tmp_path / "rgb", 2)
    cfg_path = tmp_path / "rgb" / "config.json"
    cfg = json.loads(cfg_path.read_text())
    base = ["--data", str(root), "--parts", "train", "--val-parts", "", "--steps", "2", "--batch", "2", "--crop",
            "64", "--c", "8", "--head-c", "4", "--warmup", "5", "--log-every", "50", "--xp", "numpy", "--workers",
            "0", "--select", "none", "--out", str(tmp_path / "elsewhere")]
    assert RC.differences(cfg, base) == []
    assert RC.differences(cfg, base + ["--progress", "p.json", "--prereg", "x.md@abc"]) == []
    assert RC.differences(cfg, base[:1] + [str(tmp_path / "d" / ".." / "d")] + base[2:]) == []
    cases = [(["--lr", "1e-3"], "args.lr"), (["--parts", "train,val"], "args.parts"), (["--warmup", "6"], "args.warmup"),
             (["--crop", "128"], "args.crop"), (["--recal-last"], "args.recal_last"), (["--bn-batches", "5"],
             "args.bn_batches"), (["--eval-scales", "1.0"], "args.eval_scales"), (["--seed", "486"], "model.seed"),
             (["--levels", "3"], "model.levels"), (["--head-c", "8"], "model.head_c"),
             (["--motion", str(mroot)], "model.in_ch"), (["--motion", str(mroot)], "motion:"),
             (["--init", "x/ema_0.999.npz"], "args.init"), (["--data", str(tmp_path / "e")], "args.data")]
    for extra, key in cases:
        d = RC.differences(cfg, base + extra)
        assert any(x.startswith(key) for x in d), (extra, d)
    old = json.loads(cfg_path.read_text())
    del old["args"]["bn_batches"]                     # a run made by code without that flag
    assert any(x.startswith("args.bn_batches") for x in RC.differences(old, base))
    assert RC.main([str(cfg_path), "--"] + base) == 0
    assert RC.main([str(cfg_path), "--"] + base + ["--lr", "1e-3"]) == 1 and "args.lr" in capsys.readouterr().out


# ------------------------------------------------------------------------------ GPU
@gpu
@pytest.mark.parametrize("in_ch", [4, 5])
def test_engine_conv_with_4_and_5_channels(in_ch):
    """The implicit-GEMM kernels with K = 9 C_in = 36 / 45 (not a multiple of their tiles) against the reference
    convolution, float32; negative control: the D column's weight gradient taken from the red channel's."""
    import cupy as cp
    from course.engine import conv as EC
    rng = np.random.default_rng(in_ch)
    x = rng.standard_normal((3, in_ch, 37, 29)).astype(np.float32)
    ref = nn.Conv2d(in_ch, 16, 3, 2, 1, bias=False, seed=in_ch)
    y_ref = ref.forward(x)
    dy = rng.standard_normal(y_ref.shape).astype(np.float32)
    ref.backward(dy)
    W = ref.W.data
    B.use("cupy")
    y = EC.forward(cp.asarray(x), cp.asarray(W), 2, 1)
    dw = B.to_numpy(EC.backward_weight(cp.asarray(x), cp.asarray(dy), W.shape, 2, 1))
    rel = lambda a, b: float(np.abs(B.to_numpy(a) - b).max() / np.abs(b).max())
    assert rel(y, y_ref) < 2e-5 and rel(dw, ref.W.grad) < 2e-5
    bad = dw.copy()
    bad[:, 3] = bad[:, 0]
    assert rel(bad, ref.W.grad) > 1e-2


@gpu
def test_fast_engine_zero_start_equals_rgb():
    """float16 activations, the fused engine path the runs use: the in_ch = 4 network at its start gives the RGB
    network's output bit for bit; with a nonzero D column it does not."""
    from course import engine
    B.use("cupy")
    try:
        engine.enable()
        outs = []
        x = np.random.default_rng(0).standard_normal((2, 4, 64, 64)).astype(np.float32)
        x[:, 3] = np.abs(x[:, 3])
        for in_ch, xi in ((3, x[:, :3]), (4, x)):
            m = CenterNet(c=32, head_c=16, seed=485, in_ch=in_ch)
            m.to_backend()
            engine.fuse(m)
            m.half()
            outs.append(B.to_numpy(m.forward(B.asarray(np.ascontiguousarray(xi)))))
        assert np.array_equal(outs[0], outs[1])
        W = m.stem[0].W.data.copy()     # a new array: the engine's float16 weight cache is keyed on it
        W[:, 3] = 0.05
        m.stem[0].W.data = W
        assert not np.array_equal(B.to_numpy(m.forward(B.asarray(x))), outs[0])
    finally:
        engine.enable(False)
