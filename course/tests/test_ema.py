"""course/ema.py and its use in course/tools/train_centernet.py (docs/methods/ema_last_step.md).

Nothing here has a derivative, so there is no gradient check; each property is checked exactly where it can be
(bits), and every check has a negative control: a deliberately broken variant the same check must reject.
  - beta = 0 gives e = w, beta = 1 leaves e; a constant w is approached as beta^n
  - 10 optimiser steps against a NumPy float32 reference of the update, bit for bit (decay schedule included)
  - batch-norm re-estimation = the plain mean of the batches' statistics; run twice, the same bits
  - Averaged: EMA weights inside, the trained weights and statistics back bit for bit outside
  - train_centernet: with or without EMAs and selection, the trained weights (last.npz) are the same bits
The GPU part (FlatAdamW's float32 master buffer under float16 activations) runs only with CuPy, a GPU and
HALISAHA_TEST_CUPY=1, as tests/test_engine.py."""
import json
import os

import numpy as np
import pytest

from course import backend as B
from course import ema as E
from course import nn
from course.optim import AdamW

GPU = os.environ.get("HALISAHA_TEST_CUPY") == "1" and B.cupy_available()
gpu = pytest.mark.skipif(not GPU, reason="set HALISAHA_TEST_CUPY=1 on a CUDA machine")


def bits(a):
    a = np.ascontiguousarray(B.to_numpy(a))
    return a.view(np.uint8).tobytes()


# ------------------------------------------------------------------------------ the update
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_beta_zero_is_w_and_beta_one_keeps_e(dtype):
    rng = np.random.default_rng(0)
    w = rng.standard_normal(257).astype(dtype)
    e = rng.standard_normal(257).astype(dtype)
    assert bits(E.axpby(e.copy(), w, 0.0)) == bits(w)
    assert bits(E.axpby(e.copy(), w, 1.0)) == bits(e)


def test_axpby_refuses_another_dtype():
    with pytest.raises(ValueError):
        E.axpby(np.zeros(3, np.float32), np.zeros(3, np.float16), 0.5)


@pytest.mark.parametrize("beta,warm", [(0.9, False), (0.99, False), (0.9998, True)])
def test_constant_weights_are_approached_geometrically(beta, warm):
    w = np.zeros(64, np.float32)
    ema = E.EMA(lambda: [w], beta, warmup=warm)        # starts at w = 0
    w[...] = np.linspace(-2, 3, 64, dtype=np.float32)  # then the weights stay at w
    left = 1.0
    for n in range(300):
        left *= E.ema_beta(beta, n, warm)
        ema.update()
    err = np.abs(ema.shadow[0].astype(np.float64) - w)
    # e_n - w = (prod beta_k) (e_0 - w) in exact arithmetic. In float32 the gap stops shrinking once (1 - beta) |d|
    # is below the rounding of one update: it can stall at ~ulp(w) / (1 - beta) (docs/methods/ema_last_step.md)
    floor = 2 * np.spacing(np.abs(w)).astype(np.float64) / (1 - beta)
    assert np.all(err <= left * np.abs(w) * (1 + 1e-3) + floor)
    if not warm:
        assert left == pytest.approx(beta ** 300)


def test_decay_schedules():
    assert [E.ema_beta(0.999, n) for n in (0, 10, 10 ** 6)] == [0.999] * 3
    assert E.ema_beta(0.9998, 0, True) == pytest.approx(0.1)
    assert E.ema_beta(0.9998, 90, True) == pytest.approx(91 / 100)
    assert E.ema_beta(0.9998, 10 ** 6, True) == 0.9998
    assert E.parse_specs("0.999, 0.9998w") == [(0.999, False), (0.9998, True)]
    assert E.parse_specs("") == []
    with pytest.raises(ValueError):
        E.parse_specs("1.5")
    assert E.EMA(lambda: [np.zeros(1)], 0.999).tag == "ema_0.999"
    assert E.EMA(lambda: [np.zeros(1)], 0.9998, warmup=True).tag == "ema_0.9998w"


# ------------------------------------------------------------------------------ 10 steps against NumPy float32
def reference_ema(ws, beta, warm):
    """The update written out in NumPy float32, from the list of host copies w_0 (start), w_1, ..., w_10."""
    e = ws[0].astype(np.float32).copy()
    for n, w in enumerate(ws[1:]):
        b = E.ema_beta(beta, n, warm)
        e = e * np.float32(b)
        e = e + w * np.float32(1.0 - b)
    return e


def tiny_net(seed=0, dtype=np.float32):
    return nn.Sequential(nn.Conv2d(3, 4, 3, 1, 1, seed=seed, dtype=dtype), nn.BatchNorm2d(4, dtype=dtype),
                         nn.SiLU(), nn.Conv2d(4, 2, 1, seed=seed + 1, dtype=dtype))


def ten_steps(update=None, beta=0.999, warm=False, steps=10):
    """(EMA shadows, NumPy float32 reference) after `steps` AdamW steps with random gradients on NumPy."""
    model = tiny_net()
    params = model.parameters()
    opt = AdamW(params, lr=0.05, weight_decay=1e-2)
    ema = E.EMA(E.sources_of(opt, params), beta, warmup=warm)
    if update is not None:
        ema.update = update.__get__(ema)
    hist = [[p.data.copy() for p in params]]
    rng = np.random.default_rng(7)
    for _ in range(steps):
        for p in params:
            p.grad[...] = rng.standard_normal(p.grad.shape).astype(p.grad.dtype)
        opt.step()
        ema.update()
        hist.append([p.data.copy() for p in params])
    refs = [reference_ema([h[i] for h in hist], beta, warm) for i in range(len(params))]
    return ema.shadow, refs


def matches(shadow, refs):
    return all(bits(s) == bits(r) for s, r in zip(shadow, refs))


@pytest.mark.parametrize("beta,warm", [(0.999, False), (0.9998, True), (0.5, False)])
def test_ten_steps_bit_exact_against_numpy_float32(beta, warm):
    shadow, refs = ten_steps(beta=beta, warm=warm)
    assert matches(shadow, refs)
    # the comparison is not vacuous: one unit in the last place anywhere is seen
    assert not matches(shadow, [np.nextafter(r, np.float32(np.inf)) for r in refs])


def off_by_one(self):          # negative control: the decay of update n + 1 used at update n
    b = E.ema_beta(self.beta, self.n + 1, self.warmup)
    for e, w in zip(self.shadow, self.sources()):
        E.axpby(e, w, b)
    self.n += 1


def blended(self):             # negative control: e + (1 - b)(w - e), the same average in exact arithmetic
    b = E.ema_beta(self.beta, self.n, self.warmup)
    for e, w in zip(self.shadow, self.sources()):
        e += (w - e) * e.dtype.type(1.0 - b)
    self.n += 1


def swapped(self):             # negative control: beta and 1 - beta exchanged
    b = E.ema_beta(self.beta, self.n, self.warmup)
    for e, w in zip(self.shadow, self.sources()):
        E.axpby(e, w, 1.0 - b)
    self.n += 1


@pytest.mark.parametrize("mutant", [off_by_one, blended, swapped])
def test_ten_steps_rejects_a_broken_update(mutant):
    assert not matches(*ten_steps(update=mutant, beta=0.9998, warm=True))


# ------------------------------------------------------------------------------ batch-norm re-estimation
def bn_batches(K=5, seed=1, dtype=np.float64):
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal((3, 3, 6, 5)) * (1 + k) + k).astype(dtype) for k in range(K)]


def expected_stats(model, batches):
    """The mean over batches of the BatchNorm input's mean and unbiased variance, computed apart from the layer."""
    conv = model.layers[0]
    ms, vs = [], []
    for x in batches:
        z = conv.forward(x)
        m = z.size // z.shape[1]
        ms.append(z.mean(axis=(0, 2, 3)))
        vs.append(z.var(axis=(0, 2, 3)) * m / (m - 1))
    return np.mean(ms, axis=0), np.mean(vs, axis=0)


def recal_ok(recal):
    model = tiny_net(dtype=np.float64)
    bn = model.layers[1]
    bn.running_mean[...] = np.inf     # a broken earlier state must not survive the re-estimation
    bn.running_var[...] = 5.0
    batches = bn_batches()
    n = recal(model, iter(batches))
    m, v = expected_stats(model, batches)
    return (n == len(batches) and np.allclose(bn.running_mean, m, rtol=1e-12, atol=1e-12)
            and np.allclose(bn.running_var, v, rtol=1e-12, atol=1e-12) and bn.momentum == 0.1
            and model.training is False)


def test_recalibration_is_the_mean_of_the_batch_statistics():
    assert recal_ok(lambda model, b: E.recalibrate_bn(model.eval(), b))


def fixed_momentum(model, batches):      # negative control: the training momentum kept (an EMA of the batches)
    model.train(True)
    k = 0
    for x in batches:
        model.forward(x)
        k += 1
    model.train(False)
    return k


def no_reset(model, batches):            # negative control: momentum 1 / (k + 1) but no reset (0 * inf = nan)
    bns = E.bn_layers(model)
    model.train(True)
    k = 0
    for x in batches:
        for bn in bns:
            bn.momentum = 1.0 / (k + 1)
        model.forward(x)
        k += 1
    for bn in bns:
        bn.momentum = 0.1
    model.train(False)
    return k


@pytest.mark.parametrize("mutant", [fixed_momentum, no_reset])
def test_recalibration_check_rejects_a_broken_one(mutant):
    assert not recal_ok(lambda model, b: mutant(model.eval(), b))


def test_recalibration_twice_gives_the_same_bits():
    model = tiny_net()
    batches = bn_batches(dtype=np.float32)
    E.recalibrate_bn(model, iter(batches))
    first = [(bits(bn.running_mean), bits(bn.running_var)) for bn in E.bn_layers(model)]
    model.train(True)
    model.forward(batches[0] * 3)          # the statistics moved by something else in between
    E.recalibrate_bn(model, iter(batches))
    assert [(bits(bn.running_mean), bits(bn.running_var)) for bn in E.bn_layers(model)] == first


# ------------------------------------------------------------------------------ Averaged
def averaged_ok(model, ema, batches, restore=True):
    params = model.parameters()
    before = [bits(p.data) for p in params]
    stats = [(bits(bn.running_mean), bits(bn.running_var)) for bn in E.bn_layers(model)]
    shadow = [bits(s) for s in ema.shadow]
    av = E.Averaged(model, ema, lambda: iter(batches))
    av.__enter__()
    inside = [bits(p.data) for p in params] == shadow
    if restore:
        av.__exit__(None, None, None)
    else:                                    # negative control: the weights come back, the statistics do not
        ema.swap()
    return (inside and [bits(p.data) for p in params] == before
            and [(bits(bn.running_mean), bits(bn.running_var)) for bn in E.bn_layers(model)] == stats
            and [bits(s) for s in ema.shadow] == shadow)


def averaged_case():
    model = tiny_net()
    params = model.parameters()
    ema = E.EMA(E.sources_of(object(), params), 0.9)
    for p in params:                          # the live weights move away from the average
        p.data += np.float32(0.25)
    return model, ema, bn_batches(dtype=np.float32)


def test_averaged_restores_weights_and_statistics_bit_for_bit():
    assert averaged_ok(*averaged_case())


def test_averaged_check_rejects_lost_statistics():
    assert not averaged_ok(*averaged_case(), restore=False)


# ------------------------------------------------------------------------------ train_centernet
@pytest.fixture
def data(tmp_path):
    rng = np.random.default_rng(3)
    root = tmp_path / "data"
    (root / "images").mkdir(parents=True)
    items = []
    for k in range(3):
        img = rng.integers(60, 140, (180, 320, 3), dtype=np.uint8)
        boxes = [[40, 40, 60, 90], [150, 60, 180, 140], [230, 30, 250, 80]]
        for x1, y1, x2, y2 in boxes:
            img[y1:y2, x1:x2] = rng.integers(170, 255, (y2 - y1, x2 - x1, 3))
        np.save(root / "images" / f"f{k}.npy", img)
        items.append({"file": f"images/f{k}.npy", "id": f"f{k}", "part": "train" if k < 2 else "val",
                      "width": 320, "height": 180, "boxes": boxes, "occ": [0, 0, 0], "ignore": [False] * 3})
    (root / "index.json").write_text(json.dumps({"source": "test", "items": items}))
    return root


def train(data, out, *extra):
    from course.tools import train_centernet as T
    B.use("numpy")
    T.main(["--data", str(data), "--parts", "train", "--val-parts", "val", "--out", str(out), "--steps", "6",
            "--batch", "2", "--crop", "64", "--c", "8", "--head-c", "4", "--warmup", "2", "--eval-every", "3",
            "--eval-scales", "1.0", "--log-every", "3", "--xp", "numpy", "--bn-batches", "3", *extra])
    return out


def npz_bits(path):
    with np.load(path) as f:
        return {k: bits(f[k]) for k in f.files}


def test_train_steps_are_the_same_with_or_without_ema_and_selection(data, tmp_path):
    a = train(data, tmp_path / "a")
    b = train(data, tmp_path / "b", "--ema", "0.999,0.9998w", "--recal-last", "--select", "none",
              "--prereg", "docs/prereg/x.md@abc")
    c = train(data, tmp_path / "c", "--select", "none")
    assert npz_bits(a / "last.npz") == npz_bits(b / "last.npz") == npz_bits(c / "last.npz")
    assert (a / "best.npz").is_file() and not (b / "best.npz").is_file() and not (c / "best.npz").is_file()
    sb = json.loads((b / "summary.json").read_text())
    assert sb["select"] == "none" and sb["best_AP50"] is None
    assert set(sb["averaged"]) == {"ema_0.999.npz", "ema_0.9998w.npz", "last_bn.npz"}
    assert {k: sb["averaged"]["ema_0.999.npz"][k] for k in ("updates", "bn_batches")} == {"updates": 6, "bn_batches": 3}
    assert json.loads((b / "config.json").read_text())["args"]["prereg"] == "docs/prereg/x.md@abc"
    evals = [json.loads(l) for l in (b / "log.jsonl").read_text().splitlines() if '"eval"' in l]
    assert [r["step"] for r in evals] == [3, 6] and all("best_AP50" not in r for r in evals)
    assert all(set(r["eval_ema"]) == {"ema_0.999", "ema_0.9998w"} for r in evals)
    ema, last = npz_bits(b / "ema_0.999.npz"), npz_bits(b / "last.npz")
    assert ema.keys() == last.keys() and ema != last
    # fine-tuning starts from the EMA-last checkpoint (its config.json is the one next to it)
    d = train(data, tmp_path / "d", "--init", str(b / "ema_0.999.npz"), "--select", "none", "--steps", "2")
    assert (d / "last.npz").is_file()


def split_stats(d):
    """(parameters, running statistics) of a checkpoint's arrays."""
    st = {k: v for k, v in d.items() if "running" in k}
    return {k: v for k, v in d.items() if k not in st}, st


def ema_files_ok(data, out):
    """The EMA checkpoints hold what their name says. --ema 0,1: beta 0 follows the weights (its parameters are
    last.npz's, its statistics last_bn.npz's: the same weights re-estimated on the same batches), beta 1 never
    moves (its parameters are the initial weights)."""
    from course.centernet.model import CenterNet
    train(data, out, "--ema", "0,1", "--recal-last", "--select", "none")
    init = CenterNet(c=8, head_c=4, seed=485)
    init.to_backend()
    init.save(out / "init.npz")
    (lp, ls), (bp, bs), (p0, s0), (p1, s1), (ip, _) = (split_stats(npz_bits(out / f)) for f in (
        "last.npz", "last_bn.npz", "ema_0.npz", "ema_1.npz", "init.npz"))
    assert ls and lp.keys() == ip.keys()
    return p0 == lp and s0 == bs and bp == lp and bs != ls and p1 == ip and p1 != lp


def test_train_writes_the_averages_not_the_last_weights(data, tmp_path):
    assert ema_files_ok(data, tmp_path / "a")


def test_ema_file_check_sees_an_unswapped_save(data, tmp_path, monkeypatch):
    """Negative control: the averages never swapped in (the last weights with re-estimated statistics saved
    under the EMA's name) must be caught."""
    monkeypatch.setattr(E.EMA, "swap", lambda self: None)
    assert not ema_files_ok(data, tmp_path / "a")


def test_prereg_requires_no_selection(data, tmp_path):
    with pytest.raises(SystemExit, match="--select none"):
        train(data, tmp_path / "a", "--prereg", "docs/prereg/x.md@abc")
    assert not (tmp_path / "a" / "last.npz").exists()


def test_train_comparison_sees_statistics_that_leak_out(data, tmp_path, monkeypatch):
    """Negative control of the test above: an Averaged that forgets the running statistics changes the run."""
    a = train(data, tmp_path / "a")
    monkeypatch.setattr(E.Averaged, "__exit__", lambda self, *exc: self.ema.swap() if self.ema else None)
    b = train(data, tmp_path / "b", "--ema", "0.999")
    assert npz_bits(a / "last.npz") != npz_bits(b / "last.npz")


# ------------------------------------------------------------------------------ GPU: float16 activations
@pytest.fixture
def on_gpu():
    from course import engine
    old = B.name()
    B.use("cupy")
    engine.enable(False)
    yield
    engine.enable(False)
    B.use(old)


def fast_model():
    from course import engine
    from course.centernet.model import CenterNet
    from course.engine.optim import FlatAdamW
    engine.enable()
    model = CenterNet(c=8, head_c=4, seed=3).to_backend()
    engine.fuse(model)
    model.half()
    opt = FlatAdamW(model.parameters(), lr=1e-2, weight_decay=1e-4, max_norm=10.0)
    return model, opt


def fast_steps(model, opt, ema, k, seed=0):
    import cupy as cp
    hist = []
    rng = np.random.default_rng(seed)
    for _ in range(k):
        x = cp.asarray(rng.standard_normal((2, 3, 32, 32)).astype(np.float32))
        out = model.forward(x)
        opt.zero_grad()
        model.backward((out * opt.scale * 1e-3).astype(out.dtype))
        assert np.isfinite(opt.step())
        ema.update()
        hist.append(B.to_numpy(opt.w).copy())
    return hist


@gpu
@pytest.mark.parametrize("beta,warm", [(0.999, False), (0.9998, True)])
def test_gpu_ema_follows_the_float32_master_bit_exact(on_gpu, beta, warm):
    model, opt = fast_model()
    src = E.sources_of(opt, model.parameters())
    assert src()[0] is opt.w and opt.w.dtype == np.float32
    w0 = B.to_numpy(opt.w).copy()
    ema = E.EMA(src, beta, warmup=warm)
    hist = fast_steps(model, opt, ema, 10)
    ref = reference_ema([w0] + hist, beta, warm)
    assert ema.shadow[0].dtype == np.float32 and bits(ema.shadow[0]) == bits(ref)
    # negative control: an average of the float16 copies is not what the EMA holds
    ref16 = reference_ema([h.astype(np.float16).astype(np.float32) for h in [w0] + hist], beta, warm)
    assert bits(ema.shadow[0]) != bits(ref16)


def swap_matches_loaded():
    """After swap, the fast model's forward equals a fresh fast model loaded with the EMA weights (float16
    weight copies rebuilt), with the same running statistics."""
    import cupy as cp
    model, opt = fast_model()
    ema = E.EMA(E.sources_of(opt, model.parameters()), 0.9)
    fast_steps(model, opt, ema, 3)
    x = cp.asarray(np.random.default_rng(5).standard_normal((2, 3, 32, 32)).astype(np.float32))
    model.eval()
    model.forward(x)                           # the float16 copies of the trained weights are cached now
    ema.swap()
    y = B.to_numpy(model.forward(x))
    sd = model.state_dict()
    ema.swap()
    other, _ = fast_model()
    other.load_state_dict(sd)
    other.eval()
    return bits(y) == bits(B.to_numpy(other.forward(x)))


@gpu
def test_gpu_swap_rebuilds_the_float16_weights(on_gpu):
    assert swap_matches_loaded()


@gpu
def test_gpu_swap_check_sees_stale_float16_weights(on_gpu, monkeypatch):
    monkeypatch.setattr(E, "_weights_changed", lambda: None)
    assert not swap_matches_loaded()


@gpu
def test_gpu_recalibration_twice(on_gpu):
    """The fast path's batch statistics sum in float64 across blocks; measured: the same bits, or the gap is
    reported by the assertion."""
    import cupy as cp
    model, opt = fast_model()
    rng = np.random.default_rng(2)
    xs = [cp.asarray(rng.standard_normal((4, 3, 32, 32)).astype(np.float32)) for _ in range(6)]
    E.recalibrate_bn(model, iter(xs))
    first = [(B.to_numpy(bn.running_mean).copy(), B.to_numpy(bn.running_var).copy()) for bn in E.bn_layers(model)]
    E.recalibrate_bn(model, iter(xs))
    again = [(B.to_numpy(bn.running_mean), B.to_numpy(bn.running_var)) for bn in E.bn_layers(model)]
    gap = max(float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30)) for (m1, v1), (m2, v2) in zip(first, again)
              for a, b in ((m1, m2), (v1, v2)))
    assert gap <= 1e-6, gap
