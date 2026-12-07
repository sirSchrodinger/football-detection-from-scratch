"""Flip test-time augmentation of method 4 (course/centernet/flip.py, decode.py flip=, infer_centernet --flip).

Positive controls: the mirror map is an involution; its channel map is the one the method note derives; the heat
average is the logit of the mean probability, finite for any logits; merge averages exactly the three heat
channels as probabilities and every other channel as values; a mirror-equivariant oracle network (it emits
the exact encoding of the players it sees, course/centernet/targets.py's rule) gives the same raw output and the
same detections with and without the flip; for a real network the flip-averaged output of the mirror image is the
mirror of the flip-averaged output (whatever the weights). Negative controls: each of the four ways to get the
mirror map wrong (no 1 - dx, no KP x sign, no foot swap, no spatial flip) must break the oracle test. Regression:
with flip off, scale_outputs and detect_frame are the code before the flag, bit for bit, and infer_centernet
writes the same files. Wiring (review round 3): flip=True reaches the network at every scale of scale_outputs,
in detect_part, in tune (the --tune-parts grid) and in infer_centernet's predictions.json (a flag that only
wrote "flip": true into metrics.json would otherwise pass). Round 4: every network call infer_centernet makes gets
the flag, for every frame and every scale, in detect_part and in tune, also with --tune-parts and --flip together (a flag that
reaches only the first frame, or only one of the two passes, would otherwise pass)."""
import json

import numpy as np
import pytest

from course import backend as B
from course.centernet import flip as FL
from course.centernet.decode import decode, detect_frame, pad_to, scale_outputs, to_input
from course.centernet.model import HEAT, KP, KP_HEAT, KP_OFF, N_OUT, OFF, R, SIZE, CenterNet
from course.centernet.targets import image_targets
from course.nn.functional import sigmoid

BIG = 12.0   # oracle logit of a peak cell (sigmoid 0.999994); every other heat cell gets -BIG


@pytest.fixture(autouse=True)
def numpy_backend():
    old = B.name()
    B.use("numpy")
    yield
    B.use(old)


def rnd(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


# ---------------------------------------------------------------- the mirror map
@pytest.mark.parametrize("seed,shape", [(0, (1, N_OUT, 4, 6)), (1, (2, N_OUT, 8, 8)), (2, (3, N_OUT, 5, 13))])
def test_unflip_is_an_involution(seed, shape):
    o = rnd(shape, seed)
    twice = FL.unflip(FL.unflip(o))
    assert twice.dtype == np.float64
    assert np.array_equal(twice, o.astype(np.float64))     # 1 - (1 - x) is exact for float32 x in float64


def test_unflip_channel_map():
    """Every channel at cell (j, i) comes from cell (j, w - 1 - i) of the mirror's output, transformed as derived."""
    o = rnd((2, N_OUT, 3, 7), 3)
    u = FL.unflip(o)
    w = o.shape[3]
    for i in range(w):
        m = o[..., w - 1 - i].astype(np.float64)        # (N, 15, h)
        got = u[..., i]
        assert np.array_equal(got[:, HEAT], m[:, HEAT])
        assert np.array_equal(got[:, KP_HEAT], m[:, KP_HEAT])                 # head stays head, foot stays foot
        assert np.array_equal(got[:, OFF.start], 1.0 - m[:, OFF.start])
        assert np.array_equal(got[:, OFF.start + 1], m[:, OFF.start + 1])
        assert np.array_equal(got[:, SIZE], m[:, SIZE])
        hx, hy, ax, ay, bx, by = (m[:, KP.start + q] for q in range(6))
        assert np.array_equal(got[:, KP.start + 0], -hx) and np.array_equal(got[:, KP.start + 1], hy)
        assert np.array_equal(got[:, KP.start + 2], -bx) and np.array_equal(got[:, KP.start + 3], by)   # A <- B
        assert np.array_equal(got[:, KP.start + 4], -ax) and np.array_equal(got[:, KP.start + 5], ay)   # B <- A
        assert np.array_equal(got[:, KP_OFF.start], 1.0 - m[:, KP_OFF.start])
        assert np.array_equal(got[:, KP_OFF.start + 1], m[:, KP_OFF.start + 1])


def test_foot_swap_on_a_mirrored_player():
    """A player with feet at x = -0.1 h (A, left) and +0.2 h (B): in the mirror image A' = -0.2 h, B' = +0.1 h
    (sorted by x again). Turned back: A = -0.1 h, B = +0.2 h, the original pair in its original order."""
    o_f = np.zeros((1, N_OUT, 1, 3), np.float32)
    o_f[0, KP, 0, 1] = [0.05, -0.4, -0.2, 0.45, 0.1, 0.5]   # mirror's head x, y, A x, y, B x, y at the middle cell
    u = FL.unflip(o_f)
    assert np.allclose(u[0, KP, 0, 1], [-0.05, -0.4, -0.1, 0.5, 0.2, 0.45])


def test_logit_mean():
    rng = np.random.default_rng(4)
    a, b = rng.normal(0, 4, 1000), rng.normal(0, 4, 1000)
    p = (B.to_numpy(sigmoid(a)) + B.to_numpy(sigmoid(b))) / 2
    assert np.allclose(FL.logit_mean(a, b), np.log(p) - np.log1p(-p), rtol=0, atol=1e-9)
    assert np.allclose(FL.logit_mean(a, a), a, rtol=0, atol=1e-12)
    assert np.array_equal(FL.logit_mean(a, b), FL.logit_mean(b, a))
    assert np.allclose(FL.logit_mean(-a, -b), -FL.logit_mean(a, b), rtol=0, atol=1e-12)
    ext = np.array([800.0, -800.0, 800.0, 40.0])
    ext_b = np.array([800.0, -800.0, -800.0, -40.0])
    r = FL.logit_mean(ext, ext_b)
    assert np.all(np.isfinite(r)) and np.allclose(r, [800.0, -800.0, 0.0, 0.0], atol=1e-9)


@pytest.mark.parametrize("seed,shape", [(5, (1, N_OUT, 4, 6)), (6, (2, N_OUT, 3, 9)), (7, (3, N_OUT, 5, 5))])
def test_merge_averages_the_heats_as_probabilities(seed, shape):
    """merge(a, b): the head, foot and player heats are averaged as probabilities, every other channel as values.
    The set of heat channels is written here from model.py's layout, not read from flip.PROB_CHANNELS, so a heat
    channel left out of PROB_CHANNELS fails; logits of spread 3 make a logit mean and a probability mean differ by
    far more than the tolerance (checked below, so the test cannot pass vacuously)."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(0, 3, shape), rng.normal(0, 3, shape)
    m = FL.merge(a, b)
    ub = FL.unflip(b)
    prob = {HEAT, KP_HEAT.start, KP_HEAT.start + 1}
    assert prob == set(range(N_OUT)[KP_HEAT]) | {HEAT} and len(prob) == 3
    sg = lambda z: B.to_numpy(sigmoid(z))
    for c in range(N_OUT):
        if c in prob:
            want = (sg(a[:, c]) + sg(ub[:, c])) / 2
            assert np.allclose(sg(m[:, c]), want, rtol=0, atol=1e-12), c
            assert np.max(np.abs(sg((a[:, c] + ub[:, c]) / 2) - want)) > 1e-3   # the logit mean is another number
        else:
            assert np.array_equal(m[:, c], (a[:, c] + ub[:, c]) / 2), c


# ---------------------------------------------------------------- a mirror-equivariant oracle network
W_IMG, H_IMG = 90, 64          # width not a multiple of 8: the flip of the padded input is exercised
PLAYERS = np.array([[10.3, 9.1, 23.9, 41.7], [37.2, 14.6, 52.1, 50.9], [61.7, 3.3, 75.4, 31.2]])
POSES = np.array([[[17.1, 11.2, 2], [13.3, 40.1, 2], [21.6, 39.7, 2]],      # head, foot A (left), foot B
                  [[45.2, 16.3, 2], [40.4, 49.2, 2], [49.9, 50.1, 2]],
                  [[68.1, 5.2, 2], [65.3, 30.6, 2], [0, 0, 0]]])             # one foot, left of the centre: A
KP_ERR = 0.04   # regressed head/foot x off by this many box heights (+x on the image, -x on its mirror)


class Oracle:
    """forward(x): the exact encoding of PLAYERS if x is the padded test image, of their mirror images if x is its
    mirror; anything else is refused. The regression of every head/foot is off by KP_ERR h along +x of the image it
    is the image (and along -x if it is the mirror: an equivariant network's error mirrors with the image), so snapping
    to the head/foot peaks matters."""
    multiple = 8

    def __init__(self, x_ref):
        self.x_ref = x_ref
        self.wp = x_ref.shape[3]

    def forward(self, x):
        x = B.to_numpy(x)
        if np.array_equal(x, self.x_ref):
            boxes, pose, err = PLAYERS, POSES.copy(), KP_ERR
        elif np.array_equal(x, self.x_ref[..., ::-1]):
            boxes = np.stack([self.wp - PLAYERS[:, 2], PLAYERS[:, 1], self.wp - PLAYERS[:, 0], PLAYERS[:, 3]], 1)
            pose = POSES.copy()
            pose[:, :, 0] = np.where(pose[:, :, 2] > 0, self.wp - pose[:, :, 0], 0)
            err = -KP_ERR
        else:
            raise AssertionError("the oracle saw an input that is neither the image nor its mirror")
        return encode(boxes, pose, x.shape[2] // R, x.shape[3] // R, err)


def encode(boxes, pose, gh, gw, err):
    t = image_targets(boxes, None, None, pose, gh, gw)
    o = np.zeros((1, N_OUT, gh, gw), np.float32)
    o[0, HEAT] = -BIG
    o[0, KP_HEAT] = -BIG
    for (j, i), off, size, kp in zip(t["cells"], t["off"], t["size"], t["kp"]):
        o[0, HEAT, j, i] = BIG
        o[0, OFF, j, i] = off
        o[0, SIZE, j, i] = size
        kp = kp.copy()
        kp[0::2] += err
        o[0, KP, j, i] = kp
    for (ch, j, i), off in zip(t["kpcells"], t["kpoff"]):
        o[0, KP_HEAT.start + ch, j, i] = BIG
        o[0, KP_OFF, j, i] = off
    return o


def oracle_setup():
    rgb = np.random.default_rng(5).integers(0, 255, (H_IMG, W_IMG, 3)).astype(np.float32)
    x = pad_to(to_input(rgb), 8)[None]
    return rgb, x, Oracle(x)


def oracle_gap():
    """Largest difference between the flip-averaged and the plain path of the oracle: raw output at the centre and
    head/foot cells, decoded boxes, scores and points without and with snapping."""
    rgb, x, net = oracle_setup()
    out, out_f = net.forward(x), net.forward(FL.flip_input(x))
    merged = FL.merge(out, out_f)
    gap = 0.0
    for c in range(N_OUT):
        if c in FL.PROB_CHANNELS:
            gap = max(gap, float(np.abs(sigmoid(merged[0, c]) - sigmoid(out[0, c].astype(np.float64))).max()))
        else:
            hit = (out[0, HEAT] > 0) if c < KP_OFF.start else (out[0, KP_HEAT].max(axis=0) > 0)
            gap = max(gap, float(np.abs(merged[0, c][hit] - out[0, c][hit]).max()))
    for snap in (False, True):
        a, b = decode(out, snap=snap)[0], decode(merged, snap=snap)[0]
        if len(a["boxes"]) != len(b["boxes"]):
            return np.inf
        for k in ("boxes", "scores", "kps"):
            gap = max(gap, float(np.abs(a[k] - b[k]).max()))
    a = detect_frame(net, rgb, scales=(1.0,))
    b = detect_frame(net, rgb, scales=(1.0,), flip=True)
    if len(a["boxes"]) != len(b["boxes"]) or len(a["boxes"]) != len(PLAYERS):
        return np.inf
    for k in ("boxes", "scores", "kps"):
        gap = max(gap, float(np.abs(a[k] - b[k]).max()))
    return gap


def test_oracle_flip_equals_plain():
    assert oracle_gap() < 1e-5


def test_oracle_points_need_the_snap():
    """The oracle's KP_ERR is visible without snapping and gone with it (so the KP_OFF map is exercised)."""
    _, x, net = oracle_setup()
    out = net.forward(x)
    raw, snapped = decode(out, snap=False)[0], decode(out, snap=True)[0]
    order = np.argsort(raw["boxes"][:, 0])
    labelled = POSES[:, :, 2] > 0
    err_raw = np.abs(raw["kps"][order] - POSES[:, :, :2])[labelled].max()
    err_snap = np.abs(snapped["kps"][order] - POSES[:, :, :2])[labelled].max()
    assert err_raw > 0.5 and err_snap < 1e-4


def broken_no_reflect(out_f):            # dx kept as the mirror's (the "1 -" forgotten)
    o = FL_REAL(out_f)
    o[:, OFF.start] = 1.0 - o[:, OFF.start]
    o[:, KP_OFF.start] = 1.0 - o[:, KP_OFF.start]
    return o


def broken_no_sign(out_f):               # KP x not negated
    o = FL_REAL(out_f)
    o[:, KP.start:KP.stop:2] *= -1
    return o


def broken_no_swap(out_f):               # feet A and B not swapped
    o = FL_REAL(out_f)
    o[:, KP.start + 2:KP.start + 4], o[:, KP.start + 4:KP.start + 6] = (o[:, KP.start + 4:KP.start + 6].copy(),
                                                                        o[:, KP.start + 2:KP.start + 4].copy())
    return o


def broken_no_spatial(out_f):            # the output map not mirrored back
    return FL_REAL(np.asarray(out_f)[..., ::-1])


FL_REAL = FL.unflip


@pytest.mark.parametrize("broken", [broken_no_reflect, broken_no_sign, broken_no_swap, broken_no_spatial])
def test_oracle_negative_controls(broken, monkeypatch):
    monkeypatch.setattr(FL, "unflip", broken)
    assert oracle_gap() > 0.05


# ---------------------------------------------------------------- real networks
@pytest.mark.parametrize("levels,skip,seed", [(2, False, 1), (3, True, 2), (2, False, 3)])
def test_flip_average_is_mirror_equivariant(levels, skip, seed):
    """For any weights: merge(f(I), f(I')) of the mirror image I' is unflip of merge(f(I), f(I')) of I (the two
    forward passes swap roles). Width a multiple of 16, so the padding does not move."""
    net = CenterNet(c=4, head_c=4, levels=levels, skip=skip, seed=seed)
    net.eval()
    x = rnd((1, 3, 32, 48), 10 + seed)
    xm = FL.flip_input(x)
    fx, fxm = B.to_numpy(net.forward(x)), B.to_numpy(net.forward(xm))
    m_img = FL.merge(fx, fxm)
    m_mir = FL.merge(fxm, fx)
    assert not np.allclose(m_img, fx)                       # the flip changes a real network's output
    assert np.allclose(FL.unflip(m_mir), m_img, rtol=0, atol=1e-6)


def legacy_scale_outputs(model, rgb, scales):
    """decode.scale_outputs as it was before the flip flag (befcdb6), copied verbatim."""
    from course.io.resize import resize
    H, W = rgb.shape[:2]
    outs = []
    for s in sorted(scales, reverse=True):
        ow, oh = max(1, int(round(W * s))), max(1, int(round(H * s)))
        img = rgb if (ow, oh) == (W, H) else resize(rgb, ow, oh)
        x = pad_to(to_input(img), model.multiple)[None]
        outs.append((s, B.to_numpy(model.forward(B.asarray(x))), (ow, oh)))
    return outs


@pytest.mark.parametrize("levels,skip", [(2, False), (3, True)])
def test_flag_off_is_the_old_code_bit_for_bit(levels, skip):
    net = CenterNet(c=4, head_c=4, levels=levels, skip=skip, seed=7)
    net.eval()
    net.heads[0][2].b.data[...] = 0.0          # many peaks, so the decoder has something to do
    rgb = np.random.default_rng(8).integers(0, 255, (70, 100, 3)).astype(np.float32)
    scales = (1.0, 0.5)
    old = legacy_scale_outputs(net, rgb, scales)
    for new in (scale_outputs(net, rgb, scales), scale_outputs(net, rgb, scales, flip=False)):
        for (s0, o0, w0), (s1, o1, w1) in zip(old, new):
            assert s0 == s1 and w0 == w1 and o0.dtype == o1.dtype and np.array_equal(o0, o1)
    a, b = detect_frame(net, rgb, scales=scales), detect_frame(net, rgb, scales=scales, flip=False)
    assert len(a["boxes"]) > 0
    for k in ("boxes", "scores", "kps"):
        assert np.array_equal(a[k], b[k])
    c = detect_frame(net, rgb, scales=scales, flip=True)
    assert len(c["boxes"]) != len(a["boxes"]) or not np.allclose(c["boxes"], a["boxes"])


# ---------------------------------------------------------------- the command line
@pytest.fixture
def tiny_run(tmp_path):
    rng = np.random.default_rng(9)
    (tmp_path / "data" / "images").mkdir(parents=True)
    items = []
    for k in range(2):
        np.save(tmp_path / "data" / "images" / f"f{k}.npy", rng.integers(0, 255, (72, 100, 3), dtype=np.uint8))
        items.append({"file": f"images/f{k}.npy", "id": f"f{k}", "part": "val", "width": 100, "height": 72,
                      "boxes": [[10, 10, 24, 44], [50, 20, 66, 60]], "occ": [0, 0], "ignore": [False, False]})
    for k in range(2, 4):        # a second part, for --tune-parts (the scored part "val" is unchanged)
        np.save(tmp_path / "data" / "images" / f"f{k}.npy", rng.integers(0, 255, (72, 100, 3), dtype=np.uint8))
        items.append({"file": f"images/f{k}.npy", "id": f"f{k}", "part": "tune", "width": 100, "height": 72,
                      "boxes": [[12, 8, 30, 50], [48, 18, 70, 64]], "occ": [0, 0], "ignore": [False, False]})
    (tmp_path / "data" / "index.json").write_text(json.dumps({"source": "test", "items": items}))
    net = CenterNet(c=4, head_c=4, seed=3)
    net.heads[0][2].b.data[...] = 0.0
    run = tmp_path / "run"
    run.mkdir()
    net.save(run / "last.npz")
    (run / "config.json").write_text(json.dumps({"model": net.config}))
    return tmp_path


def test_infer_flag(tiny_run):
    from course.tools import infer_centernet as IC
    base = ["--run", str(tiny_run / "run"), "--ckpt", "last.npz", "--data", str(tiny_run / "data"), "--parts", "val",
            "--scales", "1.0,0.5", "--xp", "numpy"]
    IC.main(base + ["--out", str(tiny_run / "off")])
    IC.main(base + ["--out", str(tiny_run / "on"), "--flip"])
    off = json.loads((tiny_run / "off" / "metrics.json").read_text())
    on = json.loads((tiny_run / "on" / "metrics.json").read_text())
    assert "flip" not in off and on["flip"] is True
    assert set(on) - set(off) == {"flip"}


# ---------------------------------------------------------------- the wiring (review round 3)
# The tests above prove the maths of the flip (flip.py) and that flip=False changes nothing. These prove that flip=True
# reaches the network at every place a prediction is made: decode.scale_outputs at every scale, evaluate.detect_part,
# evaluate.tune (the --tune-parts grid) and the command line (--flip must change the files it says it changed).
@pytest.mark.parametrize("levels,skip", [(2, False), (3, True)])
def test_scale_outputs_flip_is_merge_per_scale(levels, skip):
    """scale_outputs(flip=True)[k] is, for every scale k, merge(plain_k, forward(mirror of the padded input_k)),
    computed here from the pieces (resize, to_input, pad_to, flip_input, merge), exactly equal."""
    from course.io.resize import resize
    net = CenterNet(c=4, head_c=4, levels=levels, skip=skip, seed=11)
    net.eval()
    rgb = np.random.default_rng(12).integers(0, 255, (70, 100, 3)).astype(np.float32)
    scales = (1.0, 0.5, 0.25)
    plain = scale_outputs(net, rgb, scales)
    got = scale_outputs(net, rgb, scales, flip=True)
    assert [g[0] for g in got] == [1.0, 0.5, 0.25] and [g[2] for g in got] == [p[2] for p in plain]
    H, W = rgb.shape[:2]
    for (s, o, (ow, oh)), (_, g, _) in zip(plain, got):
        img = rgb if (ow, oh) == (W, H) else resize(rgb, ow, oh)
        x = pad_to(to_input(img), net.multiple)[None]
        want = FL.merge(o, B.to_numpy(net.forward(B.asarray(FL.flip_input(x)))))
        assert g.dtype == np.float64 and g.shape == o.shape
        assert np.array_equal(g, want), f"scale {s}: not the flip merge"
        assert not np.allclose(g, o), f"scale {s}: the flip changed nothing"   # so the equality above can fail


def _wiring_setup(root):
    """The COCO ground-truth file of the tiny run (image ids 100 + k, file names <id>.jpg), its id map, and the
    model as infer_centernet builds it."""
    from course.centernet.model import build
    items = json.loads((root / "data" / "index.json").read_text())["items"]
    ids = {it["id"]: 100 + k for k, it in enumerate(items)}
    gt = root / "gt.json"
    gt.write_text(json.dumps({"images": [{"id": i, "file_name": f"{n}.jpg"} for n, i in ids.items()]}))
    model = build(json.loads((root / "run" / "config.json").read_text())["model"])
    model.load(root / "run" / "last.npz")
    return gt, ids, model


def _pred_rows(preds):
    return sorted((p["image_id"], p["score"], tuple(p["bbox"])) for p in preds)


def _expected_rows(res, ids):
    """The predictions.json rows infer_centernet writes for detect_part's result (same rounding)."""
    rows = []
    for it, d in res:
        for b, s in zip(d["boxes"], d["scores"]):
            rows.append((ids[it["id"]], round(float(s), 5),
                         (round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2] - b[0]), 2),
                          round(float(b[3] - b[1]), 2))))
    return sorted(rows)


def test_infer_flag_reaches_the_predictions(tiny_run):
    """predictions.json written with --flip is detect_part(flip=True)'s, box by box and score by score; without
    --flip it is detect_part(flip=False)'s; the two differ. (The metrics.json "flip": true alone proves nothing.)"""
    from course.centernet.data import Dataset
    from course.centernet.decode import CELL_THR, NMS_IOU
    from course.centernet.evaluate import detect_part
    from course.tools import infer_centernet as IC
    gt, ids, model = _wiring_setup(tiny_run)
    base = ["--run", str(tiny_run / "run"), "--ckpt", "last.npz", "--data", str(tiny_run / "data"), "--parts", "val",
            "--scales", "1.0,0.5", "--xp", "numpy", "--gt", str(gt)]
    IC.main(base + ["--out", str(tiny_run / "off")])
    IC.main(base + ["--out", str(tiny_run / "on"), "--flip"])
    off = _pred_rows(json.loads((tiny_run / "off" / "predictions.json").read_text()))
    on = _pred_rows(json.loads((tiny_run / "on" / "predictions.json").read_text()))
    ds = Dataset(str(tiny_run / "data"), ["val"])
    want = {f: _expected_rows(detect_part(model, ds, 0, (1.0, 0.5), cell_thr=CELL_THR, nms_iou=NMS_IOU, flip=f), ids)
            for f in (False, True)}
    assert len(want[True]) > 0 and len(want[False]) > 0
    assert want[True] != want[False]                 # the flip changes this network's detections (else vacuous)
    assert on == want[True]
    assert off == want[False]


def test_infer_flag_reaches_the_tuning_grid(tiny_run):
    """--flip with --tune-parts: the grid written to metrics.json is tune(flip=True)'s rows (the decoder is tuned on
    the flip-averaged outputs), the same grid without --flip is tune(flip=False)'s, and the two differ; the chosen
    thresholds are the ones tune picked."""
    from course.centernet.data import Dataset
    from course.centernet.evaluate import tune
    from course.tools import infer_centernet as IC
    gt, ids, model = _wiring_setup(tiny_run)
    base = ["--run", str(tiny_run / "run"), "--ckpt", "last.npz", "--data", str(tiny_run / "data"), "--parts", "val",
            "--scales", "1.0,0.5", "--xp", "numpy", "--tune-parts", "tune"]
    IC.main(base + ["--out", str(tiny_run / "toff")])
    IC.main(base + ["--out", str(tiny_run / "ton"), "--flip"])
    tds = Dataset(str(tiny_run / "data"), ["tune"])
    post = {f: json.loads((tiny_run / d / "metrics.json").read_text())["postprocess"]
            for f, d in ((False, "toff"), (True, "ton"))}
    for f in (False, True):
        best, rows = tune(model, tds, 0, (1.0, 0.5), flip=f)
        assert post[f]["grid"] == json.loads(json.dumps(rows)), f"flip={f}: the grid is not tune(flip={f})'s"
        assert (post[f]["cell_thr"], post[f]["nms_iou"]) == (best["cell_thr"], best["nms_iou"])
    assert post[True]["grid"] != post[False]["grid"]     # the flip changes the tuning grid (else vacuous)


@pytest.mark.parametrize("flip", [False, True])
def test_every_network_call_gets_the_flag(tiny_run, monkeypatch, flip):
    """Every network run infer_centernet makes gets the flag: one scale_outputs call per frame (2 tune frames + 2 val
    frames), each with flip is <the flag>, also when --tune-parts and --flip are combined. A flag that reaches the first
    frame only (detect_part or tune), or that detect_part drops while tune keeps it, fails here and passes the tests above."""
    from course.centernet import decode as D
    from course.centernet import evaluate as E
    from course.tools import infer_centernet as IC
    calls = []
    real = D.scale_outputs

    def spy(model, rgb, scales=D.SCALES, flip=False):
        calls.append((tuple(scales), flip))
        return real(model, rgb, scales, flip)

    monkeypatch.setattr(D, "scale_outputs", spy)
    monkeypatch.setattr(E, "scale_outputs", spy)
    args = ["--run", str(tiny_run / "run"), "--ckpt", "last.npz", "--data", str(tiny_run / "data"), "--parts", "val",
            "--scales", "1.0,0.5", "--xp", "numpy", "--tune-parts", "tune", "--out", str(tiny_run / "o")]
    IC.main(args + (["--flip"] if flip else []))
    assert len(calls) == 4                          # 2 tune frames + 2 val frames, one call per frame
    assert all(f is flip for _, f in calls), calls
