"""Every layer's hand-written backward vs central finite differences (float64),
plus forward-correctness checks against naive loop implementations."""
import numpy as np
import pytest

from course import backend as B
from course import nn
from course.gradcheck import all_ok, check_module


def randn(*shape, seed=0):
    return B.asarray(np.random.default_rng(seed).standard_normal(shape))


def away_from_zero(x, margin=0.05):
    """Keep entries >= margin away from 0 so ReLU-type kinks are never crossed."""
    xp = B.xp_of(x)
    return xp.sign(x) * (xp.abs(x) + margin)


def distinct(*shape, seed=0):
    """Values with pairwise gaps >= 0.01, so max-pool argmax is stable under +-eps."""
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    return B.asarray((rng.permutation(n).astype(np.float64) * 0.01 - 0.005 * n).reshape(shape))


def assert_ok(rows):
    assert all_ok(rows), "\n".join(str(r) for r in rows)


CASES = [
    ("linear_2d", lambda: nn.Linear(7, 5, seed=1), lambda: randn(4, 7)),
    ("linear_3d", lambda: nn.Linear(6, 3, seed=2), lambda: randn(2, 3, 6)),
    ("conv3x3_s1_p1", lambda: nn.Conv2d(3, 4, 3, 1, 1, seed=3), lambda: randn(2, 3, 6, 5)),
    ("conv3x3_s2_p1", lambda: nn.Conv2d(3, 4, 3, 2, 1, seed=4), lambda: randn(2, 3, 7, 6)),
    ("conv3x2_s1_p0", lambda: nn.Conv2d(2, 3, (3, 2), 1, 0, seed=5), lambda: randn(1, 2, 5, 6)),
    ("conv5x5_s3_p2", lambda: nn.Conv2d(3, 2, 5, 3, 2, seed=6), lambda: randn(1, 3, 9, 8)),
    ("conv1x1", lambda: nn.Conv2d(4, 3, 1, seed=7), lambda: randn(2, 4, 3, 3)),
    ("conv_nobias", lambda: nn.Conv2d(2, 2, 3, 1, 1, bias=False, seed=8), lambda: randn(1, 2, 4, 4)),
    ("maxpool2_fast", lambda: nn.MaxPool2d(2), lambda: distinct(2, 3, 4, 6)),
    ("maxpool3_s2_overlap", lambda: nn.MaxPool2d(3, 2), lambda: distinct(1, 2, 7, 7)),
    ("maxpool2_odd", lambda: nn.MaxPool2d(2), lambda: distinct(1, 2, 5, 5)),
    ("gap", lambda: nn.GlobalAvgPool2d(), lambda: randn(2, 3, 4, 5)),
    ("bn2d_train", lambda: nn.BatchNorm2d(3), lambda: randn(4, 3, 3, 3) * 2 + 1),
    ("bn1d_train", lambda: nn.BatchNorm1d(5), lambda: randn(6, 5)),
    ("relu", lambda: nn.ReLU(), lambda: away_from_zero(randn(3, 4))),
    ("leaky_relu", lambda: nn.LeakyReLU(0.1), lambda: away_from_zero(randn(3, 4))),
    ("sigmoid", lambda: nn.Sigmoid(), lambda: randn(3, 4) * 3),
    ("tanh", lambda: nn.Tanh(), lambda: randn(3, 4) * 2),
    ("silu", lambda: nn.SiLU(), lambda: randn(3, 4) * 3),
    ("flatten", lambda: nn.Flatten(), lambda: randn(2, 3, 2, 2)),
    ("upsample2", lambda: nn.Upsample(2), lambda: randn(1, 2, 3, 4)),
    ("dropout_eval", lambda: nn.Dropout(0.5).eval(), lambda: randn(3, 4)),
]


@pytest.mark.parametrize("name,make,data", CASES, ids=[c[0] for c in CASES])
def test_layer_gradients(name, make, data):
    assert_ok(check_module(make(), data()))


def test_batchnorm_eval_gradients():
    bn = nn.BatchNorm2d(3)
    rng = np.random.default_rng(0)
    bn.running_mean = B.asarray(rng.standard_normal(3))
    bn.running_var = B.asarray(rng.uniform(0.5, 2.0, 3))
    bn.gamma.data = B.asarray(rng.uniform(0.5, 1.5, 3))
    bn.eval()
    assert_ok(check_module(bn, randn(2, 3, 3, 3)))


def test_small_cnn_end_to_end():
    """conv-bn-relu-pool-conv-bn-silu-gap-linear as one block; gradients of
    every parameter pass through every other layer's backward."""
    net = nn.Sequential(
        nn.Conv2d(3, 4, 3, 1, 1, seed=1), nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(4, 6, 3, 2, 1, seed=2), nn.BatchNorm2d(6), nn.SiLU(),
        nn.GlobalAvgPool2d(), nn.Linear(6, 3, seed=3))
    assert_ok(check_module(net, randn(3, 3, 8, 8), n_samples=15))


# ---- forward correctness (gradcheck only proves backward matches forward) ----

def naive_conv(x, W, b, s, p):
    x, W, b = B.to_numpy(x), B.to_numpy(W), B.to_numpy(b)
    N, C, H, Wd = x.shape
    F, _, kh, kw = W.shape
    xp_ = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    Ho, Wo = (H + 2 * p - kh) // s + 1, (Wd + 2 * p - kw) // s + 1
    out = np.zeros((N, F, Ho, Wo))
    for n in range(N):
        for f in range(F):
            for i in range(Ho):
                for j in range(Wo):
                    out[n, f, i, j] = (xp_[n, :, i * s:i * s + kh, j * s:j * s + kw] * W[f]).sum() + b[f]
    return out


@pytest.mark.parametrize("k,s,p", [(3, 1, 1), (3, 2, 1), (5, 3, 2), (1, 1, 0), (2, 2, 0)])
def test_conv_forward_matches_naive(k, s, p):
    conv = nn.Conv2d(3, 4, k, s, p, seed=11).astype(np.float64)
    conv.b.data = B.asarray(np.random.default_rng(1).standard_normal(4))
    x = randn(2, 3, 9, 7)
    ref = naive_conv(x, conv.W.data, conv.b.data, s, p)
    np.testing.assert_allclose(B.to_numpy(conv.forward(x)), ref, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("k,s,shape", [(2, 2, (2, 3, 6, 4)), (3, 2, (1, 2, 7, 9)), (2, 2, (1, 1, 5, 5))])
def test_maxpool_forward_matches_naive(k, s, shape):
    x = randn(*shape)
    out = B.to_numpy(nn.MaxPool2d(k, s).forward(x))
    xn = B.to_numpy(x)
    Ho, Wo = (shape[2] - k) // s + 1, (shape[3] - k) // s + 1
    ref = np.zeros(shape[:2] + (Ho, Wo))
    for i in range(Ho):
        for j in range(Wo):
            ref[:, :, i, j] = xn[:, :, i * s:i * s + k, j * s:j * s + k].max(axis=(2, 3))
    np.testing.assert_array_equal(out, ref)


def test_batchnorm_train_normalises_and_tracks_stats():
    bn = nn.BatchNorm2d(3).astype(np.float64)
    x = randn(8, 3, 5, 5) * 4 + 2
    y = B.to_numpy(bn.forward(x))
    np.testing.assert_allclose(y.mean(axis=(0, 2, 3)), 0, atol=1e-12)
    np.testing.assert_allclose(y.var(axis=(0, 2, 3)), 1, atol=1e-4)
    m = 8 * 5 * 5
    unbiased = B.to_numpy(x).var(axis=(0, 2, 3)) * m / (m - 1)
    np.testing.assert_allclose(B.to_numpy(bn.running_var), 0.9 + 0.1 * unbiased, rtol=1e-12)


def test_upsample_matches_kron():
    x = randn(1, 2, 3, 4)
    out = B.to_numpy(nn.Upsample(2).forward(x))
    ref = np.kron(B.to_numpy(x), np.ones((1, 1, 2, 2)))
    np.testing.assert_array_equal(out, ref)


def test_state_dict_roundtrip(tmp_path):
    net = nn.Sequential(nn.Conv2d(3, 4, 3, 1, 1, seed=1), nn.BatchNorm2d(4), nn.Linear(4, 2, seed=2))
    net.layers[1].running_mean += 0.5
    path = tmp_path / "w.npz"
    net.save(path)
    net2 = nn.Sequential(nn.Conv2d(3, 4, 3, 1, 1, seed=9), nn.BatchNorm2d(4), nn.Linear(4, 2, seed=8))
    net2.load(path)
    for (k, a), (_, b) in zip(net.state_dict().items(), net2.state_dict().items()):
        np.testing.assert_array_equal(a, b, err_msg=k)
