"""Tests for tracking.track.kalman: the batched filter against textbook formulas,
and its statistical consistency on data simulated from its own model."""
import numpy as np
import pytest

from tracking.track.kalman import BoxKalmanFilter

H = np.hstack([np.eye(4), np.zeros((4, 4))])


def random_spd(rng, n=8):
    a = rng.normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def test_predict_matches_formula():
    kf = BoxKalmanFilter(std_acc=0.03, std_acc_size=0.01)
    mean = np.array([[100.0, 200.0, 20.0, 50.0, 3.0, -1.0, 0.5, 0.2]])
    cov = random_spd(np.random.default_rng(0))[None]
    m2, c2 = kf.predict(mean, cov)
    assert m2[0] == pytest.approx([103.0, 199.0, 20.5, 50.2, 3.0, -1.0, 0.5, 0.2])
    F = np.eye(8)
    F[:4, 4:] = np.eye(4)
    q = 50.0 * np.array([0.03, 0.03, 0.01, 0.01])               # acceleration std, proportional to h
    G = np.vstack([np.eye(4) / 2, np.eye(4)])
    Q = G @ np.diag(q ** 2) @ G.T
    assert c2[0] == pytest.approx(F @ cov[0] @ F.T + Q)


def test_update_matches_textbook():
    rng = np.random.default_rng(1)
    kf = BoxKalmanFilter(std_meas=0.07)
    mean = np.array([[100.0, 200.0, 20.0, 50.0, 3.0, -1.0, 0.0, 0.0]])
    cov = random_spd(rng)[None]
    z = np.array([[104.0, 197.0, 22.0, 48.0]])
    m2, c2 = kf.update(mean, cov, z)
    R = np.diag((0.07 * np.array([20.0, 50.0, 20.0, 50.0])) ** 2)
    P = cov[0]
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
    assert m2[0] == pytest.approx(mean[0] + K @ (z[0] - H @ mean[0]))
    assert c2[0] == pytest.approx((np.eye(8) - K @ H) @ P, rel=1e-9, abs=1e-9)   # = Joseph form for the optimal K
    assert np.allclose(c2[0], c2[0].T) and np.all(np.linalg.eigvalsh(c2[0]) > 0)


def test_batched_equals_one_by_one():
    rng = np.random.default_rng(2)
    kf = BoxKalmanFilter()
    n = 6
    mean = np.c_[rng.uniform(0, 1000, (n, 2)), rng.uniform(10, 30, n), rng.uniform(30, 80, n), rng.normal(0, 2, (n, 4))]
    cov = np.stack([random_spd(rng) for _ in range(n)])
    z = mean[:, :4] + rng.normal(0, 2, (n, 4))
    mb, cb = kf.update(*kf.predict(mean, cov), z)
    for i in range(n):
        mi, ci = kf.update(*kf.predict(mean[i:i + 1], cov[i:i + 1]), z[i:i + 1])
        assert mb[i] == pytest.approx(mi[0]) and cb[i] == pytest.approx(ci[0])


def test_velocity_converges_on_clean_motion():
    kf = BoxKalmanFilter()
    true_v = np.array([4.0, -1.5, 0.0, 0.0])
    box = np.array([200.0, 300.0, 20.0, 50.0])
    mean, cov = kf.initiate(box[None])
    for k in range(1, 40):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, (box + k * true_v)[None])
    assert mean[0, 4:] == pytest.approx(true_v, abs=0.05)
    assert mean[0, :4] == pytest.approx(box + 39 * true_v, abs=0.05)


def test_consistency_on_simulated_model():
    """Simulate boxes that move exactly as the filter assumes (white acceleration
    proportional to h, measurement noise proportional to the box side) and check
    that innovations and errors have the covariances the filter claims:
    mean NIS ~ 4 (chi-square, 4 dof) and mean NEES ~ 8 (8 dof)."""
    rng = np.random.default_rng(3)
    kf = BoxKalmanFilter(std_acc=0.02, std_acc_size=0.002, std_meas=0.05)
    n, steps = 400, 40
    x = np.zeros((n, 8))
    x[:, :4] = np.array([1500.0, 400.0, 20.0, 50.0]) + rng.normal(0, 1, (n, 4)) * [500, 150, 2, 5]
    x[:, 4:6] = rng.normal(0, 2, (n, 2))
    P0 = np.diag([4.0, 4.0, 1.0, 4.0, 4.0, 4.0, 0.01, 0.01])
    mean = x + rng.multivariate_normal(np.zeros(8), P0, n)
    cov = np.repeat(P0[None], n, axis=0)
    F = kf.F
    nis, nees = [], []
    for _ in range(steps):
        q = x[:, 3:4] * np.array([0.02, 0.02, 0.002, 0.002])
        a = rng.normal(size=(n, 4)) * q
        x = x @ F.T
        x[:, :4] += a / 2
        x[:, 4:] += a
        mean, cov = kf.predict(mean, cov)
        zp, S, _ = kf.project(mean, cov)
        side = np.c_[x[:, 2], x[:, 3], x[:, 2], x[:, 3]]
        z = x[:, :4] + rng.normal(size=(n, 4)) * 0.05 * side
        v = z - zp
        nis.append(np.einsum("ni,nij,nj->n", v, np.linalg.inv(S), v))
        mean, cov = kf.update(mean, cov, z)
        e = x - mean
        nees.append(np.einsum("ni,nij,nj->n", e, np.linalg.inv(cov), e))
    assert np.mean(nis) == pytest.approx(4.0, abs=0.2)
    assert np.mean(nees) == pytest.approx(8.0, abs=0.4)
    # and the negative control: a filter that underestimates the measurement noise 3x is flagged
    kf_bad = BoxKalmanFilter(std_acc=0.02, std_acc_size=0.002, std_meas=0.05 / 3)
    rng = np.random.default_rng(3)
    x = np.zeros((n, 8))
    x[:, :4] = np.array([1500.0, 400.0, 20.0, 50.0])
    mean, cov = x.copy(), np.repeat(P0[None], n, axis=0)
    bad = []
    for _ in range(steps):
        x = x @ F.T
        mean, cov = kf_bad.predict(mean, cov)
        zp, S, _ = kf_bad.project(mean, cov)
        side = np.c_[x[:, 2], x[:, 3], x[:, 2], x[:, 3]]
        z = x[:, :4] + rng.normal(size=(n, 4)) * 0.05 * side
        v = z - zp
        bad.append(np.einsum("ni,nij,nj->n", v, np.linalg.inv(S), v))
        mean, cov = kf_bad.update(mean, cov, z)
    assert np.mean(bad[10:]) > 8.0
