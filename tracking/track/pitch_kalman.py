"""Constant-velocity Kalman filter on the pitch plane, batched over tracks.

State of a track (metres, metres per second):

    x = (px, py, vx, vy)

the player's feet on the pitch and their velocity. A detection measures the position, z = H x + r with
H = [I 0], and every detection brings its own covariance R (N, 2, 2): the camera model maps the image error of
the foot point onto the pitch (ground.py), so a far player's depth error is large and a near player's small.

Time is in seconds: predict(dt) moves every state dt ahead, so the same filter runs at 25, 12.5 or 5
updates a second, or with uneven gaps, without rescaling anything.

Motion: a random acceleration, per axis independent, in one of two forms (Bar-Shalom, Li & Kirubarajan,
Estimation with Applications to Tracking and Navigation, 2001, §6.2.2 and §6.3.3):

  "cwna"  continuous white-noise acceleration with power spectral density q (m^2/s^3):
              Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]].
          Two steps of dt give exactly the covariance of one step of 2 dt, so the model does not depend on the
          update rate. The velocity's std grows by sqrt(q t) over a time t: q = 4 m^2/s^3 lets a player's
          velocity change by about 2 m/s within one second (an acceleration of about 2 m/s^2 held for 1 s).
  "dwna"  an acceleration that is constant within an update and independent between updates, std sigma_a
          (m/s^2): Q = sigma_a^2 [[dt^4/4, dt^3/2], [dt^3/2, dt^2]] (the model of kalman.py, in seconds).

Initialisation from a first detection z with covariance R: x = (z, 0), P = diag(R, vel0^2 I).

The update uses the Joseph form P = (I - KH) P (I - KH)^T + K R K^T, which keeps P symmetric positive
definite. All 2 x 2 inverses are written out (adjugate over determinant), so a frame costs a fixed number of
NumPy calls whatever the number of tracks and detections.
"""
import numpy as np

MOTION_MODELS = ("cwna", "dwna")


def inv2(S):
    """Inverse and determinant of stacked 2 x 2 matrices (..., 2, 2)."""
    a, b, c, d = S[..., 0, 0], S[..., 0, 1], S[..., 1, 0], S[..., 1, 1]
    det = a * d - b * c
    inv = np.empty_like(S)
    inv[..., 0, 0], inv[..., 0, 1], inv[..., 1, 0], inv[..., 1, 1] = d, -b, -c, a
    return inv / det[..., None, None], det


class PitchKalman:
    def __init__(self, acc=4.0, motion="cwna", vel0=3.0):
        if motion not in MOTION_MODELS:
            raise ValueError(f"motion must be one of {MOTION_MODELS}, not {motion!r}")
        self.acc, self.motion, self.vel0 = float(acc), motion, float(vel0)

    def initiate(self, z, R):
        """New tracks from detections z (N, 2) with covariances R (N, 2, 2)."""
        z = np.asarray(z, dtype=float).reshape(-1, 2)
        n = len(z)
        mean = np.zeros((n, 4))
        mean[:, :2] = z
        cov = np.zeros((n, 4, 4))
        cov[:, :2, :2] = np.asarray(R, dtype=float).reshape(n, 2, 2)
        cov[:, 2, 2] = cov[:, 3, 3] = self.vel0 ** 2
        return mean, cov

    def process_noise(self, dt):
        """Q (N, 4, 4) for time steps dt (N,), seconds (see the module docstring)."""
        dt = np.asarray(dt, dtype=float).reshape(-1)
        if self.motion == "cwna":
            qpp, qpv, qvv = self.acc * dt ** 3 / 3, self.acc * dt ** 2 / 2, self.acc * dt
        else:
            s2 = self.acc ** 2
            qpp, qpv, qvv = s2 * dt ** 4 / 4, s2 * dt ** 3 / 2, s2 * dt ** 2
        Q = np.zeros((len(dt), 4, 4))
        for i in range(2):
            Q[:, i, i] = qpp
            Q[:, i, i + 2] = Q[:, i + 2, i] = qpv
            Q[:, i + 2, i + 2] = qvv
        return Q

    def predict(self, mean, cov, dt):
        """dt seconds ahead (a scalar or one per track): x' = F x, P' = F P F^T + Q."""
        n = len(mean)
        dt = np.broadcast_to(np.asarray(dt, dtype=float), (n,))
        F = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        F[:, 0, 2] = F[:, 1, 3] = dt
        mean = np.einsum("nij,nj->ni", F, mean)
        cov = F @ cov @ F.transpose(0, 2, 1) + self.process_noise(dt)
        return mean, cov

    def update(self, mean, cov, z, R):
        """Correct the states with their matched detections z (N, 2), covariances R (N, 2, 2)."""
        z = np.asarray(z, dtype=float).reshape(-1, 2)
        R = np.asarray(R, dtype=float).reshape(-1, 2, 2)
        Sinv, _ = inv2(cov[:, :2, :2] + R)
        K = cov[:, :, :2] @ Sinv                                          # (N, 4, 2) = P H^T S^-1
        mean = mean + np.einsum("nij,nj->ni", K, z - mean[:, :2])
        A = np.broadcast_to(np.eye(4), cov.shape).copy()
        A[:, :, :2] -= K                                                  # I - K H
        cov = A @ cov @ A.transpose(0, 2, 1) + K @ R @ K.transpose(0, 2, 1)
        return mean, cov

    def update_velocity(self, mean, cov, v, R):
        """Correct the states with measured velocities v (N, 2) m/s, covariances R (N, 2, 2): H = [0 I]
        (motion vectors between detections, motion.py)."""
        v = np.asarray(v, dtype=float).reshape(-1, 2)
        R = np.asarray(R, dtype=float).reshape(-1, 2, 2)
        Sinv, _ = inv2(cov[:, 2:, 2:] + R)
        K = cov[:, :, 2:] @ Sinv                                          # (N, 4, 2) = P H^T S^-1
        mean = mean + np.einsum("nij,nj->ni", K, v - mean[:, 2:])
        A = np.broadcast_to(np.eye(4), cov.shape).copy()
        A[:, :, 2:] -= K                                                  # I - K H
        cov = A @ cov @ A.transpose(0, 2, 1) + K @ R @ K.transpose(0, 2, 1)
        return mean, cov

    @staticmethod
    def distances(mean, cov, z, R):
        """For every track i and detection j: the squared Mahalanobis distance d2 (n, m) of the innovation
        z_j - H x_i under S_ij = H P_i H^T + R_j, and log det S_ij (n, m)."""
        nu = np.asarray(z, dtype=float)[None, :, :] - mean[:, None, :2]          # (n, m, 2)
        S = cov[:, None, :2, :2] + np.asarray(R, dtype=float)[None, :, :, :]      # (n, m, 2, 2)
        Sinv, det = inv2(S)
        d2 = np.einsum("nmi,nmij,nmj->nm", nu, Sinv, nu)
        return d2, np.log(np.maximum(det, 1e-300))
