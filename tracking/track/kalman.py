"""Constant-velocity Kalman filter for player boxes, batched over tracks.

State of a track (pixels, and pixels per frame):

    x = (cx, cy, w, h, vx, vy, vw, vh)

the box centre and size and their rates of change. A detection measures the
first four: z = H x + r with H = [I 0].

Motion model: constant velocity with a random acceleration that is constant
within one frame and independent between frames ("piecewise constant white
acceleration", Bar-Shalom, Li & Kirubarajan 2001, §6.3.3). Per coordinate,
with dt = 1 frame,

    p' = p + v + a/2,    v' = v + a,    a ~ N(0, q^2),

so x' = F x + G a with F = [[I, I], [0, I]] and G = [[I/2], [I]], and the
process noise is Q = G diag(q^2) G^T, i.e. per coordinate
Q[p, p] = q^2/4, Q[p, v] = q^2/2, Q[v, v] = q^2.

The acceleration scale follows the size of the player in the image, i.e. the
distance to the camera: q = h * (std_acc, std_acc, std_acc_size, std_acc_size).
The height is used for all four because it is steady from frame to frame,
unlike the width, which swings with arms and legs. On the SoccerTrack v2
validation GT the frame-to-frame second difference of the box centre has a
standard deviation of about 0.02 h, both horizontally and vertically, but that
includes the annotators' box jitter. With noisy detections the tracker works
best with a four times smaller std_acc (0.005, tuned in docs/tracking_v0.md):
the filter then trusts constant velocity over a few frames and treats most
frame-to-frame box motion as measurement noise, which gives steadier velocities
for bridging missed frames. The class defaults below are the GT-derived values;
the tracker passes its own (TrackerConfig).

Measurement noise: detector box errors grow with the box side along each
axis, R = diag((std_meas * (w, h, w, h))^2), evaluated at the predicted box.

Initialisation from the first detection z: x = (z, 0), P = diag of
(2 * std_meas * (w, h, w, h))^2 for the box and (std_vel0 * h)^2 for the
velocities (unknown, of the order of a tenth of the height per frame).

The update uses the Joseph form P = (I - KH) P (I - KH)^T + K R K^T, which
keeps P symmetric positive definite. All functions take and return stacked
arrays, mean (N, 8) and cov (N, 8, 8), so a frame costs a few NumPy calls
whatever the number of tracks.
"""
import numpy as np


class BoxKalmanFilter:
    def __init__(self, std_acc=0.02, std_acc_size=0.02, std_meas=0.05, std_vel0=0.1):
        self.std_acc = std_acc
        self.std_acc_size = std_acc_size
        self.std_meas = std_meas
        self.std_vel0 = std_vel0
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)

    @staticmethod
    def _size(boxes):
        """(N, 4) scale per measured coordinate: (w, h, w, h)."""
        return np.stack([boxes[:, 2], boxes[:, 3], boxes[:, 2], boxes[:, 3]], axis=1)

    def initiate(self, z):
        """New tracks from detections z (N, 4) = (cx, cy, w, h)."""
        z = np.asarray(z, dtype=float).reshape(-1, 4)
        n = len(z)
        mean = np.zeros((n, 8))
        mean[:, :4] = z
        std = np.concatenate([2 * self.std_meas * self._size(z), self.std_vel0 * np.repeat(z[:, 3:4], 4, axis=1)], axis=1)
        cov = np.zeros((n, 8, 8))
        i = np.arange(8)
        cov[:, i, i] = std ** 2
        return mean, cov

    def process_noise(self, mean):
        """Q (N, 8, 8) for the current states (see module docstring)."""
        h = mean[:, 3:4]
        q2 = (h * np.array([self.std_acc, self.std_acc, self.std_acc_size, self.std_acc_size])) ** 2
        Q = np.zeros((len(mean), 8, 8))
        i = np.arange(4)
        Q[:, i, i] = q2 / 4
        Q[:, i, i + 4] = q2 / 2
        Q[:, i + 4, i] = q2 / 2
        Q[:, i + 4, i + 4] = q2
        return Q

    def predict(self, mean, cov):
        """One frame ahead: x' = F x, P' = F P F^T + Q."""
        Q = self.process_noise(mean)
        return mean @ self.F.T, self.F @ cov @ self.F.T + Q

    def project(self, mean, cov):
        """Predicted measurement and its covariance: H x, S = H P H^T + R."""
        R = (self.std_meas * self._size(mean[:, :4])) ** 2
        S = cov[:, :4, :4].copy()
        i = np.arange(4)
        S[:, i, i] += R
        return mean[:, :4], S, R

    def update(self, mean, cov, z):
        """Correct the states with their matched detections z (N, 4)."""
        z = np.asarray(z, dtype=float).reshape(-1, 4)
        zp, S, R = self.project(mean, cov)
        # K = P H^T S^-1, computed as K^T = S^-1 (H P) since S and P are symmetric
        K = np.linalg.solve(S, cov[:, :4, :]).transpose(0, 2, 1)          # (N, 8, 4)
        mean = mean + np.einsum("nij,nj->ni", K, z - zp)
        A = np.broadcast_to(np.eye(8), cov.shape).copy()
        A[:, :, :4] -= K                                                  # I - K H
        cov = A @ cov @ A.transpose(0, 2, 1) + (K * R[:, None, :]) @ K.transpose(0, 2, 1)
        return mean, cov
