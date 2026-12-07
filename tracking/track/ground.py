"""Image boxes onto the pitch plane and back: the measurement model of the pitch-plane tracker.

A player stands on the pitch at the bottom centre of his box, the foot point (u, v) = (x + w/2, y + h). The
camera model maps it to the ground, (X, Y) = g(u, v), metres. Any camera object with these two methods works:

    camera.ground(px)  (N, 2) image px -> (N, 2) or (N, 3) ground points (Z = 0), NaN where the ray misses
    camera.project(P)  (N, 3) world points -> (N, 2) image px

(tracking.pitch.camera.Camera has both; train/events/soccertrack.py wraps SoccerTrack v2's calibration.)

Measurement noise. A detector's foot point errs by about a fixed fraction of the box: std meas_u * w across and
meas_v * h along the image's vertical. On the ground that error becomes R = J diag((meas_u w)^2, (meas_v h)^2) J^T
with J = dg/d(u, v), the camera's Jacobian at the foot point, taken by central differences of `ground` (eps px),
so any camera model works without its own derivatives. Far from the camera one pixel covers more pitch, mostly
in depth, and R grows and turns accordingly.

Output boxes: a track's filtered ground point goes back through `project` to its foot pixel, and the box is
drawn up from it with the track's own (smoothed) size: (u - w/2, v - h, w, h).
"""
import numpy as np


def foot_points(boxes):
    """Bottom centres (N, 2) of boxes (N, 4) [x, y, w, h] (top-left corner and size)."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.c_[b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3]]


def to_ground(camera, px):
    """Ground points (N, 2) of image points px (N, 2)."""
    g = np.asarray(camera.ground(np.asarray(px, dtype=float).reshape(-1, 2)), dtype=float)
    return g[:, :2]


def ground_jacobian(camera, px, eps=0.5):
    """d(X, Y) / d(u, v) (N, 2, 2) at image points px (N, 2), by central differences of camera.ground."""
    px = np.asarray(px, dtype=float).reshape(-1, 2)
    n = len(px)
    du, dv = np.array([eps, 0.0]), np.array([0.0, eps])
    pts = np.concatenate([px + du, px - du, px + dv, px - dv])
    g = to_ground(camera, pts)
    J = np.empty((n, 2, 2))
    J[:, :, 0] = (g[:n] - g[n:2 * n]) / (2 * eps)
    J[:, :, 1] = (g[2 * n:3 * n] - g[3 * n:]) / (2 * eps)
    return J


def measurements(camera, boxes, meas_u, meas_v, eps=0.5, points=None):
    """Ground positions z (N, 2) and their covariances R (N, 2, 2) of the foot points of boxes (N, 4)
    [x, y, w, h], and a mask (N,) of the boxes whose foot point has a finite ground point. points (N, 2), when
    given, are the image points measured instead of the boxes' bottom centres (a detector that regresses the
    ground point, halisaha/nets/student.py); the noise still scales with the box."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    feet = foot_points(b) if points is None else np.asarray(points, dtype=float).reshape(-1, 2)
    if len(feet) != len(b):
        raise ValueError(f"{len(feet)} points for {len(b)} boxes")
    z = to_ground(camera, feet)
    J = ground_jacobian(camera, feet, eps)
    s = np.stack([np.maximum(b[:, 2], 1.0) * meas_u, np.maximum(b[:, 3], 1.0) * meas_v], axis=1) ** 2
    R = (J * s[:, None, :]) @ J.transpose(0, 2, 1)
    ok = np.isfinite(z).all(1) & np.isfinite(R).all((1, 2))
    return z, R, ok


def project_ground(camera, xy):
    """Image px (N, 2) of ground points xy (N, 2)."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return np.asarray(camera.project(np.c_[xy, np.zeros(len(xy))]), dtype=float).reshape(-1, 2)


def boxes_from_ground(camera, xy, wh):
    """Boxes (N, 4) [x, y, w, h] standing on the ground points xy (N, 2) with sizes wh (N, 2) px."""
    feet = project_ground(camera, xy)
    wh = np.asarray(wh, dtype=float).reshape(-1, 2)
    return np.c_[feet[:, 0] - wh[:, 0] / 2, feet[:, 1] - wh[:, 1], wh]


class PlaneCamera:
    """The identity 'camera': image px are already pitch coordinates times `scale` (tests, and the tracker on
    a plane where the caller has done the mapping)."""

    def __init__(self, scale=1.0):
        self.scale = float(scale)

    def ground(self, px):
        return np.asarray(px, dtype=float).reshape(-1, 2) / self.scale

    def project(self, P):
        return np.asarray(P, dtype=float).reshape(-1, 3)[:, :2] * self.scale
