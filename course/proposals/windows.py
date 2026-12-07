"""Geometry windows (design m3 §2.2): foot points on a grid whose spacing follows the camera prior, and at each
foot point the prior box at three scales.

Grid. Rows are placed so that two neighbouring rows are at most f_y h_p apart everywhere along them: with
h_row(y) = min over the columns of h_p(x, y), the rows sit where integral dy / (f_y h_row(y)), taken from the
lowest valid row upwards, crosses k + 1/2. Along each row the columns sit where integral dx / (f_x kappa
h_p(x, y)) crosses k + 1/2. So a player of exactly the prior size is at most half a step from the nearest
foot point in each direction, and (design §2.2) every such player has a window at IoU >= 0.695 for
f_x = 0.25, f_y = 0.125.

The prior is a quadratic fitted on the foot points of its samples; beyond them it can turn (on the first
cameras: heights falling again towards the bottom of the frame or towards its corners, or rising above the
far touchline). So the windows use it held constant beyond the box of the fitted foot points (Clamped), take
foot rows from MARGIN H above the highest fitted foot down to the bottom of the frame, and drop foot points
whose prior height is below H_MIN px.

Boxes: (x - kappa h / 2, y - h, x + kappa h / 2, y) with h = h_p(x, y) e^s, s in (-DELTA, 0, DELTA): the
scales keep the feet where they are.
"""
import numpy as np

KAPPA = 0.43
DELTA = 0.15
FX, FY = 0.25, 0.125
H_MIN = 12.0
MARGIN = 0.1
N_COLS = 33              # columns at which the prior is sampled for h_row


class Clamped:
    """A camera prior (course/hog/prior.CameraPrior) held constant beyond the foot points it was fitted on,
    [x_lo, x_hi] x [y_lo, y_hi]: h(x, y) = prior.h(clip(x, x_lo, x_hi), clip(y, y_lo, y_hi))."""

    def __init__(self, prior, x_range, y_range):
        self.prior = prior
        (self.x_lo, self.x_hi), (self.y_lo, self.y_hi) = map(float, x_range), map(float, y_range)
        self.s, self.W, self.H = prior.s, prior.W, prior.H

    def h(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
        return self.prior.h(np.clip(x, self.x_lo, self.x_hi), np.clip(y, self.y_lo, self.y_hi))


def prior_box(x, y, h, kappa=KAPPA):
    x, y, h = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(h, np.float64))
    return np.stack([x - kappa * h / 2, y - h, x + kappa * h / 2, y], -1)


def valid_rows(prior, W, H, h_min=H_MIN, n_cols=N_COLS):
    """(y_lo, y_hi): the foot rows the windows use (module docstring), or None."""
    y0 = max(0.0, getattr(prior, "y_lo", 0.0) - MARGIN * H)
    ys = np.arange(np.floor(y0), H + 1, dtype=np.float64)
    xs = np.linspace(0, W, n_cols)
    ok = prior.h(*np.broadcast_arrays(xs[None, :], ys[:, None])).max(1) >= h_min
    if not ok.any():
        return None
    return float(ys[ok].min()), float(ys[ok].max())


def _steps(density, lo):
    """Positions where the running integral of `density` (sampled at unit steps from lo) crosses k + 1/2."""
    c = np.cumsum(density)
    k = np.arange(0.5, c[-1], 1.0) if len(c) and c[-1] > 0.5 else np.zeros(0)
    return lo + np.searchsorted(c, k).astype(np.float64)


def foot_grid(prior, W, H, fx=FX, fy=FY, kappa=KAPPA, h_min=H_MIN):
    """(x, y) arrays of the foot points of one camera."""
    rng = valid_rows(prior, W, H, h_min)
    if rng is None:
        return np.zeros(0), np.zeros(0)
    y_lo, y_hi = rng
    xs = np.linspace(0, W, N_COLS)
    ys_dense = np.arange(y_lo, y_hi + 1, dtype=np.float64)
    hh = prior.h(*np.broadcast_arrays(xs[None, :], ys_dense[:, None]))
    h_row = np.where(hh >= h_min, hh, np.inf).min(1)
    h_row = np.where(np.isfinite(h_row), h_row, h_min)
    rows = _steps((1.0 / (fy * h_row))[::-1], 0.0)          # from the bottom row up
    rows = y_hi - rows
    X, Y = [], []
    xd = np.arange(0, W + 1, dtype=np.float64)
    for y in rows:
        hx = np.maximum(prior.h(xd, np.full_like(xd, y)), h_min)
        cols = _steps(1.0 / (fx * kappa * hx), 0.0)
        cols = cols[prior.h(cols, np.full_like(cols, y)) >= h_min]
        X.append(cols)
        Y.append(np.full(len(cols), y))
    return (np.concatenate(X), np.concatenate(Y)) if X else (np.zeros(0), np.zeros(0))


def geometry_windows(prior, W, H, fx=FX, fy=FY, kappa=KAPPA, scales=(-DELTA, 0.0, DELTA), h_min=H_MIN):
    """(boxes (n, 4) float32, scale index (n,) int8): every foot point at every scale."""
    x, y = foot_grid(prior, W, H, fx, fy, kappa, h_min)
    if not len(x):
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int8)
    h = prior.h(x, y)
    boxes = [prior_box(x, y, h * np.exp(s), kappa) for s in scales]
    idx = [np.full(len(x), k, np.int8) for k in range(len(scales))]
    return np.concatenate(boxes).astype(np.float32), np.concatenate(idx)
