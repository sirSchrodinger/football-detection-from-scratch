"""IoU-type box losses: 1 - IoU, -ln IoU (UnitBox), GIoU (Rezatofighi et al.),
on corner boxes and through the three decodings we use (R-CNN deltas, FCOS/UnitBox
distances with exp, and the geometry-anchored decoding of geometry_regression.md).

Derivations: docs/methods/gradients.md section 9. min/max switch at ties, so
every compared pair of coordinates, and every intersection width/height, is kept
at least 1e-3 away from equality (step 1e-6). Run:
python docs/methods/checks/check_iou.py
"""
import numpy as np

from fd import HEADER, away_from, check_terms, row


def iou_parts(p, g):
    """I, U, C and their partial derivatives w.r.t. p = (x1, y1, x2, y2), shape (N, 4)."""
    x1, y1, x2, y2 = p.T
    gx1, gy1, gx2, gy2 = g.T
    wp, hp = x2 - x1, y2 - y1
    Ap, Ag = wp * hp, (gx2 - gx1) * (gy2 - gy1)
    iw_r = np.minimum(x2, gx2) - np.maximum(x1, gx1)
    ih_r = np.minimum(y2, gy2) - np.maximum(y1, gy1)
    iw, ih = np.maximum(iw_r, 0), np.maximum(ih_r, 0)
    I = iw * ih
    U = Ap + Ag - I
    cw = np.maximum(x2, gx2) - np.minimum(x1, gx1)
    ch = np.maximum(y2, gy2) - np.minimum(y1, gy1)
    C = cw * ch
    mw, mh = (iw_r > 0).astype(float), (ih_r > 0).astype(float)
    dI = np.stack([-ih * mw * (x1 > gx1), -iw * mh * (y1 > gy1),
                   ih * mw * (x2 < gx2), iw * mh * (y2 < gy2)], 1)
    dAp = np.stack([-hp, -wp, hp, wp], 1)
    dU = dAp - dI
    dC = np.stack([-ch * (x1 < gx1), -cw * (y1 < gy1), ch * (x2 > gx2), cw * (y2 > gy2)], 1)
    return I, U, C, dI, dU, dC


def loss_iou(p, g):
    """L = 1 - I/U;  dL = -(dI U - I dU) / U^2."""
    I, U, C, dI, dU, dC = iou_parts(p, g)
    return 1 - I / U, -(dI * U[:, None] - I[:, None] * dU) / U[:, None] ** 2


def loss_lniou(p, g):
    """L = -ln(I/U) = -ln I + ln U;  dL = -dI/I + dU/U   (needs I > 0)."""
    I, U, C, dI, dU, dC = iou_parts(p, g)
    return -np.log(I / U), -dI / I[:, None] + dU / U[:, None]


def loss_giou(p, g):
    """L = 1 - GIoU = 2 - I/U - U/C;  dL = -(dI U - I dU)/U^2 - (dU C - U dC)/C^2."""
    I, U, C, dI, dU, dC = iou_parts(p, g)
    I_, U_, C_ = I[:, None], U[:, None], C[:, None]
    return 2 - I / U - U / C, -(dI * U_ - I_ * dU) / U_ ** 2 - (dU * C_ - U_ * dC) / C_ ** 2


def loss_diou(p, g):
    """Zheng et al. (2020) eq. 7: L = 1 - IoU + rho^2(b, b_gt) / c^2, rho = distance of the box
    centres, c = diagonal of the smallest enclosing box.
    d rho^2/dx1 = d rho^2/dx2 = (xc - xc_gt) (same for y);  d c^2/dx1 = -2 cw [x1 < gx1],
    d c^2/dx2 = 2 cw [x2 > gx2];  dL = -(dI U - I dU)/U^2 + (d rho^2 c^2 - rho^2 d c^2)/c^4."""
    I, U, C, dI, dU, dC = iou_parts(p, g)
    x1, y1, x2, y2 = p.T
    gx1, gy1, gx2, gy2 = g.T
    ex, ey = (x1 + x2 - gx1 - gx2) / 2, (y1 + y2 - gy1 - gy2) / 2
    rho2 = ex * ex + ey * ey
    cw = np.maximum(x2, gx2) - np.minimum(x1, gx1)
    ch = np.maximum(y2, gy2) - np.minimum(y1, gy1)
    c2 = cw * cw + ch * ch
    drho = np.stack([ex, ey, ex, ey], 1)
    dc2 = np.stack([-2 * cw * (x1 < gx1), -2 * ch * (y1 < gy1), 2 * cw * (x2 > gx2), 2 * ch * (y2 > gy2)], 1)
    I_, U_ = I[:, None], U[:, None]
    grad = -(dI * U_ - I_ * dU) / U_ ** 2 + (drho * c2[:, None] - rho2[:, None] * dc2) / c2[:, None] ** 2
    return 1 - I / U + rho2 / c2, grad


def unitbox(x, xg):
    """UnitBox (Yu et al. 2016) Algorithm 1 and eq. 7, distances (t, b, l, r) > 0 from a
    pixel inside the ground truth. dL/dx = (1/U) grad X - (U + I)/(U I) grad I, with
    dX/dt = dX/db = l + r, dX/dl = dX/dr = t + b,
    dI/dt = Iw [t < t~], dI/db = Iw [b < b~], dI/dl = Ih [l < l~], dI/dr = Ih [r < r~]."""
    t, b, l, r = x.T
    tg, bg, lg, rg = xg.T
    X = (t + b) * (l + r)
    Xg = (tg + bg) * (lg + rg)
    Ih = np.minimum(t, tg) + np.minimum(b, bg)
    Iw = np.minimum(l, lg) + np.minimum(r, rg)
    I = Ih * Iw
    U = X + Xg - I
    gX = np.stack([l + r, l + r, t + b, t + b], 1)
    gI = np.stack([Iw * (t < tg), Iw * (b < bg), Ih * (l < lg), Ih * (r < rg)], 1)
    grad = gX / U[:, None] - ((U + I) / (U * I))[:, None] * gI
    return -np.log(I / U), grad


def rcnn_decode(d, P):
    """R-CNN eqs. 1-4: Gx = Pw dx + Px, Gy = Ph dy + Py, Gw = Pw e^dw, Gh = Ph e^dh -> corners."""
    Px, Py, Pw, Ph = P.T
    gx, gy = Px + Pw * d[:, 0], Py + Ph * d[:, 1]
    gw, gh = Pw * np.exp(d[:, 2]), Ph * np.exp(d[:, 3])
    return np.stack([gx - gw / 2, gy - gh / 2, gx + gw / 2, gy + gh / 2], 1), gw, gh


def giou_through_rcnn(d, P, g):
    """dL/ddx = Pw (L_x1 + L_x2), dL/ddy = Ph (L_y1 + L_y2),
    dL/ddw = Gw/2 (L_x2 - L_x1), dL/ddh = Gh/2 (L_y2 - L_y1)."""
    box, gw, gh = rcnn_decode(d, P)
    L, gb = loss_giou(box, g)
    Pw, Ph = P[:, 2], P[:, 3]
    gd = np.stack([Pw * (gb[:, 0] + gb[:, 2]), Ph * (gb[:, 1] + gb[:, 3]),
                   gw / 2 * (gb[:, 2] - gb[:, 0]), gh / 2 * (gb[:, 3] - gb[:, 1])], 1)
    return L, gd


def geo_decode(d, A, kappa=0.41):
    """Geometry-anchored decoding (geometry_regression.md, section b). Anchor A = (xa, ya, hp):
    foot point of the cell and prior height h_prior(ya), a constant for the network.
    xc = xa + wp dx,  yf = ya + hp dy,  h = hp e^dh,  w = kappa h e^dr,  wp = kappa hp.
    Box = (xc - w/2, yf - h, xc + w/2, yf)."""
    xa, ya, hp = A.T
    wp = kappa * hp
    xc, yf = xa + wp * d[:, 0], ya + hp * d[:, 1]
    h = hp * np.exp(d[:, 2])
    w = kappa * h * np.exp(d[:, 3])
    return np.stack([xc - w / 2, yf - h, xc + w / 2, yf], 1), w, h, wp


def giou_through_geo(d, A, g):
    """dL/ddx = wp (L_x1 + L_x2), dL/ddy = hp (L_y1 + L_y2),
    dL/ddh = -h L_y1 + w/2 (L_x2 - L_x1), dL/ddr = w/2 (L_x2 - L_x1)."""
    box, w, h, wp = geo_decode(d, A)
    L, gb = loss_giou(box, g)
    hp = A[:, 2]
    gd = np.stack([wp * (gb[:, 0] + gb[:, 2]), hp * (gb[:, 1] + gb[:, 3]),
                   -h * gb[:, 1] + w / 2 * (gb[:, 2] - gb[:, 0]), w / 2 * (gb[:, 2] - gb[:, 0])], 1)
    return L, gd


M4_R, M4_H, M4_KAPPA = 4, 48.0, 0.43    # course/centernet/model.py: stride, H_ANCHOR, KAPPA (copied, not imported)


def m4_decode(v, ij):
    """Method-4 decoding at the centre cell (giou_decoded.md section 2), v = (dx, dy, t_h, t_r), ij = cells (i, j):
    h = H e^t_h,  w = kappa h e^t_r,  cx = (i + dx) R,  cy = (j + dy) R.  Box = (cx - w/2, cy - h/2, cx + w/2, cy + h/2)."""
    h = M4_H * np.exp(v[:, 2])
    w = M4_KAPPA * h * np.exp(v[:, 3])
    cx, cy = (ij[:, 0] + v[:, 0]) * M4_R, (ij[:, 1] + v[:, 1]) * M4_R
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1), w, h


def giou_through_m4(v, ij, g, keep_tr=True):
    """dL/ddx = R (L_x1 + L_x2), dL/ddy = R (L_y1 + L_y2), dL/dt_r = w/2 (L_x2 - L_x1),
    dL/dt_h = h/2 (L_y2 - L_y1) + w/2 (L_x2 - L_x1)   (t_h reaches w too: w = kappa h e^t_r).
    keep_tr=False is the negative control's mistake: w treated as if it did not depend on t_r."""
    box, w, h = m4_decode(v, ij)
    L, gb = loss_giou(box, g)
    d_tr = w / 2 * (gb[:, 2] - gb[:, 0])
    gd = np.stack([M4_R * (gb[:, 0] + gb[:, 2]), M4_R * (gb[:, 1] + gb[:, 3]),
                   h / 2 * (gb[:, 3] - gb[:, 1]) + d_tr, d_tr if keep_tr else 0 * d_tr], 1)
    return L, gd


def m4_case(rng, n=60):
    """Overlapping method-4 pairs: cells, targets (dx, dy, t_h, t_r) and predictions near them, away from ties."""
    ij = rng.integers(5, 60, (n, 2)).astype(float)
    t = np.c_[rng.uniform(0, 1, (n, 2)), rng.normal(0, 0.3, n), rng.normal(0, 0.2, n)]
    g = m4_decode(t, ij)[0]
    # centre noise ~3 px (0.8 cells), size noise 0.15 in log: mostly partial overlaps, so the centre derivatives
    # are not zero (a pair nested along an axis has none, giou_decoded.md section 6)
    v = resample_ties(rng, t + rng.normal(0, 1, (n, 4)) * [0.8, 0.8, 0.15, 0.15], lambda x: m4_decode(x, ij)[0], g)
    return v, ij, g


def tie_gap(p, g):
    """Per row: smallest distance to any min/max switch (coordinate ties, zero intersection extent)."""
    gaps = [np.abs(p[:, k] - g[:, k]) for k in range(4)]
    for a, b in ((0, 2), (1, 3)):
        gaps.append(np.abs(np.minimum(p[:, b], g[:, b]) - np.maximum(p[:, a], g[:, a])))
    return np.min(gaps, 0)


def resample_ties(rng, d, decode, g, margin=1e-3):
    """Redraw the deltas of rows whose decoded box sits within `margin` of a tie."""
    d = d.copy()
    for _ in range(100):
        bad = tie_gap(decode(d), g) < margin
        if not bad.any():
            return d
        d[bad] += rng.normal(0, 0.01, (int(bad.sum()), d.shape[1]))
    raise RuntimeError("could not move the boxes away from ties")


def boxes(rng, n, lo=0, hi=200, wmin=8, wmax=60):
    xy = rng.uniform(lo, hi, (n, 2))
    wh = np.c_[rng.uniform(wmin, wmax, n) * 0.45, rng.uniform(wmin, wmax, n)]   # tall, player-like
    return np.c_[xy, xy + wh]


def run():
    rng = np.random.default_rng(7)
    out = []
    g = boxes(rng, 60)
    wh = g[:, 2:] - g[:, :2]
    noise = rng.normal(0, 0.15, (60, 4)) * np.c_[wh, wh]

    def jitter(nz):                                                     # overlapping predictions
        b = g + nz
        b[:, 2:] = np.maximum(b[:, 2:], b[:, :2] + 1.0)
        return b
    noise = resample_ties(rng, noise, jitter, g)
    near = jitter(noise)
    far = boxes(rng, 60, lo=300, hi=500)                                # disjoint: IoU = 0
    assert tie_gap(near, g).min() >= 1e-3 and tie_gap(far, g).min() >= 1e-3

    # disjoint pairs: every tie is > 70 px away, the loss term is ~2 and the derivatives are
    # ~1e-5..1e-3, so the difference quotient is round-off limited at eps = 1e-6; eps = 1e-4 is
    # still far inside the smooth region and brings the round-off down by 100x.
    for name, fn, pr, eps in (("1 - IoU (overlapping pairs)", loss_iou, near, 1e-6),
                              ("-ln IoU (overlapping pairs)", loss_lniou, near, 1e-6),
                              ("GIoU loss (overlapping pairs)", loss_giou, near, 1e-6),
                              ("GIoU loss (disjoint pairs, eps 1e-4)", loss_giou, far, 1e-4),
                              ("DIoU loss (overlapping pairs)", loss_diou, near, 1e-6),
                              ("DIoU loss (disjoint pairs, eps 1e-4)", loss_diou, far, 1e-4)):
        L, gr = fn(pr, g)
        out.append((name, "corners (x1, y1, x2, y2)",
                    check_terms(lambda x: fn(x, g)[0], pr, gr, grouped=True, eps=eps)))
    L, gr = loss_iou(far, g)
    out.append(("  (1 - IoU on disjoint pairs: gradient is exactly 0)", "-",
                dict(n=far.size, max_rel=0.0, max_abs=float(np.abs(gr).max()), floor=0.0, n_zero=0,
                     ok=bool(np.abs(gr).max() == 0.0))))

    # UnitBox / FCOS distance form: pixel inside the ground truth, distances > 0
    xg = rng.uniform(3, 40, (50, 4))
    x = xg * np.exp(rng.normal(0, 0.3, (50, 4)))
    x = xg + away_from(x - xg, [0.0], 1e-3)
    L, gr = unitbox(x, xg)
    out.append(("-ln IoU, UnitBox eq. 7 (distances t, b, l, r)", "distances", check_terms(lambda v: unitbox(v, xg)[0], x, gr, grouped=True)))
    z = np.log(x)                                                      # FCOS: distance = exp(z)

    def fcos(zz):
        return unitbox(np.exp(zz), xg)
    L, gx = fcos(z)
    out.append(("-ln IoU, FCOS distances exp(z)", "raw outputs z", check_terms(lambda v: fcos(v)[0], z, gx * np.exp(z), grouped=True)))

    # R-CNN deltas -> GIoU
    P = np.c_[(g[:, 0] + g[:, 2]) / 2 + rng.normal(0, 4, 60), (g[:, 1] + g[:, 3]) / 2 + rng.normal(0, 6, 60),
              (g[:, 2] - g[:, 0]) * np.exp(rng.normal(0, 0.2, 60)), (g[:, 3] - g[:, 1]) * np.exp(rng.normal(0, 0.2, 60))]
    d = resample_ties(rng, rng.normal(0, 0.1, (60, 4)), lambda v: rcnn_decode(v, P)[0], g)
    L, gd = giou_through_rcnn(d, P, g)
    out.append(("GIoU through R-CNN decoding", "deltas (dx, dy, dw, dh)",
                check_terms(lambda v: giou_through_rcnn(v, P, g)[0], d, gd, grouped=True)))

    # geometry-anchored decoding -> GIoU
    A = np.c_[(g[:, 0] + g[:, 2]) / 2 + rng.normal(0, 3, 60), g[:, 3] + rng.normal(0, 3, 60),
              (g[:, 3] - g[:, 1]) * np.exp(rng.normal(0, 0.15, 60))]
    d = resample_ties(rng, rng.normal(0, 0.1, (60, 4)), lambda v: geo_decode(v, A)[0], g)
    L, gd = giou_through_geo(d, A, g)
    out.append(("GIoU through geometry-anchored decoding", "(dx, dy, dh, dr)",
                check_terms(lambda v: giou_through_geo(v, A, g)[0], d, gd, grouped=True)))

    # method-4 cell decoding -> GIoU (A3, giou_decoded.md); own generator, so the rows above do not move
    v, ij, gm = m4_case(np.random.default_rng(485))
    L, gd = giou_through_m4(v, ij, gm)
    out.append(("GIoU through method-4 cell decoding (A3)", "(dx, dy, t_h, t_r)",
                check_terms(lambda x: giou_through_m4(x, ij, gm)[0], v, gd, grouped=True)))
    return out


if __name__ == "__main__":
    print(HEADER)
    for name, wrt, res in run():
        print(row(name, wrt, res))
