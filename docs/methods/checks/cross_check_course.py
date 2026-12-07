"""Do the formulas in gradients.md agree with the losses already in course/nn/losses.py?

Compares loss values and gradients of the six losses that exist in both places
on random inputs (float64). Needs the repository root on sys.path; run from the
repository root: python docs/methods/checks/cross_check_course.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))

import check_classification as C  # noqa: E402
import check_iou as I  # noqa: E402
import check_regression as R  # noqa: E402
from course.nn import losses as CL  # noqa: E402


def diff(a, b):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def run():
    rng = np.random.default_rng(1)
    rows = []
    z = rng.standard_normal((12, 4)) * 2
    y = rng.integers(0, 4, 12)
    w = rng.uniform(0.2, 2, 12)
    a, b = C.softmax_ce(z, y, w), CL.softmax_cross_entropy(z, y, weight=w)
    rows.append(("softmax CE", diff(a[0].sum(), b[0]), diff(a[1], b[1])))

    z = rng.standard_normal((6, 5)) * 3
    t = rng.uniform(0, 1, (6, 5))
    w = rng.uniform(0, 2, (6, 5))
    a, b = C.bce(z, t, pw=3.0, w=w), CL.bce_with_logits(z, t, pos_weight=3.0, weight=w)
    rows.append(("sigmoid BCE", diff(a[0].sum(), b[0]), diff(a[1], b[1])))

    z = rng.standard_normal(300) * 3
    t = (rng.uniform(size=300) < 0.1).astype(float)
    a, b = C.focal(z, t, 0.25, 2.0, norm=7.0), CL.sigmoid_focal_loss(z, t, 0.25, 2.0, normalizer=7.0)
    rows.append(("focal (alpha 0.25, gamma 2)", diff(a[0].sum(), b[0]), diff(a[1], b[1])))

    p, t = rng.standard_normal(100) * 2, rng.standard_normal(100)
    a, b = R.smooth_l1(p, t, 1.0), CL.smooth_l1(p, t, beta=1.0)
    rows.append(("smooth L1 (beta 1)", diff(a[0].sum(), b[0]), diff(a[1], b[1])))

    s = rng.standard_normal(100) * 2
    yy = np.where(rng.uniform(size=100) < 0.5, 1.0, -1.0)
    ours = (np.maximum(0, 1 - yy * s).mean(), -yy * (yy * s < 1) / s.size)
    b = CL.hinge(s, yy)
    rows.append(("hinge", diff(ours[0], b[0]), diff(ours[1], b[1])))

    g = I.boxes(rng, 80)
    p = g + rng.normal(0, 4, (80, 4))
    p[:, 2:] = np.maximum(p[:, 2:], p[:, :2] + 1)
    La, ga = I.loss_giou(p, g)
    Lb, gb = CL.giou_loss(p, g)
    rows.append(("GIoU (course adds eps=1e-9 to U and C)", diff(La.sum() / 80, Lb), diff(ga / 80, gb)))

    from course.centernet import giou as CG                         # A3: method-4 decoding, constants included
    from course.centernet import model as CM
    assert (CM.R, CM.H_ANCHOR, CM.KAPPA) == (I.M4_R, I.M4_H, I.M4_KAPPA), "check_iou's method-4 constants are stale"
    v, ij, gm = I.m4_case(rng)
    La, ga = I.giou_through_m4(v, ij, gm)
    t = np.c_[gm[:, 0] + gm[:, 2], gm[:, 1] + gm[:, 3]] / (2 * CM.R) - ij        # back to the target quantities
    hh, ww = gm[:, 3] - gm[:, 1], gm[:, 2] - gm[:, 0]
    t = np.c_[t, np.log(hh / CM.H_ANCHOR), np.log(ww / (CM.KAPPA * hh))]
    wt = np.ones(len(v))
    Lb, gb = CG.giou_on_cells(v, t, ij[:, 0].astype(np.int64), ij[:, 1].astype(np.int64), wt)
    rows.append(("GIoU through method-4 decoding (course/centernet/giou.py)", diff(La.sum(), Lb), diff(ga, gb)))
    return rows


if __name__ == "__main__":
    print("| loss | max abs diff, value | max abs diff, gradient |\n|---|---|---|")
    for name, dv, dg in run():
        print(f"| {name} | {dv:.1e} | {dg:.1e} |")
