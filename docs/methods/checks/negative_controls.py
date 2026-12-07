"""Negative controls: plausible but wrong gradients that the checker MUST reject.

A check that passes everything proves nothing; each case below is a mistake that
is easy to make when deriving these losses by hand. run_all.py fails if any of
them passes. Run: python docs/methods/checks/negative_controls.py
"""
import numpy as np

import check_classification as C
import check_iou as I
import check_linear_models as LM
import check_regression as R
from fd import check, check_terms, sigmoid, softplus


def cases():
    rng = np.random.default_rng(3)
    out = []

    # 1. penalty-reduced focal: treating the modulating factor (1-p)^a as a constant
    H, W = 16, 20
    Y = C.gaussian_heatmap(H, W, [(4, 5), (14, 9)], [(0.8, 2.0), (1.2, 2.5)])
    z = rng.standard_normal((H, W)) * 2
    z[5, 4], z[9, 14] = 0.3, -1.0
    loss, g = C.pr_focal(z, Y, 2)
    p, q = sigmoid(z), sigmoid(-z)
    wrong = np.where(Y >= 1, -(q ** 2) * q, (1 - Y) ** 4 * p ** 2 * p) / 2
    out.append(("PR focal: (1-p)^a and p^a treated as constants",
                check_terms(lambda x: C.pr_focal(x, Y, 2)[0], z, wrong)))

    # 2. alpha-balanced focal: alpha applied to the negatives too
    z = rng.standard_normal(100) * 3
    t = (rng.uniform(size=100) < 0.2).astype(float)
    _, g = C.focal(z, t, 0.25, 2.0)
    wrong = np.where(t > 0.5, g, g / 0.75 * 0.25)
    out.append(("focal: alpha instead of (1 - alpha) on negatives",
                check_terms(lambda x: C.focal(x, t, 0.25, 2.0)[0], z, wrong)))

    # 3. weighted softmax CE normalised by n instead of sum(w)
    z = rng.standard_normal((10, 3))
    y = rng.integers(0, 3, 10)
    w = rng.uniform(0.2, 2, 10)
    _, g = C.softmax_ce(z, y, w)
    out.append(("softmax CE: weighted loss divided by n, not sum(w)",
                check_terms(lambda x: C.softmax_ce(x, y, w)[0], z, g * w.sum() / 10, grouped=True)))

    # 4. logistic regression: L2 term forgotten in the gradient
    X = rng.standard_normal((40, 6))
    tt = (rng.uniform(size=40) < 0.4).astype(float)
    th = rng.standard_normal(7) * 0.3
    _, g = LM.logreg(th, X, tt, 0.1)
    wrong = g.copy()
    wrong[:-1] -= 0.1 * th[:-1]
    out.append(("logistic regression: lambda w missing", check(lambda v: LM.logreg(v, X, tt, 0.1)[0], th, wrong)))

    # 5. GIoU: enclosing-box derivative dC forgotten
    gb = I.boxes(rng, 40)
    wh = gb[:, 2:] - gb[:, :2]

    def jit(nz):
        b = gb + nz
        b[:, 2:] = np.maximum(b[:, 2:], b[:, :2] + 1.0)
        return b
    pr = jit(I.resample_ties(rng, rng.normal(0, 0.3, (40, 4)) * np.c_[wh, wh], jit, gb))
    Iv, U, Cv, dI, dU, dC = I.iou_parts(pr, gb)
    wrong = -(dI * U[:, None] - Iv[:, None] * dU) / U[:, None] ** 2 - dU / Cv[:, None]
    out.append(("GIoU: d(enclosing area) missing", check_terms(lambda x: I.loss_giou(x, gb)[0], pr, wrong, grouped=True)))

    # 6. R-CNN decoding: d x1/d dw taken as -Gw instead of -Gw/2
    P = np.c_[(gb[:, 0] + gb[:, 2]) / 2, (gb[:, 1] + gb[:, 3]) / 2, wh[:, 0] * 1.1, wh[:, 1] * 0.9]
    d = I.resample_ties(rng, rng.normal(0, 0.1, (40, 4)), lambda v: I.rcnn_decode(v, P)[0], gb)
    _, gd = I.giou_through_rcnn(d, P, gb)
    wrong = gd.copy()
    wrong[:, 2:] *= 2
    out.append(("R-CNN decoding: factor 1/2 of the size chain rule dropped",
                check_terms(lambda v: I.giou_through_rcnn(v, P, gb)[0], d, wrong, grouped=True)))

    # 7. Laplace NLL: exp(-u) missing in dl/ds_hat
    s_star = rng.normal(0, 0.1, 30)
    s_hat = s_star + np.where(rng.uniform(size=30) < 0.5, -1, 1) * rng.uniform(0.01, 0.2, 30)
    u = rng.normal(-2, 0.5, 30)
    _, gs, _ = R.laplace_nll(s_hat, u, s_star)
    out.append(("Laplace NLL: exp(-u) missing in d/ds_hat",
                check_terms(lambda x: R.laplace_nll(x, u, s_star)[0], s_hat, gs / np.exp(-u))))

    # 8. a 0.1 % scale error in a correct gradient (sensitivity of the tolerance)
    z = rng.standard_normal(50)
    t01 = rng.uniform(0, 1, 50)
    _, g = C.bce(z, t01)
    out.append(("BCE: gradient scaled by 1.001", check_terms(lambda x: C.bce(x, t01)[0], z, g * 1.001)))

    # 9. method-4 decoding (A3): w = kappa h e^{t_r} treated as if it did not depend on t_r (dL/dt_r = 0)
    v, ij, gm = I.m4_case(np.random.default_rng(486))
    _, wrong = I.giou_through_m4(v, ij, gm, keep_tr=False)
    out.append(("method-4 decoding: w without its t_r dependence",
                check_terms(lambda x: I.giou_through_m4(x, ij, gm)[0], v, wrong, grouped=True)))
    return out


if __name__ == "__main__":
    for name, res in cases():
        print(f"{'caught' if not res['ok'] else 'MISSED'}  {name}: max rel {res['max_rel']:.1e}")
