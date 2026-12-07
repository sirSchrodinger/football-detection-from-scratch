"""Write the gradient-check table used in the course report.

    python -m course.tools.gradcheck_report [--backend numpy|cupy] [--out PATH]

Every layer and loss is checked in float64 with central differences; the
table lists the worst relative and absolute error over the sampled entries
and the roundoff floor used for near-zero derivatives (see gradcheck.py).
"""
import argparse
import os
import platform
import time

import numpy as np

from course import backend as B
from course import nn
from course.centernet.loss import centernet_loss
from course.centernet.model import N_OUT, CenterNet
from course.centernet.targets import batch_targets, image_targets
from course.gradcheck import all_ok, check_loss, check_module, markdown
from course.nn import losses as L
from course.pitchlines import layers as PL
from course.pitchlines.loss import role_loss
from course.pitchlines.model import PPM, PitchLineNet, Res


def rnd(*shape, seed=0):
    return B.asarray(np.random.default_rng(seed).standard_normal(shape))


def distinct(*shape, seed=0):
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    return B.asarray((rng.permutation(n) * 0.01 - 0.005 * n).reshape(shape).astype(np.float64))


def away(x):
    xp = B.xp_of(x)
    return xp.sign(x) * (xp.abs(x) + 0.05)


def boxes(n, seed):
    r = np.random.default_rng(seed)
    xy, wh = r.uniform(0, 20, (n, 2)), r.uniform(1, 10, (n, 2))
    return B.asarray(np.c_[xy, xy + wh])


def centernet_targets():
    """Two images' CenterNet targets: overlapping players, occlusion 1 and 2, head/feet points."""
    bx = np.array([[8, 6, 20, 34], [12, 10, 22, 36], [40, 20, 52, 50], [60, 2, 70, 26]], float)
    pose = np.array([[[14, 7, 2], [11, 33, 2], [17, 33, 2]], [[14, 11, 2], [15, 35, 2], [19, 35, 1]],
                     [[46, 21, 2], [49, 49, 1], [0, 0, 0]], [[64, 3, 2], [67, 25, 2], [62, 25, 2]]], float)
    t = image_targets(bx, None, np.array([0, 0, 1, 2]), pose, 16, 24)
    return batch_targets([t, image_targets(bx[:2] + 4, None, None, None, 16, 24)])


def _first_last(r):
    return r[0], r[2]


def device_note():
    if B.name() != "cupy":
        return ""
    props = B.xp.cuda.runtime.getDeviceProperties(0)
    gpu = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    return f", cupy {B.xp.__version__} on {gpu}"


def run(backend="numpy", out=None):
    """Check every layer and loss on the given backend; write the markdown
    table to `out` and return True when all entries pass."""
    B.use(backend)
    out = out or ("course/reports/gradcheck.md" if backend == "numpy" else f"course/reports/gradcheck_{backend}.md")
    rng = np.random.default_rng(0)
    modules = [
        ("Linear 7->5", nn.Linear(7, 5, seed=1), rnd(4, 7)),
        ("Conv2d 3x3 s1 p1", nn.Conv2d(3, 4, 3, 1, 1, seed=3), rnd(2, 3, 6, 5)),
        ("Conv2d 3x3 s2 p1", nn.Conv2d(3, 4, 3, 2, 1, seed=4), rnd(2, 3, 7, 6)),
        ("Conv2d 5x5 s3 p2", nn.Conv2d(3, 2, 5, 3, 2, seed=6), rnd(1, 3, 9, 8)),
        ("Conv2d 1x1", nn.Conv2d(4, 3, 1, seed=7), rnd(2, 4, 3, 3)),
        ("MaxPool 2x2", nn.MaxPool2d(2), distinct(2, 3, 4, 6)),
        ("MaxPool 3x3 s2", nn.MaxPool2d(3, 2), distinct(1, 2, 7, 7)),
        ("GlobalAvgPool", nn.GlobalAvgPool2d(), rnd(2, 3, 4, 5)),
        ("BatchNorm2d (train)", nn.BatchNorm2d(3), rnd(4, 3, 3, 3) * 2 + 1),
        ("BatchNorm1d (train)", nn.BatchNorm1d(5), rnd(6, 5)),
        ("ReLU", nn.ReLU(), away(rnd(3, 4))),
        ("LeakyReLU", nn.LeakyReLU(0.1), away(rnd(3, 4))),
        ("Sigmoid", nn.Sigmoid(), rnd(3, 4) * 3),
        ("Tanh", nn.Tanh(), rnd(3, 4) * 2),
        ("SiLU", nn.SiLU(), rnd(3, 4) * 3),
        ("Upsample x2", nn.Upsample(2), rnd(1, 2, 3, 4)),
        ("Small CNN (8 layers)", nn.Sequential(
            nn.Conv2d(3, 4, 3, 1, 1, seed=1), nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(4, 6, 3, 2, 1, seed=2), nn.BatchNorm2d(6), nn.SiLU(),
            nn.GlobalAvgPool2d(), nn.Linear(6, 3, seed=3)), rnd(3, 3, 8, 8)),
        # 32 x 32: the stride-16 stage must be larger than 1 x 1 (see course/tests/test_centernet.py)
        ("CenterNet (method 4, stride 8)", CenterNet(c=4, head_c=4, levels=2, seed=1), rnd(2, 3, 32, 32)),
        ("CenterNet (stride 16 + skip)", CenterNet(c=4, head_c=4, levels=3, skip=True, seed=1), rnd(2, 3, 32, 32)),
    ]
    results = [(name, check_module(m, x)) for name, m, x in modules]
    y = B.asarray(rng.integers(0, 4, 6))
    t01 = B.asarray(rng.uniform(0, 1, (5, 3)))
    tbin = B.asarray((rng.uniform(size=40) < 0.2).astype(float))
    ypm = B.asarray(rng.choice([-1.0, 1.0], 30))
    margin = B.asarray(rng.choice([-1, 1], 30) * rng.uniform(0.05, 1.5, 30))
    tt = rnd(20, seed=4)
    dd = B.asarray(rng.choice([-1, 1], 20) * rng.choice([0.3, 0.6, 1.4, 2.5], 20))
    losses = [
        ("Softmax cross-entropy", check_loss(L.softmax_cross_entropy, rnd(6, 4) * 2, y)),
        ("BCE with logits", check_loss(L.bce_with_logits, rnd(5, 3) * 3, t01, pos_weight=3.0)),
        ("Focal loss (a=0.25, g=2)", check_loss(L.sigmoid_focal_loss, rnd(40) * 3, tbin, normalizer=3.0)),
        ("MSE", check_loss(L.mse, rnd(7), rnd(7, seed=2))),
        ("Smooth L1", check_loss(L.smooth_l1, tt + dd, tt)),
        ("Hinge (SVM)", check_loss(L.hinge, (1 + margin) * ypm, ypm)),
        ("GIoU loss", check_loss(L.giou_loss, boxes(40, 1), boxes(40, 2), n_samples=160)),
    ]
    T = centernet_targets()
    heat, mask = B.asarray(T["heat"].astype(np.float64)), B.asarray(T["heat_mask"].astype(np.float64))
    dt = B.asarray(rng.choice([-1, 1], (9, 2)) * rng.uniform(0.05, 1.0, (9, 2)))
    wl = B.asarray(rng.uniform(0.2, 2, (9, 2)))
    dsm = B.asarray(rng.choice([-1, 1], (9, 2)) * rng.choice([0.03, 0.07, 0.2, 0.5], (9, 2)))   # |d| != beta
    Td = {k: (B.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in T.items()}
    losses += [
        ("Penalty-reduced focal (masked)", check_loss(L.penalty_reduced_focal, rnd(*heat.shape, seed=5) * 2, heat,
                                                       mask=mask, normalizer=3.0, n_samples=200)),
        ("Weighted L1", check_loss(L.weighted_l1, rnd(9, 2, seed=6) + dt, rnd(9, 2, seed=6), wl, normalizer=4.0)),
        ("Weighted smooth L1 (beta 0.1)", check_loss(L.weighted_smooth_l1, rnd(9, 2, seed=8) + dsm, rnd(9, 2, seed=8),
                                                     wl, beta=0.1, normalizer=4.0)),
        ("CenterNet loss (all heads)", check_loss(lambda o: _first_last(centernet_loss(o, Td)),
                                                  rnd(2, N_OUT, 16, 24, seed=7), n_samples=400)),
    ]
    results += losses
    # the pitch-line network (course/pitchlines): its new layers, its loss and the whole hand-wired graph
    ypl = B.asarray(np.where(rng.random((2, 4, 5)) < 0.2, 255, rng.integers(0, 5, (2, 4, 5))))
    results += [
        ("LeanConv2d 3x3 s2 p1 (pitch lines)", check_module(PL.LeanConv2d(3, 4, 3, 2, 1, seed=2), rnd(2, 3, 7, 6))),
        ("LeanConv2d 1x1, batch in chunks", check_module(PL.LeanConv2d(4, 3, 1, seed=3, chunk_bytes=1), rnd(3, 4, 3, 3))),
        ("Bilinear resize 4x5 -> 8x10 (align_corners=False)", check_module(PL.Resize((8, 10)), rnd(2, 3, 4, 5))),
        ("Bilinear resize 5x6 -> 7x3", check_module(PL.Resize((7, 3)), rnd(1, 2, 5, 6))),
        ("Adaptive avg pool to 4x4 (9x7, overlapping cells)", check_module(PL.AdaptiveAvgPool2d(4), rnd(2, 3, 9, 7))),
        ("Residual block, stride 2 (pitch lines)", check_module(Res(3, 5, s=2, seed=2), rnd(3, 3, 6, 6))),
        ("Pyramid pooling module (1/2/4 cells)", check_module(PPM(8, seed=4), rnd(3, 8, 5, 6))),
        ("PitchLineNet, whole graph (widths 2-8; rel. tol 1e-5)",
         check_module(PitchLineNet(n_classes=3, widths=(2, 3, 4, 4, 8), seed=1), rnd(2, 3, 64, 64), n_samples=6,
                      rel_tol=1e-5)),
        ("Weighted CE with ignore + soft Dice (pitch lines)",
         check_loss(lambda z: role_loss(z, ypl, np.array([0.2, 1.0, 1.5, 0.7, 2.0])), rnd(2, 5, 4, 5, seed=9) * 2)),
    ]
    ok = all(all_ok(r) for _, r in results)
    header = (f"# Gradient check (float64, central differences)\n\n"
              f"Generated {time.strftime('%Y-%m-%d %H:%M')} on {platform.node()}, backend={B.name()}, "
              f"numpy {np.__version__}{device_note()}. Overall: {'PASS' if ok else 'FAIL'}.\n\n")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(header + markdown(results) + "\n")
    print(header + markdown(results))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="numpy", choices=["numpy", "cupy"])
    ap.add_argument("--out", default=None, help="default: course/reports/gradcheck[_cupy].md")
    args = ap.parse_args()
    raise SystemExit(0 if run(args.backend, args.out) else 1)


if __name__ == "__main__":
    main()
