"""Synthetic detectors on synthetic frames, for measuring the scoring shell's statistics (own NumPy code).

The generator of docs/prereg/E1a-istatistik-kabugu.md, fixed there before it was written:
- frames grouped in venues; default layout = val-50's frames per venue (8, 4, 7, 7, 2, 6, 3, 1, 3, 6, 3);
- per frame 1 + Poisson(11) players in a row (boxes 20 px wide, heights 30-120 px, so every height bucket of
  the shell has boxes), no overlap between players;
- per venue a difficulty e_v ~ N(0, venue_sd) on the logit of the find probability (base p_find), shared by every
  detector run on these frames, plus a run x venue interaction N(0, inter_sd) drawn per run;
- a found player gives one box with each corner moved by U(-j, j) times the box size, j ~ U(0, 0.08) per box
  (IoU with its box ~0.6-1), score N(1, 0.6); Poisson(fp_rate exp(-e_v)) false boxes far from every player, score
  N(0, 0.6);
- drop_tp: a fraction of the found players deleted (a known injected loss, for power).
Two runs drawn with the same frames and different generators are two independent seeds of one detector (an A/A
pair). The preregistered generator has no run-level (seed) effect shared by all venues; run_sd adds one
(exploratory, docs/methods/eval_statistics.md §6 part I), drawn independently for every run (disjoint seeds).
run_shift with paired_shifts gives the two arms of one seed index a shared part of that effect, as in a paired
ablation (same seed, same batch stream; exploratory, docs/prereg/E1a-hardening.md part K).
"""
import numpy as np

VAL50_LAYOUT = (8, 4, 7, 7, 2, 6, 3, 1, 3, 6, 3)


def frames(rng, layout=VAL50_LAYOUT, players=11, venue_sd=1.0):
    """(gt dict in eval_methods.load_gt's form, venue effects (V,)). Venues are named v00, v01, ..."""
    boxes, venues = [], []
    for v, n in enumerate(layout):
        for _ in range(n):
            m = 1 + rng.poisson(players)
            x = np.arange(m) * 100.0
            h = rng.uniform(30.0, 120.0, m)
            boxes.append(np.c_[x, np.full(m, 100.0), x + 20.0, 100.0 + h])
            venues.append(f"v{v:02d}")
    gt = {"frames": [f"f{k:03d}" for k in range(len(boxes))], "venues": venues, "boxes": boxes,
          "ignore": [np.zeros(len(b), bool) for b in boxes], "path": "synthetic"}
    return gt, rng.normal(0.0, venue_sd, len(layout))


def detect(rng, gt, effect, p_find=0.75, inter_sd=0.3, fp_rate=3.0, drop_tp=0.0, jitter=0.08, run_sd=0.0,
           run_shift=None):
    """One run's detections [(boxes (n,4), scores (n,))] on the frames of gt.
    run_sd (added after the preregistration, exploratory): a run-level shift c ~ N(0, run_sd) on the find logit of
    every venue, i.e. a seed that is better or worse everywhere: ONE number per run, the same for all venues.
    0 (the preregistered generator) draws nothing, so the random stream and every earlier measurement are
    unchanged.
    run_shift (E1a-hardening part K, exploratory): a given run-level shift (a float, the same for all venues),
    drawn by the caller, e.g. paired_shifts for two arms that share part of a seed's effect. None draws nothing."""
    names = sorted(set(gt["venues"]))
    vi = np.asarray([names.index(v) for v in gt["venues"]])
    inter = rng.normal(0.0, inter_sd, len(names))
    if run_sd > 0:
        inter = inter + rng.normal(0.0, run_sd)
    if run_shift is not None:
        inter = inter + float(run_shift)
    base = np.log(p_find / (1 - p_find))
    out = []
    for k, g in enumerate(gt["boxes"]):
        found = rng.random(len(g)) < 1.0 / (1.0 + np.exp(-(base + effect[vi[k]] + inter[vi[k]])))
        if drop_tp > 0:
            found &= rng.random(len(g)) >= drop_tp
        hit = g[found]
        wh = np.c_[hit[:, 2] - hit[:, 0], hit[:, 3] - hit[:, 1]]
        j = rng.uniform(0.0, jitter, (len(hit), 1))
        move = rng.uniform(-1.0, 1.0, (len(hit), 4)) * j * np.c_[wh, wh]
        hb = hit + move
        nf = rng.poisson(fp_rate * np.exp(-effect[vi[k]]))
        xf = rng.uniform(0.0, 1200.0, nf)
        fb = np.c_[xf, np.full(nf, 600.0), xf + 20.0, 600.0 + rng.uniform(30.0, 120.0, nf)]
        b = np.r_[hb, fb].reshape(-1, 4)
        s = np.r_[rng.normal(1.0, 0.6, len(hb)), rng.normal(0.0, 0.6, nf)]
        out.append((b, s))
    return out


def paired_shifts(rng, seeds, run_sd, rho):
    """Run-level shifts (c_A (seeds,), c_B (seeds,)) of two arms whose seed s share a part of the seed's effect
    (E1a-hardening part K, exploratory): c_X,s = run_sd (sqrt(rho) z_s + sqrt(1 - rho) u_X,s), z, u_A, u_B ~ N(0, 1)
    independent. Each shift has SD run_sd; the two arms of one seed index have correlation rho (0: disjoint seeds
    as in part I, 1: the same shift). z, u_A and u_B are always drawn, in that order, so for one rng state every
    rho gives the same draws (common random numbers across rho)."""
    if not 0.0 <= rho <= 1.0:
        raise ValueError(rho)
    z, ua, ub = rng.normal(0.0, 1.0, seeds), rng.normal(0.0, 1.0, seeds), rng.normal(0.0, 1.0, seeds)
    a, b = np.sqrt(rho), np.sqrt(1.0 - rho)
    return run_sd * (a * z + b * ua), run_sd * (a * z + b * ub)
