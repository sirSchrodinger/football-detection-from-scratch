"""course/tools/eval_methods.py's uncertainty: bootstrap weights, the coverage of its 95 % intervals on a
synthetic detector with a known population AP (and a too-narrow level as the negative control), venue
(cluster) resampling where frames of a venue are alike, and the paired seed comparison."""
import numpy as np
import pytest

from course.tools import eval_methods as em


def scene(rng, n_frames, venue_sd=0.0, per_venue=4, p_find=0.8):
    """Synthetic frames: 1 + Poisson(6) players in a row, each found with probability p_find (a venue shifts its
    logit by N(0, venue_sd)) as a box of IoU ~0.8; Poisson(3 e^-effect) false boxes far away; scores N(1, 0.6)
    for hits and N(0, 0.6) for false boxes."""
    gts, dets, venues = [], [], []
    eff = rng.normal(0, venue_sd, n_frames // per_venue + 1)
    for k in range(n_frames):
        e = eff[k // per_venue]
        m = 1 + rng.poisson(6)
        x = np.arange(m) * 100.0
        g = np.c_[x, np.zeros(m), x + 20, np.full(m, 50.0)]
        found = rng.random(m) < 1 / (1 + np.exp(-(np.log(p_find / (1 - p_find)) + e)))
        nf = rng.poisson(3 * np.exp(-e))
        fp = np.c_[np.arange(nf) * 100.0, np.full(nf, 500.0), np.arange(nf) * 100.0 + 20, np.full(nf, 550.0)]
        b = np.r_[g[found] + 1.0, fp].reshape(-1, 4)
        dets.append((b, np.r_[rng.normal(1.0, 0.6, int(found.sum())), rng.normal(0.0, 0.6, nf)]))
        gts.append(g)
        venues.append(f"v{k // per_venue}")
    gt = {"frames": [f"f{i}" for i in range(n_frames)], "venues": venues, "boxes": gts,
          "ignore": [np.zeros(len(g), bool) for g in gts], "path": "-"}
    return dets, gt


def ap50(dets, gt, W):
    return em.weighted_ap(em.match_table(dets, gt, 0.5), W)


def coverage(rng, reps, n_frames, boot, level, venue_sd=0.0, kind="frames"):
    d, g = scene(rng, 20000, venue_sd)
    true = ap50(d, g, np.ones((1, 20000)))[0]          # the population value, to within ~0.003
    hit = 0
    for _ in range(reps):
        d, g = scene(rng, n_frames, venue_sd)
        W = em.frame_weights(n_frames, boot, rng) if kind == "frames" else em.venue_weights(g["venues"], boot, rng)
        lo, hi = em.interval(ap50(d, g, W), level)
        hit += lo <= true <= hi
    return hit / reps


def test_weights_are_resample_counts():
    rng = np.random.default_rng(0)
    W = em.frame_weights(7, 50, rng)
    assert W.shape == (50, 7) and (W.sum(1) == 7).all() and (W >= 0).all()
    venues = ["a", "a", "b", "c", "c", "c"]
    V = em.venue_weights(venues, 200, rng)
    assert V.shape == (200, 6)
    assert (V[:, 0] == V[:, 1]).all() and (V[:, 3] == V[:, 4]).all() and (V[:, 4] == V[:, 5]).all()
    per_venue = V[:, [0, 2, 3]]                         # a venue's frames come together
    assert (per_venue.sum(1) == 3).all()                # three venues drawn per resample


def test_frame_intervals_cover_the_population_ap():
    """150 samples of 40 frames, 400 resamples each: the 95 % interval holds the population AP50 in ~95 % of
    them (binomial SE 1.8 %); the 50 % interval, the negative control, in about half."""
    rng = np.random.default_rng(1)
    c95 = coverage(rng, 150, 40, 400, 0.95)
    c50 = coverage(rng, 150, 40, 400, 0.50)
    assert 0.88 <= c95 <= 0.99, c95
    assert 0.35 <= c50 <= 0.65, c50


def test_venue_resampling_when_venues_differ():
    """Frames of a venue share a detector effect (logit SD 1, 4 frames per venue, 10 venues): resampling frames
    as if they were independent covers far too rarely (0.65-0.71 in two simulations of 150 samples), resampling
    venues much more often (0.81-0.91): with ~10 clusters even the venue interval runs somewhat short, which is
    why the report gives both and the venue one is the one to read."""
    rng = np.random.default_rng(2)
    cv = coverage(rng, 150, 40, 400, 0.95, venue_sd=1.0, kind="venues")
    cf = coverage(rng, 150, 40, 400, 0.95, venue_sd=1.0, kind="frames")
    assert cv >= 0.75, cv
    assert cf < cv - 0.08, (cf, cv)


def runs_of(rng, gt, dets_by_key):
    return {k: {"record": {"method": k[0], "seed": k[1], "selection": "fixed"}, "dets": d, "file": f"{k}"}
            for k, d in dets_by_key.items()}


def test_identical_methods_differ_by_exactly_zero():
    rng = np.random.default_rng(3)
    d, gt = scene(rng, 20)
    runs = runs_of(rng, gt, {("a", 0): d, ("b", 0): d})
    res = em.score_runs(runs, gt, boot=200, pairs=[("a", "b")])
    p = res["pairs"]["a - b"]
    assert p["paired_by_seed"] and p["AP50"]["diff"] == 0.0
    assert p["AP50"]["ci_frames"] == [0.0, 0.0] and p["AP50"]["ci_venues"] == [0.0, 0.0]
    assert p["AP50"]["not_better_share_frames"] == 1.0


def test_a_better_method_wins_on_every_resample():
    """B = A plus a false box above every hit in each frame: A - B > 0 on every resample."""
    rng = np.random.default_rng(4)
    d, gt = scene(rng, 30)
    worse = [(np.r_[b, [[0, 900, 20, 950]]], np.r_[s, s.max() + 1 if len(s) else 1.0]) for b, s in d]
    res = em.score_runs(runs_of(rng, gt, {("a", 0): d, ("b", 0): worse}), gt, boot=300, pairs=[("a", "b")])
    p = res["pairs"]["a - b"]["AP50"]
    assert p["diff"] > 0 and p["ci_frames"][0] > 0 and p["not_better_share_frames"] == 0.0


def test_seeds_pair_by_id_and_means_otherwise():
    """Shared seeds: the mean of the per-seed differences, each the difference of that seed's runs; no shared
    seed: the difference of the seed means. Seed SD and range of a method come from its runs."""
    rng = np.random.default_rng(5)
    base, gt = scene(rng, 25)
    a = {s: scene(np.random.default_rng(100 + s), 25)[0] for s in range(3)}
    b = {s: scene(np.random.default_rng(200 + s), 25)[0] for s in range(3)}
    runs = runs_of(rng, gt, {**{("a", s): a[s] for s in a}, **{("b", s): b[s] for s in b},
                            ("c", 7): base, ("c", 8): a[0]})
    # every run scored against the same GT (frames of `base`); the detections differ per seed
    res = em.score_runs(runs, gt, boot=100, pairs=[("a", "b"), ("a", "c")])
    per = {f"{m}|s{s}": res["runs"][f"{m}|s{s}"]["AP50"] for m, s in runs}
    ab = res["pairs"]["a - b"]
    assert ab["paired_by_seed"] and ab["seeds"] == [0, 1, 2]
    want = [per[f"a|s{s}"] - per[f"b|s{s}"] for s in range(3)]
    assert ab["AP50"]["per_seed"] == pytest.approx(want) and ab["AP50"]["diff"] == pytest.approx(np.mean(want))
    ac = res["pairs"]["a - c"]
    assert not ac["paired_by_seed"] and ac["AP50"]["per_seed"] is None
    assert ac["AP50"]["diff"] == pytest.approx(np.mean([per[f"a|s{s}"] for s in range(3)])
                                               - np.mean([per["c|s7"], per["c|s8"]]))
    ma = res["methods"]["a"]
    assert ma["AP50"] == pytest.approx(np.mean([per[f"a|s{s}"] for s in range(3)]))
    assert ma["AP50_seed_sd"] == pytest.approx(np.std([per[f"a|s{s}"] for s in range(3)], ddof=1))
    lo, hi = ma["ci_frames"]["AP50"]
    assert lo <= ma["AP50"] <= hi


def test_empty_detections_and_an_empty_size_bucket():
    """No detection at all: AP 0 with a [0, 0] interval; a height range without a labelled box: undefined (NaN,
    no interval), never 0."""
    rng = np.random.default_rng(6)
    _, gt = scene(rng, 10)                      # every box is 50 px high: medium only
    none = [(np.zeros((0, 4)), np.zeros(0))] * 10
    res = em.score_runs(runs_of(rng, gt, {("x", 0): none}), gt, boot=50)
    m = res["methods"]["x"]
    assert m["AP50"] == 0.0 and m["ci_frames"]["AP50"] == [0.0, 0.0]
    assert np.isnan(m["small_AP50"]) and m["ci_venues"]["small_AP50"] is None
    assert "-" in em.markdown(res)
