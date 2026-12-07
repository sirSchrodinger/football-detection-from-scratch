"""The scoring shell's statistics layer (E1a): the venue permutation test against brute force and its two-way
controls (identical runs p = 1, a strictly worse copy p = smallest, frame-level swaps as the negative control of
the clustering), the Student-t quantile, the venue jackknife and the cluster proportion against hand formulas, AP
by ground-truth source with the other sources ignored (the strict variant as the negative control), and the
TIDE-style error decomposition on hand-built cases (docs/methods/eval_statistics.md)."""
import json
import math

import numpy as np
import pytest

from course.eval import errors as tide
from course.eval import permutation as perm
from course.eval import synthetic as syn
from course.eval.ap import ap_by_source, average_precision, coco_map, match_detections, recall_at, source_ignore
from course.tools import eval_methods as em
from course.tools import eval_stats


def runs_of(dets_by_key):
    return {k: {"record": {"method": k[0], "seed": k[1], "selection": "fixed"}, "dets": d, "file": f"{k}"}
            for k, d in dets_by_key.items()}


def pair_delta(da, db, gt, iou=0.5):
    n = len(gt["frames"])
    return perm.paired_delta([(em.match_table(da, gt, iou), em.match_table(db, gt, iou))], em.weighted_ap, n)


# ------------------------------------------------------------------ Student t
@pytest.mark.parametrize("df,want", [(1, 12.706204736), (2, 4.302652730), (5, 2.570581836), (10, 2.228138852),
                                     (30, 2.042272456)])
def test_t_quantile_matches_the_table(df, want):
    assert perm.t_ppf(0.975, df) == pytest.approx(want, abs=1e-6)
    assert perm.t_ppf(0.025, df) == pytest.approx(-want, abs=1e-6)
    assert perm.t_cdf(want, df) == pytest.approx(0.975, abs=1e-9)


def test_t_quantile_tends_to_the_normal_one():
    assert perm.t_ppf(0.975, 1e7) == pytest.approx(1.959963985, abs=1e-5)
    assert perm.t_cdf(0.0, 3) == pytest.approx(0.5, abs=1e-15)


# ------------------------------------------------------------------ permutation
def test_exact_patterns_are_every_swap_once():
    S, exact = perm.swap_patterns(5)
    assert exact and S.shape == (32, 5) and (S[0] == 0).all()
    assert len({tuple(r) for r in S}) == 32
    rows = {tuple(r) for r in S}
    assert all(tuple(1 - np.asarray(r)) in rows for r in rows)       # every complement is there
    M, exact = perm.swap_patterns(20, mc=100, rng=np.random.default_rng(0))
    assert not exact and M.shape == (101, 20) and (M[0] == 0).all()


def test_merged_table_scores_an_unswapped_arm_exactly():
    rng = np.random.default_rng(1)
    gt, e = syn.frames(rng)
    da, db = syn.detect(rng, gt, e), syn.detect(rng, gt, e)
    ta, tb = em.match_table(da, gt, 0.5), em.match_table(db, gt, 0.5)
    m = perm.merge_tables(ta, tb, len(gt["frames"]))
    wa, wb = perm.arm_weights(np.zeros((1, len(gt["frames"]))))
    assert em.weighted_ap(m, wa)[0] == em.weighted_ap(ta, np.ones((1, 50)))[0]
    assert em.weighted_ap(m, wb)[0] == em.weighted_ap(tb, np.ones((1, 50)))[0]


def test_permutation_equals_brute_force_swapping():
    """5 venues, all 32 patterns: the merged-table difference equals physically swapping the venues' detections
    and scoring both arms with course/eval/ap.py (COCO 101-point AP50, and AP[.5:.95] for 4 patterns)."""
    rng = np.random.default_rng(2)
    gt, e = syn.frames(rng, layout=(3, 1, 4, 2, 2))
    da, db = syn.detect(rng, gt, e), syn.detect(rng, gt, e, p_find=0.6)
    names, idx = perm.venue_index(gt["venues"])
    S, _ = perm.swap_patterns(len(names))
    fast = pair_delta(da, db, gt)(S[:, idx])
    ign = gt["ignore"]
    for r, s in enumerate(S):
        sw = s[idx].astype(bool)
        a2 = [db[k] if sw[k] else da[k] for k in range(len(da))]
        b2 = [da[k] if sw[k] else db[k] for k in range(len(da))]
        slow = (average_precision(a2, gt["boxes"], 0.5, ign, method="coco101")
                - average_precision(b2, gt["boxes"], 0.5, ign, method="coco101"))
        assert fast[r] == pytest.approx(slow, abs=1e-12), r
        if r in (0, 5, 17, 31):
            pairs = [(em.match_table(da, gt, t), em.match_table(db, gt, t)) for t in em.IOUS]
            fm = perm.paired_delta(pairs, em.weighted_ap, len(da))(s[idx][None, :])[0]
            sm = coco_map(a2, gt["boxes"], ign)["mAP"] - coco_map(b2, gt["boxes"], ign)["mAP"]
            assert fm == pytest.approx(sm, abs=1e-12)
    assert fast[-1] == pytest.approx(-fast[0], abs=1e-12)            # all venues swapped: the sign flips


@pytest.mark.parametrize("decimals", [2, 1])
def test_permutation_equals_brute_force_with_scores_tied_across_arms(decimals):
    """Scores rounded to 1-2 decimals, so the two arms share score values on detections with different TP flags.
    The physically swapped run orders equal scores by frame and then by the frame's own order; the merged table
    must do the same for every one of the 32 patterns (AP50, COCO 101-point, to 1e-12). Negative control in the
    test: merging with "A before B on equal scores" (the first version) differs from brute force on some pattern."""
    rng = np.random.default_rng(20 + decimals)
    gt, e = syn.frames(rng, layout=(3, 1, 4, 2, 2))
    rnd = lambda d: [(b, np.round(s, decimals)) for b, s in d]
    da, db = rnd(syn.detect(rng, gt, e)), rnd(syn.detect(rng, gt, e, p_find=0.6))
    names, idx = perm.venue_index(gt["venues"])
    S, _ = perm.swap_patterns(len(names))
    fast = pair_delta(da, db, gt)(S[:, idx])
    ta, tb = em.match_table(da, gt, 0.5), em.match_table(db, gt, 0.5)
    n = len(da)
    s = np.concatenate([ta["score"], tb["score"]])
    o = np.argsort(-s, kind="stable")                                  # A before B on ties
    a_first = {"score": s[o], "tp": np.r_[ta["tp"], tb["tp"]][o], "frame": np.r_[ta["frame"], tb["frame"] + n][o],
               "n_gt": np.r_[ta["n_gt"], tb["n_gt"]]}
    worst_old = 0.0
    for r, sw in enumerate(S):
        f = sw[idx].astype(bool)
        a2 = [db[k] if f[k] else da[k] for k in range(n)]
        b2 = [da[k] if f[k] else db[k] for k in range(n)]
        slow = (average_precision(a2, gt["boxes"], 0.5, gt["ignore"], method="coco101")
                - average_precision(b2, gt["boxes"], 0.5, gt["ignore"], method="coco101"))
        assert fast[r] == pytest.approx(slow, abs=1e-12), r
        wa, wb = perm.arm_weights(f[None, :].astype(float))
        worst_old = max(worst_old, abs(em.weighted_ap(a_first, wa)[0] - em.weighted_ap(a_first, wb)[0] - slow))
    assert worst_old > 1e-6, worst_old                                # the tie order matters on this input


def test_identical_runs_give_zero_and_p_one():
    rng = np.random.default_rng(3)
    gt, e = syn.frames(rng)
    d = syn.detect(rng, gt, e)
    t = perm.permutation_test(pair_delta(d, d, gt), gt["venues"])
    assert t["observed"] == 0.0 and t["p"] == 1.0 and t["exact"] and t["patterns"] == 2048
    assert t["p_min"] == pytest.approx(2 / 2048) and t["null_95"] == [0.0, 0.0]


def test_a_strictly_worse_copy_gets_the_smallest_p():
    """B = A plus a false box above every frame's best score: A beats B inside every venue, so only the identity
    and the full swap are as extreme as the observed difference."""
    rng = np.random.default_rng(4)
    gt, e = syn.frames(rng)
    d = syn.detect(rng, gt, e)
    worse = [(np.r_[b, [[0, 900, 20, 950]]], np.r_[s, (s.max() if len(s) else 0.0) + 1.0]) for b, s in d]
    t = perm.permutation_test(pair_delta(d, worse, gt), gt["venues"])
    assert t["observed"] > 0 and t["p"] == pytest.approx(t["p_min"])


def test_monte_carlo_p_agrees_with_the_exact_p():
    rng = np.random.default_rng(5)
    gt, e = syn.frames(rng)
    da, db = syn.detect(rng, gt, e), syn.detect(rng, gt, e, drop_tp=0.08)
    fn = pair_delta(da, db, gt)
    ex = perm.permutation_test(fn, gt["venues"])
    mc = perm.permutation_test(fn, gt["venues"], exact_max=0, mc=4000, seed=7)
    assert not mc["exact"] and mc["patterns"] == 4001 and mc["observed"] == ex["observed"]
    se = math.sqrt(ex["p"] * (1 - ex["p"]) / 4000)
    assert abs(mc["p"] - ex["p"]) <= 3 * se + 1 / 4000, (mc["p"], ex["p"])


def test_monte_carlo_p_counts_the_identity_once():
    """Every random pattern gives a smaller |D| than the observed one: p = 1 / (1 + R), never 0 (and never
    0 / R, the version without the +1)."""
    fn = lambda F: np.where(np.asarray(F).sum(1) == 0, 1.0, 0.5)
    venues = [f"v{k:02d}" for k in range(20)]
    t = perm.permutation_test(fn, venues, exact_max=12, mc=999, seed=3)
    assert not t["exact"] and t["patterns"] == 1000
    assert t["p"] == pytest.approx(1 / 1000, abs=1e-15) and t["p_min"] == pytest.approx(1 / 1000, abs=1e-15)
    t = perm.permutation_test(lambda F: np.ones(len(F)), venues, exact_max=12, mc=999, seed=3)
    assert t["p"] == 1.0                                               # every pattern as extreme: p = 1


def test_exact_enumeration_up_to_twelve_venues_by_default():
    assert perm.EXACT_MAX == 12
    assert perm.swap_patterns(12)[1] and not perm.swap_patterns(13, mc=10, rng=np.random.default_rng(0))[1]


def test_run_level_effect_is_off_by_default_and_keeps_the_stream():
    """run_sd = 0 (the preregistered generator) draws nothing extra: the same detections as without the argument;
    run_sd > 0 changes them."""
    gt, e = syn.frames(np.random.default_rng(30))
    base = syn.detect(np.random.default_rng(31), gt, e)
    same = syn.detect(np.random.default_rng(31), gt, e, run_sd=0.0)
    other = syn.detect(np.random.default_rng(31), gt, e, run_sd=0.3)
    assert all(np.array_equal(b1, b2) and np.array_equal(s1, s2) for (b1, s1), (b2, s2) in zip(base, same))
    assert any(len(s1) != len(s2) or not np.array_equal(s1, s2) for (_, s1), (_, s2) in zip(base, other))


def fpr(rng, reps, inter_sd, by_frame):
    hits = 0
    for _ in range(reps):
        gt, e = syn.frames(rng)
        da, db = syn.detect(rng, gt, e, inter_sd=inter_sd), syn.detect(rng, gt, e, inter_sd=inter_sd)
        venues = gt["frames"] if by_frame else gt["venues"]
        t = perm.permutation_test(pair_delta(da, db, gt), venues, mc=999, seed=int(rng.integers(1 << 30)))
        hits += t["p"] <= 0.05
    return hits / reps


def test_swapping_frames_instead_of_venues_is_anticonservative():
    """Negative control of the clustering. With a run x venue effect (SD 1: a detector's luck on a camera holds
    for all its frames) frames of a venue are not exchangeable one by one. 80 A/A pairs: swapping venues keeps
    the false-positive rate near 0.05; swapping single frames rejects far more often. The measured rates with
    the preregistered generator are in docs/methods/checks/eval_stats_checks.out.md."""
    rng = np.random.default_rng(6)
    v = fpr(rng, 80, 1.0, by_frame=False)
    f = fpr(rng, 80, 1.0, by_frame=True)
    assert v <= 0.125, v
    assert f >= v + 0.15, (f, v)


# ------------------------------------------------------------------ intervals and proportions
def test_jackknife_of_a_mean_is_the_classical_se():
    """Equal venues, statistic = mean of a per-frame value: the venue jackknife SE is SD(venue means) / sqrt(V)
    and the interval uses t on V - 1 df."""
    rng = np.random.default_rng(8)
    venues = [f"v{k // 3}" for k in range(18)]
    x = rng.normal(0, 1, 18)
    fn = lambda W: (W @ x) / W.sum(1)
    r = perm.jackknife_t(fn, venues)
    vm = x.reshape(6, 3).mean(1)
    se = vm.std(ddof=1) / math.sqrt(6)
    assert r["estimate"] == pytest.approx(x.mean(), abs=1e-12)
    assert r["se"] == pytest.approx(se, abs=1e-12) and r["df"] == 5
    q = perm.t_ppf(0.975, 5)
    assert r["ci"] == pytest.approx([x.mean() - q * se, x.mean() + q * se], abs=1e-12)


def test_cluster_ratio_design_effect_by_hand():
    """One box per venue: deff = V / (V - 1). All-or-nothing venues of 10 boxes: deff = 10 V / (V - 1) and the
    effective number of boxes is V - 1, not 10 V: an iid box interval would be sqrt(10) times too narrow."""
    V = 8
    venues = [f"v{k}" for k in range(V)]
    num = np.array([1, 0, 1, 1, 0, 1, 0, 1], float)
    one = perm.cluster_ratio(num, np.ones(V), venues, boot=0)
    assert one["value"] == 5 / 8 and one["deff"] == pytest.approx(V / (V - 1), abs=1e-12)
    ten = perm.cluster_ratio(10 * num, np.full(V, 10.0), venues, boot=500)
    assert ten["value"] == 5 / 8 and ten["deff"] == pytest.approx(10 * V / (V - 1), abs=1e-12)
    assert ten["n_eff"] == pytest.approx(V - 1, abs=1e-9)
    lo, hi = ten["ci_venues"]
    assert lo < 5 / 8 < hi and "ci_iid" not in ten


def test_box_counts_match_recall_at():
    rng = np.random.default_rng(9)
    gt, e = syn.frames(rng)
    d = syn.detect(rng, gt, e)
    tab = em.match_table(d, gt, 0.5)
    for thr in (-1.0, 0.3, 1.0):
        tp, det, ngt = perm.box_counts_at(tab, thr)
        assert tp.sum() / ngt.sum() == pytest.approx(recall_at(d, gt["boxes"], 0.5, thr, gt["ignore"]), abs=1e-12)
        assert det.sum() == sum(int((s >= thr).sum()) for _, s in d)


# ------------------------------------------------------------------ AP by source
def two_source_frame():
    gts = [np.array([[0, 0, 10, 20], [50, 0, 60, 20]], float)]
    sources = [["manual", "proposal"]]
    dets = [(np.array([[50, 0, 60, 20], [0, 0, 10, 20]], float), np.array([0.9, 0.5]))]
    return dets, gts, sources


def test_scoring_one_source_ignores_the_others():
    """The detection on the proposal box (ranked first) is neither TP nor FP when manual boxes are scored: AP 1.
    Negative control: counted as FP (the strict variant) it gives 0.5, so a scorer that turned other sources'
    boxes into background would fail the first assertion."""
    dets, gts, sources = two_source_frame()
    subs = {"manual": {"manual"}, "proposal": {"proposal"}, "all": {"manual", "proposal"}}
    r = ap_by_source(dets, gts, sources, subs)
    assert r["manual"]["AP50_voc"] == 1.0 and r["manual"]["AP50"] == 1.0 and r["manual"]["n_gt"] == 1
    assert r["proposal"]["AP50_voc"] == 1.0 and r["all"]["n_gt"] == 2
    s = ap_by_source(dets, gts, sources, subs, variant="strict")
    assert s["manual"]["AP50_voc"] == pytest.approx(0.5) and s["manual"]["AP50_voc"] != r["manual"]["AP50_voc"]
    _, tp, cnt, n = match_detections(dets, gts, 0.5, source_ignore(sources, "manual"))
    assert n == 1 and tp.sum() == 1 and cnt.sum() == 1              # one counted detection, the TP


def test_another_sources_unfound_box_is_ignored_not_missed():
    """The manual box is found, the proposal box is found by nothing. Scoring manual: the proposal box is an
    ignore region, so it is no miss: AP 1 from 1 labelled box. Counting it as a real box (the mutation this guards
    against: other sources as ground truth) gives recall 1/2, COCO AP50 51/101 and VOC AP50 1/2."""
    gts = [np.array([[0, 0, 10, 20], [50, 0, 60, 20]], float)]
    sources = [["manual", "proposal"]]
    dets = [(np.array([[0, 0, 10, 20], [300, 0, 310, 20]], float), np.array([0.9, 0.1]))]
    r = ap_by_source(dets, gts, sources, {"manual": {"manual"}})["manual"]
    assert r["n_gt"] == 1 and r["AP50_voc"] == 1.0 and r["AP50"] == 1.0
    every = coco_map(dets, gts)
    assert every["AP50"] == pytest.approx(51 / 101, abs=1e-12)
    assert average_precision(dets, gts, 0.5, method="all_point") == pytest.approx(0.5, abs=1e-12)
    assert r["AP50"] != every["AP50"]


def test_by_source_box_count_equals_the_matchers_count():
    """n_gt written by ap_by_source = the number of labelled boxes course/eval/ap.py's matcher counts under the
    same ignore masks, for every source subset, on synthetic frames with random sources and crowd boxes."""
    rng = np.random.default_rng(15)
    gt, e = syn.frames(rng)
    d = syn.detect(rng, gt, e)
    names = ("manual", "proposal", "proposal_edited")
    sources = [[names[i] for i in rng.integers(0, 3, len(b))] for b in gt["boxes"]]
    crowd = [rng.random(len(b)) < 0.05 for b in gt["boxes"]]
    subs = {"all": set(names), "manual": {"manual"}, "proposed": {"proposal", "proposal_edited"}}
    r = ap_by_source(d, gt["boxes"], sources, subs, crowd)
    for name, keep in subs.items():
        ign = source_ignore(sources, keep, crowd)
        assert r[name]["n_gt"] == match_detections(d, gt["boxes"], 0.5, ign)[3]
        assert r[name]["AP50"] == pytest.approx(coco_map(d, gt["boxes"], ign)["AP50"], abs=1e-15)
    assert r["manual"]["n_gt"] < r["all"]["n_gt"]


def test_source_ignore_keeps_crowd_boxes_ignored():
    m = source_ignore([["manual", "manual"]], {"manual"}, [np.array([False, True])])
    assert m[0].tolist() == [False, True]
    r = ap_by_source(*two_source_frame(), {"none": {"edited"}})
    assert r["none"]["n_gt"] == 0 and r["none"]["AP50"] is None


def test_shell_reads_sources_and_scores_by_source(tmp_path):
    """A COCO file with a "source" per annotation: load_gt keeps it, --by-source equals ap_by_source; without the
    field load_gt returns exactly what it returned before (no "sources" key)."""
    dets, gts, sources = two_source_frame()
    coco = {"images": [{"id": 1, "file_name": "f0.jpg", "frame_id": "f0", "venue": "a"}],
            "annotations": [{"id": i + 1, "image_id": 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "iscrowd": 0,
                             "source": s} for i, (b, s) in enumerate(zip(gts[0], sources[0]))], "categories": []}
    p = tmp_path / "gt.json"
    p.write_text(json.dumps(coco))
    gt = em.load_gt(p, test_ids=set())
    assert gt["sources"] == sources
    for a in coco["annotations"]:
        del a["source"]
    q = tmp_path / "gt_plain.json"
    q.write_text(json.dumps(coco))
    assert "sources" not in em.load_gt(q, test_ids=set())
    runs = runs_of({("x", 0): dets})
    res = em.score_runs(runs, gt, boot=0)
    eval_stats.add_stats(res, runs, gt, by_source=True)
    B = res["stats"]["by_source"]
    assert B["methods"]["x"]["manual"]["AP50_voc"] == 1.0 and set(B["subsets"]) == {"all", "manual", "proposal"}
    assert "manual" in eval_stats.markdown(res)


# ------------------------------------------------------------------ shell layer end to end
def test_add_stats_pairs_and_permutation_round_trip():
    rng = np.random.default_rng(10)
    gt, e = syn.frames(rng)
    a = {s: syn.detect(np.random.default_rng(100 + s), gt, e) for s in range(2)}
    runs = runs_of({**{("a", s): a[s] for s in a}, ("b", 0): a[0], ("b", 1): a[1]})
    res = em.score_runs(runs, gt, boot=50, pairs=[("a", "b")])
    eval_stats.add_stats(res, runs, gt, [("a", "b")], perm_test=True, errors=True, pr_at=0.5)
    P = res["stats"]["permutation"]["pairs"]["a - b"]
    assert P["paired_by"] == "seed" and P["AP50"]["observed"] == 0.0 and P["AP50"]["p"] == 1.0
    assert P["mAP"]["p"] == 1.0 and P["AP50"]["jackknife_t"]["ci"] == [0.0, 0.0]
    assert P["AP50"]["observed"] == res["pairs"]["a - b"]["AP50"]["diff"]
    jm = res["stats"]["permutation"]["methods"]["a"]["AP50"]
    assert jm["estimate"] == pytest.approx(res["methods"]["a"]["AP50"], abs=1e-12)
    md = eval_stats.markdown(res)
    assert "permutation" in md and "v00" not in md                  # venues are counted, never named
    json.dumps(res)                                                 # JSON-able


def test_pair_without_shared_seeds_pairs_by_order_or_refuses():
    rng = np.random.default_rng(11)
    gt, e = syn.frames(rng, layout=(2, 2, 2))
    d = syn.detect(rng, gt, e)
    runs = runs_of({("a", 0): d, ("b", 5): d, ("c", 1): d, ("c", 2): d})
    res = em.score_runs(runs, gt, boot=0)
    eval_stats.add_stats(res, runs, gt, [("a", "b")], perm_test=True)
    assert res["stats"]["permutation"]["pairs"]["a - b"]["paired_by"] == "order"
    with pytest.raises(em.RefusedRun):
        eval_stats.add_stats(res, runs, gt, [("a", "c")], perm_test=True)


# ------------------------------------------------------------------ TIDE
def g2():
    return [np.array([[0, 0, 10, 20], [50, 0, 60, 20]], float)]


def test_dupe_is_classified_and_its_fix_by_hand():
    """GT 1 found (0.9), a duplicate of it (0.8), GT 2 found (0.7): PR (1/2, 1), (1/2, 1/2), (1, 2/3), COCO AP50
    (51 + 50 * 2/3) / 101; dropping the duplicate gives 1."""
    d = [(np.array([[0, 0, 10, 20], [0, 1, 10, 20], [50, 0, 60, 20]], float), np.array([0.9, 0.8, 0.7]))]
    r = tide.decompose(d, g2())
    base = (51 + 50 * 2 / 3) / 101
    assert r["AP"] == pytest.approx(base, abs=1e-12)
    assert r["counts"]["Dupe"] == 1 and r["counts"]["Loc"] == r["counts"]["Bkg"] == r["counts"]["Miss"] == 0
    assert r["dAP"]["Dupe"] == pytest.approx(1 - base, abs=1e-12)
    assert r["dAP"]["Loc"] == r["dAP"]["Bkg"] == r["dAP"]["Miss"] == 0.0
    assert r["Cls"] is None and r["Both"] is None


def test_loc_bkg_and_miss_by_hand():
    """GT 1: a box of IoU 0.4 (Loc, 0.9); a box on nothing (Bkg, 0.8); GT 2 found (0.7); GT 3 never found (Miss).
    Ranked: FP, FP, TP: precision 1/3 at recall 1/3 -> COCO AP50 = 34 / 101 / 3 (recall points 0 ... 0.33).
    Loc fix: TP, (Bkg FP), TP -> envelope 1 to recall 1/3, 2/3 to 2/3; Bkg fix: FP, TP; Miss fix: n_gt 2."""
    gts = [np.array([[0, 0, 10, 20], [50, 0, 60, 20], [100, 0, 110, 20]], float)]
    d = [(np.array([[0, 0, 10, 8], [300, 300, 310, 320], [50, 0, 60, 20]], float), np.array([0.9, 0.8, 0.7]))]
    r = tide.decompose(d, gts)
    c = r["counts"]
    assert (c["Loc"], c["Bkg"], c["Miss"], c["LocTarget"], c["TP"]) == (1, 1, 1, 1, 1)
    pts = np.linspace(0, 1, 101)

    def c101(rec, prec):                       # COCO 101-point from a monotone envelope given as steps
        env = np.maximum.accumulate(np.asarray(prec)[::-1])[::-1]
        pos = np.searchsorted(rec, pts, side="left")
        return float(np.mean([env[p] if p < len(env) else 0.0 for p in pos]))
    base = c101([0, 0, 1 / 3], [0, 0, 1 / 3])
    assert r["AP"] == pytest.approx(base, abs=1e-12)
    assert r["dAP"]["Loc"] == pytest.approx(c101([1 / 3, 1 / 3, 2 / 3], [1, 1 / 2, 2 / 3]) - base, abs=1e-12)
    assert r["dAP"]["Bkg"] == pytest.approx(c101([0, 1 / 3], [0, 1 / 2]) - base, abs=1e-12)
    assert r["dAP"]["Miss"] == pytest.approx(c101([0, 0, 1 / 2], [0, 0, 1 / 3]) - base, abs=1e-12)
    assert r["by_size"]["small"]["counts"]["Miss"] == 1                 # 20 px high: the small bucket


def test_a_wrong_background_threshold_is_caught():
    """Negative control: the IoU 0.4 box is Loc with t_b = 0.1; a classifier with t_b above 0.4 calls it Bkg,
    which the previous test's counts would reject."""
    gts = [np.array([[0, 0, 10, 20]], float)]
    d = [(np.array([[0, 0, 10, 8]], float), np.array([0.9]))]
    assert tide.classify(d, gts)["det"]["kind"].tolist() == ["Loc"]
    assert tide.classify(d, gts, t_b=0.45)["det"]["kind"].tolist() == ["Bkg"]


def test_a_real_box_is_taken_before_an_overlapping_ignored_one():
    """An ignored box (listed first) and a real box under one detection: IoU 1.0 with the ignored box, 0.8 with
    the real one. As in course/eval/ap.py the real box wins: a TP of box 1, AP 1. Without the preference (or
    without putting real boxes first) the detection would go to the ignored box: not counted, AP 0."""
    gts = [np.array([[0, 0, 10, 20], [0, 0, 10, 16]], float)]
    ign = [np.array([True, False])]
    d = [(np.array([[0, 0, 10, 20]], float), np.array([0.9]))]
    c = tide.classify(d, gts, ign)
    assert c["det"]["kind"].tolist() == ["TP"] and c["det"]["target"].tolist() == [1]
    assert c["gt"]["kind"].tolist() == ["found", "ignored"]
    r = tide.decompose(d, gts, ign)
    assert r["AP"] == 1.0 and r["counts"]["TP"] == 1 and r["counts"]["ignored_dets"] == 0
    _, tp, _, n = match_detections(d, gts, 0.5, ign)
    assert tp.tolist() == [True] and n == 1                          # the same decision as ap.py


def test_loc_on_an_already_found_box_is_dropped_not_doubled():
    """IoU 0.4 box (0.9) and an exact box (0.5) on GT 1, GT 2 never found: the Loc fix drops the poor box (its
    target is taken), leaving one TP at recall 1/2: COCO AP50 51 / 101. Turning it into a second TP of the same
    box (the mutation this guards against) would give recall 1 and AP 1."""
    gts = [np.array([[0, 0, 10, 20], [50, 0, 60, 20]], float)]
    d = [(np.array([[0, 0, 10, 8], [0, 0, 10, 20]], float), np.array([0.9, 0.5]))]
    r = tide.decompose(d, gts)
    assert r["counts"]["Loc"] == 1 and r["counts"]["LocTarget"] == 0 and r["counts"]["Miss"] == 1
    assert r["AP"] + r["dAP"]["Loc"] == pytest.approx(51 / 101, abs=1e-12)


def test_base_ap_and_matches_equal_course_ap_on_synthetic_runs():
    rng = np.random.default_rng(12)
    gt, e = syn.frames(rng)
    for k in range(3):
        d = syn.detect(rng, gt, e)
        ign = [rng.random(len(b)) < 0.1 for b in gt["boxes"]]
        r = tide.decompose(d, gt["boxes"], ign, frame_groups=["day" if i % 2 else "night" for i in range(50)])
        assert r["AP"] == pytest.approx(average_precision(d, gt["boxes"], 0.5, ign, method="coco101"), abs=1e-12)
        _, tp, cnt, n = match_detections(d, gt["boxes"], 0.5, ign)
        c = r["counts"]
        assert c["TP"] == tp.sum() and c["gt"] == n and c["Loc"] + c["Dupe"] + c["Bkg"] == (cnt & ~tp).sum()
        assert c["Miss"] + c["LocTarget"] == n - tp.sum()
        assert r["dAP_FP"] >= max(r["dAP"]["Bkg"], r["dAP"]["Dupe"]) - 1e-12   # dropping more FPs never hurts
        assert set(r["by_group"]) == {"day", "night"}
        assert sum(r["by_size"][s]["counts"]["Miss"] for s in tide.SIZES) == c["Miss"]


def test_rank_scores_keep_each_runs_ap_and_make_scales_comparable():
    """Within-run ranks are a strictly increasing map of a run's scores (ties stay tied): the unswapped arms score
    as before. B = an independent run with 20 % fewer found players and its scores mapped by 3 s + 2: on raw
    scores the merged arms rank B's boxes above all of A's, which widens the null; on ranks they interleave."""
    rng = np.random.default_rng(13)
    gt, e = syn.frames(rng)
    a = syn.detect(rng, gt, e)
    b = [(bx, 3.0 * s + 2.0) for bx, s in syn.detect(rng, gt, e, drop_tp=0.2)]
    ta, tb = em.match_table(a, gt, 0.5), em.match_table(b, gt, 0.5)
    r = perm.rank_scores(ta)
    assert em.weighted_ap(r, np.ones((1, 50)))[0] == em.weighted_ap(ta, np.ones((1, 50)))[0]
    assert (np.diff(r["score"]) <= 0).all() and r["score"].max() == 1.0
    tie = perm.rank_scores({"score": np.array([0.9, 0.5, 0.5, 0.1]), "tp": np.zeros(4, bool),
                            "frame": np.zeros(4, int), "n_gt": np.ones(1)})
    assert tie["score"].tolist() == [1.0, 0.75, 0.75, 0.25]
    raw = perm.permutation_test(perm.paired_delta([(ta, tb)], em.weighted_ap, 50, "raw"), gt["venues"])
    rk = perm.permutation_test(perm.paired_delta([(ta, tb)], em.weighted_ap, 50, "rank"), gt["venues"])
    assert raw["observed"] == rk["observed"]                       # the observed difference does not change
    assert rk["null_95"][1] - rk["null_95"][0] < raw["null_95"][1] - raw["null_95"][0]
    with pytest.raises(ValueError):
        perm.paired_delta([(ta, tb)], em.weighted_ap, 50, "zscore")


def test_every_printed_p_carries_the_measured_aa_rate():
    """The preregistration's rule after part B (0.066): the measured A/A rate is printed beside every p."""
    rng = np.random.default_rng(14)
    gt, e = syn.frames(rng, layout=(2, 2, 2))
    d = syn.detect(rng, gt, e)
    runs = runs_of({("a", 0): d, ("b", 0): d})
    res = em.score_runs(runs, gt, boot=0)
    eval_stats.add_stats(res, runs, gt, [("a", "b")], perm_test=True)
    assert "0.066" in eval_stats.markdown(res) and eval_stats.AA_NOTE in eval_stats.markdown(res)


# ------------------------------------------------------------------ hardening (E1a second review, docs/prereg/E1a-hardening.md)
# Each test below names the mutant of the review it fixes; the mutants are in
# plan-20261011/uygulama/dogrulama/E1a-istatistik-kabugu/r2/mut.py (X numbers) and the extra negative controls of this
# round in plan-20261011/uygulama/e1a/r3/mut3.py.
def test_seed_pairs_pair_the_same_seed_of_both_arms():
    """Shared seeds: A485 with B485, A486 with B486, ... whatever order the runs came in; without shared seeds and
    with equal counts: the runs in sorted seed order. End to end with B = A seed by seed (three different seeds):
    every swap pattern gives D = 0, so the null is the single point 0, and the pairs are written. The reversed
    pairing of X10 (A485-B487, A486-B486, A487-B485) also gives a zero null here (pairs 1 and 3 mirror each
    other, their differences cancel in the mean: why the mutant survived the old tests), so the written pairs
    are what catches it; negative control of the null check: a cyclic pairing gives a null of nonzero width."""
    methods = {"a": [("a", 487), ("a", 485), ("a", 486)], "b": [("b", 486), ("b", 487), ("b", 485)]}
    sp, how = eval_stats.seed_pairs("a", "b", methods)
    assert how == "seed" and sp == [(("a", 485), ("b", 485)), (("a", 486), ("b", 486)), (("a", 487), ("b", 487))]
    sp, how = eval_stats.seed_pairs("a", "c", {"a": [("a", 2), ("a", 1)], "c": [("c", 9), ("c", 7)]})
    assert how == "order" and sp == [(("a", 1), ("c", 7)), (("a", 2), ("c", 9))]
    rng = np.random.default_rng(40)
    gt, e = syn.frames(rng)
    d = {s: syn.detect(np.random.default_rng(400 + s), gt, e) for s in (485, 486, 487)}
    runs = runs_of({**{("a", s): d[s] for s in d}, **{("b", s): d[s] for s in d}})
    res = em.score_runs(runs, gt, boot=0)
    eval_stats.add_stats(res, runs, gt, [("a", "b")], perm_test=True)
    P = res["stats"]["permutation"]["pairs"]["a - b"]
    assert P["paired_by"] == "seed" and P["seeds"] == [[485, 485], [486, 486], [487, 487]]
    assert P["AP50"]["null_95"] == [0.0, 0.0] and P["mAP"]["null_95"] == [0.0, 0.0]
    wrong = [(em.match_table(d[s], gt, 0.5), em.match_table(d[t], gt, 0.5)) for s, t in zip((485, 486, 487), (486, 487, 485))]
    w = perm.permutation_test(perm.paired_delta(wrong, em.weighted_ap, len(gt["frames"])), gt["venues"])
    assert w["observed"] == pytest.approx(0.0, abs=1e-12) and w["null_95"][1] - w["null_95"][0] > 1e-3


def test_perm_map_is_the_mean_over_the_ten_coco_thresholds():
    """PERM_KEYS: AP50 at 0.5 only, AP[.5:.95] over 0.50, 0.55, ..., 0.95. End to end: the permutation's observed
    AP[.5:.95] difference and the per-method jackknife estimate equal course/eval/ap.py's coco_map. Negative
    control (X23, two thresholds 0.5 and 0.75): the observed difference moves by more than 1e-3 on this input."""
    assert eval_stats.PERM_KEYS["AP50"] == (0.5,)
    assert tuple(eval_stats.PERM_KEYS["mAP"]) == tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
    rng = np.random.default_rng(41)
    gt, e = syn.frames(rng)
    da, db = syn.detect(rng, gt, e), syn.detect(rng, gt, e, p_find=0.6, jitter=0.2)
    runs = runs_of({("a", 0): da, ("b", 0): db})
    res = em.score_runs(runs, gt, boot=0)
    eval_stats.add_stats(res, runs, gt, [("a", "b")], perm_test=True)
    ma, mb = coco_map(da, gt["boxes"], gt["ignore"]), coco_map(db, gt["boxes"], gt["ignore"])
    P = res["stats"]["permutation"]
    assert P["pairs"]["a - b"]["mAP"]["observed"] == pytest.approx(ma["mAP"] - mb["mAP"], abs=1e-12)
    assert P["methods"]["a"]["mAP"]["estimate"] == pytest.approx(ma["mAP"], abs=1e-12)
    two = np.mean([ma["per_threshold"][t] - mb["per_threshold"][t] for t in (0.5, 0.75)])
    assert abs(two - (ma["mAP"] - mb["mAP"])) > 1e-3                 # the negative control is visible here


def test_perm_ap75_is_coco_ap_at_075_and_reported():
    """PERM_KEYS["AP75"] = (0.75,) (docs/prereg/A3-giou-egitim.md primary). End to end: the permutation's observed
    AP75 difference and the per-method jackknife estimate equal course/eval/ap.py's coco_map at IoU 0.75, the
    p-value comes from the exact 2^V enumeration, and the markdown prints the row. Negative control (AP75 wired to
    0.5 by mistake): on this input the AP50 difference differs from the AP75 one by more than 1e-3. Adding the key
    leaves the AP50 and AP[.5:.95] results as they were (each test seeds its own patterns)."""
    assert eval_stats.PERM_KEYS["AP75"] == (0.75,)
    rng = np.random.default_rng(41)
    gt, e = syn.frames(rng)
    da, db = syn.detect(rng, gt, e), syn.detect(rng, gt, e, p_find=0.6, jitter=0.2)
    runs = runs_of({("a", 0): da, ("b", 0): db})
    res = em.score_runs(runs, gt, boot=0)
    eval_stats.add_stats(res, runs, gt, [("a", "b")], perm_test=True)
    ma, mb = coco_map(da, gt["boxes"], gt["ignore"]), coco_map(db, gt["boxes"], gt["ignore"])
    P = res["stats"]["permutation"]
    d75 = ma["per_threshold"][0.75] - mb["per_threshold"][0.75]
    r = P["pairs"]["a - b"]["AP75"]
    assert r["observed"] == pytest.approx(d75, abs=1e-12)
    assert P["methods"]["a"]["AP75"]["estimate"] == pytest.approx(ma["per_threshold"][0.75], abs=1e-12)
    assert r["exact"] and r["patterns"] == 2 ** len(set(gt["venues"])) and 0 < r["p"] <= 1
    d50 = ma["per_threshold"][0.5] - mb["per_threshold"][0.5]
    assert abs(d50 - d75) > 1e-3                                         # the negative control is visible here
    old = dict(eval_stats.PERM_KEYS)
    try:                                                                 # without AP75: AP50 / mAP rows unchanged
        eval_stats.PERM_KEYS.pop("AP75")
        res2 = em.score_runs(runs, gt, boot=0)
        eval_stats.add_stats(res2, runs, gt, [("a", "b")], perm_test=True)
    finally:
        eval_stats.PERM_KEYS.clear()
        eval_stats.PERM_KEYS.update(old)
    P2 = res2["stats"]["permutation"]
    for k in ("AP50", "mAP"):
        assert P2["pairs"]["a - b"][k] == P["pairs"]["a - b"][k] and P2["methods"]["a"][k] == P["methods"]["a"][k]
    md = eval_stats.markdown(res)
    assert "| A - B | AP75 diff | p | jackknife-t CI |" in md and f"| a - b | {d75:+.3f} |" in md


def test_perm_output_keys_are_the_old_ones_plus_ap75_and_nothing_with_the_flag_off():
    """What a consumer of the shell's output sees (A3 review, round 2: PERM_KEYS gained AP75, and the shell is shared).
    Flag off (perm_test=False): no "permutation" section at all and no AP75 row in the markdown, so every script that
    never passes --perm gets the output it got before. Flag on: the pair row has exactly the keys it had (paired_by,
    seeds, AP50, mAP) plus AP75, the method row exactly (AP50, mAP) plus AP75, and each test result inside has the
    keys of the AP50 one. The reference sets are written out here, not read from PERM_KEYS, so a key added by
    mistake (or AP75 leaking when the flag is off) turns this red."""
    rng = np.random.default_rng(43)
    gt, e = syn.frames(rng)
    da, db = syn.detect(rng, gt, e), syn.detect(rng, gt, e, p_find=0.6, jitter=0.2)
    runs = runs_of({("a", 0): da, ("b", 0): db})
    off = em.score_runs(runs, gt, boot=0)
    eval_stats.add_stats(off, runs, gt, [("a", "b")], perm_test=False)
    assert "permutation" not in (off.get("stats") or {})
    md_off = eval_stats.markdown(off)
    assert "AP75" not in md_off and "jackknife" not in md_off
    on = em.score_runs(runs, gt, boot=0)
    eval_stats.add_stats(on, runs, gt, [("a", "b")], perm_test=True)
    P = on["stats"]["permutation"]
    pair, meth = P["pairs"]["a - b"], P["methods"]["a"]
    assert set(P) == {"exact_max", "mc", "seed", "scores", "pairs", "methods"}
    assert set(pair) == {"paired_by", "seeds", "AP50", "mAP", "AP75"} and set(meth) == {"AP50", "mAP", "AP75"}
    assert set(pair["AP75"]) == set(pair["AP50"]) == set(pair["mAP"])
    assert set(meth["AP75"]) == set(meth["AP50"]) == set(meth["mAP"])
    assert sorted(eval_stats.PERM_KEYS) == ["AP50", "AP75", "mAP"]


def test_all_subset_holds_every_source_present():
    """"all" = every source that occurs (here manual, proposal, proposal_edited), each source alone, and "proposed"
    = the two detector-proposed sources. Through ap_by_source, "all" counts every box. Negative control (X9,
    proposal_edited left out of "all"): the subset and the box count differ."""
    gt = {"sources": [["manual", "proposal_edited"], ["proposal", "manual", "proposal_edited"], []]}
    subs = eval_stats.source_subsets(gt)
    every = {"manual", "proposal", "proposal_edited"}
    assert subs == {"all": every, "manual": {"manual"}, "proposal": {"proposal"},
                    "proposal_edited": {"proposal_edited"}, "proposed": {"proposal", "proposal_edited"}}
    boxes = [np.array([[0, 0, 10, 20], [50, 0, 60, 20]], float),
             np.array([[0, 0, 10, 20], [50, 0, 60, 20], [100, 0, 110, 20]], float), np.zeros((0, 4))]
    dets = [(b, np.linspace(0.9, 0.5, len(b))) for b in boxes]
    r = ap_by_source(dets, boxes, gt["sources"], subs)
    assert r["all"]["n_gt"] == 5 and r["proposed"]["n_gt"] == 3 and r["proposal_edited"]["n_gt"] == 2
    assert eval_stats.source_subsets({"sources": [["manual"], ["manual"]]}) == {"all": {"manual"}, "manual": {"manual"}}


def test_loc_target_is_a_real_box_never_an_ignored_one():
    """An ignored box I = [0, 0, 10, 20] (listed first) and a real box R = [13, 0, 23, 20]; the detection
    [6, 0, 16, 20] has IoU 4/16 = 0.25 with I and 3/17 = 0.18 with R: no match (both < 0.5). TIDE's Loc target is
    taken among the labelled (real) boxes only, so it is R (index 1), R is a LocTarget and nothing is a Miss. A
    detection near I only (IoU 0.25, nothing real within 0.1) is Bkg. Negative control (X14, target among all
    boxes): the first detection would target I and R would become a Miss; the second would be Loc."""
    gts = [np.array([[0, 0, 10, 20], [13, 0, 23, 20]], float)]
    ign = [np.array([True, False])]
    c = tide.classify([(np.array([[6, 0, 16, 20]], float), np.array([0.9]))], gts, ign)
    assert c["det"]["kind"].tolist() == ["Loc"] and c["det"]["target"].tolist() == [1]
    assert sorted(c["gt"]["kind"].tolist()) == ["LocTarget", "ignored"]
    gts = [np.array([[0, 0, 10, 20], [80, 0, 90, 20]], float)]
    c = tide.classify([(np.array([[6, 0, 16, 20]], float), np.array([0.9]))], gts, ign)
    assert c["det"]["kind"].tolist() == ["Bkg"] and c["det"]["target"].tolist() == [-1]
    r = tide.decompose([(np.array([[6, 0, 16, 20]], float), np.array([0.9]))], gts, ign)
    assert r["counts"]["Bkg"] == 1 and r["counts"]["Loc"] == 0 and r["counts"]["Miss"] == 1


def test_a_second_detection_on_a_taken_ignore_box_is_a_counted_bkg():
    """Documented behaviour (not changed): an ignore box absorbs ONE detection, as in course/eval/ap.py. The second
    detection on it (0.8) finds no free box, is counted, and with no real box within IoU 0.1 its TIDE type is Bkg;
    the Bkg fix drops it. ap.py counts it as an FP too (tp/counted [F, F] / [F, T] for the two)."""
    gts = [np.array([[0, 0, 10, 20], [100, 0, 110, 20]], float)]
    ign = [np.array([False, True])]
    dets = [(np.array([[100, 0, 110, 20], [100, 0, 110, 20], [0, 0, 10, 20]], float), np.array([0.9, 0.8, 0.7]))]
    _, tp, cnt, n = match_detections(dets, gts, 0.5, ign)
    assert tp.tolist() == [False, False, True] and cnt.tolist() == [False, True, True] and n == 1
    c = tide.classify(dets, gts, ign)
    assert c["det"]["kind"].tolist() == ["ign", "Bkg", "TP"]
    r = tide.decompose(dets, gts, ign)
    assert r["AP"] == pytest.approx(average_precision(dets, gts, 0.5, ign, method="coco101"), abs=1e-12)
    assert r["AP"] + r["dAP"]["Bkg"] == pytest.approx(1.0, abs=1e-12)


def test_box_counts_keep_a_score_equal_to_the_threshold():
    """score >= thr, as recall_at: a hand table with two detections exactly at 0.5, and on a synthetic run every
    threshold taken from the run's own score values. Negative control (X4, score > thr): the hand case gives
    det [1, 0] and the synthetic check differs from recall_at."""
    tab = {"score": np.array([0.9, 0.5, 0.5, 0.2]), "tp": np.array([True, True, False, True]),
           "frame": np.array([0, 1, 1, 0]), "n_gt": np.array([2.0, 2.0])}
    tp, det, ngt = perm.box_counts_at(tab, 0.5)
    assert tp.tolist() == [1.0, 1.0] and det.tolist() == [1.0, 2.0] and ngt.tolist() == [2.0, 2.0]
    rng = np.random.default_rng(42)
    gt, e = syn.frames(rng)
    d = [(b, np.round(s, 1)) for b, s in syn.detect(rng, gt, e)]   # rounded: many detections sit on each threshold
    t = em.match_table(d, gt, 0.5)
    for thr in (0.5, 1.0, 1.5):
        tp, det, ngt = perm.box_counts_at(t, thr)
        assert det.sum() == sum(int((s >= thr).sum()) for _, s in d)
        assert tp.sum() / ngt.sum() == pytest.approx(recall_at(d, gt["boxes"], 0.5, thr, gt["ignore"]), abs=1e-12)


def test_jackknife_with_an_undefined_venue_uses_the_k_defined_values():
    """4 venues; leaving out venue a makes the statistic undefined (NaN). The remaining k = 3 leave-one-out values
    give SE^2 = (k - 1) / k * sum (theta - mean)^2 and t on k - 1 = 2 df, by hand. Negative control (X21, factor
    (V - 1) / V = 3/4 instead of 2/3): the SE is sqrt(9/8) times larger and the test fails."""
    venues = ["a", "a", "b", "b", "c", "d"]
    x = np.array([1.0, 2.0, 4.0, 3.0, 7.0, 5.0])

    def fn(W):
        W = np.atleast_2d(W)
        out = (W @ x) / W.sum(1)
        out[W[:, 0] == 0] = np.nan
        return out
    r = perm.jackknife_t(fn, venues)
    th = np.array([np.mean(x[[0, 1, 4, 5]]), np.mean(x[[0, 1, 2, 3, 5]]), np.mean(x[:5])])
    se = math.sqrt(2 / 3 * ((th - th.mean()) ** 2).sum())
    assert r["left_out_undefined"] == 1 and r["df"] == 2
    assert r["se"] == pytest.approx(se, abs=1e-12) and r["estimate"] == pytest.approx(x.mean(), abs=1e-12)
    q = perm.t_ppf(0.975, 2)
    assert r["t"] == pytest.approx(4.302652730, abs=1e-6)
    assert r["ci"] == pytest.approx([x.mean() - q * se, x.mean() + q * se], abs=1e-12)


def test_run_level_shift_is_one_number_for_every_venue():
    """run_sd: ONE shift per run, on every venue. With no venue effect, no run x venue interaction, no false boxes and
    40 players per frame, a run's recall is the same on all 8 venues up to binomial noise (mean within-run SD of
    the venue recalls: 0.021 measured), while runs differ (SD of the run means 0.25 at run_sd 2). Negative controls:
    a shift drawn per venue (X11) makes the venues of one run differ (0.30); no shift at all makes the runs alike."""
    rng = np.random.default_rng(41)
    gt, e = syn.frames(rng, layout=(6,) * 8, players=40, venue_sd=0.0)
    names = sorted(set(gt["venues"]))
    vi = np.asarray([names.index(v) for v in gt["venues"]])
    ngt = np.bincount(vi, [len(b) for b in gt["boxes"]], 8)
    within, means = [], []
    for r in range(20):
        d = syn.detect(np.random.default_rng(500 + r), gt, e, inter_sd=0.0, run_sd=2.0, fp_rate=0.0, jitter=0.0)
        rec = np.bincount(vi, [len(s) for _, s in d], 8) / ngt
        within.append(rec.std(ddof=1))
        means.append(rec.mean())
    assert np.mean(within) < 0.06, np.mean(within)
    assert np.std(means, ddof=1) > 0.15, np.std(means, ddof=1)


def test_run_shift_is_added_to_every_venue_and_none_draws_nothing():
    """run_shift = c on every venue equals moving every venue effect by c (no false boxes, whose rate also depends
    on the venue effect); run_shift None and 0 keep the stream (bit-identical to the preregistered generator)."""
    gt, e = syn.frames(np.random.default_rng(43))
    base = syn.detect(np.random.default_rng(44), gt, e)
    for shift in (None, 0.0):
        same = syn.detect(np.random.default_rng(44), gt, e, run_shift=shift)
        assert all(np.array_equal(b1, b2) and np.array_equal(s1, s2) for (b1, s1), (b2, s2) in zip(base, same))
    a = syn.detect(np.random.default_rng(45), gt, e, fp_rate=0.0, run_shift=0.7)
    b = syn.detect(np.random.default_rng(45), gt, e + 0.7, fp_rate=0.0)
    assert all(np.array_equal(b1, b2) and np.array_equal(s1, s2) for (b1, s1), (b2, s2) in zip(a, b))
    c = syn.detect(np.random.default_rng(45), gt, e, fp_rate=0.0)
    assert sum(len(s) for _, s in a) > sum(len(s) for _, s in c)       # a positive shift finds more players


def test_paired_shifts_share_rho_of_the_run_variance():
    """c_X = run_sd (sqrt(rho) z + sqrt(1 - rho) u_X): SD run_sd for both arms, correlation rho (20000 draws, to
    0.02); rho 1 gives equal shifts, rho 0 the arm-specific normals; z, u_A, u_B are drawn in that order whatever
    rho is (common random numbers). Negative controls: B given A's arm-specific part (correlation 1 at every rho)
    or rho used as the weight instead of sqrt(rho) (SD and correlation off) fail the statistical lines."""
    for rho in (0.0, 0.5, 0.9):
        ca, cb = syn.paired_shifts(np.random.default_rng(46), 20000, 0.3, rho)
        assert ca.std() == pytest.approx(0.3, abs=0.01) and cb.std() == pytest.approx(0.3, abs=0.01)
        assert np.corrcoef(ca, cb)[0, 1] == pytest.approx(rho, abs=0.02)
    g = np.random.default_rng(47)
    z, ua, ub = g.normal(0, 1, 5), g.normal(0, 1, 5), g.normal(0, 1, 5)
    ca, cb = syn.paired_shifts(np.random.default_rng(47), 5, 0.3, 1.0)
    assert np.array_equal(ca, cb) and np.allclose(ca, 0.3 * z, atol=1e-15)
    ca, cb = syn.paired_shifts(np.random.default_rng(47), 5, 0.3, 0.0)
    assert np.allclose(ca, 0.3 * ua, atol=1e-15) and np.allclose(cb, 0.3 * ub, atol=1e-15)
    with pytest.raises(ValueError):
        syn.paired_shifts(np.random.default_rng(0), 3, 0.3, 1.5)


def test_t_quantile_stops_when_the_cdf_never_reaches_q(monkeypatch):
    """A t_cdf that never reaches q (as the sign-error mutant X13 does for t > 0) used to make the bracket doubling
    loop for ever; now it raises after BRACKET_MAX doublings. Negative control (the loop without the limit): the
    fake below raises RuntimeError after 5000 calls instead, and pytest.raises(ArithmeticError) fails. Large
    quantiles still bracket: t_{0.9995, 1} = 636.619 (table)."""
    assert perm.t_ppf(0.9995, 1) == pytest.approx(636.6192487, abs=1e-5)
    assert np.isfinite(perm.t_ppf(1 - 1e-12, 1))
    calls = []

    def never(t, df):
        calls.append(t)
        if len(calls) > 5000:
            raise RuntimeError("no iteration limit")
        return 0.0
    monkeypatch.setattr(perm, "t_cdf", never)
    with pytest.raises(ArithmeticError):
        perm.t_ppf(0.975, 5)
    assert len(calls) == perm.BRACKET_MAX


def test_cluster_ratio_with_one_venue_has_no_uncertainty_numbers():
    """One venue: no between-venue variance can be estimated; se_cluster, deff, n_eff and the interval are None, not
    the 0 the formula gives (which reads as "no uncertainty"), and the report prints "-". Two venues: numbers.
    Negative control: without the V < 2 branch se_cluster is 0.0 and deff 0.0."""
    r = perm.cluster_ratio(np.array([1.0, 2.0]), np.array([2.0, 2.0]), ["a", "a"], boot=10)
    assert r["value"] == 0.75 and r["venues"] == 1
    assert r["se_cluster"] is None and r["deff"] is None and r["n_eff"] is None and r["ci_venues"] is None
    two = perm.cluster_ratio(np.array([1.0, 2.0]), np.array([2.0, 2.0]), ["a", "b"], boot=10)
    assert two["se_cluster"] > 0 and two["deff"] is not None and two["ci_venues"] is not None
    rng = np.random.default_rng(48)
    gt, e = syn.frames(rng, layout=(4,))
    d = syn.detect(rng, gt, e)
    runs = runs_of({("a", 0): d})
    res = em.score_runs(runs, gt, boot=0)
    eval_stats.add_stats(res, runs, gt, pr_at=0.5)
    rec = res["stats"]["box_pr"]["a|s0"]["recall"]
    assert rec["se_cluster"] is None and rec["ci_venues"] is None
    assert "| a|s0 | 0.5 |" in eval_stats.markdown(res) and json.dumps(res)


# ------------------------------------------------------------------ fourth round (second review of E1a-hardening)
# Negative controls: plan-20261011/uygulama/e1a/r4/mut4.py (N12, N13).
def test_seed_pairs_order_seeds_by_number_not_by_string():
    """Without a shared seed and with equal counts, seeds 8, 9, 10 against 11, 12, 13 pair 8-11, 9-12, 10-13 (seed
    order by value). Sorting by str (the code before this round) gave (10, 11), (8, 12), (9, 13). Shared seeds come
    out in numeric order too; a str seed sorts after the numbers, by its str, and a None seed does not crash.
    Negative control (N12, seed_order back to str): the first assert fails."""
    m = {"a": [("a", 10), ("a", 8), ("a", 9)], "b": [("b", 13), ("b", 11), ("b", 12)]}
    sp, how = eval_stats.seed_pairs("a", "b", m)
    assert how == "order" and [(x[1], y[1]) for x, y in sp] == [(8, 11), (9, 12), (10, 13)]
    sp, how = eval_stats.seed_pairs("a", "c", {"a": [("a", 10), ("a", 9), ("a", 8)],
                                              "c": [("c", 9), ("c", 8), ("c", 10)]})
    assert how == "seed" and [(x[1], y[1]) for x, y in sp] == [(8, 8), (9, 9), (10, 10)]
    sp, how = eval_stats.seed_pairs("a", "d", {"a": [("a", "x"), ("a", 2), ("a", None)],
                                              "d": [("d", 7), ("d", "y"), ("d", 3)]})
    assert how == "order" and [(x[1], y[1]) for x, y in sp] == [(2, 3), (None, 7), ("x", "y")]
    sp, how = eval_stats.seed_pairs("a", "b", {"a": [("a", 487), ("a", 485), ("a", 486)],
                                              "b": [("b", 492), ("b", 490), ("b", 491)]})
    assert [(x[1], y[1]) for x, y in sp] == [(485, 490), (486, 491), (487, 492)]
    # the B arm is ordered by value too (a: 1, 2, 3 against b: 10, 8, 9 pairs 1-8, 2-9, 3-10; by str b would be
    # 10, 8, 9 and pair 1-10, 2-8, 3-9). Negative control (Q4, only the B arm back to str): this assert fails.
    sp, how = eval_stats.seed_pairs("a", "b", {"a": [("a", 3), ("a", 1), ("a", 2)],
                                              "b": [("b", 10), ("b", 8), ("b", 9)]})
    assert how == "order" and [(x[1], y[1]) for x, y in sp] == [(1, 8), (2, 9), (3, 10)]
    # NumPy integer seeds (a seed that went through an array) sort by value, not as strings: 8 < 9 < 10
    sp, how = eval_stats.seed_pairs("a", "b", {"a": [("a", np.int64(10)), ("a", np.int64(8)), ("a", np.int64(9))],
                                              "b": [("b", np.int64(13)), ("b", np.int64(11)), ("b", np.int64(12))]})
    assert how == "order" and [(int(x[1]), int(y[1])) for x, y in sp] == [(8, 11), (9, 12), (10, 13)]


def test_t_quantile_refuses_a_non_positive_df():
    """df <= 0, NaN or inf: ValueError, for either tail (before: df = 0 returned ~4.5e-13 without a word, df < 0 raised
    ZeroDivisionError, NaN ran the bracket to its limit). A df just above 0 and the table value at df = 1 still
    work. Negative control (N13, the check removed): t_ppf(0.975, 0) returns a number and pytest.raises fails."""
    for df in (0, 0.0, -1, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            perm.t_ppf(0.975, df)
        with pytest.raises(ValueError):
            perm.t_ppf(0.025, df)
    assert perm.t_ppf(0.975, 1) == pytest.approx(12.706204736, abs=1e-6)
    assert np.isfinite(perm.t_ppf(0.975, 0.5)) and perm.t_ppf(0.975, 0.5) > perm.t_ppf(0.975, 1)
