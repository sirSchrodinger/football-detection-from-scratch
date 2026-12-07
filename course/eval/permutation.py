"""Inference with few, unequal venues (own NumPy code): a venue-clustered paired permutation test for a
difference of AP, a venue jackknife interval with a Student-t quantile, and box-level proportions (precision,
recall) with a cluster interval and their effective number of boxes. docs/methods/eval_statistics.md derives
each one.

Why venues. Frames of one venue share the camera, the light and the players, so they are not independent: the
unit a new venue changes is the venue. val-50 has 11 venues holding 1 to 8 frames each, which is too few for a
percentile bootstrap to keep its nominal coverage (0.81-0.91 measured for 0.95).

Permutation (paired). Arms A and B are scored on the same frames. If A and B are the same detector (H0), which
of the two produced a venue's detections is an arbitrary label, so swapping the labels of all frames of a venue
gives a data set exactly as likely as the observed one. Every swap pattern s in {0, 1}^V (V venues) gives arms
A^s, B^s and a difference D(s) = AP(A^s) - AP(B^s); s = 0 is the observed D. Two-sided p = the share of
patterns with |D(s)| >= |D(0)|. With V <= exact_max all 2^V patterns are enumerated (the complement of s gives
-D(s), so the smallest p is 2 / 2^V); with more, Monte Carlo patterns, p = (1 + #{|D| >= |D(0)|}) / (1 + R).

What H0 is. The test holds its level when each run's detections are independent across venues given the frames
(a run's density factorises over venue blocks). A run-level effect (a seed better or worse on every venue) breaks
that: the swapped arms mix two seeds and the test rejects too often (docs/methods/eval_statistics.md §1, §6 part
I). It tests "these runs are exchangeable venue by venue", not "the methods differ beyond seed variance".

AP is computed from one match table per (run, IoU threshold) in course/tools/eval_methods.py's format: dict with
"score", "tp", "frame" (counted detections, descending score) and "n_gt" (per frame), scored under frame weights
by a function ap_fn(table, W (R, n)) -> (R,) passed in (eval_methods.weighted_ap). Matching is per frame, so a
swap does not re-match anything: the two arms' tables are merged once (frames of B renumbered n..2n-1) and a
pattern becomes a 0/1 weight on each (frame, arm).
"""
import math

import numpy as np

EXACT_MAX = 12          # 2^12 = 4096 patterns; eval-32's 16 venues (65 536, AP[.5:.95]: minutes) go Monte Carlo
MC = 10000
SEED = 485
LEVEL = 0.95
CHUNK = 256


# ------------------------------------------------------------------ venues and patterns
def venue_index(venues):
    """(sorted venue names, index (n,) of each frame's venue)."""
    names = sorted(set(venues))
    pos = {v: i for i, v in enumerate(names)}
    return names, np.asarray([pos[v] for v in venues], int)


def swap_patterns(n_venues, exact_max=EXACT_MAX, mc=MC, rng=None):
    """(patterns (R, V) of 0/1, exact). Row 0 is the identity (nothing swapped). Exact: all 2^V patterns, row r
    the binary digits of r. Otherwise row 0 and mc uniform random patterns."""
    V = int(n_venues)
    if V <= exact_max:
        r = np.arange(2 ** V)[:, None]
        return ((r >> np.arange(V)[None, :]) & 1).astype(float), True
    rng = np.random.default_rng(SEED) if rng is None else rng
    return np.vstack([np.zeros((1, V)), rng.integers(0, 2, (mc, V)).astype(float)]), False


def merge_tables(tab_a, tab_b, n_frames):
    """One table holding both arms: frame k of A stays k, frame k of B becomes n + k. Sorted by (descending
    score, frame index mod n, position in its own run's table): the order a physically swapped run has, since
    match_table orders equal scores by frame and then by the frame's own order. So every swap pattern, not only
    the unswapped arms, scores exactly as the physically swapped runs, also when the two arms share score values
    (A's and B's copies of one frame never both carry weight in an arm, so how they tie with each other does not
    matter)."""
    s = np.concatenate([tab_a["score"], tab_b["score"]])
    fr = np.concatenate([tab_a["frame"], tab_b["frame"]])
    pos = np.concatenate([np.arange(len(tab_a["score"])), np.arange(len(tab_b["score"]))])
    order = np.lexsort((pos, fr, -s))
    return {"score": s[order], "tp": np.concatenate([tab_a["tp"], tab_b["tp"]])[order],
            "frame": np.concatenate([tab_a["frame"], tab_b["frame"] + n_frames])[order],
            "n_gt": np.concatenate([tab_a["n_gt"], tab_b["n_gt"]])}


def arm_weights(F):
    """Frame swap indicators F (R, n) -> weights (R, 2n) of arm A^s and of arm B^s on a merged table."""
    F = np.asarray(F, float)
    return np.hstack([1 - F, F]), np.hstack([F, 1 - F])


def rank_scores(tab):
    """The table with every score replaced by its rank in the run, (rank of the score from below, ties sharing
    the highest rank) / count, in (0, 1]. A strictly increasing map of the run's own scores, so the run's own AP
    is unchanged; it makes two runs' scores comparable when the arms are merged (scores of an SVM margin and of a
    probability are not)."""
    s = np.asarray(tab["score"], float)
    out = dict(tab)
    out["score"] = np.searchsorted(np.sort(s), s, side="right") / max(len(s), 1)
    return out


def paired_delta(pairs, ap_fn, n_frames, scores="raw"):
    """D(F) for swap indicators F (R, n): the mean over the given (tab_a, tab_b) pairs (seeds, or IoU thresholds
    and seeds) of AP(A^s) - AP(B^s), the same swap for every pair. scores "rank": each run's scores are replaced
    by their within-run rank before merging (rank_scores; exploratory, docs/methods/eval_statistics.md §1)."""
    if scores == "rank":
        pairs = [(rank_scores(a), rank_scores(b)) for a, b in pairs]
    elif scores != "raw":
        raise ValueError(scores)
    merged = [merge_tables(a, b, n_frames) for a, b in pairs]

    def delta(F):
        wa, wb = arm_weights(F)
        return np.mean([ap_fn(m, wa) - ap_fn(m, wb) for m in merged], 0)
    return delta


def permutation_test(delta_fn, venues, exact_max=EXACT_MAX, mc=MC, seed=SEED, chunk=CHUNK):
    """Two-sided venue permutation test of D = delta_fn(no swap). delta_fn(F) -> (R,) for frame swap indicators
    F (R, n). Returns a JSON-able dict: observed, p, smallest attainable p, number of patterns, exact or Monte
    Carlo, and the null distribution's 2.5 / 97.5 percentiles."""
    names, idx = venue_index(venues)
    S, exact = swap_patterns(len(names), exact_max, mc, np.random.default_rng(seed))
    D = np.concatenate([np.asarray(delta_fn(S[i:i + chunk][:, idx]), float) for i in range(0, len(S), chunk)])
    if not np.isfinite(D).all():
        raise ValueError("a swap pattern gave an undefined difference (no labelled box?)")
    obs = float(D[0])
    tol = 1e-12 * max(1.0, abs(obs))           # equal to the observed up to rounding counts as "as extreme"
    ext = np.abs(D) >= abs(obs) - tol
    if exact:
        p, p_min = float(ext.mean()), 2.0 / len(D)
    else:
        p, p_min = float((1 + ext[1:].sum()) / len(D)), 1.0 / len(D)
    return {"observed": obs, "p": p, "p_min": p_min, "patterns": int(len(D)), "exact": bool(exact),
            "venues": len(names), "null_95": [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))],
            "seed": None if exact else int(seed)}


# ------------------------------------------------------------------ Student t (no SciPy)
def _betacf(a, b, x, eps=1e-15, itmax=500):
    """Continued fraction of the incomplete beta function (modified Lentz; Press et al., Numerical Recipes 6.4)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise ArithmeticError("incomplete beta: continued fraction did not converge")


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    """P(T <= t) for Student's t with df degrees of freedom: P(|T| > |t|) = I_{df / (df + t^2)}(df / 2, 1 / 2)."""
    tail = 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


BRACKET_MAX = 200      # doublings of the upper end: 2^200 ~ 1.6e60, far above any quantile a level here asks for


def t_ppf(q, df):
    """The q quantile of Student's t (bisection on t_cdf, to 1e-12). The upper end of the bracket is doubled from 1
    until t_cdf reaches q; past BRACKET_MAX doublings (t_cdf never reaching q, e.g. a broken t_cdf) it raises
    instead of looping for ever. df must be finite and > 0 (ValueError otherwise, NaN and inf included: df = inf is the normal quantile, which
    this bisection does not compute and used to fail on with a misleading "t_cdf did not reach q"): df = 0 used to return
    ~4.5e-13 without a word and df < 0 a ZeroDivisionError. The jackknife calls it with df >= 1 only."""
    if not 0.0 < q < 1.0:
        raise ValueError(q)
    if not (df > 0 and math.isfinite(df)):
        raise ValueError(f"t_ppf: df must be finite and > 0, got {df}")
    if q < 0.5:
        return -t_ppf(1.0 - q, df)
    lo, hi = 0.0, 1.0
    for _ in range(BRACKET_MAX):
        if t_cdf(hi, df) >= q:
            break
        hi *= 2.0
    else:
        raise ArithmeticError(f"t_ppf({q}, {df}): t_cdf did not reach q below t = 2^{BRACKET_MAX}")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------ intervals
def jackknife_t(stat_fn, venues, level=LEVEL):
    """Venue (delete-one-cluster) jackknife: theta_(-v) is the statistic with venue v's frames left out
    (weight 0), SE^2 = (V - 1) / V * sum_v (theta_(-v) - mean)^2, interval theta +- t_{V-1, (1+level)/2} SE.
    A venue whose removal leaves the statistic undefined (NaN: no labelled box left) is skipped and counted; then
    the k < V defined values are a jackknife of k venues: factor (k - 1) / k, mean over k, t on k - 1 df.
    stat_fn(W (R, n) frame weights) -> (R,)."""
    names, idx = venue_index(venues)
    V, n = len(names), len(idx)
    if V < 2:
        return {"estimate": float(stat_fn(np.ones((1, n)))[0]), "se": None, "ci": None, "df": 0}
    W = (idx[None, :] != np.arange(V)[:, None]).astype(float)
    full = float(np.asarray(stat_fn(np.ones((1, n))), float)[0])
    th = np.asarray(stat_fn(W), float)
    ok = np.isfinite(th)
    if not np.isfinite(full) or ok.sum() < 2:
        return {"estimate": full, "se": None, "ci": None, "df": int(ok.sum()) - 1}
    th = th[ok]
    k = len(th)
    se = math.sqrt((k - 1) / k * float(((th - th.mean()) ** 2).sum()))
    q = t_ppf(0.5 + level / 2, k - 1)
    return {"estimate": full, "se": se, "ci": [full - q * se, full + q * se], "df": k - 1, "t": q,
            "left_out_undefined": int((~ok).sum())}


def cluster_ratio(num, den, venues, boot=2000, seed=SEED, level=LEVEL):
    """A box-level proportion r = sum num / sum den (num, den per frame, e.g. matched and labelled boxes:
    recall) with its venue-cluster uncertainty. Linearised cluster variance (ratio estimator):
    Var(r) ~ V / (V - 1) * sum_v (num_v - r den_v)^2 / (sum den)^2; design effect = Var(r) / (r (1 - r) / sum den);
    effective number of boxes n_eff = r (1 - r) / Var(r) = sum den / deff. The interval is the venue percentile
    bootstrap (a venue's frames drawn together). No iid box interval is returned on purpose. With fewer than 2
    venues there is no between-venue variance to estimate: se_cluster, deff, n_eff and ci_venues are None (the
    formula would give 0, which reads as "no uncertainty")."""
    names, idx = venue_index(venues)
    V = len(names)
    nv = np.bincount(idx, np.asarray(num, float), V)
    dv = np.bincount(idx, np.asarray(den, float), V)
    tot = dv.sum()
    if tot <= 0:
        return {"value": None, "boxes": 0}
    r = float(nv.sum() / tot)
    if V < 2:
        return {"value": r, "boxes": float(tot), "venues": V, "se_cluster": None, "deff": None, "n_eff": None,
                "ci_venues": None}
    var = V / max(V - 1, 1) * float(((nv - r * dv) ** 2).sum()) / tot ** 2
    iid = r * (1 - r) / tot
    out = {"value": r, "boxes": float(tot), "venues": V, "se_cluster": math.sqrt(var),
           "deff": var / iid if iid > 0 else None, "n_eff": r * (1 - r) / var if var > 0 else None}
    if boot:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, V, (boot, V))
        cnt = np.stack([np.bincount(d, minlength=V) for d in draws]).astype(float)
        dd = cnt @ dv
        rr = np.divide(cnt @ nv, dd, out=np.full(boot, np.nan), where=dd > 0)
        a = (1 - level) / 2 * 100
        out["ci_venues"] = [float(np.nanpercentile(rr, a)), float(np.nanpercentile(rr, 100 - a))]
    return out


def box_counts_at(tab, thr):
    """Per frame, from a match table at one IoU: matched detections (TP), counted detections and labelled boxes,
    keeping the detections with score >= thr (greedy matching goes in score order, so the matches of the kept
    detections are the ones they had among all)."""
    n = len(tab["n_gt"])
    keep = tab["score"] >= thr
    fr = tab["frame"][keep]
    tp = np.bincount(fr, tab["tp"][keep].astype(float), n)
    det = np.bincount(fr, None, n).astype(float)
    return tp, det, np.asarray(tab["n_gt"], float)
