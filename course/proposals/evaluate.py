"""Scores of method 3 with the protocol of methods 2 and 4, bootstrap intervals, and proposal recall.

metrics(): course/centernet/evaluate.py's score() (course/eval: COCO mAP@[.5:.95], AP50, AP75, recall at
score >= 0.3 and 0.05, recall by height) plus AP50 by labelled height, as course/tools/train_hog.py reports
method 2; boxes flagged `ignore` are ignore regions. Also the same with occ-2 players ignored (geometry §d).

bootstrap(): 95 % percentile intervals of AP50 and AP[.5:.95] over resampled frames, or resampled venues
(the unit the split was made in). Matching is per image, so each frame's matches are computed once per IoU
threshold and a resample only re-sorts the concatenated matches: the same numbers as calling coco_map on
the resampled set (tests/test_m3_eval.py checks this).

proposal_recall(): the share of labelled players (occ 0-1, not ignored) with at least one proposal at IoU >=
0.5 and >= 0.7, overall, by height bucket (< 40, 40-80, >= 80 px) and by occlusion level (occ 2 counted
here, as a row of its own), with the number of proposals per frame: the ceiling of method 3 (design §2.3).
"""
import numpy as np

from course.centernet.evaluate import HEIGHT_BUCKETS, score
from course.eval.ap import coco_map, match_detections, pr_curve
from course.eval.boxes import box_iou

THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
RECALL_BUCKETS = ((0, 40), (40, 80), (80, 1e9))
BOOT = 2000


def gt_of(it, occ2_ignored=False):
    g = np.asarray(it["boxes"], float).reshape(-1, 4)
    ign = np.asarray(it.get("ignore") or [False] * len(g), bool)
    if occ2_ignored:
        ign = ign | (np.asarray(it.get("occ") or [0] * len(g)) >= 2)
    return g, ign


def metrics(items, dets):
    """dets: per item dict(boxes, scores)."""
    s = score([(dict(it, pose=None), d) for it, d in zip(items, dets)])
    pairs = [gt_of(it) for it in items]
    gts, ign = [p[0] for p in pairs], [p[1] for p in pairs]
    dl = [(d["boxes"], d["scores"]) for d in dets]
    s["AP50_by_height"] = {}
    for lo, hi in HEIGHT_BUCKETS:
        key = f"{lo}-{hi if hi < 1e9 else 'inf'}"
        s["AP50_by_height"][key] = coco_map(dl, gts, gt_ignore=ign, size_range=(lo, hi), thresholds=[0.5])["AP50"]
    pairs2 = [gt_of(it, True) for it in items]
    m2 = coco_map(dl, [p[0] for p in pairs2], gt_ignore=[p[1] for p in pairs2])
    s["occ2_ignored"] = {"AP50": m2["AP50"], "mAP": m2["mAP"], "AP75": m2["AP75"],
                         "gt_boxes": int(sum((~p[1]).sum() for p in pairs2))}
    return s


def _ap101(scores, tp, n_gt):
    if n_gt == 0:
        return float("nan")
    precision, recall = pr_curve(scores, tp, np.ones(len(scores), bool), n_gt)
    if precision.size == 0:
        return 0.0
    mpre = np.maximum.accumulate(precision[::-1])[::-1]
    pos = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([mpre[p] if p < len(mpre) else 0.0 for p in pos]))


def per_frame_matches(items, dets, occ2_ignored=False):
    """[[(scores, is_tp, n_gt) per threshold] per frame], the counted detections only."""
    out = []
    for it, d in zip(items, dets):
        g, ign = gt_of(it, occ2_ignored)
        row = []
        for t in THRESHOLDS:
            s, tp, cnt, n = match_detections([(d["boxes"], d["scores"])], [g], float(t), [ign])
            row.append((s[cnt], tp[cnt], n))
        out.append(row)
    return out


def aps_of(matches, frames):
    """(AP50, AP[.5:.95]) of a multiset of frame indices (COCO 101-point, as coco_map)."""
    aps = []
    for k in range(len(THRESHOLDS)):
        s = np.concatenate([matches[f][k][0] for f in frames]) if len(frames) else np.zeros(0)
        tp = np.concatenate([matches[f][k][1] for f in frames]) if len(frames) else np.zeros(0, bool)
        n = int(sum(matches[f][k][2] for f in frames))
        aps.append(_ap101(s, tp.astype(bool), n))
    return aps[0], float(np.mean(aps))


def bootstrap(items, dets, by="frame", n=BOOT, seed=485, occ2_ignored=False):
    """{"AP50": [lo, hi], "mAP": [lo, hi], "n_units": k} over resampled frames or venues."""
    matches = per_frame_matches(items, dets, occ2_ignored)
    rng = np.random.default_rng(seed)
    if by == "frame":
        units = [[k] for k in range(len(items))]
    else:
        venues = {}
        for k, it in enumerate(items):
            venues.setdefault(it.get("venue") or it["id"].rsplit("_t", 1)[0], []).append(k)
        units = list(venues.values())
    a50, amap = [], []
    for _ in range(n):
        pick = rng.integers(len(units), size=len(units))
        frames = [f for u in pick for f in units[u]]
        x, y = aps_of(matches, frames)
        a50.append(x)
        amap.append(y)
    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
    return {"AP50": q(a50), "mAP": q(amap), "n_units": len(units), "by": by, "resamples": n}


def paired_bootstrap(items, dets_a, dets_b, by="frame", n=BOOT, seed=485):
    """Interval of AP50(a) - AP50(b) and AP[.5:.95](a) - AP[.5:.95](b), the same resamples for both."""
    ma, mb = per_frame_matches(items, dets_a), per_frame_matches(items, dets_b)
    rng = np.random.default_rng(seed)
    units = [[k] for k in range(len(items))]
    if by == "venue":
        venues = {}
        for k, it in enumerate(items):
            venues.setdefault(it.get("venue") or it["id"].rsplit("_t", 1)[0], []).append(k)
        units = list(venues.values())
    d50, dm = [], []
    for _ in range(n):
        pick = rng.integers(len(units), size=len(units))
        frames = [f for u in pick for f in units[u]]
        a, b = aps_of(ma, frames), aps_of(mb, frames)
        d50.append(a[0] - b[0])
        dm.append(a[1] - b[1])
    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
    return {"AP50_diff": q(d50), "mAP_diff": q(dm), "by": by, "resamples": n}


def proposal_recall(items, proposals, thresholds=(0.5, 0.7)):
    """items: dataset items; proposals: per item (n, 4) array. Returns the dict described in the docstring."""
    best, hs, occs, n_prop = [], [], [], []
    for it, P in zip(items, proposals):
        g = np.asarray(it["boxes"], float).reshape(-1, 4)
        ign = np.asarray(it.get("ignore") or [False] * len(g), bool)
        occ = np.asarray(it.get("occ") or [0] * len(g))
        P = np.asarray(P, float).reshape(-1, 4)
        n_prop.append(len(P))
        keep = ~ign
        if not keep.any():
            continue
        iou = box_iou(g[keep], P).max(1) if len(P) else np.zeros(int(keep.sum()))
        best.append(iou)
        hs.append(g[keep, 3] - g[keep, 1])
        occs.append(occ[keep])
    best = np.concatenate(best) if best else np.zeros(0)
    hs = np.concatenate(hs) if hs else np.zeros(0)
    occs = np.concatenate(occs) if occs else np.zeros(0, int)
    out = {"proposals_per_frame": {"mean": float(np.mean(n_prop)) if n_prop else 0.0,
                                   "median": float(np.median(n_prop)) if n_prop else 0.0}}
    vis = occs < 2
    for t in thresholds:
        r = {"all": {"n": int(vis.sum()), "recall": float((best[vis] >= t).mean()) if vis.any() else None}}
        for lo, hi in RECALL_BUCKETS:
            m = vis & (hs >= lo) & (hs < hi)
            r[f"h{lo}-{hi if hi < 1e9 else 'inf'}"] = {"n": int(m.sum()),
                                                        "recall": float((best[m] >= t).mean()) if m.any() else None}
        for o in (0, 1, 2):
            m = occs == o
            r[f"occ{o}"] = {"n": int(m.sum()), "recall": float((best[m] >= t).mean()) if m.any() else None}
        out[f"iou{t}"] = r
    out["best_iou_median"] = float(np.median(best[vis])) if vis.any() else None
    return out
