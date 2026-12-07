"""The statistics layer of course/tools/eval_methods.py (E1a): what `score` adds when asked.

    --perm            per pair A:B, the venue-clustered paired permutation test of the AP50, AP75 and AP[.5:.95]
                      differences (AP75: the A3 preregistration's primary; exact over all 2^V venue swaps up to 12 venues, Monte Carlo beyond) and the
                      venue jackknife-t interval beside the bootstrap ones; per method a jackknife-t interval
                      (--perm-scores rank: within-run score ranks before merging the arms, exploratory)
    --by-source       AP by ground-truth source (annotation field "source"; data_tools/gt_sources.py writes it):
                      each source alone, every source, and the detector-proposed ones together, the other
                      sources' boxes ignored (course/eval/ap.py ap_by_source)
    --errors          TIDE-style error decomposition per run (course/eval/errors.py), by labelled height and,
                      with --frame-groups <json {frame_id: group}>, by frame group
    --pr-at S         box-level precision and recall of the detections with score >= S, with the venue-cluster
                      interval and the effective number of boxes (no iid box interval)

course/eval/permutation.py and errors.py hold the statistics; this module only feeds them the shell's runs and
match tables. Venue names never appear in what it adds (venues are counted, not named).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from course.eval import errors as tide
from course.eval import permutation as perm
from course.eval.ap import ap_by_source
from course.tools import eval_methods as em

PERM_KEYS = {"AP50": (0.5,), "AP75": (0.75,), "mAP": em.IOUS}   # each test seeds its own patterns: order is free
# measured A/A false-positive rates of the exact venue permutation test at 0.05 (raw scores, val-50 layout,
# synthetic; docs/methods/eval_statistics.md section 6): printed beside every p, as the preregistration asks
AA_NOTE = ("A/A false-positive rate of this test at 0.05, measured on synthetic val-50-layout pairs without a seed "
           "effect: 0.066 (1000 pairs, preregistered success <= 0.064 missed), 0.0515 (2000 pairs, another seed), "
           "0.0508 (4000 pairs, 4 seeds, independent re-run); rank scores 0.037 (300, exploratory). CAUTION: the "
           "test assumes the runs are exchangeable venue by venue and leaves seed-to-seed variance out; with a "
           "run-level (seed) effect on every venue it rejects far too often (section 6 part I), so with 1-3 seeds "
           "per arm this p alone does not decide a method claim. docs/methods/eval_statistics.md sections 1, 6, 7.")
PROPOSED = ("proposal", "proposal_edited")


def source_subsets(gt):
    """{name: sources}: every source alone, "all", and "proposed" (detector-proposed boxes, edited or not)."""
    present = sorted({s for src in gt["sources"] for s in src})
    subs = {"all": set(present)}
    subs.update({s: {s} for s in present})
    prop = set(PROPOSED) & set(present)
    if len(prop) > 1:
        subs["proposed"] = prop
    return subs


def seed_order(s):
    """Sort key of a seed: numbers by value (8 < 9 < 10; sorting by str put 10 before 8), anything else (a str,
    None) after all numbers, by its str. NumPy integers and floats count as numbers (a seed read through NumPy
    is an np.int64, not an int). For three-digit seeds (485-487) both orders are the same."""
    return (0, s) if isinstance(s, (int, float, np.integer, np.floating)) and not isinstance(s, bool) else (1, str(s))


def seed_pairs(a, b, methods):
    """[(run key of A, run key of B)]: shared seeds (in seed_order); else equal counts paired in seed_order."""
    sa = sorted(methods[a], key=lambda k: seed_order(k[1]))
    sb = sorted(methods[b], key=lambda k: seed_order(k[1]))
    common = sorted({k[1] for k in sa} & {k[1] for k in sb}, key=seed_order)
    if common:
        return [((a, s), (b, s)) for s in common], "seed"
    if len(sa) == len(sb):
        return list(zip(sa, sb)), "order"
    raise em.RefusedRun(f"pair {a}:{b}: no shared seed and {len(sa)} vs {len(sb)} runs; a paired permutation "
                        "needs runs paired one to one")


def add_stats(res, runs, gt, pairs=(), perm_test=False, by_source=False, errors=False, frame_groups=None,
              pr_at=None, exact_max=perm.EXACT_MAX, mc=perm.MC, seed=em.SEED, perm_scores="raw"):
    """Add the requested layers to the result of eval_methods.score_runs (in place) and return it."""
    n = len(gt["frames"])
    methods = defaultdict(list)
    for key in runs:
        methods[key[0]].append(key)
    need_iou = set()
    if perm_test:
        need_iou |= set(em.IOUS)
    if pr_at is not None:
        need_iou.add(0.5)
    tabs = {key: {t: em.match_table(r["dets"], gt, t) for t in sorted(need_iou)} for key, r in runs.items()}
    stats = {}
    if perm_test:
        V = len(set(gt["venues"]))
        if V > perm.EXACT_MAX and exact_max >= V:
            print(f"eval_stats: {V} venues enumerated exactly ({2 ** V} patterns per pair and IoU): this can take "
                  f"many minutes with AP[.5:.95]; --perm-exact-max {perm.EXACT_MAX} uses {mc} Monte Carlo patterns",
                  file=sys.stderr)
        stats["permutation"] = {"exact_max": exact_max, "mc": mc, "seed": seed, "scores": perm_scores, "pairs": {},
                                "methods": {}}
        for m, keys in sorted(methods.items()):
            row = {}
            for k, ious in PERM_KEYS.items():
                fn = (lambda W, keys=keys, ious=ious:
                      np.mean([em.weighted_ap(tabs[key][t], W) for key in keys for t in ious], 0))
                row[k] = perm.jackknife_t(fn, gt["venues"])
            stats["permutation"]["methods"][m] = row
        for a, b in pairs:
            if a not in methods or b not in methods:
                raise em.RefusedRun(f"pair {a}:{b}: no runs of {a if a not in methods else b}")
            sp, how = seed_pairs(a, b, methods)
            row = {"paired_by": how, "seeds": [[ka[1], kb[1]] for ka, kb in sp]}
            for k, ious in PERM_KEYS.items():
                tp = [(tabs[ka][t], tabs[kb][t]) for ka, kb in sp for t in ious]
                test = perm.permutation_test(perm.paired_delta(tp, em.weighted_ap, n, perm_scores), gt["venues"],
                                             exact_max, mc, seed)
                jk = perm.jackknife_t(lambda W, tp=tp: np.mean([em.weighted_ap(x, W) - em.weighted_ap(y, W)
                                                                for x, y in tp], 0), gt["venues"])
                row[k] = {**test, "jackknife_t": jk}
            stats["permutation"]["pairs"][f"{a} - {b}"] = row
    if by_source:
        if "sources" not in gt:
            raise em.RefusedRun(f"{gt['path']}: no annotation carries a 'source' (data_tools/gt_sources.py)")
        subs = source_subsets(gt)
        per_run = {f"{k[0]}|s{k[1]}": ap_by_source(r["dets"], gt["boxes"], gt["sources"], subs, gt["ignore"])
                   for k, r in sorted(runs.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))}
        per_m = {}
        for m, keys in sorted(methods.items()):
            rows = [per_run[f"{k[0]}|s{k[1]}"] for k in keys]
            per_m[m] = {s: {"n_gt": rows[0][s]["n_gt"],
                            **{q: (None if rows[0][s][q] is None else float(np.mean([r[s][q] for r in rows])))
                               for q in ("AP50_voc", "AP50", "AP75", "mAP")}} for s in subs}
        stats["by_source"] = {"subsets": {k: sorted(v) for k, v in subs.items()}, "rule": "other sources ignored",
                              "runs": per_run, "methods": per_m}
    if errors:
        groups = None
        if frame_groups is not None:
            fg = frame_groups if isinstance(frame_groups, dict) else json.loads(Path(frame_groups).read_text())
            missing = [f for f in gt["frames"] if f not in fg]
            if missing:
                raise em.RefusedRun(f"frame groups: {len(missing)} frame(s) without a group, e.g. {missing[0]!r}")
            groups = [fg[f] for f in gt["frames"]]
        stats["errors"] = {f"{k[0]}|s{k[1]}": tide.decompose(r["dets"], gt["boxes"], gt["ignore"], groups)
                           for k, r in sorted(runs.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))}
    if pr_at is not None:
        out = {}
        for key in sorted(runs, key=lambda k: (k[0], str(k[1]))):
            tp, det, ngt = perm.box_counts_at(tabs[key][0.5], float(pr_at))
            out[f"{key[0]}|s{key[1]}"] = {"score_min": float(pr_at),
                                          "recall": perm.cluster_ratio(tp, ngt, gt["venues"], seed=seed),
                                          "precision": perm.cluster_ratio(tp, det, gt["venues"], seed=seed)}
        stats["box_pr"] = out
    res["stats"] = stats
    return res


# ------------------------------------------------------------------ report
def _f(v, sign=False):
    if v is None or not np.isfinite(v):
        return "-"
    return f"{v:+.3f}" if sign else f"{v:.3f}"


def _ci(c, sign=False):
    return "-" if not c else f"[{_f(c[0], sign)}, {_f(c[1], sign)}]"


def _p(t):
    return f"{t['p']:.4f} (min {t['p_min']:.4f}, {'exact' if t['exact'] else 'MC'} {t['patterns']})"


def markdown(res):
    st = res.get("stats") or {}
    lines = []
    if "permutation" in st:
        P = st["permutation"]
        lines += ["", "Venue jackknife-t intervals (95 %, t on V - 1 df; seeds held fixed):", "",
                  "| method | AP50 | jackknife-t CI | AP[.5:.95] | jackknife-t CI |", "|---|---|---|---|---|"]
        for m, r in P["methods"].items():
            lines.append(f"| {m} | {_f(r['AP50']['estimate'])} | {_ci(r['AP50']['ci'])} | {_f(r['mAP']['estimate'])} | "
                         f"{_ci(r['mAP']['ci'])} |")
        if P["pairs"]:
            lines += ["", f"Paired venue permutation (a venue's frames swap arms together; two-sided p; "
                          f"{P['scores']} scores):", "",
                      "| A - B | paired by | AP50 diff | p | jackknife-t CI | AP[.5:.95] diff | p | jackknife-t CI |",
                      "|---|---|---|---|---|---|---|---|"]
            for name, r in P["pairs"].items():
                a, m = r["AP50"], r["mAP"]
                lines.append(f"| {name} | {r['paired_by']} ({len(r['seeds'])}) | {_f(a['observed'], True)} | {_p(a)} | "
                             f"{_ci(a['jackknife_t']['ci'], True)} | {_f(m['observed'], True)} | {_p(m)} | "
                             f"{_ci(m['jackknife_t']['ci'], True)} |")
            lines += ["", "AP75 (docs/prereg/A3-giou-egitim.md primary; its A/A rate is not the AP50 one below):", "",
                      "| A - B | AP75 diff | p | jackknife-t CI |", "|---|---|---|---|"]
            for name, r in P["pairs"].items():
                if "AP75" in r:
                    t = r["AP75"]
                    lines.append(f"| {name} | {_f(t['observed'], True)} | {_p(t)} | {_ci(t['jackknife_t']['ci'], True)} |")
            lines += ["", AA_NOTE]
    if "by_source" in st:
        B = st["by_source"]
        subs = list(B["subsets"])
        first = next(iter(B["methods"].values()), {})
        lines += ["", "AP by ground-truth source (other sources' boxes ignored; AP50 VOC / AP50 / AP75 / AP[.5:.95]):", "",
                  "| method | " + " | ".join(f"{s} (n={first.get(s, {}).get('n_gt', 0)})" for s in subs) + " |",
                  "|" + "---|" * (len(subs) + 1)]
        for m, r in B["methods"].items():
            lines.append(f"| {m} | " + " | ".join(f"{_f(r[s]['AP50_voc'])} / {_f(r[s]['AP50'])} / {_f(r[s]['AP75'])} / "
                                                  f"{_f(r[s]['mAP'])}" for s in subs) + " |")
    if "errors" in st:
        lines += ["", "Error decomposition (TIDE, IoU 0.5 / background 0.1, COCO 101-point AP50; dAP = gain from "
                  "fixing only that type; count in brackets):", "",
                  "| run | AP50 | Loc | Dupe | Bkg | Miss | FP | FN |", "|---|---|---|---|---|---|---|---|"]
        for name, e in st["errors"].items():
            c = e["counts"]
            lines.append(f"| {name} | {_f(e['AP'])} | " + " | ".join(f"{_f(e['dAP'][t], True)} ({c[t]})" for t in tide.TYPES)
                         + f" | {_f(e['dAP_FP'], True)} | {_f(e['dAP_FN'], True)} |")
        first = next(iter(st["errors"].values()), None)
        if first:
            for part in ("by_size", "by_group"):
                if part not in first:
                    continue
                labels = list(first[part])
                lines += ["", f"dAP by {'labelled height' if part == 'by_size' else 'frame group'} (Loc / Dupe / Bkg / Miss):",
                          "", "| run | " + " | ".join(str(x) for x in labels) + " |", "|" + "---|" * (len(labels) + 1)]
                for name, e in st["errors"].items():
                    lines.append(f"| {name} | " + " | ".join(" / ".join(_f(e[part][x]['dAP'][t], True) for t in tide.TYPES)
                                                            for x in labels) + " |")
    if "box_pr" in st:
        lines += ["", "Box-level precision and recall (venue-cluster bootstrap interval; n_eff = effective boxes):", "",
                  "| run | score >= | recall | CI venues | n_eff / boxes | precision | CI venues | n_eff / dets |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, r in st["box_pr"].items():
            R, Pp = r["recall"], r["precision"]
            ne = lambda x: "-" if x.get("n_eff") is None else f"{x['n_eff']:.0f} / {x['boxes']:.0f}"
            lines.append(f"| {name} | {r['score_min']:g} | {_f(R.get('value'))} | {_ci(R.get('ci_venues'))} | {ne(R)} | "
                         f"{_f(Pp.get('value'))} | {_ci(Pp.get('ci_venues'))} | {ne(Pp)} |")
    return "\n".join(lines)
