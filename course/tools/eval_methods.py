"""One scoring shell for the four methods on the val split (course/eval, own code).

Every method hands in its detections in one format, JSON lines, one file per run (method x seed):
    {"run": {"method": "m1_gmm", "seed": 0, "selection": "last", "frames": ["<frame id>", ...], ...}}
    {"frame_id": "190000001_cam0_t00100.0", "box": [x1, y1, x2, y2], "score": 0.83, "method": "m1_gmm", "seed": 0}
The run record comes first and lists every frame the run detected on, so a frame without detections is told
apart from a frame the run never saw. Boxes are in the frame's own pixels, x2/y2 exclusive
(course/bgmodel/morphology.py).

Refused (RefusedRun): a file without a run record or with two; a detection whose method/seed differ from the
record's; two files of one (method, seed); a run that skipped a ground-truth frame or detected on a frame the
ground truth does not hold; a test-manifest frame (data_index/frames_test.json) in the ground truth or in a run;
a run whose `selection` is not one the protocol allows: "last" (the last step), "fixed" (a step or setting fixed
before looking at the scored frames) or "train_internal" (chosen by a criterion on training data only, e.g.
method 2's and method 4's select part). A checkpoint picked by its score on the frames being scored is selection
optimism (~0.047 AP here) and never read: this shell only scores the outputs it is given, it chooses nothing.

Metrics (course/eval/ap.py's matching: greedy per frame, iscrowd boxes are ignore regions): COCO 101-point AP50,
AP75 and AP[.5:.95], VOC all-point AP50, recall at IoU 0.5 over all detections; by labelled box height (SIZES,
frame pixels, COCO's rule: a GT box outside the range is ignored, an unmatched detection outside it dropped);
per venue.

Uncertainty. Matching is per frame, so a bootstrap resample is a vector of frame weights (how often each frame
was drawn) over the same matched detections, and precision/recall become weighted cumulative sums: every
resample is scored at once. Two resamplings with the same draws for every run: frames, and venues (clusters: a
venue's frames are drawn together; the unit the split was made in, the honest one for a new venue). 95 %
percentile intervals. A method with several seeds is scored per seed and as the seed mean, whose intervals hold
the seeds fixed (the seed SD is reported beside them). Paired comparison A - B: the difference of the seed means
on the same resamples (seed by seed where both runs have the seed), its interval, and the share of resamples
with A - B <= 0.

    python -m course.tools.eval_methods score --gt <instances_val.json> --dets <dir or .jsonl> ... \
        [--pair m1_gmm_prior:m1_gmm ...] [--boot 2000] [--out scores.json] [--md scores.md] \
        [--perm] [--by-source] [--errors [--frame-groups groups.json]] [--pr-at 0.3]   (course/tools/eval_stats.py)
    python -m course.tools.eval_methods convert-coco --pred <predictions.json> --gt <the GT whose ids it uses> \
        --method m2_svm --seed 0 --selection train_internal --selected-on select --out m2_svm_s0.jsonl
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from course.eval.ap import match_detections
from course.paths import REPO

SIZES = {"small": (0.0, 40.0), "medium": (40.0, 80.0), "large": (80.0, float("inf"))}
IOUS = tuple(float(t) for t in np.round(np.arange(0.5, 0.96, 0.05), 2))
SELECTIONS = ("last", "fixed", "train_internal")
BOOT = 2000
SEED = 485
LEVEL = 0.95
TEST_MANIFEST = REPO / "data_index" / "frames_test.json"
POINT_KEYS = ("AP50", "AP75", "mAP", "AP50_voc", "recall50") + tuple(f"{s}_{k}" for s in SIZES for k in ("AP50", "mAP"))
BOOT_KEYS = ("AP50", "AP75", "mAP", "AP50_voc", "recall50") + tuple(f"{s}_AP50" for s in SIZES)


class RefusedRun(ValueError):
    """Detections or ground truth the protocol does not score."""


# ------------------------------------------------------------------ input
def test_frame_ids(path=TEST_MANIFEST):
    p = Path(path)
    return {e["frame_id"] for e in json.loads(p.read_text()).get("frames", [])} if p.is_file() else set()


def load_gt(path, test_ids=None):
    """COCO ground truth (data_tools/export_val.py) -> {frames, venues, boxes (xyxy), ignore}, in file order."""
    c = json.loads(Path(path).read_text())
    frames = [im.get("frame_id") or Path(im["file_name"]).stem for im in c["images"]]
    if len(set(frames)) != len(frames):
        raise RefusedRun(f"{path}: a frame is listed twice")
    bad = sorted(set(frames) & (test_frame_ids() if test_ids is None else set(test_ids)))
    if bad:
        raise RefusedRun(f"{path} holds {len(bad)} test frame(s), e.g. {bad[0]!r}: the test split is not scored here")
    pos = {im["id"]: k for k, im in enumerate(c["images"])}
    boxes, ign, src = [[] for _ in frames], [[] for _ in frames], [[] for _ in frames]
    for a in c["annotations"]:
        k = pos.get(a["image_id"])
        if k is None:
            continue
        x, y, w, h = a["bbox"]
        boxes[k].append([x, y, x + w, y + h])
        ign[k].append(bool(a.get("iscrowd", 0)))
        src[k].append(a.get("source"))
    venues = [im.get("venue") or f.rsplit("_t", 1)[0] for im, f in zip(c["images"], frames)]
    out = {"frames": frames, "venues": venues, "boxes": [np.asarray(b, float).reshape(-1, 4) for b in boxes],
           "ignore": [np.asarray(i, bool) for i in ign], "path": str(path)}
    if any(v is not None for s in src for v in s):   # who drew each box (data_tools/gt_sources.py), for --by-source
        out["sources"] = [[v if v is not None else "unknown" for v in s] for s in src]
    return out


def run_files(specs):
    """.jsonl files of the given files and directories (a directory: its *.jsonl, sorted)."""
    out = []
    for s in specs:
        p = Path(s)
        out += sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    return out


def read_run(path):
    """(record, {frame_id: (boxes (n,4), scores (n,))}) of one detection file."""
    rec, dets = None, defaultdict(lambda: ([], []))
    for k, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "run" in row:
            if rec is not None:
                raise RefusedRun(f"{path}:{k}: a second run record (one run per file)")
            rec = row["run"]
            continue
        if rec is None:
            raise RefusedRun(f"{path}:{k}: a detection before the run record")
        if row.get("method", rec["method"]) != rec["method"] or row.get("seed", rec.get("seed")) != rec.get("seed"):
            raise RefusedRun(f"{path}:{k}: method/seed {row.get('method')}/{row.get('seed')} differ from the record's")
        b = [float(v) for v in row["box"]]
        if len(b) != 4 or not (b[2] > b[0] and b[3] > b[1]) or not np.isfinite(b + [float(row["score"])]).all():
            raise RefusedRun(f"{path}:{k}: box {row['box']} is not [x1, y1, x2, y2] with x2 > x1, y2 > y1")
        d = dets[row["frame_id"]]
        d[0].append(b)
        d[1].append(float(row["score"]))
    if rec is None:
        raise RefusedRun(f"{path}: no run record")
    for key in ("method", "selection", "frames"):
        if key not in rec:
            raise RefusedRun(f"{path}: the run record has no {key!r}")
    if rec["selection"] not in SELECTIONS:
        raise RefusedRun(f"{path}: selection {rec['selection']!r}; only {', '.join(SELECTIONS)} are scored "
                         "(a checkpoint chosen on the scored frames is selection optimism)")
    stray = sorted(set(dets) - set(rec["frames"]))
    if stray:
        raise RefusedRun(f"{path}: detections on {len(stray)} frame(s) the run record does not list, e.g. {stray[0]!r}")
    return rec, {f: (np.asarray(b, float).reshape(-1, 4), np.asarray(s, float)) for f, (b, s) in dets.items()}


def load_runs(files, gt, test_ids=None):
    """{(method, seed): {"record", "dets": [(boxes, scores)] in the ground truth's frame order, "file"}}."""
    test_ids = test_frame_ids() if test_ids is None else set(test_ids)
    runs = {}
    for path in files:
        rec, dets = read_run(path)
        key = (rec["method"], rec.get("seed"))
        if key in runs:
            raise RefusedRun(f"{path}: {key} is also in {runs[key]['file']}")
        listed = set(rec["frames"])
        bad = sorted(listed & test_ids)
        if bad:
            raise RefusedRun(f"{path}: {len(bad)} test frame(s), e.g. {bad[0]!r}")
        missing = [f for f in gt["frames"] if f not in listed]
        if missing:
            raise RefusedRun(f"{path}: the run skipped {len(missing)} ground-truth frame(s), e.g. {missing[0]!r}")
        extra = sorted(listed - set(gt["frames"]))
        if extra:
            raise RefusedRun(f"{path}: {len(extra)} frame(s) the ground truth does not hold, e.g. {extra[0]!r} "
                             f"(detections for another set?)")
        empty = (np.zeros((0, 4)), np.zeros(0))
        runs[key] = {"record": rec, "dets": [dets.get(f, empty) for f in gt["frames"]], "file": str(path)}
    return runs


# ------------------------------------------------------------------ scoring
def match_table(dets, gt, iou_thr, size_range=None):
    """Matched detections over all frames: score, tp, frame index of the counted ones (descending score, stable),
    and n_gt per frame. Same matching and order as course/eval/ap.py's coco_map."""
    s_all, tp_all, fr_all, n_gt = [], [], [], []
    for k, ((b, s), g, ig) in enumerate(zip(dets, gt["boxes"], gt["ignore"])):
        s_, tp, cnt, n = match_detections([(b, s)], [g], iou_thr, [ig], size_range)
        s_all.append(s_[cnt]), tp_all.append(tp[cnt]), fr_all.append(np.full(int(cnt.sum()), k))
        n_gt.append(n)
    s = np.concatenate(s_all) if s_all else np.zeros(0)
    order = np.argsort(-s, kind="stable")
    return {"score": s[order], "tp": np.concatenate(tp_all).astype(bool)[order] if tp_all else np.zeros(0, bool),
            "frame": np.concatenate(fr_all).astype(int)[order] if fr_all else np.zeros(0, int),
            "n_gt": np.asarray(n_gt, float)}


def weighted_pr(tab, W):
    """Precision and recall (R, n) and the GT count (R,) of a match table under frame weights W (R, n_frames)."""
    w = W[:, tab["frame"]]
    ctp = np.cumsum(w * tab["tp"], 1)
    cfp = np.cumsum(w * ~tab["tp"], 1)
    ngt = W @ tab["n_gt"]
    d = ctp + cfp
    prec = np.divide(ctp, d, out=np.zeros_like(ctp), where=d > 0)
    rec = ctp / np.maximum(ngt, 1e-12)[:, None]
    return prec, rec, ngt


def weighted_ap(tab, W, method="coco101"):
    """AP (R,) for every row of frame weights W; NaN where no GT box carries weight. Integer weights give the
    AP of the resampled frames (course/eval/ap.py average_precision) up to the order of tied scores."""
    W = np.atleast_2d(np.asarray(W, float))
    prec, rec, ngt = weighted_pr(tab, W)
    R, n = prec.shape
    out = np.zeros(R)
    if n:
        if method == "all_point":
            mrec = np.concatenate([np.zeros((R, 1)), rec, np.ones((R, 1))], 1)
            mpre = np.concatenate([np.zeros((R, 1)), prec, np.zeros((R, 1))], 1)
            mpre = np.maximum.accumulate(mpre[:, ::-1], 1)[:, ::-1]
            out = ((mrec[:, 1:] - mrec[:, :-1]) * mpre[:, 1:]).sum(1)
        elif method == "coco101":
            env = np.maximum.accumulate(prec[:, ::-1], 1)[:, ::-1]
            env = np.concatenate([env, np.zeros((R, 1))], 1)   # past the last recall: precision 0
            pts = np.linspace(0, 1, 101)
            pos = np.stack([np.searchsorted(r, pts, side="left") for r in rec])  # first index with recall >= pt
            out = np.take_along_axis(env, pos, 1).mean(1)
        else:
            raise ValueError(method)
    return np.where(ngt > 0, out, np.nan)


def tables(dets, gt):
    """Every match table a run's metrics need: {(size, iou): table}, size None = all heights."""
    out = {}
    for size in (None, *SIZES):
        rng = None if size is None else SIZES[size]
        for t in IOUS:
            out[(size, t)] = match_table(dets, gt, t, rng)
    return out


def metric_rows(tabs, W, keys=POINT_KEYS):
    """{metric: (R,)} under frame weights W (R, n_frames); a size's metrics are prefixed "<size>_"."""
    W = np.atleast_2d(np.asarray(W, float))
    cache = {}

    def ap(size, t, method="coco101"):
        if (size, t, method) not in cache:
            cache[(size, t, method)] = weighted_ap(tabs[(size, t)], W, method)
        return cache[(size, t, method)]
    res = {}
    for k in keys:
        head, _, rest = k.partition("_")
        size, name = (head, rest) if head in SIZES else (None, k)
        if name == "AP50":
            res[k] = ap(size, 0.5)
        elif name == "AP75":
            res[k] = ap(size, 0.75)
        elif name == "mAP":
            res[k] = np.mean(np.stack([ap(size, t) for t in IOUS]), 0)
        elif name == "AP50_voc":
            res[k] = ap(size, 0.5, "all_point")
        elif name == "recall50":
            t5 = tabs[(size, 0.5)]
            ngt = W @ t5["n_gt"]
            hit = (W[:, t5["frame"]] * t5["tp"]).sum(1)
            res[k] = np.where(ngt > 0, hit / np.maximum(ngt, 1e-12), np.nan)
        else:
            raise KeyError(k)
    return res


def frame_weights(n, R, rng):
    """(R, n) counts of each frame in R resamples of the n frames."""
    draws = rng.integers(0, n, (R, n))
    return np.stack([np.bincount(d, minlength=n) for d in draws]).astype(float)


def venue_weights(venues, R, rng):
    """(R, n) frame counts when the venues are resampled (a drawn venue brings all its frames)."""
    names = sorted(set(venues))
    idx = np.asarray([names.index(v) for v in venues])
    vc = frame_weights(len(names), R, rng)
    return vc[:, idx]


def interval(v, level=LEVEL):
    v = np.asarray(v, float)
    if not np.isfinite(v).any():
        return None
    a = (1 - level) / 2 * 100
    return [float(np.nanpercentile(v, a)), float(np.nanpercentile(v, 100 - a))]


def score_runs(runs, gt, boot=BOOT, seed=SEED, pairs=()):
    """Point metrics per run, per method (seed mean, SD), per venue and size; bootstrap intervals over frames and
    venues; paired differences. Returns a JSON-able dict."""
    n = len(gt["frames"])
    rng = np.random.default_rng(seed)
    Wf = frame_weights(n, boot, rng) if boot else None
    Wv = venue_weights(gt["venues"], boot, rng) if boot else None
    venues = sorted(set(gt["venues"]))
    Vind = np.stack([[float(v == name) for v in gt["venues"]] for name in venues])
    per_run, draws = {}, {}
    for key, r in sorted(runs.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        tabs = tables(r["dets"], gt)
        point = {k: float(v[0]) for k, v in metric_rows(tabs, np.ones((1, n))).items()}
        pv = metric_rows(tabs, Vind, ("AP50", "mAP", "recall50"))
        point["venues"] = {name: dict({k: float(pv[k][i]) for k in pv}, frames=int(Vind[i].sum()),
                                      gt=int(Vind[i] @ tabs[(None, 0.5)]["n_gt"])) for i, name in enumerate(venues)}
        point["detections"] = int(sum(len(s) for _, s in r["dets"]))
        point["gt"] = int(tabs[(None, 0.5)]["n_gt"].sum())
        point["gt_by_size"] = {s: int(tabs[(s, 0.5)]["n_gt"].sum()) for s in SIZES}
        per_run[f"{key[0]}|s{key[1]}"] = {"method": key[0], "seed": key[1], "file": r["file"],
                                         "record": {k: v for k, v in r["record"].items() if k != "frames"}, **point}
        if boot:
            draws[key] = {"frames": metric_rows(tabs, Wf, BOOT_KEYS), "venues": metric_rows(tabs, Wv, BOOT_KEYS)}
    methods = defaultdict(list)
    for key in runs:
        methods[key[0]].append(key)
    per_method = {}
    for m, keys in sorted(methods.items()):
        keys = sorted(keys, key=lambda k: str(k[1]))
        rows = [per_run[f"{k[0]}|s{k[1]}"] for k in keys]
        res = {"seeds": [k[1] for k in keys], "runs": len(keys)}
        for k in POINT_KEYS:
            v = np.asarray([row[k] for row in rows], float)
            res[k] = float(np.mean(v))
            res[f"{k}_seed_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
            res[f"{k}_seed_range"] = [float(v.min()), float(v.max())]
        res["venues"] = {name: dict({k: float(np.mean([row["venues"][name][k] for row in rows]))
                                     for k in ("AP50", "mAP", "recall50")},
                                    frames=rows[0]["venues"][name]["frames"], gt=rows[0]["venues"][name]["gt"])
                         for name in venues}
        if boot:
            for kind in ("frames", "venues"):
                res[f"ci_{kind}"] = {k: interval(np.mean([draws[key][kind][k] for key in keys], 0)) for k in BOOT_KEYS}
        per_method[m] = res
    out = {"gt": gt["path"], "frames": n, "venues": len(venues), "gt_boxes": int(sum((~i).sum() for i in gt["ignore"])),
           "boot": boot, "seed": seed, "level": LEVEL, "sizes": {k: list(v) for k, v in SIZES.items()},
           "methods": per_method, "runs": per_run, "pairs": {}}
    for a, b in pairs:
        out["pairs"][f"{a} - {b}"] = paired(a, b, methods, per_run, draws if boot else None)
    return out


def paired(a, b, methods, per_run, draws):
    """A - B on the same frames: seed by seed where both have the seed, else the difference of seed means."""
    if a not in methods or b not in methods:
        raise RefusedRun(f"pair {a}:{b}: no runs of {a if a not in methods else b}")
    sa, sb = {k[1] for k in methods[a]}, {k[1] for k in methods[b]}
    common = sorted(sa & sb, key=str)
    res = {"paired_by_seed": bool(common), "seeds": common or None}
    for k in BOOT_KEYS:
        if common:
            d = [per_run[f"{a}|s{s}"][k] - per_run[f"{b}|s{s}"][k] for s in common]
        else:
            d = [np.mean([per_run[f"{a}|s{s}"][k] for s in sa]) - np.mean([per_run[f"{b}|s{s}"][k] for s in sb])]
        res[k] = {"diff": float(np.mean(d)), "per_seed": [float(x) for x in d] if common else None}
        if draws is not None:
            for kind in ("frames", "venues"):
                if common:
                    dd = np.mean([draws[(a, s)][kind][k] - draws[(b, s)][kind][k] for s in common], 0)
                else:
                    dd = (np.mean([draws[(a, s)][kind][k] for s in sa], 0) - np.mean([draws[(b, s)][kind][k] for s in sb], 0))
                res[k][f"ci_{kind}"] = interval(dd)
                fin = dd[np.isfinite(dd)]
                res[k][f"not_better_share_{kind}"] = float((fin <= 0).mean()) if fin.size else None
    return res


# ------------------------------------------------------------------ report
def _ci(c):
    return "-" if not c else f"[{c[0]:.3f}, {c[1]:.3f}]"


def _f(v):
    return "-" if v is None or not np.isfinite(v) else f"{v:.3f}"


def markdown(res):
    lines = [f"Ground truth {res['gt']}: {res['frames']} frames, {res['venues']} venues, {res['gt_boxes']} boxes; "
             f"COCO 101-point AP; 95 % intervals from {res['boot']} resamples of frames / of venues "
             f"(seed {res['seed']}), seeds held fixed.", "",
             "| method | seeds | AP50 | AP50 CI frames | AP50 CI venues | AP75 | AP[.5:.95] | AP[.5:.95] CI venues | "
             "AP50 VOC | recall50 | seed SD AP50 |", "|" + "---|" * 11]
    for m, r in res["methods"].items():
        cf, cv = r.get("ci_frames", {}), r.get("ci_venues", {})
        lines.append(f"| {m} | {len(r['seeds'])} | {_f(r['AP50'])} | {_ci(cf.get('AP50'))} | {_ci(cv.get('AP50'))} | "
                     f"{_f(r['AP75'])} | {_f(r['mAP'])} | {_ci(cv.get('mAP'))} | {_f(r['AP50_voc'])} | "
                     f"{_f(r['recall50'])} | {_f(r['AP50_seed_sd'])} |")
    first = next(iter(res["runs"].values()), None)
    if first:
        n = first["gt_by_size"]
        lines += ["", "By labelled box height (frame px; AP50 [venue CI], AP[.5:.95]):", "",
                  "| method | " + " | ".join(f"{s} {SIZES[s][0]:g}-{SIZES[s][1]:g} (n={n[s]})" for s in SIZES) + " |",
                  "|" + "---|" * (len(SIZES) + 1)]
        for m, r in res["methods"].items():
            cv = r.get("ci_venues", {})
            lines.append(f"| {m} | " + " | ".join(f"{_f(r[f'{s}_AP50'])} {_ci(cv.get(f'{s}_AP50'))}, {_f(r[f'{s}_mAP'])}"
                                                  for s in SIZES) + " |")
        names = list(first["venues"])
        lines += ["", "AP50 per venue (seed mean):", "",
                  "| method | " + " | ".join(f"{v} ({first['venues'][v]['frames']} fr, {first['venues'][v]['gt']} gt)"
                                            for v in names) + " |", "|" + "---|" * (len(names) + 1)]
        for m, r in res["methods"].items():
            lines.append(f"| {m} | " + " | ".join(_f(r["venues"][v]["AP50"]) for v in names) + " |")
    if res["pairs"]:
        lines += ["", "Paired differences (same resamples; seed by seed where both have the seed):", "",
                  "| A - B | seeds | AP50 diff | CI frames | CI venues | share <= 0 (venues) | AP[.5:.95] diff | CI venues |",
                  "|" + "---|" * 8]
        for name, p in res["pairs"].items():
            a, m = p["AP50"], p["mAP"]
            sign = lambda v: "-" if not np.isfinite(v) else f"{v:+.3f}"
            lines.append(f"| {name} | {len(p['seeds']) if p['seeds'] else 'means'} | {sign(a['diff'])} | "
                         f"{_ci(a.get('ci_frames'))} | {_ci(a.get('ci_venues'))} | {_f(a.get('not_better_share_venues'))} | "
                         f"{sign(m['diff'])} | {_ci(m.get('ci_venues'))} |")
    return "\n".join(lines)


# ------------------------------------------------------------------ adapters
def run_lines(record, dets_by_frame):
    """JSON lines of one run: the record, then one line per detection."""
    rec = dict(record)
    rec["frames"] = list(rec["frames"])
    out = [json.dumps({"run": rec})]
    for f in rec["frames"]:
        b, s = dets_by_frame.get(f, (np.zeros((0, 4)), np.zeros(0)))
        for bb, ss in zip(np.asarray(b, float).reshape(-1, 4), np.asarray(s, float)):
            out.append(json.dumps({"frame_id": f, "box": [round(float(v), 2) for v in bb], "score": round(float(ss), 6),
                                   "method": rec["method"], "seed": rec.get("seed")}))
    return "\n".join(out) + "\n"


def coco_provenance(pred_path):
    """(checkpoint, parts it was chosen on) from a predictions.json's metrics.json and its run's config.json
    (course/tools/infer_centernet.py, train_centernet.py), or (None, None)."""
    m = Path(pred_path).parent / "metrics.json"
    if not m.is_file():
        return None, None
    met = json.loads(m.read_text())
    ckpt, chosen_on = met.get("ckpt"), None
    if met.get("run") and (Path(met["run"]) / "config.json").is_file():
        chosen_on = json.loads((Path(met["run"]) / "config.json").read_text()).get("args", {}).get("val_parts")
    return ckpt, chosen_on


def convert_coco(pred_path, gt_path, method, seed, selection, selected_on=None, scored_part="eval", note=None):
    """A COCO detection list (predictions.json of train_hog.py / infer_centernet.py / eval_fullframe.py) and the
    ground truth whose image ids it uses -> the run's JSON lines. A checkpoint chosen by AP ("best*") is taken
    only as train_internal, chosen on parts other than the scored one."""
    if selection not in SELECTIONS:
        raise RefusedRun(f"selection {selection!r}: one of {', '.join(SELECTIONS)}")
    gt = json.loads(Path(gt_path).read_text())
    fid = {im["id"]: im.get("frame_id") or Path(im["file_name"]).stem for im in gt["images"]}
    ckpt, chosen_on = coco_provenance(pred_path)
    if ckpt and str(ckpt).startswith("best"):
        parts = set(str(selected_on or chosen_on or "").split(",")) - {""}
        if selection != "train_internal" or not parts:
            raise RefusedRun(f"{pred_path}: checkpoint {ckpt} was chosen by its AP; only a choice on training-side "
                             f"parts is scored (--selection train_internal --selected-on <parts>)")
        if scored_part in parts:
            raise RefusedRun(f"{pred_path}: checkpoint {ckpt} was chosen on {sorted(parts)}, which holds the scored "
                             f"part {scored_part!r}: selection optimism")
    dets = defaultdict(lambda: ([], []))
    for p in json.loads(Path(pred_path).read_text()):
        if p["image_id"] not in fid:
            raise RefusedRun(f"{pred_path}: image id {p['image_id']} is not in {gt_path}")
        x, y, w, h = p["bbox"]
        if w <= 0 or h <= 0:
            continue
        d = dets[fid[p["image_id"]]]
        d[0].append([x, y, x + w, y + h])
        d[1].append(p["score"])
    rec = {"method": method, "seed": seed, "selection": selection, "frames": list(fid.values()),
           "source": str(pred_path), "source_gt": str(gt_path), "checkpoint": ckpt,
           "selected_on": selected_on or chosen_on, "converted_from": "coco detection list"}
    if note:
        rec["note"] = note
    return run_lines(rec, {f: (np.asarray(b, float), np.asarray(s, float)) for f, (b, s) in dets.items()})


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--gt", required=True)
    sc.add_argument("--dets", nargs="+", required=True, help=".jsonl files or directories of them")
    sc.add_argument("--pair", nargs="*", default=[], help="A:B (method names) for paired differences")
    sc.add_argument("--boot", type=int, default=BOOT)
    sc.add_argument("--seed", type=int, default=SEED)
    sc.add_argument("--out", default=None)
    sc.add_argument("--md", default=None)
    sc.add_argument("--perm", action="store_true", help="venue permutation test per pair, jackknife-t intervals")
    sc.add_argument("--perm-exact-max", type=int, default=12, help="enumerate all 2^V swaps up to this many venues")
    sc.add_argument("--perm-mc", type=int, default=10000, help="Monte Carlo swap patterns beyond it")
    sc.add_argument("--perm-scores", choices=("raw", "rank"), default="raw", help="rank: within-run score ranks")
    sc.add_argument("--by-source", action="store_true", help="AP by GT source, other sources ignored")
    sc.add_argument("--errors", action="store_true", help="TIDE-style error decomposition per run")
    sc.add_argument("--frame-groups", default=None, help="json {frame_id: group} for --errors (e.g. day / night)")
    sc.add_argument("--pr-at", type=float, default=None, help="box-level precision / recall at score >= this")
    cv = sub.add_parser("convert-coco")
    cv.add_argument("--pred", required=True)
    cv.add_argument("--gt", required=True, help="the ground truth whose image ids the predictions use")
    cv.add_argument("--method", required=True)
    cv.add_argument("--seed", type=int, required=True)
    cv.add_argument("--selection", required=True, choices=SELECTIONS)
    cv.add_argument("--selected-on", default=None, help="parts a best-by-AP checkpoint was chosen on")
    cv.add_argument("--scored-part", default="eval")
    cv.add_argument("--note", default=None)
    cv.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "convert-coco":
        text = convert_coco(args.pred, args.gt, args.method, args.seed, args.selection, args.selected_on,
                            args.scored_part, args.note)
        Path(args.out).write_text(text)
        print(f"{args.out}: {text.count(chr(10)) - 1} detections")
        return
    gt = load_gt(args.gt)
    runs = load_runs(run_files(args.dets), gt)
    pairs = [tuple(p.split(":", 1)) for p in args.pair]
    res = score_runs(runs, gt, args.boot, args.seed, pairs)
    md = markdown(res)
    if args.perm or args.by_source or args.errors or args.pr_at is not None:   # E1a statistics layer
        from course.tools import eval_stats
        eval_stats.add_stats(res, runs, gt, pairs, args.perm, args.by_source, args.errors, args.frame_groups,
                             args.pr_at, args.perm_exact_max, args.perm_mc, args.seed, args.perm_scores)
        md += eval_stats.markdown(res)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    if args.md:
        Path(args.md).write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
