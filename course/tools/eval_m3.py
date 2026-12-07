"""Score method-3 runs (course/tools/train_m3.py) on the val frames with the protocol of methods 2 and 4.

    python -m course.tools.eval_m3 --data <export> --props <props dir> --runs <run>[,<run> ...] \
        [--part val] [--xp cupy] [--summary <file.json>]

Per run: the model of the last step (last.npz); every proposal of every frame of the part is scored, boxes
decoded and suppressed by course/proposals/detect.py with its fixed settings (p >= 0.05, NMS IoU 0.5, at most
100 per frame; none of them tuned on val). Writes <run>/eval_<part>/:
  metrics.json      course/proposals/evaluate.py: COCO mAP@[.5:.95], AP50, AP75, recall, AP50 by height (the
                    centernet/evaluate.score() keys methods 2 and 4 report), the same with occ-2 players ignored,
                    95 % frame- and venue-bootstrap intervals; with and without box regression and their
                    paired difference; seconds per frame
  predictions.json  COCO detections with the export's image ids (a COCO-style scorer reads them)
With several runs, --summary gets each run's numbers and their mean and standard deviation; --compare A:B gives
paired bootstrap intervals of AP(A) - AP(B) from the two runs' predictions. --oracle adds the
labelled boxes to the proposals (eval_<part>_oracle/): the classifier's upper bound with perfect proposals
(design §8), a diagnostic that reads the labels and is never a result of the method.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from course import backend as B
from course.proposals import detect as D
from course.proposals.evaluate import bootstrap, metrics, paired_bootstrap
from course.proposals.model import build


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def predictions(items, dets):
    out = []
    for it, d in zip(items, dets):
        for b, s in zip(d["boxes"], d["scores"]):
            out.append({"image_id": it.get("image_id", it["id"]), "category_id": 0, "score": round(float(s), 5),
                        "bbox": [round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2] - b[0]), 2),
                                 round(float(b[3] - b[1]), 2)]})
    return out


def load_predictions(path, items):
    """Per item dict(boxes, scores) from a predictions.json written by evaluate_run."""
    by = {}
    for p in json.loads(Path(path).read_text()):
        x, y, w, h = p["bbox"]
        by.setdefault(p["image_id"], []).append(([x, y, x + w, y + h], p["score"]))
    out = []
    for it in items:
        d = by.get(it.get("image_id", it["id"]), [])
        out.append({"boxes": np.array([v[0] for v in d], float).reshape(-1, 4),
                    "scores": np.array([v[1] for v in d], float)})
    return out


def compare(data, part, run_a, run_b, boot=2000):
    """Paired bootstrap of AP(a) - AP(b) over the same resampled frames, and venues, from their predictions."""
    items = [it for it in json.loads((Path(data) / "index.json").read_text())["items"] if it["part"] == part]
    a = load_predictions(Path(run_a) / f"eval_{part}" / "predictions.json", items)
    b = load_predictions(Path(run_b) / f"eval_{part}" / "predictions.json", items)
    ma, mb = metrics(items, a), metrics(items, b)
    return {"a": str(run_a), "b": str(run_b), "AP50": [ma["AP50"], mb["AP50"]], "mAP": [ma["mAP"], mb["mAP"]],
            "frames": paired_bootstrap(items, a, b, "frame", boot), "venues": paired_bootstrap(items, a, b, "venue", boot)}


def short(m):
    return {k: m[k] for k in ("AP50", "mAP", "AP75", "recall50_at_0.3", "recall50_at_0.05")}


def evaluate_run(run, data, props, part, boot=2000, max_frames=0, oracle=False, **kw):
    run, data, props = Path(run), Path(data), Path(props)
    cfg = json.loads((run / "config.json").read_text())
    model = build(cfg["model"])
    model.load(run / "last.npz")
    model.to_backend()
    model.eval()
    items = [it for it in json.loads((data / "index.json").read_text())["items"] if it["part"] == part]
    items = items[:max_frames] if max_frames else items
    mean, std = np.asarray(cfg["target_mean"]), np.asarray(cfg["target_std"])
    reg, raw, secs, n_props = [], [], [], []
    for it in items:
        z = np.load(props / "frames" / f"{it['id']}.npz")
        boxes = z["boxes"]
        if oracle:          # upper bound (design §8): the labelled boxes added to the proposals
            boxes = np.concatenate([boxes, np.asarray(it["boxes"], np.float32).reshape(-1, 4)])
        extra, unit = None, 1.0
        if cfg.get("bgdiff"):
            e = np.load(props / "bg" / f"{it['id']}.npz")
            extra, unit = e["diff"].astype(np.float32), float(e["factor"])
        a, b, s = D.detect_frame(model, np.load(data / it["file"]), boxes, mean, std, extra, unit, **kw)
        reg.append(a)
        raw.append(b)
        secs.append(s)
        n_props.append(len(boxes))
        if B.name() == "cupy":      # one frame's buffers back to the shared card (11 Oct: 5-6 GB cached per run)
            B.xp.get_default_memory_pool().free_all_blocks()
    res = {"run": str(run), "part": part, "frames": len(items), "oracle_gt_proposals": oracle,
           "settings": {"thr": D.THR, "nms_iou": D.NMS_IOU, "max_det": D.MAX_DET, **kw},
           "proposals_per_frame": float(np.mean(n_props)), "seconds_per_frame": float(np.median(secs)),
           "with_regression": metrics(items, reg), "without_regression": metrics(items, raw)}
    for key, dets in (("with_regression", reg), ("without_regression", raw)):
        res[key]["ci_frames"] = bootstrap(items, dets, "frame", boot)
        res[key]["ci_venues"] = bootstrap(items, dets, "venue", boot)
    res["regression_minus_none"] = paired_bootstrap(items, reg, raw, "frame", boot)
    out = run / (f"eval_{part}" + ("_oracle" if oracle else "") + (f"_first{max_frames}" if max_frames else ""))
    out.mkdir(exist_ok=True)
    write_json(out / "metrics.json", res)
    (out / "predictions.json").write_text(json.dumps(predictions(items, reg)))
    (out / "predictions_noreg.json").write_text(json.dumps(predictions(items, raw)))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--props", required=True)
    ap.add_argument("--runs", default="", help="comma-separated run directories")
    ap.add_argument("--compare", nargs="*", default=[], help="A:B run pairs: paired bootstrap of AP(A) - AP(B) "
                                                              "from their predictions (into --summary)")
    ap.add_argument("--part", default="val")
    ap.add_argument("--xp", default=os.environ.get("HALISAHA_XP", "numpy"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--summary", default="")
    ap.add_argument("--max-frames", type=int, default=0, help="dry runs: the first n frames of the part")
    ap.add_argument("--force", action="store_true", help="score again a run that already has eval_<part>/metrics.json")
    ap.add_argument("--oracle", action="store_true", help="upper bound: the labelled boxes added to the proposals "
                                                          "(eval_<part>_oracle/; never a result of the method)")
    args = ap.parse_args(argv)
    B.use(args.xp)
    if args.compare:
        res = [compare(args.data, args.part, *pair.split(":"), boot=args.boot) for pair in args.compare]
        for r in res:
            print(f"{r['a']} - {r['b']}: AP50 {r['AP50'][0] - r['AP50'][1]:+.4f} frames {r['frames']['AP50_diff']} "
                  f"venues {r['venues']['AP50_diff']}; AP[.5:.95] {r['mAP'][0] - r['mAP'][1]:+.4f} "
                  f"frames {r['frames']['mAP_diff']}", flush=True)
        if args.summary:
            write_json(args.summary, {"part": args.part, "pairs": res})
        return
    rows = []
    for run in args.runs.split(","):
        t = time.time()
        done = Path(run) / (f"eval_{args.part}" + ("_oracle" if args.oracle else "")) / "metrics.json"
        if done.is_file() and not args.force and not args.max_frames:
            r = json.loads(done.read_text())
        else:
            r = evaluate_run(run, args.data, args.props, args.part, args.boot, args.max_frames, args.oracle)
        w = r["with_regression"]
        print(f"{run}: AP50 {w['AP50']:.4f} {w['ci_frames']['AP50']} AP[.5:.95] {w['mAP']:.4f} {w['ci_frames']['mAP']} "
              f"AP75 {w['AP75']:.4f}; no regression AP50 {r['without_regression']['AP50']:.4f} "
              f"AP[.5:.95] {r['without_regression']['mAP']:.4f} ({time.time() - t:.0f} s)", flush=True)
        rows.append({"run": run, "with_regression": short(w), "without_regression": short(r["without_regression"]),
                     "ci_frames": w["ci_frames"], "ci_venues": w["ci_venues"],
                     "occ2_ignored": w["occ2_ignored"], "AP50_by_height": w["AP50_by_height"]})
    if args.summary:
        agg = {}
        for key in ("with_regression", "without_regression"):
            for m in ("AP50", "mAP", "AP75"):
                v = np.array([r[key][m] for r in rows], float)
                agg[f"{key}.{m}"] = {"mean": round(float(v.mean()), 4),
                                     "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
                                     "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
        write_json(args.summary, {"part": args.part, "runs": rows, "over_runs": agg})
        print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
