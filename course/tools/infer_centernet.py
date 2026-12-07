"""Detect players on a dataset part with a trained CenterNet run, and score them (course/eval).

    python -m course.tools.infer_centernet --run <run dir> --data <export dir> --parts eval \
        [--gt instances_valfull.json] --out <dir> [--ckpt best.npz] [--xp cupy]

Writes <out>/metrics.json (course/centernet/evaluate.py: mAP, AP50, AP75, recall overall and by
height) and, with --gt, <out>/predictions.json: a COCO detection list whose image ids are the ones
of that ground-truth file (matched by file name <frame id>.jpg), for a COCO-style scorer.
Keypoints (head, foot, foot) are written as an extra "kps" field. A run trained with the motion channel needs
--motion <data_tools/export_motion.py dir> for the same export (course/centernet/motion.py).
--flip: horizontal-flip test-time augmentation (course/centernet/flip.py, docs/methods/flip_tta_capacity.md), also in
--tune-parts; metrics.json then records "flip": true. Without it the outputs are those of the code before, bit for bit.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from course import backend as B
from course.centernet.data import Dataset
from course.centernet.decode import CELL_THR, NMS_IOU, SCALES
from course.centernet.evaluate import detect_part, score, tune
from course.centernet.model import build


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.npz")
    ap.add_argument("--data", required=True)
    ap.add_argument("--parts", default="eval")
    ap.add_argument("--gt", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", default=",".join(str(s) for s in SCALES))
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--tune-parts", default="", help="parts whose images tune the decoder's thresholds first "
                                                       "(the select frames; never the eval frames)")
    ap.add_argument("--xp", default=os.environ.get("HALISAHA_XP", "numpy"))
    ap.add_argument("--motion", default="", help="the motion export of --data (runs trained with --motion)")
    ap.add_argument("--flip", action="store_true", help="horizontal-flip test-time augmentation (2 forward passes)")
    args = ap.parse_args(argv)

    B.use(args.xp)
    run = Path(args.run)
    model = build(json.loads((run / "config.json").read_text())["model"])
    model.load(run / args.ckpt)
    model.to_backend()
    if model.in_ch != 3 + (1 if args.motion else 0):
        raise SystemExit(f"the run takes {model.in_ch} input channels: --motion is "
                         f"{'missing' if model.in_ch > 3 else 'extra'}")
    ds = Dataset(args.data, args.parts.split(","), motion=args.motion or None)
    scales = tuple(float(s) for s in args.scales.split(","))
    post = {"cell_thr": CELL_THR, "nms_iou": NMS_IOU, "tuned_on": None}
    if args.tune_parts:
        if set(args.tune_parts.split(",")) & set(args.parts.split(",")):
            raise SystemExit("the tuning parts and the scored parts must differ")
        tune_ds = Dataset(args.data, args.tune_parts.split(","), motion=args.motion or None)
        best, rows = tune(model, tune_ds, args.max_images, scales, flip=args.flip)
        post = dict(best, tuned_on=args.tune_parts, grid=rows)
        print("decoder tuned on", args.tune_parts, json.dumps(best))
    res = detect_part(model, ds, args.max_images, scales, cell_thr=post["cell_thr"], nms_iou=post["nms_iou"],
                      flip=args.flip)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = dict(score(res), run=str(run), ckpt=args.ckpt, scales=list(scales), postprocess=post)
    if args.flip:     # only then: without --flip metrics.json is the file it was
        metrics["flip"] = True
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({k: metrics[k] for k in ("images", "gt_boxes", "mAP", "AP50", "AP75", "recall50_at_0.3")}))
    if args.gt:
        gt = json.loads(Path(args.gt).read_text())
        ids = {im["file_name"]: im["id"] for im in gt["images"]}
        preds, missing = [], 0
        for it, d in res:
            key = f"{it.get('frame_id') or it['id']}.jpg"
            if key not in ids:
                missing += 1
                continue
            for b, s, k in zip(d["boxes"], d["scores"], d["kps"]):
                preds.append({"image_id": ids[key], "category_id": 0, "score": round(float(s), 5),
                              "bbox": [round(float(b[0]), 2), round(float(b[1]), 2),
                                       round(float(b[2] - b[0]), 2), round(float(b[3] - b[1]), 2)],
                              "kps": np.round(k, 1).tolist()})
        if missing:
            raise SystemExit(f"{missing} image(s) of the part are not in {args.gt}")
        (out / "predictions.json").write_text(json.dumps(preds))
        print(f"{len(preds)} detections on {len(res)} images -> {out / 'predictions.json'}")


if __name__ == "__main__":
    main()
