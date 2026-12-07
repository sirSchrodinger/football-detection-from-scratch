"""Scores of a CenterNet model on whole images of a dataset part (course/eval, own code).

Ground truth: an item's boxes; the ones flagged `ignore` (off the pitch line, cut by a tile edge)
are ignore regions (a detection on one is neither a TP nor an FP). Metrics: COCO mAP@[.5:.95],
AP50, AP75, recall at IoU 0.5 for detections with score >= 0.3 (the labelling tool's proposal
threshold) and >= 0.05, and recall by box height (HEIGHT_BUCKETS, in the image's pixels).

Pose, where players have head/feet labels: PCK (percentage of correct keypoints) with a tolerance
tied to the player's size, a point being correct when it lies within alpha h of the label (h the
labelled box height; alpha = 0.1 and 0.2, both reported, per kind: head, feet, all). The points are
tapped coarsely on purpose, so nothing pixel-exact is measured. Each labelled player is paired with
the detection of highest score overlapping it with IoU >= POSE_MATCH_IOU (greedy, as for AP); the
feet are an unordered pair, so the two predicted feet are assigned to the labelled ones by whichever
of the two matchings has the smaller total distance (one labelled foot: the nearer prediction).
PCK counts the points of matched players; the share of posed players matched is reported with it.
"""
import time

import numpy as np

from course.centernet.decode import CELL_THR, NMS_IOU, SCALES, detect_from_outputs, detect_frame, scale_outputs
from course.eval.ap import coco_map, recall_at
from course.eval.boxes import box_iou

HEIGHT_BUCKETS = ((0, 40), (40, 80), (80, 160), (160, 1e9))
PCK_ALPHAS = (0.1, 0.2)
POSE_MATCH_IOU = 0.5


def match_pairs(db, ds, gb, iou_thr=POSE_MATCH_IOU):
    """[(detection, labelled box)]: by descending score, each detection takes the free labelled box it
    overlaps most, if that IoU is >= iou_thr."""
    db, gb = np.asarray(db, float).reshape(-1, 4), np.asarray(gb, float).reshape(-1, 4)
    if not len(db) or not len(gb):
        return []
    iou = box_iou(db, gb)
    taken = np.zeros(len(gb), bool)
    pairs = []
    for d in np.argsort(-np.asarray(ds, float), kind="stable"):
        cand = np.nonzero(~taken & (iou[d] >= iou_thr))[0]
        if len(cand):
            g = int(cand[np.argmax(iou[d, cand])])
            taken[g] = True
            pairs.append((int(d), g))
    return pairs


def pose_distances(pred, gt):
    """pred (3, 2): head, foot, foot; gt (3, 3) rows [x, y, v]. Returns (head distance or None,
    [foot distances]) for the labelled points, the feet matched as an unordered pair."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    d = lambda a, b: float(np.hypot(*(a - b)))
    head = d(pred[0], gt[0, :2]) if gt[0, 2] > 0 else None
    feet = [g[:2] for g in gt[1:] if g[2] > 0]
    if len(feet) == 2:
        one = [d(pred[1], feet[0]), d(pred[2], feet[1])]
        two = [d(pred[1], feet[1]), d(pred[2], feet[0])]
        return head, (one if sum(one) <= sum(two) else two)
    if len(feet) == 1:
        return head, [min(d(pred[1], feet[0]), d(pred[2], feet[0]))]
    return head, []


def pck(results, alphas=PCK_ALPHAS):
    """PCK at alpha h for the players with pose labels; None when no player has any."""
    n = {"head": 0, "feet": 0}
    hit = {a: {"head": 0, "feet": 0} for a in alphas}
    posed = matched = 0
    for it, det in results:
        pose = it.get("pose")
        if not pose:
            continue
        gb = np.asarray(it["boxes"], float).reshape(-1, 4)
        ign = np.asarray(it.get("ignore") or [False] * len(gb), bool)
        pairs = {g: d for d, g in match_pairs(det["boxes"], det["scores"], gb)}
        for k, p in enumerate(pose):
            if p is None or ign[k] or not any(pt[2] > 0 for pt in p):
                continue
            posed += 1
            if k not in pairs:
                continue
            matched += 1
            h = gb[k, 3] - gb[k, 1]
            head, feet = pose_distances(det["kps"][pairs[k]], p)
            for kind, dists in (("head", [] if head is None else [head]), ("feet", feet)):
                for dist in dists:
                    n[kind] += 1
                    for a in alphas:
                        hit[a][kind] += dist <= a * h
    if posed == 0:
        return None
    ratio = lambda a, b: a / b if b else float("nan")
    out = {"players_posed": posed, "players_matched": matched, "points": dict(n)}
    for a in alphas:
        out[f"pck@{a}h"] = {"head": ratio(hit[a]["head"], n["head"]), "feet": ratio(hit[a]["feet"], n["feet"]),
                            "all": ratio(hit[a]["head"] + hit[a]["feet"], n["head"] + n["feet"])}
    return out


GRID = {"cell_thr": (0.2, 0.3, 0.4, 0.5), "nms_iou": (0.5, 0.6, 0.7)}


def _frame(ds, k):
    """The whole input of item k: RGB, or RGB + motion channel when the dataset has one (data.Dataset.frame)."""
    return ds.frame(k) if hasattr(ds, "frame") else ds.image(k)


def detect_part(model, ds, max_images=0, scales=SCALES, thr=0.05, cell_thr=CELL_THR, nms_iou=NMS_IOU, flip=False):
    """[(item, dets)] for the dataset's items (all, or the first max_images); flip: flip test-time augmentation
    (course/centernet/flip.py)."""
    model.eval()
    n = len(ds) if not max_images else min(max_images, len(ds))
    out = []
    for k in range(n):
        out.append((ds.items[k], detect_frame(model, np.asarray(_frame(ds, k)), scales=scales, thr=thr,
                                              cell_thr=cell_thr, nms_iou=nms_iou, flip=flip)))
    model.train()
    return out


def tune(model, ds, max_images=0, scales=SCALES, grid=GRID, flip=False):
    """The candidate threshold and the box-NMS IoU of the decoder (course/centernet/decode.py) with the
    best AP50 (then AP[.5:.95]) on the dataset's images: the network runs once per image and scale,
    every grid point only redoes the decoding. Returns (best params, [rows]). flip: on the flip-averaged outputs."""
    model.eval()
    n = len(ds) if not max_images else min(max_images, len(ds))
    outs = [(ds.items[k], scale_outputs(model, np.asarray(_frame(ds, k)), scales, flip)) for k in range(n)]
    model.train()
    rows, best = [], None
    for c in grid["cell_thr"]:
        for iou in grid["nms_iou"]:
            res = [(it, detect_from_outputs(o, it["width"], it["height"], cell_thr=c, nms_iou=iou)) for it, o in outs]
            s = score(res)
            key = tuple(-1.0 if v is None or not np.isfinite(v) else v for v in (s["AP50"], s["mAP"]))
            rows.append({"cell_thr": c, "nms_iou": iou, "AP50": s["AP50"], "mAP": s["mAP"]})
            if best is None or key > best[0]:
                best = (key, {"cell_thr": c, "nms_iou": iou})
    if best[0][0] < 0:           # no labelled box among the images: nothing to tune on, keep the defaults
        return {"cell_thr": CELL_THR, "nms_iou": NMS_IOU, "untuned": "no labelled box in the tuning images"}, rows
    return best[1], rows


def score(results):
    dets = [(d["boxes"], d["scores"]) for _, d in results]
    gts = [np.asarray(it["boxes"], float).reshape(-1, 4) for it, _ in results]
    ign = [np.asarray(it.get("ignore") or [False] * len(g), bool) for (it, _), g in zip(results, gts)]
    m = coco_map(dets, gts, gt_ignore=ign)
    out = {"images": len(results), "gt_boxes": int(sum((~i).sum() for i in ign)),
           "mAP": m["mAP"], "AP50": m["AP50"], "AP75": m["AP75"],
           "recall50_at_0.3": recall_at(dets, gts, 0.5, 0.3, ign),
           "recall50_at_0.05": recall_at(dets, gts, 0.5, 0.05, ign), "recall50_by_height": {}}
    for lo, hi in HEIGHT_BUCKETS:
        n = int(sum(((g[:, 3] - g[:, 1] >= lo) & (g[:, 3] - g[:, 1] < hi) & ~i).sum() for g, i in zip(gts, ign)))
        out["recall50_by_height"][f"{lo}-{hi if hi < 1e9 else 'inf'}"] = (
            {"n": n, "recall_at_0.3": recall_at(dets, gts, 0.5, 0.3, ign, (lo, hi))} if n else {"n": 0})
    out["pose"] = pck(results)
    return out


def evaluate(model, ds, max_images=0, scales=SCALES):
    t0 = time.time()
    res = detect_part(model, ds, max_images, scales)
    s = score(res)
    s["seconds"] = round(time.time() - t0, 1)
    return s
