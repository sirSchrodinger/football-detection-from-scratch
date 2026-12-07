"""Average precision for single-class detection (own implementation).

Matching follows PASCAL VOC / COCO: detections of all images are sorted by
score; each detection is matched to the unmatched ground-truth box in its
image with the highest IoU >= thr (true positive), otherwise it is a false
positive. AP is the area under the precision-recall curve after making
precision monotone from the right ("all-point" interpolation, VOC 2010+),
or the COCO 101-point version.

Ignore regions (people outside the pitch, crowd boxes) and size ranges use
the COCO rule: a detection matched to an ignored GT box counts as neither
TP nor FP, and an unmatched detection whose own size is outside the range is
dropped instead of counted as FP. Size is box HEIGHT in pixels, because
player height (not area) is what shrinks with distance from the camera.
"""
import numpy as np

from course.eval.boxes import box_iou


def match_detections(dets, gts, iou_thr=0.5, gt_ignore=None, size_range=None):
    """dets: list over images of (boxes (n,4), scores (n,)); gts: list of (m,4).
    Returns (scores, is_tp, is_counted, n_gt) over all detections."""
    all_s, all_tp, all_cnt, n_gt = [], [], [], 0
    for i, ((db, ds), gb) in enumerate(zip(dets, gts)):
        db, ds, gb = np.asarray(db, float).reshape(-1, 4), np.asarray(ds, float), np.asarray(gb, float).reshape(-1, 4)
        ign = np.zeros(len(gb), bool) if gt_ignore is None else np.asarray(gt_ignore[i], bool).copy()
        if size_range is not None:
            h = gb[:, 3] - gb[:, 1]
            ign |= (h < size_range[0]) | (h >= size_range[1])
        n_gt += int((~ign).sum())
        # non-ignored GT first so a detection prefers a real match over an ignored one
        order_g = np.argsort(ign, kind="stable")
        gb, ign = gb[order_g], ign[order_g]
        order = np.argsort(-ds, kind="stable")
        db, ds = db[order], ds[order]
        iou = box_iou(db, gb) if len(gb) and len(db) else np.zeros((len(db), len(gb)))
        taken = np.zeros(len(gb), bool)
        for d in range(len(db)):
            best, best_j = iou_thr, -1
            for j in range(len(gb)):
                if taken[j]:
                    continue
                if best_j >= 0 and not ign[best_j] and ign[j]:
                    break  # a real match beats any ignored one
                if iou[d, j] >= best:
                    best, best_j = iou[d, j], j
            if best_j >= 0:
                taken[best_j] = True
                all_s.append(ds[d]), all_tp.append(not ign[best_j]), all_cnt.append(not ign[best_j])
            else:
                h = db[d, 3] - db[d, 1]
                outside = size_range is not None and not (size_range[0] <= h < size_range[1])
                all_s.append(ds[d]), all_tp.append(False), all_cnt.append(not outside)
    return np.asarray(all_s), np.asarray(all_tp, bool), np.asarray(all_cnt, bool), n_gt


def pr_curve(scores, is_tp, is_counted, n_gt):
    keep = is_counted
    s, tp = scores[keep], is_tp[keep]
    order = np.argsort(-s, kind="stable")
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1)
    return precision, recall


def average_precision(dets, gts, iou_thr=0.5, gt_ignore=None, size_range=None, method="all_point"):
    s, tp, cnt, n_gt = match_detections(dets, gts, iou_thr, gt_ignore, size_range)
    if n_gt == 0:
        return float("nan")
    precision, recall = pr_curve(s, tp, cnt, n_gt)
    return ap_from_curve(precision, recall, method)


def ap_from_curve(precision, recall, method="all_point"):
    """AP from a precision-recall curve in descending-score order (pr_curve's output)."""
    if precision.size == 0:
        return 0.0
    if method == "all_point":
        mrec = np.concatenate([[0.0], recall, [1.0]])
        mpre = np.concatenate([[0.0], precision, [0.0]])
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
        return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())
    if method == "coco101":
        mpre = np.maximum.accumulate(precision[::-1])[::-1]
        pts = np.linspace(0, 1, 101)
        pos = np.searchsorted(recall, pts, side="left")
        return float(np.mean([mpre[p] if p < len(mpre) else 0.0 for p in pos]))
    raise ValueError(method)


def coco_map(dets, gts, gt_ignore=None, size_range=None, thresholds=None):
    """mAP@[.5:.95] (COCO 101-point), plus AP50 and AP75 in the returned dict."""
    th = np.round(np.arange(0.5, 0.96, 0.05), 2) if thresholds is None else thresholds
    aps = {float(t): average_precision(dets, gts, t, gt_ignore, size_range, "coco101") for t in th}
    return {"mAP": float(np.mean(list(aps.values()))), "AP50": aps.get(0.5), "AP75": aps.get(0.75),
            "per_threshold": aps}


def recall_at(dets, gts, iou_thr=0.5, min_score=0.0, gt_ignore=None, size_range=None):
    """Fraction of (non-ignored) GT boxes matched by a detection with score >= min_score."""
    fdets = [(np.asarray(b).reshape(-1, 4)[np.asarray(s) >= min_score], np.asarray(s)[np.asarray(s) >= min_score])
             for b, s in dets]
    _, tp, _, n_gt = match_detections(fdets, gts, iou_thr, gt_ignore, size_range)
    return float(tp.sum()) / max(n_gt, 1)


def source_ignore(sources, keep, gt_ignore=None):
    """Ignore masks that score only the labelled boxes whose source (who drew the box: e.g. "manual",
    "proposal", "proposal_edited") is in `keep`: every other box becomes an ignore region, so a detection on it
    is neither TP nor FP, exactly like an iscrowd box (gt_ignore stays ignored)."""
    keep = {keep} if isinstance(keep, str) else set(keep)
    out = []
    for k, src in enumerate(sources):
        m = np.asarray([s not in keep for s in src], bool).reshape(-1)
        if gt_ignore is not None:
            m |= np.asarray(gt_ignore[k], bool).reshape(-1)
        out.append(m)
    return out


def ap_by_source(dets, gts, sources, subsets, gt_ignore=None, variant="ignore"):
    """{subset name: {n_gt, AP50_voc (all-point), AP50, AP75, mAP (COCO 101-point)}} with only the boxes of the
    subset's sources scored. subsets: {name: set of sources}. variant "ignore" (the definition): other sources
    are ignore regions. variant "strict" (negative control, and H09's second table): every box not scored is
    removed, so a detection on another source's box becomes a false positive."""
    out = {}
    for name, keep in subsets.items():
        ign = source_ignore(sources, keep, gt_ignore)
        if variant == "ignore":
            g, ig = gts, ign
        elif variant == "strict":
            g = [np.asarray(b, float).reshape(-1, 4)[~m] for b, m in zip(gts, ign)]
            ig = [np.zeros(len(b), bool) for b in g]
        else:
            raise ValueError(variant)
        n_gt = int(sum((~m).sum() for m in ign))
        if n_gt == 0:
            out[name] = {"n_gt": 0, "AP50_voc": None, "AP50": None, "AP75": None, "mAP": None}
            continue
        cm = coco_map(dets, g, gt_ignore=ig)
        out[name] = {"n_gt": n_gt, "AP50_voc": average_precision(dets, g, 0.5, ig, method="all_point"),
                     "AP50": cm["AP50"], "AP75": cm["AP75"], "mAP": cm["mAP"]}
    return out
