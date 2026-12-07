"""Where the AP is lost: a TIDE-style error decomposition for one-class detection (own NumPy code).

Bolya et al. 2020, "TIDE: A General Toolbox for Identifying Object Detection Errors" (arXiv 2008.08115), sec. 2.
Every detection that is not a true positive at the foreground threshold t_f (IoU 0.5) gets one error type from its
largest IoU with a labelled (non-ignored) box, and every labelled box that no detection found may be a miss:

    Dupe   IoU >= t_f with a box that a higher-scoring detection already took
    Loc    t_b <= IoU < t_f (t_b = 0.1): the right object, a box too poor to count; its target is that box
    Bkg    IoU < t_b with every box: a detection on nothing
    Miss   a labelled box that no detection took and that is no Loc detection's target
    Cls, Both   do not exist with one class (reported as None)

The size of an error is what fixing only that type gains: dAP_T = AP(after the oracle fix of T) - AP. Fixes, each
alone on the original matching (TIDE sec. 2.2): Dupe and Bkg: drop those detections. Loc: in descending score a Loc
detection becomes the TP of its target if the target is still free, otherwise it is dropped. Miss: those boxes
leave the count of labelled boxes (recall's denominator). Also TIDE's FP (drop every false positive) and FN (every
unfound box leaves the count). Matching is course/eval/ap.py's (greedy per frame in descending score, a real
match before an ignored one, a detection matched to an ignored box is not counted), so the base AP here equals
average_precision on the same input.

By bucket: errors are also fixed only inside one bucket (labelled height of the box an error belongs to: the
target for Loc / Dupe / Miss, the detection's own height for Bkg; or a per-frame group such as day / night), which
says where (which size, which group) the AP is lost. Bucket gains need not add up to the overall gain: AP is not
linear in the fixes.
"""
from collections import Counter

import numpy as np

from course.eval.ap import ap_from_curve, pr_curve
from course.eval.boxes import box_iou

T_F = 0.5
T_B = 0.1
TYPES = ("Loc", "Dupe", "Bkg", "Miss")
SIZES = {"small": (0.0, 40.0), "medium": (40.0, 80.0), "large": (80.0, float("inf"))}


def size_of(h, sizes=SIZES):
    for name, (lo, hi) in sizes.items():
        if lo <= h < hi:
            return name
    return None


def classify(dets, gts, gt_ignore=None, t_f=T_F, t_b=T_B):
    """Error type of every detection and every labelled box.
    dets: per frame (boxes (n,4), scores (n,)); gts: per frame (m,4); gt_ignore: per frame (m,) bool.
    Returns {"det": {frame, score, kind, target, height}, "gt": {frame, height, found, kind}} as arrays; a
    detection's kind is TP / Loc / Dupe / Bkg / ign (matched to an ignored box: not counted), its target the
    index of the box (within the frame, original order) it took or belongs to, -1 for Bkg; a box's kind is
    found / Miss / LocTarget / ignored."""
    D = {"frame": [], "score": [], "kind": [], "target": [], "height": []}
    G = {"frame": [], "index": [], "height": [], "kind": []}
    for k, ((db, ds), gb) in enumerate(zip(dets, gts)):
        db = np.asarray(db, float).reshape(-1, 4)
        ds = np.asarray(ds, float).reshape(-1)
        gb = np.asarray(gb, float).reshape(-1, 4)
        ign = np.zeros(len(gb), bool) if gt_ignore is None else np.asarray(gt_ignore[k], bool).reshape(-1)
        order_g = np.argsort(ign, kind="stable")           # real boxes first, as course/eval/ap.py
        g2, ign2 = gb[order_g], ign[order_g]
        order = np.argsort(-ds, kind="stable")
        db, ds = db[order], ds[order]
        iou = box_iou(db, g2) if len(db) and len(g2) else np.zeros((len(db), len(g2)))
        taken = np.zeros(len(g2), bool)
        loc_target = np.zeros(len(g2), bool)
        for d in range(len(db)):
            best, bj = t_f, -1
            for j in range(len(g2)):
                if taken[j]:
                    continue
                if bj >= 0 and not ign2[bj] and ign2[j]:
                    break
                if iou[d, j] >= best:
                    best, bj = iou[d, j], j
            if bj >= 0:
                taken[bj] = True
                kind, tgt = ("ign", bj) if ign2[bj] else ("TP", bj)
            else:
                real = np.nonzero(~ign2)[0]
                if real.size:
                    jj = real[int(np.argmax(iou[d, real]))]
                    m = iou[d, jj]
                else:
                    jj, m = -1, 0.0
                if m >= t_f:
                    kind, tgt = "Dupe", jj
                elif m >= t_b:
                    kind, tgt = "Loc", jj
                    loc_target[jj] = True
                else:
                    kind, tgt = "Bkg", -1
            D["frame"].append(k), D["score"].append(ds[d]), D["kind"].append(kind)
            D["target"].append(int(order_g[tgt]) if tgt >= 0 else -1), D["height"].append(db[d, 3] - db[d, 1])
        for j in range(len(g2)):
            if ign2[j]:
                kind = "ignored"
            elif taken[j]:
                kind = "found"
            else:
                kind = "LocTarget" if loc_target[j] else "Miss"
            G["frame"].append(k), G["index"].append(int(order_g[j])), G["height"].append(g2[j, 3] - g2[j, 1])
            G["kind"].append(kind)
    det = {"frame": np.asarray(D["frame"], int), "score": np.asarray(D["score"], float),
           "kind": np.asarray(D["kind"], object), "target": np.asarray(D["target"], int),
           "height": np.asarray(D["height"], float)}
    gt = {"frame": np.asarray(G["frame"], int), "index": np.asarray(G["index"], int),
          "height": np.asarray(G["height"], float), "kind": np.asarray(G["kind"], object)}
    return {"det": det, "gt": gt, "t_f": t_f, "t_b": t_b}


def _ap(score, tp, n_gt, method):
    if n_gt <= 0:
        return float("nan")
    p, r = pr_curve(np.asarray(score, float), np.asarray(tp, bool), np.ones(len(score), bool), n_gt)
    return ap_from_curve(p, r, method)


def _gt_height(c):
    """{(frame, box index): labelled height}."""
    g = c["gt"]
    return {(int(f), int(i)): float(h) for f, i, h in zip(g["frame"], g["index"], g["height"])}


def fixed_ap(c, fix, select=None, method="coco101"):
    """AP after the oracle fix of error type `fix` (one of TYPES, "FP", "FN", or None = no fix), applied only to
    the errors where select(kind, frame, height_of_its_box) is True (None: all)."""
    d, g = c["det"], c["gt"]
    hgt = _gt_height(c)
    pick = (lambda kind, frame, h: True) if select is None else select
    counted = d["kind"] != "ign"
    score, kind, frame, tgt = d["score"][counted], d["kind"][counted], d["frame"][counted], d["target"][counted]
    dh = d["height"][counted]
    tp = kind == "TP"
    n_gt = int((g["kind"] != "ignored").sum())

    def h_of(i):
        if kind[i] == "Bkg":
            return float(dh[i])
        return hgt[(int(frame[i]), int(tgt[i]))]
    keep = np.ones(len(score), bool)
    tp = tp.copy()
    if fix in ("Dupe", "Bkg"):
        for i in np.nonzero(kind == fix)[0]:
            if pick(fix, int(frame[i]), h_of(i)):
                keep[i] = False
    elif fix == "Loc":
        used = {(int(f), int(t)) for f, t, k in zip(frame, tgt, kind) if k == "TP"}
        order = np.argsort(-score, kind="stable")
        for i in order:
            if kind[i] != "Loc" or not pick("Loc", int(frame[i]), h_of(i)):
                continue
            key = (int(frame[i]), int(tgt[i]))
            if key in used:
                keep[i] = False
            else:
                used.add(key)
                tp[i] = True
    elif fix == "Miss":
        for f, h, k in zip(g["frame"], g["height"], g["kind"]):
            if k == "Miss" and pick("Miss", int(f), float(h)):
                n_gt -= 1
    elif fix == "FP":
        keep &= tp
    elif fix == "FN":
        n_gt = int(tp.sum())
    elif fix is not None:
        raise ValueError(fix)
    return _ap(score[keep], tp[keep], n_gt, method)


def decompose(dets, gts, gt_ignore=None, frame_groups=None, sizes=SIZES, method="coco101", t_f=T_F, t_b=T_B):
    """TIDE-style table: base AP at IoU t_f, counts and dAP per error type, the same by labelled height bucket and
    by frame group (frame_groups: one label per frame, or None). JSON-able."""
    c = classify(dets, gts, gt_ignore, t_f, t_b)
    base = fixed_ap(c, None, method=method)
    kinds = Counter(c["det"]["kind"])
    gk = Counter(c["gt"]["kind"])
    counts = {"TP": kinds["TP"], "Loc": kinds["Loc"], "Dupe": kinds["Dupe"], "Bkg": kinds["Bkg"], "Miss": gk["Miss"],
              "LocTarget": gk["LocTarget"], "gt": int((c["gt"]["kind"] != "ignored").sum()), "ignored_dets": kinds["ign"]}
    out = {"AP": base, "method": method, "t_f": t_f, "t_b": t_b, "counts": counts,
           "dAP": {t: fixed_ap(c, t, method=method) - base for t in TYPES},
           "dAP_FP": fixed_ap(c, "FP", method=method) - base, "dAP_FN": fixed_ap(c, "FN", method=method) - base,
           "Cls": None, "Both": None}

    def bucket_rows(label_of, labels):
        rows = {}
        for lab in labels:
            sel = lambda kind, frame, h, lab=lab: label_of(frame, h) == lab
            n = Counter()
            for kind, f, h in _errors_with_place(c):
                if label_of(f, h) == lab:
                    n[kind] += 1
            rows[lab] = {"counts": {t: n[t] for t in TYPES},
                         "dAP": {t: fixed_ap(c, t, sel, method) - base for t in TYPES}}
        return rows
    out["by_size"] = bucket_rows(lambda f, h: size_of(h, sizes), list(sizes))
    if frame_groups is not None:
        groups = list(frame_groups)
        out["by_group"] = bucket_rows(lambda f, h: groups[f], sorted(set(groups), key=str))
    return out


def _errors_with_place(c):
    """(type, frame, height of the box the error belongs to) for every error (Loc, Dupe, Bkg detections, Miss
    boxes), the same placement fixed_ap's select sees."""
    d, g = c["det"], c["gt"]
    hgt = _gt_height(c)
    for k, f, t, h in zip(d["kind"], d["frame"], d["target"], d["height"]):
        if k in ("Loc", "Dupe"):
            yield k, int(f), hgt[(int(f), int(t))]
        elif k == "Bkg":
            yield k, int(f), float(h)
    for k, f, h in zip(g["kind"], g["frame"], g["height"]):
        if k == "Miss":
            yield k, int(f), float(h)
