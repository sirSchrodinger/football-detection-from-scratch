"""Multi-object tracking metrics: CLEAR MOT (MOTA), identity (IDF1) and HOTA.

Written from the definitions below. The matching rules and edge cases follow
TrackEval (Luiten & Hoffhues, MIT), the reference implementation behind the
MOTChallenge and SoccerTrack leaderboards, so the numbers are comparable with
published ones; no TrackEval code is copied (agreement with TrackEval and
py-motmetrics on SoccerTrack sequences: docs/tracking_v0.md §3). A GT box and a tracker box are
compared by their IoU. Inputs are MOT rows ``[frame, id, x, y, w, h, ...]``
(pixels, top-left origin); every (frame, id) may occur at most once. There are
no ignore regions or distractor classes (SoccerTrack v2 has none).

CLEAR MOT (Bernardin & Stiefelhagen 2008). In each frame, GT and tracker boxes
are matched one-to-one among pairs with IoU >= 0.5 by a Hungarian assignment
that maximises ``1000 * [pair was matched in the previous frame] + IoU``: a
correspondence is kept while it stays valid, then overlap decides. With TP/FN/FP
the matched GT, unmatched GT and unmatched tracker boxes,

    MOTA = 1 - (FN + FP + IDSW) / #GT,     MOTP = mean IoU over TP,

where IDSW counts matches whose tracker id differs from the id the same GT
object was matched to the last time it was matched (any number of frames
before). Recall = TP / #GT, precision = TP / (TP + FP). MT / PT / ML are the GT
trajectories matched in > 80 % / 20-80 % / < 20 % of their frames; Frag counts
the times a GT trajectory is picked up again after an interruption.

Identity metrics (Ristani et al. 2016). Each GT trajectory is paired with at
most one tracker trajectory for the whole sequence (one-to-one), choosing the
pairing that maximises IDTP, the number of frames in which the paired boxes
overlap with IoU >= 0.5. This is a linear assignment between trajectories in
which a trajectory may also stay unpaired. Every other box is an IDFN (GT) or
an IDFP (tracker):

    IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN).

A swap in the middle of a clip therefore costs half of the frames of both
players, whereas MOTA charges it as two errors.

HOTA (Luiten et al., IJCV 2020). Let S(g, t) be the IoU of GT box g and tracker
box t in a frame. First, a global alignment between trajectory ids is
accumulated over the sequence,

    A(G, T) = M(G, T) / (|G| + |T| - M(G, T)),
    M(G, T) = sum over frames of S(g, t) / (sum_t' S(g, t') + sum_g' S(g', t) - S(g, t)),

a soft Jaccard index between the two trajectories (|G| = number of boxes of
G). In each frame the boxes are then matched by one Hungarian assignment that
maximises A(G, T) * S(g, t). For a localisation threshold alpha, a matched pair
with S >= alpha is a true positive c = (g, t) with ids (G, T); the other boxes
are FN / FP. For a TP c, TPA(c) is the number of TPs with the same id pair,
FNA(c) = |G| - TPA(c) and FPA(c) = |T| - TPA(c). Then

    DetA  = |TP| / (|TP| + |FN| + |FP|)
    AssA  = (1 / |TP|) * sum_{c in TP} TPA(c) / (TPA(c) + FNA(c) + FPA(c))
    HOTA  = sqrt(DetA * AssA),     LocA = mean S over TP,

and HOTA, DetA, AssA, LocA (and DetRe/DetPr/AssRe/AssPr) are averaged over
alpha = 0.05, 0.10, ..., 0.95. As in TrackEval the matching is done once per
frame and then thresholded at every alpha, and LocA at an alpha without any TP
counts as 1.

Several sequences are combined as TrackEval does: counts are summed, AssA /
AssRe / AssPr / LocA are averaged with weights |TP| (per alpha), and the final
ratios are formed from the combined values.

    from tracking.eval.mot import evaluate, combine, summary, read_mot
    res = evaluate(read_mot("gt.txt"), read_mot("tracks.txt"))
    print(summary(res))
"""
import numpy as np
from tracking.solve.assign import linear_sum_assignment

ALPHAS = np.arange(0.05, 0.99, 0.05)   # HOTA localisation thresholds, 19 values (as in TrackEval)
EPS = np.finfo(float).eps

_CLEAR_COUNTS = ("TP", "FN", "FP", "IDSW", "MT", "PT", "ML", "Frag", "MOTP_sum")
_ID_COUNTS = ("IDTP", "IDFN", "IDFP")
_SIZE_COUNTS = ("frames", "gt_dets", "pred_dets", "gt_ids", "pred_ids")
_HOTA_COUNTS = ("HOTA_TP", "HOTA_FN", "HOTA_FP")
_HOTA_WEIGHTED = ("AssA_alpha", "AssRe_alpha", "AssPr_alpha")


# ----------------------------------------------------------------------------- I/O

def read_mot(path):
    """MOT text file -> float array (N, 7): frame, id, x, y, w, h, score.

    The score is the 7th column of the file (-1 in SoccerTrack GT); files with
    only six columns get score 1."""
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    if a.size == 0:
        return np.zeros((0, 7))
    if a.shape[1] < 6:
        raise ValueError(f"{path}: expected at least 6 columns, got {a.shape[1]}")
    score = a[:, 6] if a.shape[1] > 6 else np.ones(len(a))
    return np.c_[a[:, :6], score]


def write_mot(path, rows):
    """Write rows [frame, id, x, y, w, h(, score)] in MOTChallenge format
    (``frame,id,x,y,w,h,score,-1,-1,-1``), sorted by frame then id."""
    rows = np.asarray(rows, dtype=float)
    if rows.size == 0:
        rows = np.zeros((0, 6))
    score = rows[:, 6] if rows.shape[1] > 6 else np.ones(len(rows))
    order = np.lexsort((rows[:, 1], rows[:, 0]))
    with open(path, "w") as fh:
        for r, s in zip(rows[order], score[order]):
            fh.write(f"{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{s:.4f},-1,-1,-1\n")


# ------------------------------------------------------------------- preparation

def box_iou(a, b):
    """IoU matrix (N, M) between boxes a (N, 4) and b (M, 4) given as [x, y, w, h].
    Boxes without area have IoU 0 with everything."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    ax1, ay1 = a[:, 0:1], a[:, 1:2]
    ax2, ay2 = ax1 + a[:, 2:3], ay1 + a[:, 3:4]
    bx1, by1 = b[:, 0], b[:, 1]
    bx2, by2 = bx1 + b[:, 2], by1 + b[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0.0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0.0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None, :] - inter
    return np.where(union > EPS, inter / np.maximum(union, EPS), 0.0)


def _check(rows, name):
    rows = np.asarray(rows, dtype=float)
    if rows.size == 0:
        return np.zeros((0, 6))
    if rows.ndim != 2 or rows.shape[1] < 6:
        raise ValueError(f"{name}: expected rows [frame, id, x, y, w, h, ...], got shape {rows.shape}")
    key = rows[:, 0].astype(np.int64) * (1 << 32) + rows[:, 1].astype(np.int64)
    if len(np.unique(key)) != len(key):
        raise ValueError(f"{name}: an id occurs more than once in the same frame")
    return rows[:, :6]


class _Sequence:
    """GT and tracker boxes grouped by frame, ids relabelled to 0..n-1, and the
    per-frame IoU matrices (computed once, shared by the three metric families)."""

    def __init__(self, gt, pred):
        gt, pred = _check(gt, "gt"), _check(pred, "pred")
        g_frame, p_frame = gt[:, 0].astype(np.int64), pred[:, 0].astype(np.int64)
        _, g_id = np.unique(gt[:, 1], return_inverse=True)
        _, p_id = np.unique(pred[:, 1], return_inverse=True)
        self.n_gt_ids = int(g_id.max()) + 1 if len(g_id) else 0
        self.n_pred_ids = int(p_id.max()) + 1 if len(p_id) else 0
        self.n_gt_dets, self.n_pred_dets = len(gt), len(pred)
        self.gt_count = np.bincount(g_id, minlength=self.n_gt_ids).astype(float)
        self.pred_count = np.bincount(p_id, minlength=self.n_pred_ids).astype(float)
        og, op = np.argsort(g_frame, kind="stable"), np.argsort(p_frame, kind="stable")
        g_frame, g_id, g_box = g_frame[og], g_id[og], gt[og, 2:6]
        p_frame, p_id, p_box = p_frame[op], p_id[op], pred[op, 2:6]
        frames = np.union1d(g_frame, p_frame)
        g_lo, g_hi = np.searchsorted(g_frame, frames, "left"), np.searchsorted(g_frame, frames, "right")
        p_lo, p_hi = np.searchsorted(p_frame, frames, "left"), np.searchsorted(p_frame, frames, "right")
        self.n_frames = len(frames)
        self.steps = []   # per frame: (gt ids, tracker ids, IoU matrix)
        for a, b, c, d in zip(g_lo, g_hi, p_lo, p_hi):
            self.steps.append((g_id[a:b], p_id[c:d], box_iou(g_box[a:b], p_box[c:d])))


# ----------------------------------------------------------------------- CLEAR MOT

def _clear(seq, threshold):
    r = dict.fromkeys(_CLEAR_COUNTS, 0)
    r["MOTP_sum"] = 0.0
    G = seq.n_gt_ids
    if seq.n_pred_dets == 0:
        r["FN"], r["ML"] = seq.n_gt_dets, G
        return r
    if seq.n_gt_dets == 0:
        r["FP"] = seq.n_pred_dets
        return r
    gt_frames = np.zeros(G)       # frames in which each GT id is present
    gt_matched = np.zeros(G)      # ... and matched
    starts = np.zeros(G)          # times each GT id starts being tracked (Frag)
    last_id = np.full(G, -1)      # tracker id of the last match, any frame back (IDSW)
    prev_id = np.full(G, -1)      # tracker id matched in the previous frame (continuation)
    for g, t, S in seq.steps:
        if len(g) == 0:           # as TrackEval: frames without GT or without tracker boxes
            r["FP"] += len(t)     # leave the continuation state untouched
            continue
        if len(t) == 0:
            r["FN"] += len(g)
            gt_frames[g] += 1
            continue
        score = 1000.0 * (t[None, :] == prev_id[g][:, None]) + S
        score[S < threshold - EPS] = 0.0
        rows, cols = linear_sum_assignment(score, maximize=True)
        ok = score[rows, cols] > EPS
        rows, cols = rows[ok], cols[ok]
        mg, mt = g[rows], t[cols]
        before = last_id[mg]
        r["IDSW"] += int(np.sum((before >= 0) & (before != mt)))
        gt_frames[g] += 1
        gt_matched[mg] += 1
        was_untracked = prev_id < 0
        last_id[mg] = mt
        prev_id[:] = -1
        prev_id[mg] = mt
        starts += was_untracked & (prev_id >= 0)
        r["TP"] += len(rows)
        r["FN"] += len(g) - len(rows)
        r["FP"] += len(t) - len(rows)
        r["MOTP_sum"] += float(S[rows, cols].sum())
    present = gt_frames > 0
    ratio = gt_matched[present] / gt_frames[present]
    r["MT"] = int(np.sum(ratio > 0.8))
    r["PT"] = int(np.sum(ratio >= 0.2)) - r["MT"]
    r["ML"] = G - r["MT"] - r["PT"]
    r["Frag"] = int(np.sum(starts[starts > 0] - 1))
    return r


# ------------------------------------------------------------------------ identity

def _identity(seq, threshold):
    r = dict.fromkeys(_ID_COUNTS, 0)
    if seq.n_pred_dets == 0:
        r["IDFN"] = seq.n_gt_dets
        return r
    if seq.n_gt_dets == 0:
        r["IDFP"] = seq.n_pred_dets
        return r
    G, T = seq.n_gt_ids, seq.n_pred_ids
    overlap = np.zeros((G, T))    # frames in which GT id and tracker id overlap with IoU >= threshold
    for g, t, S in seq.steps:
        i, j = np.nonzero(S >= threshold)
        overlap[g[i], t[j]] += 1
    # IDFN + IDFP = #GT boxes + #tracker boxes - 2 IDTP, so the optimal trajectory
    # pairing is a maximum-weight matching on the overlap counts. (TrackEval
    # solves the same problem as a square assignment with a dummy partner per
    # trajectory.) Ids that never overlap anything can only stay unpaired.
    gi = np.flatnonzero(overlap.sum(1) > 0)
    ti = np.flatnonzero(overlap.sum(0) > 0)
    sub = overlap[np.ix_(gi, ti)]
    rows, cols = linear_sum_assignment(sub, maximize=True)
    r["IDTP"] = int(round(sub[rows, cols].sum()))
    r["IDFN"] = seq.n_gt_dets - r["IDTP"]
    r["IDFP"] = seq.n_pred_dets - r["IDTP"]
    return r


# ---------------------------------------------------------------------------- HOTA

def _hota(seq):
    A = len(ALPHAS)
    r = {k: np.zeros(A) for k in _HOTA_COUNTS + _HOTA_WEIGHTED + ("LocA_alpha",)}
    if seq.n_pred_dets == 0 or seq.n_gt_dets == 0:
        r["HOTA_FN"][:] = seq.n_gt_dets
        r["HOTA_FP"][:] = seq.n_pred_dets
        r["LocA_alpha"][:] = 1.0
        return r
    G, T = seq.n_gt_ids, seq.n_pred_ids
    gt_count, pred_count = seq.gt_count[:, None], seq.pred_count[None, :]

    # pass 1: soft trajectory overlap M(G, T) -> global alignment A(G, T)
    soft = np.zeros((G, T))
    for g, t, S in seq.steps:
        if len(g) and len(t):
            denom = S.sum(0)[None, :] + S.sum(1)[:, None] - S
            soft[g[:, None], t[None, :]] += np.where(denom > EPS, S / np.maximum(denom, EPS), 0.0)
    align = soft / (gt_count + pred_count - soft)

    # pass 2: one matching per frame, thresholded at every alpha
    m_g, m_t, m_s = [], [], []
    for g, t, S in seq.steps:
        if len(g) == 0 or len(t) == 0:
            r["HOTA_FN"] += len(g)
            r["HOTA_FP"] += len(t)
            continue
        rows, cols = linear_sum_assignment(align[g[:, None], t[None, :]] * S, maximize=True)
        s = S[rows, cols]
        ok = s[None, :] >= ALPHAS[:, None] - EPS          # (alphas, matches)
        n = ok.sum(1)
        r["HOTA_TP"] += n
        r["HOTA_FN"] += len(g) - n
        r["HOTA_FP"] += len(t) - n
        r["LocA_alpha"] += (ok * s[None, :]).sum(1)
        m_g.append(g[rows])
        m_t.append(t[cols])
        m_s.append(s)
    m_g, m_t, m_s = np.concatenate(m_g), np.concatenate(m_t), np.concatenate(m_s)
    pair = m_g * T + m_t
    for a, alpha in enumerate(ALPHAS):
        keep = m_s >= alpha - EPS
        tpa = np.bincount(pair[keep], minlength=G * T).reshape(G, T).astype(float)
        tp = max(1.0, r["HOTA_TP"][a])
        # each of the TPA(c) matches of a pair contributes the same ratio: weight by TPA
        r["AssA_alpha"][a] = np.sum(tpa * tpa / np.maximum(1.0, gt_count + pred_count - tpa)) / tp
        r["AssRe_alpha"][a] = np.sum(tpa * tpa / np.maximum(1.0, gt_count)) / tp
        r["AssPr_alpha"][a] = np.sum(tpa * tpa / np.maximum(1.0, pred_count)) / tp
    r["LocA_alpha"] = np.maximum(1e-10, r["LocA_alpha"]) / np.maximum(1e-10, r["HOTA_TP"])
    return r


# --------------------------------------------------------------------- final values

def _finalize(r):
    """Add the ratio metrics to a dict of raw counts (in place) and return it."""
    n_gt = r["TP"] + r["FN"]
    r["MOTA"] = (r["TP"] - r["FP"] - r["IDSW"]) / max(1.0, n_gt)
    r["MODA"] = (r["TP"] - r["FP"]) / max(1.0, n_gt)
    r["MOTP"] = r["MOTP_sum"] / max(1.0, r["TP"])
    r["recall"] = r["TP"] / max(1.0, n_gt)
    r["precision"] = r["TP"] / max(1.0, r["TP"] + r["FP"])
    r["IDF1"] = r["IDTP"] / max(1.0, r["IDTP"] + 0.5 * r["IDFP"] + 0.5 * r["IDFN"])
    r["IDR"] = r["IDTP"] / max(1.0, r["IDTP"] + r["IDFN"])
    r["IDP"] = r["IDTP"] / max(1.0, r["IDTP"] + r["IDFP"])
    tp, fn, fp = r["HOTA_TP"], r["HOTA_FN"], r["HOTA_FP"]
    r["DetRe_alpha"] = tp / np.maximum(1.0, tp + fn)
    r["DetPr_alpha"] = tp / np.maximum(1.0, tp + fp)
    r["DetA_alpha"] = tp / np.maximum(1.0, tp + fn + fp)
    r["HOTA_alpha"] = np.sqrt(r["DetA_alpha"] * r["AssA_alpha"])
    for k in ("HOTA", "DetA", "AssA", "LocA", "DetRe", "DetPr", "AssRe", "AssPr"):
        r[k] = float(np.mean(r[k + "_alpha"]))
    return r


def evaluate(gt, pred, threshold=0.5):
    """All metrics for one sequence.

    gt, pred: arrays of rows [frame, id, x, y, w, h, ...]. ``threshold`` is the
    IoU needed for a match in CLEAR MOT and the identity metrics (HOTA uses its
    own range of thresholds). Returns a dict with the raw counts, the per-alpha
    HOTA arrays (``*_alpha``) and the final scores."""
    seq = _Sequence(gt, pred)
    r = {"frames": seq.n_frames, "gt_dets": seq.n_gt_dets, "pred_dets": seq.n_pred_dets,
         "gt_ids": seq.n_gt_ids, "pred_ids": seq.n_pred_ids}
    r.update(_clear(seq, threshold))
    r.update(_identity(seq, threshold))
    r.update(_hota(seq))
    return _finalize(r)


def combine(results):
    """Combine per-sequence results of :func:`evaluate` into one (TrackEval's
    way: summed counts, |TP|-weighted association and localisation terms)."""
    results = list(results)
    out = {k: sum(r[k] for r in results) for k in _SIZE_COUNTS + _CLEAR_COUNTS + _ID_COUNTS}
    for k in _HOTA_COUNTS:
        out[k] = np.sum([r[k] for r in results], axis=0)
    tp = out["HOTA_TP"]
    for k in _HOTA_WEIGHTED:
        out[k] = np.sum([r[k] * r["HOTA_TP"] for r in results], axis=0) / np.maximum(1.0, tp)
    loc = np.sum([r["LocA_alpha"] * r["HOTA_TP"] for r in results], axis=0)
    out["LocA_alpha"] = np.maximum(1e-10, loc) / np.maximum(1e-10, tp)
    return _finalize(out)


SUMMARY_KEYS = ("HOTA", "DetA", "AssA", "LocA", "DetRe", "DetPr", "AssRe", "AssPr",
                "MOTA", "MOTP", "IDF1", "IDP", "IDR", "precision", "recall",
                "IDSW", "Frag", "MT", "PT", "ML", "TP", "FP", "FN", "IDTP", "IDFP", "IDFN",
                "frames", "gt_dets", "pred_dets", "gt_ids", "pred_ids")


def summary(res):
    """Flat dict of plain Python scalars (JSON-ready) with the headline metrics."""
    out = {}
    for k in SUMMARY_KEYS:
        v = res[k]
        out[k] = float(v) if isinstance(v, (float, np.floating)) else int(v)
    return out
