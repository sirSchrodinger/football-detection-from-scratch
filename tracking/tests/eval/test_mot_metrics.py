"""Tests for tracking.eval.mot.

Three kinds of evidence:
1. toy sequences whose metrics are computed by hand in the comments;
2. an independent, deliberately naive reference implementation (dicts, loops,
   exhaustive enumeration instead of the Hungarian algorithm) compared with
   the vectorised one on random sequences;
3. negative controls: plausible but wrong implementations (per-frame IDF1,
   MOTA without ID switches, HOTA without the global alignment, CLEAR without
   the continuation rule) give different numbers on the same toy cases, so the
   hand-computed expectations really discriminate.
"""
import itertools
import math
from collections import Counter, defaultdict

import numpy as np
import pytest

from tracking.eval.mot import ALPHAS, EPS, combine, evaluate, read_mot, summary, write_mot

A_BOX = [0.0, 0.0, 10.0, 20.0]
B_BOX = [50.0, 0.0, 10.0, 20.0]
T = 10


def rows(*items):
    return np.array(items, dtype=float).reshape(-1, 6)


def two_players(n=T):
    """GT: player 1 at A_BOX, player 2 at B_BOX, frames 0..n-1."""
    return rows(*[[f, 1, *A_BOX] for f in range(n)], *[[f, 2, *B_BOX] for f in range(n)])


def iou(a, b):
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# ------------------------------------------------------------------ hand-computed

def test_perfect_tracking_scores_one():
    gt = two_players()
    r = evaluate(gt, gt)
    for k in ("HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1", "precision", "recall"):
        assert r[k] == pytest.approx(1.0), k
    assert (r["IDSW"], r["FP"], r["FN"], r["Frag"], r["MT"]) == (0, 0, 0, 0, 2)


@pytest.mark.parametrize("k", [5, 7])
def test_single_id_swap(k):
    # the two tracker ids swap players at frame k (boxes exact, players far apart)
    gt = two_players()
    pred = rows(*[[f, 1 if f < k else 2, *A_BOX] for f in range(T)],
                *[[f, 2 if f < k else 1, *B_BOX] for f in range(T)])
    r = evaluate(gt, pred)
    # CLEAR: every box matched, both players switch once -> MOTA = 1 - 2/20
    assert r["IDSW"] == 2 and r["TP"] == 20 and r["FP"] == 0 and r["FN"] == 0
    assert r["MOTA"] == pytest.approx(0.9)
    # IDF1: best one-to-one pairing keeps max(k, T-k) frames per player -> k/T for k >= T/2
    assert r["IDF1"] == pytest.approx(k / T)
    # HOTA: DetA = 1. A match on the majority id pair has TPA = k, FNA = T-k,
    # FPA = T-k (that tracker id spends T-k frames on the other player);
    # a minority match has TPA = T-k, FNA = FPA = k.
    ass = (k * k / (2 * T - k) + (T - k) * (T - k) / (T + k)) / T
    assert r["DetA"] == pytest.approx(1.0)
    assert r["AssA"] == pytest.approx(ass)
    assert r["HOTA"] == pytest.approx(math.sqrt(ass))
    if k == 5:
        assert r["AssA"] == pytest.approx(1 / 3)


def test_missed_detections():
    # player 1 is not reported in frames 3, 4, 5; same tracker id before and after
    gt = two_players()
    pred = gt[~((gt[:, 1] == 1) & np.isin(gt[:, 0], [3, 4, 5]))]
    r = evaluate(gt, pred)
    assert (r["TP"], r["FN"], r["FP"], r["IDSW"], r["Frag"]) == (17, 3, 0, 0, 1)
    assert r["MOTA"] == pytest.approx(1 - 3 / 20)
    assert r["recall"] == pytest.approx(17 / 20) and r["precision"] == pytest.approx(1.0)
    assert (r["MT"], r["PT"], r["ML"]) == (1, 1, 0)             # 7/10 tracked is "partly tracked"
    assert r["IDF1"] == pytest.approx(2 * 17 / (2 * 17 + 3))
    # HOTA: DetA = 17/20; the 7 TPs of player 1 have TPA = 7, FNA = 3, FPA = 0
    det, ass = 17 / 20, (7 * 7 / 10 + 10 * 1.0) / 17
    assert r["DetA"] == pytest.approx(det) and r["AssA"] == pytest.approx(ass)
    assert r["HOTA"] == pytest.approx(math.sqrt(det * ass))


def test_false_positives():
    # an extra tracker id far from everybody in frames 0..3
    gt = two_players()
    pred = np.r_[gt, rows(*[[f, 3, 200.0, 0.0, 10.0, 20.0] for f in range(4)])]
    r = evaluate(gt, pred)
    assert (r["TP"], r["FP"], r["FN"], r["IDSW"]) == (20, 4, 0, 0)
    assert r["MOTA"] == pytest.approx(1 - 4 / 20)
    assert r["precision"] == pytest.approx(20 / 24)
    assert r["IDF1"] == pytest.approx(2 * 20 / (2 * 20 + 4))
    assert r["DetA"] == pytest.approx(20 / 24) and r["AssA"] == pytest.approx(1.0)
    assert r["HOTA"] == pytest.approx(math.sqrt(20 / 24))
    assert r["pred_ids"] == 3 and r["gt_ids"] == 2


def test_localisation_error():
    # every tracker box shifted by 2 px: IoU = 8*20 / (2*200 - 8*20) = 2/3
    gt = two_players()
    pred = gt.copy()
    pred[:, 2] += 2.0
    r = evaluate(gt, pred)
    assert r["MOTA"] == pytest.approx(1.0) and r["IDF1"] == pytest.approx(1.0)
    assert r["MOTP"] == pytest.approx(2 / 3)
    # HOTA: matched at the 13 thresholds 0.05..0.65 (HOTA_alpha = 1), unmatched at 0.70..0.95
    assert np.sum(r["HOTA_TP"] > 0) == 13
    assert r["HOTA"] == pytest.approx(13 / 19)
    assert r["DetA"] == pytest.approx(13 / 19) and r["AssA"] == pytest.approx(13 / 19)
    # LocA: 2/3 where there are matches; TrackEval's convention counts an alpha without TP as 1
    assert r["LocA_alpha"][:13] == pytest.approx(np.full(13, 2 / 3))
    assert r["LocA"] == pytest.approx((13 * 2 / 3 + 6 * 1.0) / 19)


# The "ambiguity" sequence: in frames 0..8 tracker 1 sits exactly on player 1 and
# tracker 2 on player 2. In frame 9 player 2 steps next to player 1 and only
# tracker 1 reports, between the two: IoU 76/124 with player 1, 84/116 with player 2.
S_A, S_B = 76 / 124, 84 / 116


def ambiguity_sequence():
    gt = rows(*[[f, 1, 0.0, 0.0, 10.0, 10.0] for f in range(10)],
              *[[f, 2, 100.0, 0.0, 10.0, 10.0] for f in range(9)], [9, 2, 4.0, 0.0, 10.0, 10.0])
    pred = rows(*[[f, 1, 0.0, 0.0, 10.0, 10.0] for f in range(9)], [9, 1, 2.4, 0.0, 10.0, 10.0],
                *[[f, 2, 100.0, 0.0, 10.0, 10.0] for f in range(9)])
    assert iou(pred[9, 2:], gt[9, 2:]) == pytest.approx(S_A)
    assert iou(pred[9, 2:], gt[19, 2:]) == pytest.approx(S_B)
    return gt, pred


def hota_ambiguity(global_alignment=True):
    """Hand computation for the ambiguity sequence. With the global alignment the
    frame-9 box is matched to player 1 (A = 0.90 vs 0.03 outweighs the lower IoU);
    matching on IoU alone gives it to player 2."""
    below = ALPHAS <= S_A - 1e-9                       # 12 thresholds, 0.05..0.60
    mid = (ALPHAS > S_A) & (ALPHAS <= S_B - 1e-9)       # 0.65, 0.70
    above = ALPHAS > S_B                               # 0.75..0.95
    assert (below.sum(), mid.sum(), above.sum()) == (12, 2, 5)
    # no TP in frame 9 (same with either matching): TP 18, FN 2, FP 1
    h_none = math.sqrt(18 / 21 * (9 * 9 / 11 + 9 * 9 / 10) / 18)
    if global_alignment:
        # frame-9 TP (player 1, tracker 1): pairs (1,1) x10 ratio 1, (2,2) x9 ratio 9/10
        h_match = math.sqrt(19 / 20 * (10 * 1.0 + 9 * 0.9) / 19)
        return (below.sum() * h_match + (mid.sum() + above.sum()) * h_none) / 19
    # IoU-only: frame-9 TP (player 2, tracker 1): (1,1) x9 ratio 9/11, (2,2) x9 9/10, (2,1) x1 1/19
    h_match = math.sqrt(19 / 20 * (9 * 9 / 11 + 9 * 0.9 + 1 / 19) / 19)
    return ((below.sum() + mid.sum()) * h_match + above.sum() * h_none) / 19


def test_hota_uses_global_alignment():
    gt, pred = ambiguity_sequence()
    r = evaluate(gt, pred)
    assert r["HOTA"] == pytest.approx(hota_ambiguity(True), abs=1e-12)
    # CLEAR keeps the valid correspondence (player 1, tracker 1): no switch, player 2 missed
    assert (r["TP"], r["FN"], r["FP"], r["IDSW"]) == (19, 1, 0, 0)
    assert r["MOTA"] == pytest.approx(19 / 20)
    # IDF1: pairs (1,1) overlap in 10 frames (IoU 0.61 >= 0.5) and (2,2) in 9
    assert r["IDF1"] == pytest.approx(2 * 19 / (20 + 19))


def test_empty_inputs():
    gt = two_players()
    none = np.zeros((0, 6))
    r = evaluate(gt, none)
    assert (r["FN"], r["TP"], r["ML"], r["IDFN"]) == (20, 0, 2, 20)
    assert r["HOTA"] == 0.0 and r["MOTA"] == 0.0 and r["IDF1"] == 0.0
    r = evaluate(none, gt)
    assert (r["FP"], r["IDFP"]) == (20, 20) and r["HOTA"] == 0.0


def test_duplicate_id_in_frame_is_rejected():
    gt = two_players()
    with pytest.raises(ValueError):
        evaluate(gt, np.r_[gt, gt[:1]])


def test_mot_file_roundtrip(tmp_path):
    pred = np.c_[two_players(), np.linspace(0.1, 0.9, 2 * T)]
    write_mot(tmp_path / "t.txt", pred)
    back = read_mot(tmp_path / "t.txt")
    order = np.lexsort((pred[:, 1], pred[:, 0]))
    assert back[:, :6] == pytest.approx(pred[order, :6], abs=0.005)
    assert back[:, 6] == pytest.approx(pred[order, 6], abs=5e-5)


# ------------------------------------------------ independent naive reference

def by_frame(a):
    d = defaultdict(list)
    for r in a:
        d[int(r[0])].append((int(r[1]), tuple(r[2:6])))
    return d


def partial_matchings(n, m):
    """Every one-to-one partial assignment between range(n) and range(m)."""
    for k in range(min(n, m) + 1):
        for rows_ in itertools.combinations(range(n), k):
            for cols in itertools.permutations(range(m), k):
                yield list(zip(rows_, cols))


def ref_clear(gt, pred, thr=0.5):
    """Classic CLEAR MOT: keep last frame's still-valid correspondences, match the
    rest by exhaustive search for the largest total IoU."""
    G, P = by_frame(gt), by_frame(pred)
    tp = fn = fp = idsw = 0
    prev, last = {}, {}
    for f in sorted(set(G) | set(P)):
        g, p = G.get(f, []), P.get(f, [])
        if not g or not p:
            fp += len(p)
            fn += len(g)
            continue
        S = [[iou(gb, pb) for _, pb in p] for _, gb in g]
        pidx = {pid: j for j, (pid, _) in enumerate(p)}
        kept = [(i, pidx[prev[gid]]) for i, (gid, _) in enumerate(g)
                if gid in prev and prev[gid] in pidx and S[i][pidx[prev[gid]]] >= thr - EPS]
        free_g = [i for i in range(len(g)) if i not in {a for a, _ in kept}]
        free_p = [j for j in range(len(p)) if j not in {b for _, b in kept}]
        best, best_val = [], -1.0
        for m in partial_matchings(len(free_g), len(free_p)):
            pairs = [(free_g[a], free_p[b]) for a, b in m]
            if all(S[i][j] >= thr - EPS for i, j in pairs):
                val = sum(S[i][j] for i, j in pairs) + 1e-9 * len(pairs)
                if val > best_val:
                    best, best_val = pairs, val
        matched = kept + best
        prev = {}
        for i, j in matched:
            gid, pid = g[i][0], p[j][0]
            if gid in last and last[gid] != pid:
                idsw += 1
            last[gid] = prev[gid] = pid
        tp += len(matched)
        fn += len(g) - len(matched)
        fp += len(p) - len(matched)
    n_gt = tp + fn
    return {"TP": tp, "FN": fn, "FP": fp, "IDSW": idsw, "MOTA": (tp - fp - idsw) / max(1, n_gt)}


def ref_idf1(gt, pred, thr=0.5):
    """Exhaustive search over all one-to-one pairings of trajectories."""
    G, P = by_frame(gt), by_frame(pred)
    gids = sorted({int(i) for i in gt[:, 1]})
    pids = sorted({int(i) for i in pred[:, 1]})
    overlap = Counter()
    for f in set(G) & set(P):
        for gid, gb in G[f]:
            for pid, pb in P[f]:
                if iou(gb, pb) >= thr:
                    overlap[gid, pid] += 1
    idtp = max(sum(overlap[gids[a], pids[b]] for a, b in m) for m in partial_matchings(len(gids), len(pids)))
    return 2 * idtp / (len(gt) + len(pred))


def ref_hota(gt, pred, global_alignment=True):
    """HOTA straight from the definitions, with exhaustive per-frame matching."""
    G, P = by_frame(gt), by_frame(pred)
    n_g = Counter(int(i) for i in gt[:, 1])
    n_p = Counter(int(i) for i in pred[:, 1])
    soft = Counter()
    for f in set(G) & set(P):
        S = [[iou(gb, pb) for _, pb in P[f]] for _, gb in G[f]]
        for i, (gid, _) in enumerate(G[f]):
            for j, (pid, _) in enumerate(P[f]):
                denom = sum(S[i]) + sum(S[k][j] for k in range(len(G[f]))) - S[i][j]
                if denom > EPS:
                    soft[gid, pid] += S[i][j] / denom
    align = {k: v / (n_g[k[0]] + n_p[k[1]] - v) for k, v in soft.items()}
    matches = []                                        # (gid, pid, iou)
    for f in set(G) & set(P):
        g, p = G[f], P[f]
        S = [[iou(gb, pb) for _, pb in p] for _, gb in g]
        w = [[(align.get((gid, pid), 0.0) if global_alignment else 1.0) * S[i][j]
              for j, (pid, _) in enumerate(p)] for i, (gid, _) in enumerate(g)]
        best = max(partial_matchings(len(g), len(p)), key=lambda m: sum(w[i][j] for i, j in m))
        matches += [(g[i][0], p[j][0], S[i][j]) for i, j in best]
    hota, det_a, ass_a = [], [], []
    for alpha in ALPHAS:
        tps = [(gid, pid) for gid, pid, s in matches if s >= alpha - EPS]
        tpa = Counter(tps)
        n_tp = len(tps)
        det = n_tp / max(1, len(gt) + len(pred) - n_tp)
        ass = sum(tpa[c] / (n_g[c[0]] + n_p[c[1]] - tpa[c]) for c in tps) / max(1, n_tp)
        det_a.append(det)
        ass_a.append(ass)
        hota.append(math.sqrt(det * ass))
    return {"HOTA": np.mean(hota), "DetA": np.mean(det_a), "AssA": np.mean(ass_a)}


def random_sequence(rng, n_frames=12, n_gt=3, n_pred_ids=4):
    """Small crowded sequence: players random-walk in a 40 px square; the tracker
    reports noisy copies under an id mapping that changes now and then, drops
    some boxes and adds false positives."""
    gt, pred = [], []
    pos = rng.uniform(0, 40, size=(n_gt, 2))
    mapping = rng.permutation(n_pred_ids)[:n_gt]
    for f in range(n_frames):
        pos += rng.normal(0, 4, size=pos.shape)
        if rng.random() < 0.25:
            mapping = rng.permutation(n_pred_ids)[:n_gt]
        used = set()
        for i in range(n_gt):
            if rng.random() < 0.1:
                continue
            box = [pos[i, 0], pos[i, 1], 10.0, 20.0]
            gt.append([f, i + 1, *box])
            if rng.random() < 0.85:
                pred.append([f, mapping[i] + 1, *(np.array(box) + rng.normal(0, 2.5, 4) * [1, 1, 0.3, 0.3])])
                used.add(mapping[i])
        free = [k for k in range(n_pred_ids) if k not in used]
        if free and rng.random() < 0.3:
            pred.append([f, free[0] + 1, *rng.uniform(0, 40, 2), 10.0, 20.0])
    return np.array(gt, dtype=float), np.array(pred, dtype=float)


@pytest.mark.parametrize("seed", range(25))
def test_matches_naive_reference(seed):
    gt, pred = random_sequence(np.random.default_rng(seed))
    r = evaluate(gt, pred)
    c = ref_clear(gt, pred)
    for k in ("TP", "FN", "FP", "IDSW"):
        assert r[k] == c[k], k
    assert r["MOTA"] == pytest.approx(c["MOTA"], abs=1e-12)
    assert r["IDF1"] == pytest.approx(ref_idf1(gt, pred), abs=1e-12)
    h = ref_hota(gt, pred)
    for k in ("HOTA", "DetA", "AssA"):
        assert r[k] == pytest.approx(h[k], abs=1e-9), k


def test_combine_equals_concatenation():
    rng = np.random.default_rng(7)
    (g1, p1), (g2, p2) = random_sequence(rng), random_sequence(rng)
    g2c, p2c = g2.copy(), p2.copy()
    g2c[:, :2] += [100, 10]           # later frames, fresh ids
    p2c[:, :2] += [100, 10]
    joint = evaluate(np.r_[g1, g2c], np.r_[p1, p2c])
    comb = combine([evaluate(g1, p1), evaluate(g2, p2)])
    s_joint, s_comb = summary(joint), summary(comb)
    for k in s_joint:
        assert s_comb[k] == pytest.approx(s_joint[k], abs=1e-12), k


# ------------------------------------------------------------ negative controls
# Wrong implementations that must NOT reproduce the hand-computed values above.

def wrong_idf1_per_frame(gt, pred):
    """Counts a box as correct whenever some tracker box overlaps it in that frame,
    i.e. no trajectory-level one-to-one pairing (insensitive to swaps)."""
    G, P = by_frame(gt), by_frame(pred)
    hits = sum(any(iou(gb, pb) >= 0.5 for _, pb in P.get(f, [])) for f in G for _, gb in G[f])
    return 2 * hits / (len(gt) + len(pred))


def wrong_mota_without_idsw(gt, pred):
    c = ref_clear(gt, pred)
    return (c["TP"] - c["FP"]) / (c["TP"] + c["FN"])


def wrong_clear_without_continuation(gt, pred):
    """Per-frame best-IoU matching that forgets the previous correspondences."""
    G, P = by_frame(gt), by_frame(pred)
    tp = fp = fn = idsw = 0
    last = {}
    for f in sorted(set(G) | set(P)):
        g, p = G.get(f, []), P.get(f, [])
        S = [[iou(gb, pb) for _, pb in p] for _, gb in g]
        best = max(partial_matchings(len(g), len(p)),
                   key=lambda m: sum(S[i][j] for i, j in m if S[i][j] >= 0.5) - 10 * sum(S[i][j] < 0.5 for i, j in m))
        best = [(i, j) for i, j in best if S[i][j] >= 0.5]
        for i, j in best:
            if g[i][0] in last and last[g[i][0]] != p[j][0]:
                idsw += 1
            last[g[i][0]] = p[j][0]
        tp += len(best)
        fn += len(g) - len(best)
        fp += len(p) - len(best)
    return (tp - fp - idsw) / (tp + fn)


def swap_sequence(k=5):
    gt = two_players()
    pred = rows(*[[f, 1 if f < k else 2, *A_BOX] for f in range(T)],
                *[[f, 2 if f < k else 1, *B_BOX] for f in range(T)])
    return gt, pred


def test_negative_control_idf1_per_frame():
    gt, pred = swap_sequence()
    assert evaluate(gt, pred)["IDF1"] == pytest.approx(0.5)
    assert wrong_idf1_per_frame(gt, pred) == pytest.approx(1.0)   # would fail the swap test


def test_negative_control_mota_without_idsw():
    gt, pred = swap_sequence()
    assert evaluate(gt, pred)["MOTA"] == pytest.approx(0.9)
    assert wrong_mota_without_idsw(gt, pred) == pytest.approx(1.0)


def test_negative_control_hota_without_alignment():
    gt, pred = ambiguity_sequence()
    right, wrong = hota_ambiguity(True), hota_ambiguity(False)
    assert abs(right - wrong) > 0.04
    assert ref_hota(gt, pred, global_alignment=True)["HOTA"] == pytest.approx(right, abs=1e-12)
    assert ref_hota(gt, pred, global_alignment=False)["HOTA"] == pytest.approx(wrong, abs=1e-12)
    assert evaluate(gt, pred)["HOTA"] != pytest.approx(wrong, abs=1e-3)


def test_negative_control_clear_without_continuation():
    gt, pred = ambiguity_sequence()
    # forgetting the previous correspondence hands the frame-9 box to player 2: one
    # switch, and player 1 missed -> MOTA 18/20 instead of 19/20
    assert wrong_clear_without_continuation(gt, pred) == pytest.approx(18 / 20)
    assert evaluate(gt, pred)["MOTA"] == pytest.approx(19 / 20)


# ----------------------------------------- two-way check on real ground truth

def _real_gt(n_frames=250):
    from tracking.paths import data_root
    path = data_root() / "external" / "soccertrack_v2" / "mot" / "117093.txt"
    if not path.is_file():
        pytest.skip("SoccerTrack v2 MOT ground truth not available")
    gt = read_mot(path)
    return gt[gt[:, 0] < n_frames, :6]


def test_real_gt_healthy_and_corrupted():
    gt = _real_gt()
    healthy = evaluate(gt, gt)
    assert healthy["HOTA"] == pytest.approx(1.0) and healthy["IDF1"] == pytest.approx(1.0)
    assert healthy["MOTA"] == pytest.approx(1.0) and healthy["IDSW"] == 0

    # identities rotated among all 22 players from frame 125 on: boxes perfect, ids wrong
    scrambled = gt.copy()
    late = scrambled[:, 0] >= 125
    scrambled[late, 1] = scrambled[late, 1] % 22 + 1
    r = evaluate(gt, scrambled)
    assert r["DetA"] == pytest.approx(1.0)
    assert r["IDSW"] == 22
    assert r["IDF1"] == pytest.approx(0.5, abs=0.01)
    assert r["AssA"] < 0.4 and r["HOTA"] < 0.62

    # boxes shifted by 30 % of their width: identities intact, localisation worse
    shifted = gt.copy()
    shifted[:, 2] += 0.3 * shifted[:, 4]
    r = evaluate(gt, shifted)
    assert r["IDF1"] == pytest.approx(1.0) and r["IDSW"] == 0
    assert r["LocA"] < 0.9 and r["DetA"] < 0.8
