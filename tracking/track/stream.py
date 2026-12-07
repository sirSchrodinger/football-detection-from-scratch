"""HS_STREAM (R168b, after the cloud report K6 MEM-PERF): lean paths of the track stage that give the same bytes as the plain ones.

The plain track stage widens the (N, 136) colour table to float64 several times over (three copies inside track_sequence_pitch, two in
the rejector's kit clusters and features, four in mix_vectors), which is where a long, busy file's peak comes from (K6: 7.8 GiB at
1.5 M boxes). Here every one of those is done a block of rows at a time, or a picture at a time, into one output array, with the same
arithmetic on every element:

- what is done to a row depends only on that row (widening, row norms, the mix of colour and embedding, sorting a row, argmax of a row),
  so a block gives the same numbers as the whole table;
- a matrix product is the one exception: BLAS may sum in another order when the number of rows is small, so `blocks` never makes a
  block under MIN_BLOCK rows (the last short piece is joined to the block before it), and the rejector's logistic layer is still applied
  once to the whole (N, ncol) table, as before (K6 found that product to move in the last bit when it is split);
- the embedding is made in the 65536-row blocks ident.embed already uses.

Off unless HS_STREAM is exactly "1" (on()). Nothing here changes what is computed, only how much of it is held at once; the replay of a
real job and the synthetic case compare the outputs byte for byte (DECISION_TABLE of R168b, section 2).

K6's own code never reached this machine (its cloud branch was not fetched); this module is written from its report.
"""
import os

import numpy as np

BLOCK = 65536
MIN_BLOCK = 8192
ENV = "HS_STREAM"


def on(environ=None) -> bool:
    return (os.environ if environ is None else environ).get(ENV, "") == "1"


def blocks(n, size=None):
    """Row ranges (a, b) that cover 0..n in order; none shorter than MIN_BLOCK unless n itself is (a short tail joins the block before)."""
    size = size or BLOCK
    out, a = [], 0
    while a < n:
        b = min(n, a + size)
        if n - b < MIN_BLOCK:
            b = n
        out.append((a, b))
        a = b
    return out


def rownorm_above(col, thr, dtype=np.float64):
    """np.linalg.norm(np.asarray(col, dtype), axis=1) > thr, a block at a time."""
    out = np.zeros(len(col), bool)
    for a, b in blocks(len(col)):
        out[a:b] = np.linalg.norm(np.asarray(col[a:b], dtype=dtype), axis=1) > thr
    return out


def rownorm_below(col, thr, dtype=np.float32):
    out = np.zeros(len(col), bool)
    for a, b in blocks(len(col)):
        out[a:b] = np.linalg.norm(np.asarray(col[a:b], dtype=dtype), axis=1) < thr
    return out


def argmax_product(col, centres):
    """(np.asarray(col, float64) @ centres.T).argmax(1), a block at a time."""
    out = np.zeros(len(col), np.intp)
    for a, b in blocks(len(col)):
        out[a:b] = (np.asarray(col[a:b], dtype=np.float64) @ centres.T).argmax(1)
    return out


def kit_centres(col, xy, score, region, k=3, min_score=0.5, margin_m=2.0):
    """ident.kit_centres(np.asarray(col, float64), ...) without the float64 copy of the whole table."""
    from tracking.track.colour import team_labels
    x0, x1, y0, y1 = region
    on_ = ((xy[:, 0] > x0 - margin_m) & (xy[:, 0] < x1 + margin_m) & (xy[:, 1] > y0 - margin_m) & (xy[:, 1] < y1 + margin_m)
           & (score >= min_score) & rownorm_above(col, 0.5))
    if on_.sum() < 3 * k:
        return np.zeros((k, col.shape[1])), np.zeros(k)
    lab, cent = team_labels(np.asarray(col[on_], dtype=np.float64), k=k)
    share = np.bincount(lab[lab >= 0], minlength=k) / max(int((lab >= 0).sum()), 1)
    return cent, share


def reject_features(rows, xy, region, coef, col=None, emb=None, lay=None, centres=None, share=None, crowd_m=2.0):
    """ident.reject_features with the same columns, filled into one float32 table: the small columns as there, the kit-cluster cosines and
    the appearance columns a block at a time."""
    from tracking.track import ident as ID
    n = len(rows)
    sc = rows[:, 5].astype(np.float64)
    x0, x1, y0, y1 = region
    xy = np.where(np.isfinite(xy), xy, 1.0e3)
    ox = np.maximum(np.maximum(x0 - xy[:, 0], xy[:, 0] - x1), -5.0)
    oy = np.maximum(np.maximum(y0 - xy[:, 1], xy[:, 1] - y1), -5.0)
    inside = np.maximum(ox, oy)
    out_all = np.where(inside > 0, np.hypot(np.maximum(ox, 0), np.maximum(oy, 0)), inside)
    near, best_iou, rel = np.zeros(n), np.zeros(n), np.ones(n)
    fr = rows[:, 0]
    cuts = np.r_[0, np.flatnonzero(np.diff(fr) != 0) + 1, n]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 2:
            continue
        d = np.hypot(xy[a:b, None, 0] - xy[None, a:b, 0], xy[a:b, None, 1] - xy[None, a:b, 1])
        np.fill_diagonal(d, np.inf)
        strong = sc[a:b] >= 0.3
        near[a:b] = ((d < crowd_m) & strong[None, :]).sum(1)
        iou = ID._box_iou_pair(rows[a:b, 1:5], rows[a:b, 1:5])
        np.fill_diagonal(iou, 0.0)
        j = iou.argmax(1)
        best_iou[a:b] = iou[np.arange(b - a), j]
        rel[a:b] = np.where(best_iou[a:b] > 0.3, sc[a:b] / np.maximum(sc[a:b][j], 1e-6), 1.0)
    small = [sc, np.log(np.maximum(sc, 1e-3)), ID.geometry(rows[:, 1:5], coef), np.clip(out_all, -5, 10)[:, None] / 5.0,
             np.clip(ox, -5, 10)[:, None] / 5.0, np.clip(oy, -5, 10)[:, None] / 5.0, np.minimum(near, 6)[:, None] / 3.0,
             best_iou[:, None], np.minimum(rel, 3.0)[:, None]]
    small = [np.asarray(x, dtype=np.float32).reshape(n, -1) for x in small]
    kit = col is not None and centres is not None and len(centres)
    wide = [v for v in (col, lay, emb) if v is not None]
    width = sum(x.shape[1] for x in small) + (3 if kit else 0) + sum(int(np.shape(v)[1]) if np.ndim(v) == 2 else 1 for v in wide)
    out = np.zeros((n, width), np.float32)
    c = 0
    for x in small:
        out[:, c:c + x.shape[1]] = x
        c += x.shape[1]
    del small
    for a, b in blocks(n):
        cc = c
        if kit:
            m = np.asarray(col[a:b], dtype=np.float64) @ centres.T
            sim = np.sort(m, axis=1)[:, ::-1]
            out[a:b, cc] = sim[:, 0]
            out[a:b, cc + 1] = sim[:, 1] if sim.shape[1] > 1 else 0.0
            out[a:b, cc + 2] = share[m.argmax(1)] if share is not None else 0.0
            cc += 3
        for v in wide:
            blk = np.asarray(v[a:b], dtype=np.float32).reshape(b - a, -1)
            out[a:b, cc:cc + blk.shape[1]] = blk
            cc += blk.shape[1]
    return out


def standardise(std, x, ncol=None):
    """std(x[:, :ncol]) (ident.Standardiser) into a new C-contiguous float32 table, a block at a time."""
    n = len(x)
    w = x.shape[1] if ncol is None else min(ncol, x.shape[1])
    out = np.zeros((n, w), np.float32)
    for a, b in blocks(n):
        out[a:b] = std(x[a:b, :w])
    return out


def embedding_vectors(model, col):
    """identify.EmbeddingModel.vectors(col) without the float32 standardised table or the float64 copies of mix_vectors: the embedding
    in ident.embed's own 65536-row blocks, then the mix a block at a time into the (N, D + d) float32 table."""
    from tracking.track import ident as ID
    col = np.asarray(col, dtype=np.float32)
    n = len(col)
    z = np.empty((n, model.net.b[-1].shape[0]), dtype=np.float32)
    for a in range(0, n, 65536):                                     # the blocks of ident.embed: the same products as there
        z[a:a + 65536] = ID._unit(model.net.forward(np.asarray(model.std(col[a:a + 65536]), np.float32)))[0]
    z[rownorm_below(col, 1e-6, np.float32)] = 0.0
    return mix_vectors(col, z, model.mix)


def mix_vectors(col, z, w):
    """identify.mix_vectors, a block at a time into one float32 table (every step there is a function of one row)."""
    n = len(col)
    if w >= 1.0:
        return np.asarray(z, dtype=np.float32)
    width = col.shape[1] if w <= 0.0 else col.shape[1] + np.shape(z)[1]
    out = np.zeros((n, width), np.float32)
    for a, b in blocks(n):
        c = np.asarray(col[a:b], dtype=np.float64)
        c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)
        if w <= 0.0:
            out[a:b] = c.astype(np.float32)
            continue
        v = np.concatenate([np.sqrt(1.0 - w) * c, np.sqrt(w) * np.asarray(z[a:b], dtype=np.float64)], axis=1)
        out[a:b] = (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)).astype(np.float32)
    return out
