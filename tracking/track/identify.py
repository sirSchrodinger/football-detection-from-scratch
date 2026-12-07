"""Tracker v1 with learned identity cues: the pipeline the identity study ends with (NumPy only).

    models = load_models("student_s16.npz")                  # or EmbeddingModel / RejectorModel built by the bench
    rows, ground = track_players(dets, camera, cfg, frames, fps, col, region, models, with_ground=True)

1. Appearance. The tracker's appearance vector is the kit-colour vector (tracking.track.colour) mixed with a small learned
   embedding of it (`EmbeddingModel`): cosine = (1 - w) cos(colour) + w cos(embedding). The embedding is a linear map
   trained so that the boxes of one kit class of a match are close and the other kit classes far (labels: the ground-truth
   classes of the training matches, or the clusters of an unlabelled clip: `ident_bench exp --labels`). It sharpens the
   team cue the plain colour cosine blurs; it does not recognise a player across matches.
2. Rejection. After tracking, a track whose detections look like no player is dropped. `RejectorModel` is a logistic model on
   `ident.reject_features` (score, crop geometry against the clip's row-height law, position against the pitch, crowding,
   duplicate-ness, distance to the clip's kit clusters, the colour vector); its probability is averaged over a track's
   detections and the track is dropped when the mean is below `theta`. Dropping single detections instead costs more
   (real but small players go with them); dropping whole tracks does not touch the association of the others.
"""
from dataclasses import dataclass

import numpy as np

from tracking.track import ident as ID
from tracking.track import stream as _stream
from tracking.track.ground import foot_points, to_ground
from tracking.track.pitch_tracker import track_sequence_pitch


def mix_vectors(col, z, w):
    """Unit vectors whose cosine is (1 - w) cos(col) + w cos(z), for unit-or-zero rows col (N, D) and z (N, d)."""
    col = np.asarray(col, dtype=np.float64)
    col = col / np.maximum(np.linalg.norm(col, axis=1, keepdims=True), 1e-9)
    if w >= 1.0:
        return np.asarray(z, dtype=np.float32)
    if w <= 0.0:
        return col.astype(np.float32)
    v = np.concatenate([np.sqrt(1.0 - w) * col, np.sqrt(w) * np.asarray(z, dtype=np.float64)], axis=1)
    return (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)).astype(np.float32)


@dataclass
class EmbeddingModel:
    std: ID.Standardiser
    net: ID.Net
    mix: float = 0.5

    def vectors(self, col):
        """The appearance vectors (N, D + d) of the colour vectors col (N, D): a rows of zeros stays a row of zeros."""
        if _stream.on():                              # HS_STREAM (R168b): the same vectors, without the float32 / float64 copies of the table
            return _stream.embedding_vectors(self, col)
        col = np.asarray(col, dtype=np.float32)
        z = ID.embed(self.net, self.std(col))
        z[np.linalg.norm(col, axis=1) < 1e-6] = 0.0
        return mix_vectors(col, z, self.mix)


@dataclass
class RejectorModel:
    std: ID.Standardiser
    net: ID.Net
    ncol: int = 150
    theta: float = 0.7
    ref: float = 1.0          # a track is dropped when its mean probability is below theta * ref (self-supervised fits: ref is the
                              # probability the confident player tracks themselves reach, so the cut does not depend on the base rate)

    def row_probabilities(self, rows, camera, col, region):
        """P(player) for every detection row (N, 6) [frame, x, y, w, h, score] of one clip; the clip's own row-height law and
        kit clusters are fitted here, without labels."""
        xy = to_ground(camera, foot_points(rows[:, 1:5]))
        coef = ID.fit_height_law(rows[:, 1:5], rows[:, 5])
        if _stream.on():                              # HS_STREAM (R168b): kit clusters and features a block at a time; the layer once, as below
            cent, share = _stream.kit_centres(col, xy, rows[:, 5], region)
            f = _stream.reject_features(rows, xy, region, coef, col=col, centres=cent, share=share)
            x = _stream.standardise(self.std, f, self.ncol)
            del f
            return ID.predict_logistic(self.net, x)
        cent, share = ID.kit_centres(np.asarray(col, dtype=np.float64), xy, rows[:, 5], region)
        f = ID.reject_features(rows, xy, region, coef, col=col, centres=cent, share=share)
        return ID.predict_logistic(self.net, self.std(f[:, :self.ncol]))


def prune_tracks(rows, ground, src, p_rows, theta):
    """Drop the tracks whose mean player probability over their rows is below theta. rows (K, 7), ground (K, 6), src (K,)
    and p_rows (K,) are row-aligned. Returns (rows, ground, src) of the kept tracks and the ids dropped."""
    if len(rows) == 0:
        return rows, ground, src, np.zeros(0)
    ids, inv = np.unique(rows[:, 1], return_inverse=True)
    mean = np.bincount(inv, weights=p_rows) / np.bincount(inv)
    keep = (mean >= theta)[inv]
    return rows[keep], ground[keep], src[keep], ids[mean < theta]


def track_players(detections, camera, cfg, frames, fps, col, region, models=None, with_ground=False, with_index=False):
    """Tracker v1 (config cfg) with the learned cues of `models` (a dict with the optional keys "emb" (EmbeddingModel) and
    "rej" (RejectorModel)). detections (N, 6) [frame, x, y, w, h, score]; col (N, D) the kit-colour vectors, row-aligned
    (None only with cfg.app_weight == 0 and no models); region (x0, x1, y0, y1) in the camera's ground frame, metres.
    Returns MOT rows (K, 7) [frame, id, x, y, w, h, score] (and with_ground (K, 6) [frame, id, px, py, vx, vy]; with_index also the index
    of each row's detection, (K,); with_index needs with_ground)."""
    models = models or {}
    detections = np.asarray(detections, dtype=float).reshape(-1, 6)
    app = None
    if cfg.app_weight > 0:
        if col is None:
            raise ValueError("app_weight > 0 needs the kit-colour vectors")
        app = models["emb"].vectors(col) if models.get("emb") is not None else col
    use_region = region if (cfg.region_drop_m >= 0 or cfg.region_birth_m >= 0) else None
    rows, ground, src = track_sequence_pitch(detections, camera, cfg, frames=frames, fps=fps, with_ground=True, with_index=True,
                                             emb=app, region=use_region)
    if _stream.on():
        app = None                                    # HS_STREAM: the appearance table is not needed by the rejector
    rej = models.get("rej")
    if rej is not None and len(rows):
        if col is None or region is None:
            raise ValueError("the rejector needs the kit-colour vectors and the pitch region")
        p = rej.row_probabilities(detections, camera, col, region)
        rows, ground, src, _ = prune_tracks(rows, ground, src, p[src], rej.theta * rej.ref)
    if with_index:
        return rows, ground, src
    return (rows, ground) if with_ground else rows


# ----------------------------------------------------------------------------------------------- files
def save_models(path, emb=None, rej=None):
    """One npz with the models (arrays only: no pickle)."""
    d = {}
    for name, m in (("emb", emb), ("rej", rej)):
        if m is None:
            continue
        for k, v in m.std.state().items():
            d[f"{name}.std.{k}"] = v
        for k, v in m.net.state().items():
            d[f"{name}.net.{k}"] = v
    if emb is not None:
        d["emb.mix"] = np.asarray(emb.mix)
    if rej is not None:
        d["rej.ncol"] = np.asarray(rej.ncol)
        d["rej.theta"] = np.asarray(rej.theta)
        d["rej.ref"] = np.asarray(rej.ref)
    np.savez(path, **d)


def load_models(path):
    z = np.load(path)
    out = {}
    for name in ("emb", "rej"):
        keys = [k for k in z.files if k.startswith(f"{name}.")]
        if not keys:
            continue
        std = ID.Standardiser.from_state({k.split(".")[-1]: z[k] for k in keys if k.startswith(f"{name}.std.")})
        net = ID.Net.from_state({k.split(".", 2)[2]: z[k] for k in keys if k.startswith(f"{name}.net.")})
        if name == "emb":
            out[name] = EmbeddingModel(std, net, float(z["emb.mix"]))
        else:
            out[name] = RejectorModel(std, net, int(z["rej.ncol"]), float(z["rej.theta"]),
                                      float(z["rej.ref"]) if "rej.ref" in z.files else 1.0)
    return out


# ------------------------------------------------------------------------------- without ground truth
def pseudo_player_labels(rows, ground, src, n_det, fps, region, span_s=6.0, inside_min=0.9, path_min=4.0, short_s=2.0):
    """Labels of a clip's detection rows from the tracks of an earlier tracker run, no ground truth: 1 = a row of a track
    that lasts span_s seconds, stays on the pitch (inside_min of its rows within 1 m of the region) and moves (path_min
    metres); 0 = a row of a track shorter than short_s, mostly off the pitch, or long and still (path under a quarter of
    path_min), or a row no track used; -1 = a row of any other track (not used for fitting).
    rows (K, 7), ground (K, 6), src (K,) as track_sequence_pitch(with_index=True) returns them; n_det the number of detection
    rows given to it; fps the pictures per second of the frame numbers."""
    lab = np.zeros(n_det, dtype=np.float32)
    if len(rows) == 0:
        return lab
    x0, x1, y0, y1 = region
    ids, inv = np.unique(rows[:, 1], return_inverse=True)
    o = np.lexsort((rows[:, 0], inv))
    fr, g, iv = rows[o, 0], ground[o, 2:4], inv[o]
    first = np.full(len(ids), np.inf)
    last = np.full(len(ids), -np.inf)
    np.minimum.at(first, iv, fr)
    np.maximum.at(last, iv, fr)
    same = np.r_[False, iv[1:] == iv[:-1]]
    step = np.where(same, np.r_[0.0, np.hypot(*np.diff(g, axis=0).T)], 0.0)
    path = np.bincount(iv, weights=step, minlength=len(ids))
    on = (g[:, 0] > x0 - 1) & (g[:, 0] < x1 + 1) & (g[:, 1] > y0 - 1) & (g[:, 1] < y1 + 1)
    inside = np.bincount(iv, weights=on.astype(float), minlength=len(ids)) / np.bincount(iv, minlength=len(ids))
    span = (last - first) / fps
    good = (span >= span_s) & (inside >= inside_min) & (path >= path_min)
    bad = (span < short_s) | (inside < 0.5) | ((span >= span_s) & (path < 0.25 * path_min))
    lab[src] = np.where(good, 1.0, np.where(bad, 0.0, -1.0)).astype(np.float32)[inv]
    return lab


def fit_self_supervised(clips, cfg, mix=0.4, theta=0.7, dim=8, tau=0.2, steps=1200, ncol=150, seed=0):
    """Both learned parts fitted without any identity or box label, on the clips themselves (the unseen pitches: halisaha has
    no labels). clips: list of dicts with rows (N, 6) [frame, x, y, w, h, score], camera, frames, fps, col (N, D), region.
    Kit classes (embedding labels) = the clip's own cosine k-means clusters (k = 3) of the confident detections; rejector labels =
    pseudo_player_labels of a run of tracker v1 with cfg. Returns {"emb": EmbeddingModel, "rej": RejectorModel}."""
    emb_clips, feats, labels = [], [], []
    for c in clips:
        rows, col = np.asarray(c["rows"], dtype=float), np.asarray(c["col"], dtype=np.float32)
        xy = to_ground(c["camera"], foot_points(rows[:, 1:5]))
        coef = ID.fit_height_law(rows[:, 1:5], rows[:, 5])
        lean = _stream.on()                           # HS_STREAM (R168b): the same numbers without the float64 copies of the window's table
        if lean:
            cent, share = _stream.kit_centres(col, xy, rows[:, 5], c["region"])
            f = _stream.reject_features(rows, xy, c["region"], coef, col=col, centres=cent, share=share)
        else:
            cent, share = ID.kit_centres(col.astype(np.float64), xy, rows[:, 5], c["region"])
            f = ID.reject_features(rows, xy, c["region"], coef, col=col, centres=cent, share=share)
        use_region = c["region"] if (cfg.region_drop_m >= 0 or cfg.region_birth_m >= 0) else None
        trk, grd, src = track_sequence_pitch(rows, c["camera"], cfg, frames=c["frames"], fps=c["fps"], with_ground=True,
                                             with_index=True, emb=col if cfg.app_weight > 0 else None, region=use_region)
        y = pseudo_player_labels(trk, grd, src, len(rows), c["fps"], c["region"])
        ok = np.linalg.norm(col, axis=1) > 0.5
        lab = np.where(ok, _stream.argmax_product(col, cent) if lean else (col.astype(np.float64) @ cent.T).argmax(1), -1)
        pic = np.unique(rows[:, 0], return_inverse=True)[1]
        sel = (lab >= 0) & (rows[:, 5] >= 0.2)
        emb_clips.append({"col": col[sel], "lab": lab[sel], "pic": pic[sel]})
        feats.append(f[:, :ncol][rows[:, 5] >= 0.2])
        labels.append(y[rows[:, 5] >= 0.2])
    std = ID.Standardiser(np.concatenate([e["col"] for e in emb_clips]))
    tc = [{"X": std(e["col"]), "lab": e["lab"], "pic": e["pic"]} for e in emb_clips if len(e["pic"]) > 100]
    net = ID.fit_embedding(tc, dim=dim, tau=tau, steps=steps, radius=0.0, seed=seed)
    X, y = np.concatenate(feats), np.concatenate(labels)
    keep = y >= 0
    rstd = ID.Standardiser(X[keep])
    rnet = ID.fit_logistic(rstd(X[keep]), y[keep], steps=400, wd=1e-3, lr=0.05, seed=seed)
    good = y == 1
    ref = float(np.median(ID.predict_logistic(rnet, rstd(X[good])))) if good.any() else 1.0
    return {"emb": EmbeddingModel(std, net, mix), "rej": RejectorModel(rstd, rnet, ncol, theta, ref)}
