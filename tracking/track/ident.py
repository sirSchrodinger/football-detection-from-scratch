"""Identity cues learned from data, for tracker v1 (NumPy only, hand-written gradients).

Three small parts, all fitted on cached per-detection features and applied to matches the fit never saw:

- `fit_embedding` / `embed`: a metric on box appearance (kit-colour vector, colour layout, the student's embedding, crop
  geometry). A linear or one-hidden-layer map to a unit vector, trained with a supervised contrastive loss inside short
  windows of pictures (positives: the same identity at another picture of the window, negatives: every other identity of
  the window, so the hard negatives are the players that are on the pitch together). The labels are any integer
  identities per detection: ground truth on the training matches (supervised) or the ids of confident tracklets
  (`tracklet_labels`, self-supervised: no identity label anywhere). The cosine of two embeddings replaces the kit-colour
  cosine in the tracker's appearance term. It must generalise to new players within a match; nothing here re-identifies
  a player across matches, and nothing reads a face.
- `fit_logistic` / `predict_logistic`: a logistic model with Adam, used as the false-box rejector (is this detection a
  player?) on `reject_features`.
- `tracklet_labels`: pseudo identities from a tracker's own confident tracklets (the self-supervised labels).

Deterministic for a given seed. No SciPy, no PyTorch.
"""
import numpy as np


# ----------------------------------------------------------------------------------------------- features
def fit_height_law(boxes, scores, min_score=0.5, deg=2, iters=3):
    """Coefficients of log(box height) as a polynomial of the box's bottom edge (image y), fitted on the confident
    boxes with a few rounds of trimming (3 sigma): the row-height law of a fixed camera, label free."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    ok = np.asarray(scores) >= min_score
    if ok.sum() < deg + 2:
        ok = np.ones(len(boxes), bool)
    yb, lh = boxes[ok, 1] + boxes[ok, 3], np.log(np.maximum(boxes[ok, 3], 1.0))
    if len(yb) < deg + 2:
        return np.zeros(deg + 1)
    sel = np.ones(len(yb), bool)
    c = np.zeros(deg + 1)
    for _ in range(iters):
        c = np.polyfit(yb[sel], lh[sel], deg)
        r = lh - np.polyval(c, yb)
        s = 1.4826 * np.median(np.abs(r[sel] - np.median(r[sel]))) + 1e-6
        sel = np.abs(r) < 3.0 * s
        if sel.sum() < deg + 2:
            break
    return c


def height_ratio(boxes, coef):
    """log(h) minus the law's log(h) at the box's bottom edge: 0 for a box of the law's height."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.log(np.maximum(b[:, 3], 1.0)) - np.polyval(coef, b[:, 1] + b[:, 3])


def geometry(boxes, coef):
    """(N, 3) crop geometry: log h / 4, log(w / h), the height ratio to the row-height law."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    h = np.maximum(b[:, 3], 1.0)
    return np.c_[np.log(h) / 4.0, np.log(np.maximum(b[:, 2], 1.0) / h), height_ratio(b, coef)].astype(np.float32)


class Standardiser:
    """Per-column mean / std of the fit rows (std floored), applied as (x - mean) / std."""

    def __init__(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.mean = x.mean(0).astype(np.float32)
        self.std = np.maximum(x.std(0), 1e-3).astype(np.float32)

    def __call__(self, x):
        return ((np.asarray(x, dtype=np.float32) - self.mean) / self.std).astype(np.float32)

    def state(self):
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_state(cls, s):
        o = cls.__new__(cls)
        o.mean, o.std = np.asarray(s["mean"], np.float32), np.asarray(s["std"], np.float32)
        return o


# ------------------------------------------------------------------------------------------ small network
class Net:
    """x -> (Linear -> ReLU)* -> Linear, with the backward pass written out. sizes = [in, hidden..., out]."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [(rng.normal(size=(a, b)) * np.sqrt(1.0 / a)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
        # hidden biases start positive (no row begins with every ReLU dead); the output bias is small and random, so that
        # h is never exactly 0 where it is normalised to a unit vector
        self.b = [np.full(b, 0.1, np.float32) for b in sizes[1:-1]] + [(0.05 * rng.normal(size=sizes[-1])).astype(np.float32)]

    def params(self):
        return self.W + self.b

    def forward(self, x, cache=False):
        acts, h = [x], x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
            acts.append(h)
        return (h, acts) if cache else h

    def backward(self, acts, dout):
        n = len(self.W)
        gW, gb = [None] * n, [None] * n
        d = dout
        for i in reversed(range(n)):
            gW[i], gb[i] = acts[i].T @ d, d.sum(0)
            if i > 0:
                d = (d @ self.W[i].T) * (acts[i] > 0)
        return gW + gb

    def state(self):
        return {f"W{i}": w for i, w in enumerate(self.W)} | {f"b{i}": b for i, b in enumerate(self.b)}

    @classmethod
    def from_state(cls, s):
        n = len([k for k in s if k.startswith("W")])
        o = cls.__new__(cls)
        o.W = [np.asarray(s[f"W{i}"], np.float32) for i in range(n)]
        o.b = [np.asarray(s[f"b{i}"], np.float32) for i in range(n)]
        return o


class Adam:
    def __init__(self, params, lr=2e-3, wd=0.0, b1=0.9, b2=0.999):
        self.p, self.lr, self.wd, self.b1, self.b2, self.t = params, lr, wd, b1, b2, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            if self.wd and p.ndim == 2:
                g = g + self.wd * p
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= (self.lr * (m / c1) / (np.sqrt(v / c2) + 1e-8)).astype(p.dtype)


# ---------------------------------------------------------------------------------------- the embedding
def _unit(h):
    n = np.sqrt((h * h).sum(1, keepdims=True)) + 1e-8
    return h / n, n


def supcon(z, lab, tau, valid=None):
    """Supervised contrastive loss of unit vectors z (n, d) with integer labels lab (n,) inside one window:
    returns (mean loss over the anchors that have a positive, dL/dz). Anchors without a positive only serve as
    negatives. valid (n, n) bool: only these pairs take part (as positives or as negatives): the study uses it to keep
    the pairs that are close on the pitch, so that position cannot tell a positive from a negative."""
    n = len(z)
    s = (z @ z.T) / tau
    off = np.eye(n, dtype=bool) if valid is None else (np.eye(n, dtype=bool) | ~valid)
    s = np.where(off, -1e9, s)
    s -= s.max(1, keepdims=True)
    e = np.exp(s)
    q = e / np.maximum(e.sum(1, keepdims=True), 1e-30)
    pos = (lab[:, None] == lab[None, :]) & ~off
    npos = pos.sum(1)
    anchors = npos > 0
    if not anchors.any():
        return 0.0, np.zeros_like(z)
    logq = np.log(np.maximum(q, 1e-30))
    loss = -(np.where(pos, logq, 0.0).sum(1)[anchors] / npos[anchors]).mean()
    g = np.zeros((n, n), dtype=np.float32)
    g[anchors] = (q[anchors] - pos[anchors] / npos[anchors, None]) / tau
    g /= anchors.sum()
    return float(loss), (g + g.T) @ z


def pair_sampler(clips, window, rng):
    """Draw a window: rows of one clip within `window` consecutive pictures that carry an identity (lab >= 0).
    clips: list of dicts with sorted "pic" (picture index per row), "lab" and "X"; returns (clip index, row indices)."""
    sizes = np.array([len(c["pic"]) for c in clips], dtype=float)
    for _ in range(50):
        ci = int(rng.choice(len(clips), p=sizes / sizes.sum()))
        c = clips[ci]
        p0 = int(rng.integers(c["pic"][0], c["pic"][-1] - window + 2))
        a, b = np.searchsorted(c["pic"], [p0, p0 + window])
        idx = a + np.flatnonzero(c["lab"][a:b] >= 0)
        if len(idx) >= 12:
            return ci, idx
    return ci, idx


def embedding_grads(net, x, lab, tau, valid=None):
    """Loss and parameter gradients of one window: forward, unit normalisation, supcon, backward."""
    h, acts = net.forward(x, cache=True)
    z, nrm = _unit(h)
    loss, dz = supcon(z, lab, tau, valid)
    dh = (dz - z * (dz * z).sum(1, keepdims=True)) / nrm                  # through the normalisation
    return loss, net.backward(acts, dh.astype(np.float32))


def fit_embedding(clips, dim=32, hidden=0, tau=0.1, steps=1500, window=12, windows_per_step=6, lr=2e-3, wd=1e-4,
                  radius=0.0, seed=0, log=None):
    """Train the embedding network on clips = [{"X" (n, F) standardised features, "lab" (n,) integer identity or -1,
    "pic" (n,) sorted picture index, "xy" (n, 2) pitch position in m (needed with radius > 0)}]. hidden = 0: one linear
    map; hidden > 0: one ReLU layer of that width. radius > 0: only pairs of rows closer than radius metres count.
    Returns the Net (output not normalised: use embed())."""
    rng = np.random.default_rng(seed)
    f = clips[0]["X"].shape[1]
    net = Net([f, hidden, dim] if hidden else [f, dim], seed=seed)
    opt = Adam(net.params(), lr=lr, wd=wd)
    run = 0.0
    for step in range(steps):
        grads = [np.zeros_like(p) for p in net.params()]
        tot = 0.0
        for _ in range(windows_per_step):
            ci, idx = pair_sampler(clips, window, rng)
            c = clips[ci]
            valid = None
            if radius > 0:
                p = c["xy"][idx]
                valid = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1]) < radius
            loss, g = embedding_grads(net, c["X"][idx], c["lab"][idx], tau, valid)
            for gacc, gi in zip(grads, g):
                gacc += gi / windows_per_step
            tot += loss / windows_per_step
        opt.step(grads)
        run = tot if step == 0 else 0.98 * run + 0.02 * tot
        if log and (step % 250 == 0 or step == steps - 1):
            log(f"step {step}: loss {run:.4f}")
    return net


def embed(net, x):
    """Unit embeddings (n, dim) of standardised features x."""
    out = np.empty((len(x), net.b[-1].shape[0]), dtype=np.float32)
    for a in range(0, len(x), 65536):
        out[a:a + 65536] = _unit(net.forward(np.asarray(x[a:a + 65536], np.float32)))[0]
    return out


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie) from two score samples (rank statistic)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    # average ranks over ties
    new = np.r_[True, sv[1:] != sv[:-1]]
    grp = np.cumsum(new) - 1
    first = np.flatnonzero(new)
    last = np.r_[first[1:], len(sv)]
    avg = (first + last + 1) / 2.0
    ranks[order] = avg[grp]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


# ----------------------------------------------------------------------------------- logistic model
def fit_logistic(x, y, w=None, steps=800, lr=0.05, wd=1e-3, hidden=0, seed=0):
    """Logistic regression (hidden = 0) or a one-hidden-layer network with Adam, full batch, on standardised x (n, F)
    and y in {0, 1}; w: optional sample weights. Returns the Net (logit output)."""
    sizes = [x.shape[1], hidden, 1] if hidden else [x.shape[1], 1]
    net = Net(sizes, seed=seed)
    opt = Adam(net.params(), lr=lr, wd=wd)
    y = np.asarray(y, np.float32)[:, None]
    w = np.ones_like(y) if w is None else np.asarray(w, np.float32)[:, None]
    w = w / w.mean()
    for _ in range(steps):
        out, acts = net.forward(x, cache=True)
        p = 1.0 / (1.0 + np.exp(-np.clip(out, -30, 30)))
        opt.step(net.backward(acts, (p - y) * w / len(x)))
    return net


def predict_logistic(net, x):
    out = net.forward(np.asarray(x, np.float32))[:, 0]
    return 1.0 / (1.0 + np.exp(-np.clip(out, -30, 30)))


# --------------------------------------------------------------------------------------------- tracklets
def tracklet_labels(rows, ground, crowd_m=2.5, min_len=4, max_gap=3):
    """Self-supervised identity labels from a tracker's output, no ground truth: the confident tracklets.
    rows (K, 7) [frame, id, ...] and ground (K, 6) [frame, id, px, py, vx, vy] as the tracker returns them (same row
    order). A track is cut where another track is within crowd_m metres in the same picture (a swap can happen there)
    and where it jumps more than max_gap pictures; every remaining stretch of at least min_len rows is one pseudo
    identity. Returns (K,) integer labels, -1 for the rows in a crowd or in a short stretch."""
    k = len(rows)
    lab = np.full(k, -1, dtype=np.int64)
    if k == 0:
        return lab
    fr, tid, pos = rows[:, 0], rows[:, 1].astype(np.int64), ground[:, 2:4]
    uf = np.unique(fr)
    step = float(np.min(np.diff(uf))) if len(uf) > 1 else 1.0
    near = np.zeros(k, bool)
    order = np.argsort(fr, kind="stable")
    cuts = np.r_[0, np.flatnonzero(np.diff(fr[order]) != 0) + 1, k]
    for a, b in zip(cuts[:-1], cuts[1:]):
        idx = order[a:b]
        if len(idx) > 1:
            d = np.hypot(pos[idx, None, 0] - pos[None, idx, 0], pos[idx, None, 1] - pos[None, idx, 1])
            np.fill_diagonal(d, np.inf)
            near[idx] = d.min(1) < crowd_m
    nxt = 0
    for t in np.unique(tid):
        idx = np.flatnonzero(tid == t)
        idx = idx[np.argsort(fr[idx], kind="stable")]
        ok = ~near[idx]
        cut = np.flatnonzero((np.diff(fr[idx]) > max_gap * step) | ~ok[1:] | ~ok[:-1]) + 1
        for seg in np.split(np.arange(len(idx)), cut):
            seg = seg[ok[seg]]
            if len(seg) >= min_len:
                lab[idx[seg]] = nxt
                nxt += 1
    return lab


# --------------------------------------------------------------------------------------- false boxes
def _box_iou_pair(a, b):
    """IoU of the boxes a (n, 4) with the boxes b (m, 4), both [x, y, w, h]: (n, m)."""
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.maximum(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0)
    ih = np.maximum(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0)
    inter = iw * ih
    return inter / np.maximum(a[:, 2:3] * a[:, 3:4] + (b[:, 2] * b[:, 3])[None] - inter, 1e-9)


def kit_centres(col, xy, score, region, k=3, min_score=0.5, margin_m=2.0):
    """Kit clusters of a clip without labels: cosine k-means on the colour vectors of the confident detections on the pitch.
    Returns (centres (k, D), share (k,) of those detections in each cluster)."""
    from tracking.track.colour import team_labels
    x0, x1, y0, y1 = region
    on = ((xy[:, 0] > x0 - margin_m) & (xy[:, 0] < x1 + margin_m) & (xy[:, 1] > y0 - margin_m) & (xy[:, 1] < y1 + margin_m)
          & (score >= min_score) & (np.linalg.norm(col, axis=1) > 0.5))
    if on.sum() < 3 * k:
        return np.zeros((k, col.shape[1])), np.zeros(k)
    lab, cent = team_labels(col[on], k=k)
    share = np.bincount(lab[lab >= 0], minlength=k) / max(int((lab >= 0).sum()), 1)
    return cent, share


def reject_features(rows, xy, region, coef, col=None, emb=None, lay=None, centres=None, share=None, crowd_m=2.0):
    """Per-detection features of the false-box rejector, all label free. rows (N, 6) [frame, x, y, w, h, score]; xy (N, 2)
    the foot point on the pitch (m); region (x0, x1, y0, y1); coef the clip's row-height law (fit_height_law); col / emb /
    lay the appearance vectors (optional); centres / share the clip's kit clusters (kit_centres). Returns (N, F) float32:
    score, log score; crop geometry (3); signed distance outside the pitch (overall, x, y; m / 5, clipped); neighbours
    within crowd_m (count), the largest IoU with another box of the picture and the score relative to that box;
    the two best kit-cluster cosines and the share of the best one; then col, lay, emb as they are."""
    n = len(rows)
    sc = rows[:, 5].astype(np.float64)
    x0, x1, y0, y1 = region
    xy = np.where(np.isfinite(xy), xy, 1.0e3)          # a foot point the camera cannot place (above the horizon): far outside
    ox = np.maximum(np.maximum(x0 - xy[:, 0], xy[:, 0] - x1), -5.0)
    oy = np.maximum(np.maximum(y0 - xy[:, 1], xy[:, 1] - y1), -5.0)
    inside = np.maximum(ox, oy)
    out_all = np.where(inside > 0, np.hypot(np.maximum(ox, 0), np.maximum(oy, 0)), inside)     # signed: < 0 inside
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
        iou = _box_iou_pair(rows[a:b, 1:5], rows[a:b, 1:5])
        np.fill_diagonal(iou, 0.0)
        j = iou.argmax(1)
        best_iou[a:b] = iou[np.arange(b - a), j]
        rel[a:b] = np.where(best_iou[a:b] > 0.3, sc[a:b] / np.maximum(sc[a:b][j], 1e-6), 1.0)
    f = [sc, np.log(np.maximum(sc, 1e-3)), geometry(rows[:, 1:5], coef), np.clip(out_all, -5, 10)[:, None] / 5.0,
         np.clip(ox, -5, 10)[:, None] / 5.0, np.clip(oy, -5, 10)[:, None] / 5.0, np.minimum(near, 6)[:, None] / 3.0,
         best_iou[:, None], np.minimum(rel, 3.0)[:, None]]
    if col is not None and centres is not None and len(centres):
        sim = np.sort(np.asarray(col, dtype=np.float64) @ centres.T, axis=1)[:, ::-1]
        best = (np.asarray(col, dtype=np.float64) @ centres.T).argmax(1)
        f += [sim[:, :1], sim[:, 1:2] if sim.shape[1] > 1 else np.zeros((n, 1)), (share[best] if share is not None else np.zeros(n))[:, None]]
    for v in (col, lay, emb):
        if v is not None:
            f.append(np.asarray(v, dtype=np.float32))
    return np.concatenate([np.asarray(x, dtype=np.float32).reshape(n, -1) for x in f], axis=1)
