"""Train method 3 (course/proposals) on the proposals of course/tools/m3_proposals.py, NumPy or CuPy.

    python -m course.tools.train_m3 --data <export> --props <props dir> --out <run dir> --seed 485 \
        [--steps 6000 --batch 256] [--box smoothl1|l1|giou|diou|none] [--bgdiff] [--hard-pool 0] [--hard-from RUN] \
        [--xp cupy] [--engine ref|fast]

Data: the train part of data_tools/export_m3_data.py (method 4's training frames and boxes) and its frames'
proposals and labels. Nothing of the val frames is read.

Batches (design m3 §5). Each step takes --frames frames, each from a venue drawn uniformly (frames of one match
are near-duplicates), and from each frame batch / frames proposals; a quarter of the batch are players (Fast
R-CNN's 25 %, i.e. 1 : 3), shared by the drawn frames that have players:
  players     a labelled player of the frame that has positive proposals, drawn uniformly, then one of its
              positive proposals; at most POS_CAP draws per player and step (near players have many);
  background  uniform over the frame's background proposals (blob proposals and windows alike); with
              --hard-pool K, half of them are the K x as many random ones the current model (eval mode)
              scores highest (online hard-negative mining); with --hard-from RUN, half of them come from the
              earlier model's false positives (design §5, plan 1): that model scores HARD_CAND random
              background proposals of every training frame once, before training, and keeps the HARD_KEEP
              highest after NMS at HARD_NMS (OHEM's 0.7), so one region does not fill the set.
              --neg-iou 0.5 drops the grey zone (backgrounds are all proposals below IoU 0.5 with every
              player, still never near an occ-2 player or an ignore region) and --near-neg q draws a share q
              of the backgrounds from IoU [0.1, neg-iou): Fast R-CNN's background rule (design §4 ablation).
Each drawn proposal is jittered (scale e^U(-SJ, SJ), shift U(-TJ, TJ) of its height and width) and labelled again
against the ground truth: a jittered proposal that lands in the grey zone or on a non-target is dropped, so
player proposals are drawn twice over and at most the quota (POS_CAP per player) of those still positive kept.
Then cropped (crops.py, photometric jitter) and flipped with probability 1/2; a flipped player's box is mirrored
about the proposal's centre, so its target t_x changes sign.

Loss: course/proposals/loss.m3_loss; the R-CNN targets are normalised by the mean and std of the targets of all
positive proposals of the training frames (config.json, used again by eval_m3). Optimiser: AdamW (weight decay
1e-4, none on biases and BatchNorm), linear warm-up, cosine decay to 2 % of the base rate, global gradient-norm
clipping at CLIP. A fixed number of steps: the model of the last step is the result, no checkpoint is picked
on validation frames. --engine fast runs the convolutions, batch norms, ReLUs and pools on course/engine's
kernels (float32) with its flat AdamW; the reference path is the default.

Writes to --out: config.json, log.jsonl, last.npz, summary.json (and --progress for the GPU queue).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from course import backend as B
from course.proposals.crops import Levels, make_crops
from course.proposals.labels import IGNORED, NEG_IOU, assign, rcnn_targets
from course.proposals.loss import BOX_LOSSES, m3_loss, target_stats
from course.proposals.model import M3Net
from course.optim import AdamW, CosineSchedule, clip_grad_norm

CLIP = 10.0
POS_CAP = 4
HARD_CAND, HARD_KEEP, HARD_NMS = 20000, 300, 0.7
NEAR_IOU = 0.1           # Fast R-CNN's backgrounds come from IoU [0.1, 0.5) only
SJ, TJ = 0.05, 0.05
POS_SHARE = 0.25


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


class Frames:
    """The training frames with their proposals, labels and mip levels on the current backend."""

    def __init__(self, data, props, bgdiff=False, items=None, max_frames=0, neg_iou=NEG_IOU):
        data, props = Path(data), Path(props)
        if items is None:
            idx = json.loads((data / "index.json").read_text())
            items = [it for it in idx["items"] if it["part"] == "train"]
        if max_frames:
            items = items[:max_frames]
        self.items, self.lv, self.ex, self.P, self.label, self.match = items, [], [], [], [], []
        self.pos_by_gt, self.neg, self.near, self.hard = [], [], [], None
        self.neg_iou = neg_iou
        for it in items:
            self.lv.append(Levels(np.load(data / it["file"])))
            if bgdiff:
                z = np.load(props / "bg" / f"{it['id']}.npz")
                self.ex.append(Levels(z["diff"].astype(np.float32), unit=float(z["factor"])))
            z = np.load(props / "frames" / f"{it['id']}.npz")
            P = z["boxes"].astype(np.float64)
            lab, match, best = z["label"], z["match"], z["iou"]
            if neg_iou != NEG_IOU:          # another background threshold: label the proposals again
                lab, match, best = assign(P, it["boxes"], it["occ"], it["ignore"], neg_iou=neg_iou)
            self.P.append(P)
            self.label.append(lab)
            self.match.append(match)
            pos = np.nonzero(lab == 1)[0]
            groups = {}
            for i in pos:
                groups.setdefault(int(match[i]), []).append(int(i))
            self.pos_by_gt.append({g: np.asarray(v) for g, v in groups.items()})
            self.neg.append(np.nonzero(lab == 0)[0])
            self.near.append(np.nonzero((lab == 0) & (best >= NEAR_IOU))[0])
        venues = {}
        for k, it in enumerate(items):
            venues.setdefault(it.get("venue") or it["id"].split("_")[0], []).append(k)
        self.venues = list(venues.values())

    def gt(self, k):
        it = self.items[k]
        return (np.asarray(it["boxes"], np.float64).reshape(-1, 4), np.asarray(it["occ"]),
                np.asarray(it["ignore"], bool))

    def all_targets(self):
        t = [rcnn_targets(self.P[k][self.label[k] == 1], self.gt(k)[0][self.match[k][self.label[k] == 1]])
             for k in range(len(self.items))]
        return np.concatenate([v for v in t if len(v)])


def mine(fr, run, rng, bgdiff, batch=512):
    """fr.hard: per frame the indices of the HARD_KEEP background proposals that the model of an earlier run
    scores highest among HARD_CAND random ones, after NMS at HARD_NMS. Returns a summary."""
    from course.eval.boxes import nms
    from course.nn.functional import sigmoid
    from course.proposals.model import build
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    m = build(cfg["model"])
    m.load(run / "last.npz")
    m.to_backend()
    m.eval()
    fr.hard, top = [], []
    for k in range(len(fr.items)):
        neg = fr.neg[k]
        cand = neg if len(neg) <= HARD_CAND else np.sort(rng.choice(neg, HARD_CAND, replace=False))
        ps = []
        for s in range(0, len(cand), batch):
            o = m.forward(make_crops(fr.lv[k], fr.P[k][cand[s:s + batch]], fr.ex[k] if bgdiff else None))
            ps.append(B.to_numpy(sigmoid(o[:, 1] - o[:, 0])).astype(np.float64))
        p = np.concatenate(ps) if ps else np.zeros(0)
        keep = nms(fr.P[k][cand], p, HARD_NMS, HARD_KEEP) if len(p) else np.zeros(0, int)
        fr.hard.append(cand[keep])
        top.append(float(p[keep].min()) if len(keep) else 0.0)
        if B.name() == "cupy":  # the scoring's buffers back to the card (11 Oct: 12 GB stayed cached otherwise)
            B.xp.get_default_memory_pool().free_all_blocks()
    return {"from": str(run), "candidates": HARD_CAND, "kept": HARD_KEEP, "nms": HARD_NMS,
            "lowest_kept_score_median": float(np.median(top))}


def mirror(P, G):
    """G mirrored about the vertical centre line of P: the box of a player in the horizontally flipped crop."""
    cx = (P[:, 0] + P[:, 2]) / 2
    return np.stack([2 * cx - G[:, 2], G[:, 1], 2 * cx - G[:, 0], G[:, 3]], 1)


def jitter(P, rng):
    n = len(P)
    w, h = P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]
    s = np.exp(rng.uniform(-SJ, SJ, n))
    cx = (P[:, 0] + P[:, 2]) / 2 + rng.uniform(-TJ, TJ, n) * w
    cy = (P[:, 1] + P[:, 3]) / 2 + rng.uniform(-TJ, TJ, n) * h
    return np.stack([cx - s * w / 2, cy - s * h / 2, cx + s * w / 2, cy + s * h / 2], 1)


def draw_frame(fr, k, n_pos, n_neg, rng, hard=None, cap=POS_CAP, near=0.0):
    """Indices of the proposals of frame k drawn for one step (players, backgrounds): n_pos player draws, at most
    `cap` per player; n_neg backgrounds plus the player draws the frame could not supply."""
    groups = fr.pos_by_gt[k]
    pos = []
    if groups and n_pos:
        keys = list(groups)
        used = {g: 0 for g in keys}
        for _ in range(4 * n_pos):
            if len(pos) >= n_pos:
                break
            g = keys[int(rng.integers(len(keys)))]
            if used[g] >= cap:
                continue
            used[g] += 1
            pos.append(int(groups[g][int(rng.integers(len(groups[g])))]))
    neg_all = fr.neg[k]
    if not len(neg_all):
        return np.asarray(pos, int), np.zeros(0, int)
    mined = fr.hard[k] if fr.hard is not None else None
    if near and len(fr.near[k]):
        n_near = int(round(near * n_neg))
        neg = np.r_[fr.near[k][rng.integers(len(fr.near[k]), size=n_near)],
                    neg_all[rng.integers(len(neg_all), size=n_neg - n_near)]]
    elif mined is not None and len(mined):
        n_hard = n_neg // 2
        neg = np.r_[mined[rng.integers(len(mined), size=n_hard)],
                    neg_all[rng.integers(len(neg_all), size=n_neg - n_hard)]]
    elif hard is not None:
        n_hard = n_neg // 2
        cand = neg_all[rng.integers(len(neg_all), size=hard[1] * max(n_hard, 1))]
        p = hard[0](k, cand)
        neg = np.r_[cand[np.argsort(-p)[:n_hard]], neg_all[rng.integers(len(neg_all), size=n_neg - n_hard)]]
    else:
        neg = neg_all[rng.integers(len(neg_all), size=n_neg)]
    return np.asarray(pos, int), neg


def make_batch(fr, rng, batch, frames, bgdiff, hard=None, near=0.0):
    """(x, y, t, P, G) of one step; x on the backend, the rest NumPy. The players' quarter of the batch is shared by
    the drawn frames that have players (empty-pitch frames give backgrounds only). Player proposals are drawn
    twice over (the jitter moves some into the grey zone) and at most the frame's quota of them, POS_CAP per
    player, kept; places a frame cannot fill with players go to backgrounds."""
    xp = B.xp
    ks = [int(rng.choice(fr.venues[int(rng.integers(len(fr.venues)))])) for _ in range(frames)]
    per = batch // frames
    with_players = sum(1 for k in ks if fr.pos_by_gt[k])
    n_pos = min(per, int(round(batch * POS_SHARE / max(with_players, 1))))
    xs, ys, ts, Ps, Gs = [], [], [], [], []
    for k in ks:
        pos, neg = draw_frame(fr, k, 2 * n_pos, per, rng, hard, cap=2 * POS_CAP, near=near)
        g, occ, ign = fr.gt(k)
        if len(pos):
            Pp = jitter(fr.P[k][pos], rng)
            lab, match, _ = assign(Pp, g, occ, ign, neg_iou=fr.neg_iou)
            keep, seen = [], {}
            for i in np.nonzero(lab == 1)[0]:
                if len(keep) < n_pos and seen.get(int(match[i]), 0) < POS_CAP:
                    keep.append(i)
                    seen[int(match[i])] = seen.get(int(match[i]), 0) + 1
            Pp = Pp[keep]
        else:
            Pp = np.zeros((0, 4))
        Pn = jitter(fr.P[k][neg[:per - len(Pp)]], rng)
        P = np.concatenate([Pp, Pn])
        lab, match, _ = assign(P, g, occ, ign, neg_iou=fr.neg_iou)
        ok = lab != IGNORED
        P, lab, match = P[ok], lab[ok], match[ok]
        if not len(P):
            continue
        G = np.where((lab == 1)[:, None], g[np.maximum(match, 0)] if len(g) else P, P)
        flip = rng.random(len(P)) < 0.5
        G = np.where(flip[:, None], mirror(P, G), G)
        xs.append(make_crops(fr.lv[k], P, fr.ex[k] if bgdiff else None, flip, rng))
        ys.append(lab.astype(np.int64))
        Ps.append(P)
        Gs.append(G)
    P, G = np.concatenate(Ps), np.concatenate(Gs)
    y = np.concatenate(ys)
    t = np.where((y == 1)[:, None], rcnn_targets(P, G), 0.0)     # backgrounds have G = P: t = 0, never read
    return xp.concatenate(xs), y, t, P, G


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--props", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=485)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--frames", type=int, default=8, help="frames (one per drawn venue) per step")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--box", choices=BOX_LOSSES, default="smoothl1")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--bgdiff", action="store_true", help="method 1's background difference as a fourth channel")
    ap.add_argument("--hard-pool", type=int, default=0, help="K > 0: online hard-negative mining over K x candidates")
    ap.add_argument("--hard-from", default="", help="a run whose model mines hard negatives before training")
    ap.add_argument("--neg-iou", type=float, default=NEG_IOU, help="background below this IoU (0.5: no grey zone)")
    ap.add_argument("--near-neg", type=float, default=0.0, help="share of backgrounds drawn from IoU [0.1, neg-iou)")
    ap.add_argument("--xp", default=os.environ.get("HALISAHA_XP", "numpy"))
    ap.add_argument("--engine", choices=("ref", "fast"), default="ref")
    ap.add_argument("--max-frames", type=int, default=0, help="dry runs: the first n training frames")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--progress", default="")
    args = ap.parse_args(argv)

    B.use(args.xp)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t_load = time.time()
    fr = Frames(args.data, args.props, args.bgdiff, max_frames=args.max_frames, neg_iou=args.neg_iou)
    mean, std = target_stats(fr.all_targets())
    mined = mine(fr, args.hard_from, np.random.default_rng([args.seed, 1]), args.bgdiff) if args.hard_from else None
    model = M3Net(in_ch=4 if args.bgdiff else 3, seed=args.seed)
    model.to_backend()
    params = model.parameters()
    fast = args.engine == "fast"
    if fast:
        from course import engine
        from course.engine.optim import FlatAdamW
        engine.enable()
        engine.fuse(model)
        opt = FlatAdamW(params, lr=args.lr, weight_decay=args.wd, max_norm=CLIP, loss_scale=1.0, dynamic=False)
    else:
        opt = AdamW(params, lr=args.lr, weight_decay=args.wd)
    sched = CosineSchedule(opt, args.steps, args.lr, warmup=args.warmup, min_lr=0.02 * args.lr)
    n_pos_props = int(sum((l == 1).sum() for l in fr.label))
    n_neg_props = int(sum((l == 0).sum() for l in fr.label))
    cfg = {"model": model.config, "params": model.num_params(), "classifier_params": model.classifier_params(),
           "target_mean": mean.tolist(), "target_std": std.tolist(), "box": args.box, "bgdiff": args.bgdiff,
           "args": vars(args), "train_frames": len(fr.items), "venues": len(fr.venues),
           "proposals": {"player": n_pos_props, "background": n_neg_props,
                         "ignored": int(sum((l == IGNORED).sum() for l in fr.label))},
           "hard_negatives": mined, "seconds_load": round(time.time() - t_load, 1)}
    write_json(out / "config.json", cfg)
    print(json.dumps({k: cfg[k] for k in ("params", "classifier_params", "train_frames", "venues", "proposals")}),
          flush=True)

    hard = None
    if args.hard_pool:
        from course.nn.functional import sigmoid

        def score(k, idx):
            model.eval()
            o = model.forward(make_crops(fr.lv[k], fr.P[k][idx], fr.ex[k] if args.bgdiff else None))
            model.train()
            return B.to_numpy(sigmoid(o[:, 1] - o[:, 0]))
        hard = (score, args.hard_pool)

    log = open(out / "log.jsonl", "a")
    acc, t0 = {}, time.time()
    xp = B.xp
    for step in range(args.steps):
        lr = sched.apply(step)
        x, y, t, P, G = make_batch(fr, rng, args.batch, args.frames, args.bgdiff, hard, args.near_neg)
        outp = model.forward(x)
        loss, parts, dout = m3_loss(outp, xp.asarray(y), xp.asarray(t), xp.asarray(P), xp.asarray(G), args.box,
                                    mean, std, lam=args.lam)
        loss = float(loss)
        if not math.isfinite(loss):
            raise SystemExit(f"step {step}: loss {loss}")
        if fast:
            opt.zero_grad()
            model.backward(dout)
            gnorm = opt.step()
        else:
            model.zero_grad()
            model.backward(dout)
            gnorm = clip_grad_norm(params, CLIP)
            opt.step()
        z = B.to_numpy(outp[:, 1] - outp[:, 0])
        acc_k = {"loss": loss, "cls": parts["cls"], "box": parts["box"], "gnorm": gnorm, "n": len(y),
                 "pos": int((y == 1).sum()), "acc": float(((z > 0) == (y == 1)).mean())}
        for k_, v in acc_k.items():
            acc[k_] = acc.get(k_, 0.0) + v
        acc["_n"] = acc.get("_n", 0) + 1
        done = step + 1
        if done % args.log_every == 0 or done == args.steps:
            n = acc.pop("_n")
            rec = {"step": done, "lr": round(lr, 6), "sec_per_step": round((time.time() - t0) / done, 4),
                   **{k_: round(v / n, 5) for k_, v in acc.items()}}
            acc = {}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if args.progress:
                write_json(args.progress, {"bitti": done, "toplam": args.steps})
    model.save(out / "last.npz")
    write_json(out / "summary.json", {"steps": args.steps, "seconds": round(time.time() - t0, 1),
                                      "crops_per_s": round(args.steps * args.batch / (time.time() - t0), 1)})
    log.close()


if __name__ == "__main__":
    main()
