"""Train and score method 2 (course/hog) on a course/centernet export, the way method 4 is trained and scored.

    OPENBLAS_NUM_THREADS=1 python -m course.tools.train_hog --data <export dir> --out <run dir> \
        [--workers 6] [--rounds 2] [--gt <instances_valfull.json>] [--max-train-frames 0] \
        [--frames <subsets.json> --frames-key 25]

--frames trains on one frozen label-efficiency subset (course/tools/frame_subsets.py, the file method 4's
--frames reads): the train part is cut to the frames of its --frames-key subset before anything else; the
select and eval parts are untouched. Without --frames nothing changes.

Data: the export of data_tools/export_centernet_data.py, i.e. method 4's frames and frozen parts: the
train frames for training, the select frames for every choice (C, number of mining rounds, NMS IoU), the
eval frames scored with the chosen models. The export's index.json is copied into the run first and
read from there, so a later refresh of the export cannot change what this run used.

Stages (each writes its files into --out and is skipped when they exist, so a stopped run resumes):
  prepare  pyramid range (1st percentile of the training heights, floored at H0 / MAX_UP, to their
           maximum) and box aspect (median w/h) from the training players; camera priors of the
           training cameras; positive crops (+ jitter, + mirror) and random negatives; eps = EPS_REL x
           the median raw block norm of all these training windows
  fit r    for every C of --C: Pegasos SVM (lambda = 1/(n C), n the current training set; mini-batches
           of --batch, --epochs passes, the iterates of the second half averaged; bias then refitted),
           with a certificate of how far it is from the optimum (the dual lower bound of
           classifiers.svm_dual_bound), and logistic regression with the same lambda, on the positives,
           the random negatives and the hard negatives of rounds 1..r. Run 1 (30 Sep) used mini-batches
           of 256 and the last iterate, which at C = 0.1 ended 38 % above the optimum; run 2 used 16
  mine r   the round r-1 SVM at C_MINE (D&T's C = 0.01) scans every training frame through the pyramid
           at --mine-octave levels per octave (5, DPM's training density); hard negatives as in
           course/hog/mining.py, windows mined in an earlier round skipped; a contact sheet of 50 of
           them (hard_<r>.png) to look at
  select   every model of every round on the select frames (--eval-octave levels per octave, 10):
           candidates once per frame, then greedy NMS at each IoU of NMS_GRID; per classifier the
           (round, C, IoU) with the best AP50, then AP[.5:.95] (as method 4's decoder is tuned)
  eval     the eval frames the same way; metrics of the chosen models from course/centernet/evaluate.py's
           score() (the same AP code, recall thresholds and height buckets as method 4; no pose), AP50
           by height, the other rounds for the per-round table, predictions.json per classifier for
           a COCO-style scorer
  timing   both chosen models on the select and eval frames through the scales a camera prior allows,
           the prior fitted on those frames' own labels (geometry §e.5: an upper bound on what a prior
           can give; never used for a choice); then the chosen SVM alone on the eval frames, one process,
           one frame at a time: wall and CPU seconds and windows per frame, pyramid against that prior

Frames go through --workers forked processes (os.fork: course/ may not import multiprocessing);
OPENBLAS_NUM_THREADS=1 keeps every process on one core.
"""
import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from course.centernet.data import Dataset, keep_frames
from course.centernet.evaluate import HEIGHT_BUCKETS, score
from course.eval.ap import coco_map
from course.eval.boxes import nms
from course.hog import features as Fe
from course.hog.classifiers import pegasos, refit_bias, svm_dual_bound, svm_objective, train_logreg
from course.hog.mining import crop_at, mine_frame, player_mask, positive_crops, random_negative_crops
from course.hog.prior import CameraPrior, camera_of, camera_samples, fit, fit_cameras, MIN_BOXES
from course.hog.scan import MAX_UP, pyramid, scan, templates
from course.io.images import write_png

C_MINE = 0.01
NMS_GRID = (0.3, 0.4, 0.5, 0.6)
MAX_DET = 100
KINDS = ("svm", "lr")


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def fork_map(fn, jobs, workers, tmp):
    """[fn(job) for job in jobs], in `workers` forked processes; fn returns a dict of arrays, which the
    child writes to tmp/<k>.npz. workers <= 1: in this process."""
    if workers <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    for p in tmp.glob("*.npz"):
        p.unlink()
    pids = []
    for r in range(min(workers, len(jobs))):
        pid = os.fork()
        if pid == 0:
            code = 0
            try:
                for k in range(r, len(jobs), workers):
                    np.savez(tmp / f"{k}.part.npz", **fn(jobs[k]))
                    os.replace(tmp / f"{k}.part.npz", tmp / f"{k}.npz")
            except BaseException:
                traceback.print_exc()
                code = 1
            finally:
                os._exit(code)
        pids.append(pid)
    failed = sum(os.waitpid(pid, 0)[1] != 0 for pid in pids)
    if failed:
        raise RuntimeError(f"{failed} worker(s) failed; see the traceback above")
    out = []
    for k in range(len(jobs)):
        with np.load(tmp / f"{k}.npz") as z:
            out.append({key: z[key] for key in z.files})
        (tmp / f"{k}.npz").unlink()
    return out


class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        (self.out / "cache").mkdir(parents=True, exist_ok=True)
        (self.out / "models").mkdir(exist_ok=True)
        index = self.out / "index.json"
        if not index.is_file():
            src = json.loads((Path(args.data) / "index.json").read_text())
            index.write_text(json.dumps(src))
        self.data = Path(args.data)
        self.logf = open(self.out / "log.txt", "a")
        self.cfg = json.loads((self.out / "config.json").read_text()) if (self.out / "config.json").is_file() else None

    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def dataset(self, part):
        ds = Dataset(self.data, [part])
        own = json.loads((self.out / "index.json").read_text())["items"]
        ds.items = [it for it in own if it["part"] == part]    # the run's copy of the index
        if part == "train" and getattr(self.args, "frames", ""):
            keep_frames(ds, json.loads(Path(self.args.frames).read_text())["subsets"][self.args.frames_key])
        if part == "train" and self.args.max_train_frames:
            step = len(ds.items) / self.args.max_train_frames
            ds.items = [ds.items[int(k * step)] for k in range(self.args.max_train_frames)]
        if part != "train" and self.args.limit:
            ds.items = ds.items[:self.args.limit]
        return ds

    def scales(self, per_octave):
        return pyramid(self.cfg["h_lo"], self.cfg["h_hi"], per_octave)


def prepare(run):
    a = run.args
    ds = run.dataset("train")
    heights, aspects = [], []
    for k in range(len(ds)):
        b, ign, occ, _ = ds.arrays(k)
        keep = player_mask(b, occ, ign)
        heights += list(b[keep, 3] - b[keep, 1])
        aspects += list((b[keep, 2] - b[keep, 0]) / (b[keep, 3] - b[keep, 1]))
    h_lo = max(float(np.percentile(heights, 1)), Fe.H0 / MAX_UP)
    h_hi = float(np.max(heights))
    kappa = float(np.median(aspects))
    priors, pop = fit_cameras(camera_samples(ds.items))
    run.log(f"prepare: {len(ds)} train frames, {len(heights)} players, heights {h_lo:.1f}-{h_hi:.1f} px, "
            f"kappa {kappa:.3f}, priors for {len(priors)} cameras ({sum(p.kind == 'robust' for p in priors.values())} "
            f"with >= {MIN_BOXES} boxes)")

    def job(k):
        frame = np.asarray(ds.image(k))
        b, ign, occ, _ = ds.arrays(k)
        r = np.random.default_rng([a.seed, k])
        pc, rows = positive_crops(frame, b, occ, ign, r, n_jitter=a.jitter)
        prior = priors.get(camera_of(ds.items[k]["id"]))
        nc, nb = random_negative_crops(frame, b, a.neg_per_frame, r, (h_lo, h_hi), kappa, prior)
        return {"pos": Fe.crop_cells(pc), "rows": rows, "neg": Fe.crop_cells(nc), "nboxes": nb}

    t = time.time()
    res = fork_map(job, list(range(len(ds))), a.workers, run.out / "tmp")
    pos = np.concatenate([r["pos"] for r in res])
    neg = np.concatenate([r["neg"] for r in res])
    eps = Fe.EPS_REL * Fe.median_block_norm(np.concatenate([pos, neg]))
    Xp = Fe.l2hys(Fe.window_blocks(pos), eps).reshape(len(pos), Fe.DIM)
    Xp = np.concatenate([Xp, Fe.flip_descriptors(Xp)])
    Xn = Fe.l2hys(Fe.window_blocks(neg), eps).reshape(len(neg), Fe.DIM)
    np.save(run.out / "cache" / "pos.npy", Xp.astype(np.float32))
    np.save(run.out / "cache" / "neg_0.npy", Xn.astype(np.float32))
    rows = [np.c_[np.full(len(r["rows"]), k), r["rows"]] for k, r in enumerate(res)]
    np.save(run.out / "cache" / "pos_rows.npy", np.concatenate(rows))
    run.cfg = {"h_lo": h_lo, "h_hi": h_hi, "kappa": kappa, "eps": eps, "eps2": Fe.EPS_REL,
               "median_block_norm": eps / Fe.EPS_REL, "train_frames": len(ds), "train_players": len(heights),
               "positives": int(len(Xp)), "random_negatives": int(len(Xn)), "args": vars(a),
               "priors": {c: p.to_json() for c, p in priors.items()}, "prior_population": pop,
               "frames": [it["id"] for it in ds.items], "seconds_prepare": round(time.time() - t, 1)}
    if a.frames:   # which frozen subset (only with --frames: without it config.json keeps its old keys)
        sub = json.loads(Path(a.frames).read_text())
        run.cfg["subset"] = {"file": a.frames, "key": a.frames_key, "sha1": sub.get("sha1"),
                             "frames": len(sub["subsets"][a.frames_key])}
    write_json(run.out / "config.json", run.cfg)
    run.log(f"prepare: {len(Xp)} positives (with mirrors), {len(Xn)} random negatives, eps {eps:.3f} "
            f"({time.time() - t:.0f} s)")


def training_set(run, r):
    X = [np.load(run.out / "cache" / "pos.npy", mmap_mode="r"), np.load(run.out / "cache" / "neg_0.npy", mmap_mode="r")]
    X += [np.load(run.out / "cache" / f"hard_{q}.npy", mmap_mode="r") for q in range(1, r + 1)]
    n_pos = len(X[0])
    X = np.concatenate(X)
    y = np.r_[np.ones(n_pos), -np.ones(len(X) - n_pos)]
    return X, y


def fit_round(run, r):
    a = run.args
    X, y = training_set(run, r)
    n = len(y)
    run.log(f"fit {r}: {n} windows ({int((y > 0).sum())} positive), C in {a.C}")

    def job(C):
        lam = 1.0 / (n * C)
        t = time.time()
        w, b_raw, info_svm = pegasos(X, y, lam, epochs=a.epochs, k=a.batch, seed=a.seed, average=a.svm_average)
        s = (X @ w.astype(np.float32)).astype(np.float64)
        b = refit_bias(s, y)
        info_svm.update(lam=lam, b_pegasos=b_raw, b_refit=b, seconds=round(time.time() - t, 1))
        if a.dual_epochs:                # certificate: min F lies in [lower, upper]
            lower, th = svm_dual_bound(X, y, lam, epochs=a.dual_epochs, seed=a.seed)
            info_svm.update(dual_lower_bound=lower, dual_primal_upper=svm_objective(th, X, y, lam)[0],
                            gap_to_bound=(info_svm["objective"] - lower) / lower)
        t = time.time()
        wl, bl, info_lr = train_logreg(X, (y > 0).astype(float), lam, iters=a.lr_iters, tol=a.lr_tol)
        info_lr.update(lam=lam, seconds=round(time.time() - t, 1))
        return {"w_svm": w, "b_svm": np.float64(b), "w_lr": wl, "b_lr": np.float64(bl),
                "info": np.array(json.dumps({"svm": info_svm, "lr": info_lr}))}

    res = fork_map(job, list(a.C), a.workers, run.out / "tmp")
    arrays, info = {}, {}
    for C, d in zip(a.C, res):
        for kind in KINDS:
            arrays[f"w_{kind}_{C}"] = d[f"w_{kind}"]
            arrays[f"b_{kind}_{C}"] = d[f"b_{kind}"]
        info[str(C)] = json.loads(str(d["info"]))
        i = info[str(C)]
        o = i["svm"]["objective_per_epoch"]
        cert = (f", min F in [{i['svm']['dual_lower_bound']:.5f}, {i['svm']['dual_primal_upper']:.5f}] "
                f"(Pegasos {100 * i['svm']['gap_to_bound']:.2f} % above the lower bound)") if "gap_to_bound" in i["svm"] else ""
        run.log(f"fit {r} C={C}: svm F {i['svm']['objective']:.5f} (last iterate per epoch: first {o[0]:.4f}, "
                f"min {min(o):.4f}, last {o[-1]:.4f}){cert}, "
                f"margin violators {i['svm']['train_margin_violators']:.3f}, {i['svm']['seconds']} s; "
                f"lr loss {i['lr']['loss']:.5f}, |grad| rel {i['lr']['grad_rel']:.1e} after {i['lr']['iters']} "
                f"iterations, {i['lr']['seconds']} s")
    np.savez(run.out / "models" / f"round_{r}.npz", **arrays)
    write_json(run.out / "models" / f"round_{r}.json", {"n": n, "n_pos": int((y > 0).sum()), "info": info})


def load_model(run, r, kind, C):
    with np.load(run.out / "models" / f"round_{r}.npz") as z:
        return z[f"w_{kind}_{C}"], float(z[f"b_{kind}_{C}"])


def contact_sheet(run, ds, meta, path, n=50, rows=5, seed=0):
    """n random mined windows as they look at the canonical scale, 2x enlarged, with their data."""
    if not len(meta["scores"]):
        return []
    pick = np.random.default_rng(seed).choice(len(meta["scores"]), min(n, len(meta["scores"])), replace=False)
    tiles, info = [], []
    for q in pick:
        k = int(meta["frame"][q])
        x1, y1, x2, y2 = meta["boxes"][q]
        crop = crop_at(np.asarray(ds.image(k)), (x1 + x2) / 2, y1, y2 - y1)
        win = crop[Fe.MARGIN:Fe.MARGIN + Fe.WIN_H, Fe.MARGIN:Fe.MARGIN + Fe.WIN_W]
        tiles.append(np.clip(win, 0, 255).astype(np.uint8))
        info.append({"frame": ds.items[k]["id"], "box": [round(float(v), 1) for v in meta["boxes"][q]],
                     "score": round(float(meta["scores"][q]), 3), "max_iou_with_labels": round(float(meta["max_iou"][q]), 3)})
    cols = -(-len(tiles) // rows)
    sheet = np.full((rows * (Fe.WIN_H + 2), cols * (Fe.WIN_W + 2), 3), 255, np.uint8)
    for t, tile in enumerate(tiles):
        r_, c_ = divmod(t, cols)
        sheet[r_ * (Fe.WIN_H + 2):r_ * (Fe.WIN_H + 2) + Fe.WIN_H, c_ * (Fe.WIN_W + 2):c_ * (Fe.WIN_W + 2) + Fe.WIN_W] = tile
    write_png(path, np.repeat(np.repeat(sheet, 2, axis=0), 2, axis=1))
    return info


def mine_round(run, r):
    a, cfg = run.args, run.cfg
    ds = run.dataset("train")
    model = load_model(run, r - 1, "svm", C_MINE)
    scales = run.scales(a.mine_octave)
    seen = set()
    for q in range(1, r):
        with np.load(run.out / "cache" / f"hard_{q}_meta.npz") as z:
            seen |= set(zip(z["frame"].tolist(), z["level"].tolist(), z["j"].tolist(), z["i"].tolist()))

    def job(k):
        t, cpu = time.time(), time.process_time()
        b, ign, occ, _ = ds.arrays(k)
        res = mine_frame(np.asarray(ds.image(k)), model, scales, cfg["eps"], cfg["kappa"], b,
                         per_octave=a.mine_octave, cap=a.cap)
        res["frame"] = np.full(len(res["scores"]), k)
        res["seconds"] = np.float64(time.time() - t)
        res["cpu"] = np.float64(time.process_time() - cpu)
        return res

    t = time.time()
    res = fork_map(job, list(range(len(ds))), a.workers, run.out / "tmp")
    cat = {key: np.concatenate([d[key] for d in res]) for key in ("X", "boxes", "scores", "level", "j", "i", "max_iou", "frame")}
    new = np.array([(f, l, j, i) not in seen for f, l, j, i in zip(cat["frame"].tolist(), cat["level"].tolist(),
                                                                  cat["j"].tolist(), cat["i"].tolist())], bool)
    cat = {key: v[new] for key, v in cat.items()}
    np.save(run.out / "cache" / f"hard_{r}.npy", cat.pop("X").astype(np.float32))
    np.savez(run.out / "cache" / f"hard_{r}_meta.npz", **cat)
    per_frame = np.bincount(cat["frame"], minlength=len(ds))
    sheet = contact_sheet(run, ds, cat, run.out / f"hard_{r}.png")
    write_json(run.out / f"hard_{r}.json", {"round": r, "mined": int(len(cat["scores"])),
                                            "already_mined_before": int((~new).sum()),
                                            "per_frame": {"min": int(per_frame.min()), "median": float(np.median(per_frame)),
                                                          "max": int(per_frame.max()), "at_cap": int((per_frame >= a.cap).sum())},
                                            "score_quantiles": np.quantile(cat["scores"], [0, 0.5, 0.9, 1]).round(3).tolist()
                                            if len(cat["scores"]) else [],
                                            "seconds_per_frame": float(np.median([float(d["seconds"]) for d in res])),
                                            "cpu_seconds_per_frame": float(np.median([float(d["cpu"]) for d in res])),
                                            "sheet": sheet})
    run.log(f"mine {r}: {len(cat['scores'])} new hard negatives ({int((~new).sum())} mined before), per frame "
            f"median {np.median(per_frame):.0f}, {int((per_frame >= a.cap).sum())} frames at the cap; "
            f"{time.time() - t:.0f} s")


def all_models(run):
    names, models = [], []
    for r in range(run.args.rounds + 1):
        for kind in KINDS:
            for C in run.args.C:
                names.append((r, kind, C))
                models.append(load_model(run, r, kind, C))
    return names, models


def scan_part(run, part, models, prior_of=None, workers=None, keep=2000):
    """Candidates of every model on every frame of a part: (dataset, [per frame dict])."""
    cfg, a = run.cfg, run.args
    ds = run.dataset(part)
    Wt, bb = templates(models)
    scales = run.scales(a.eval_octave)

    def job(k):
        prior = None if prior_of is None else prior_of(ds.items[k])
        cands, st = scan(np.asarray(ds.image(k)), Wt, bb, scales, cfg["eps"], cfg["kappa"], prior, a.eval_octave, keep=keep)
        d = {f"b{m}": c["boxes"] for m, c in enumerate(cands)}
        d.update({f"s{m}": c["scores"] for m, c in enumerate(cands)})
        d["stats"] = np.array([st["windows"], st["sec_hog"], st["sec_score"], st["hog_pixels"], st["sec_total"],
                               st["cpu_total"]], float)
        return d

    return ds, fork_map(job, list(range(len(ds))), a.workers if workers is None else workers, run.out / "tmp")


def detections(res, m, nms_iou, prob=False):
    out = []
    for d in res:
        b, s = d[f"b{m}"], d[f"s{m}"]
        keep = nms(b, s, nms_iou, MAX_DET) if len(s) else np.zeros(0, int)
        s = s[keep].astype(np.float64)
        out.append((b[keep], 1 / (1 + np.exp(-s)) if prob else s))
    return out


def metrics(ds, dets):
    s = score([(dict(it, pose=None), {"boxes": b, "scores": sc}) for it, (b, sc) in zip(ds.items, dets)])
    gts = [np.asarray(it["boxes"], float).reshape(-1, 4) for it in ds.items]
    ign = [np.asarray(it.get("ignore") or [False] * len(g), bool) for it, g in zip(ds.items, gts)]
    s["AP50_by_height"] = {}
    for lo, hi in HEIGHT_BUCKETS:
        key = f"{lo}-{hi if hi < 1e9 else 'inf'}"
        s["AP50_by_height"][key] = coco_map(dets, gts, gt_ignore=ign, size_range=(lo, hi), thresholds=[0.5])["AP50"]
    return s


def frame_stats(res):
    st = np.stack([d["stats"] for d in res])
    return {"frames": len(res), "windows_per_frame_median": float(np.median(st[:, 0])),
            "windows_per_frame_mean": float(st[:, 0].mean()), "hog_pixels_per_frame_median": float(np.median(st[:, 3])),
            "sec_hog_median": float(np.median(st[:, 1])), "sec_score_median": float(np.median(st[:, 2])),
            "sec_total_median": float(np.median(st[:, 4])), "sec_total_mean": float(st[:, 4].mean()),
            "cpu_sec_median": float(np.median(st[:, 5])), "cpu_sec_mean": float(st[:, 5].mean())}


def select_stage(run):
    names, models = all_models(run)
    t = time.time()
    ds, res = scan_part(run, "select", models)
    run.log(f"select: {len(ds)} frames scanned with {len(models)} models ({time.time() - t:.0f} s)")
    rows, best = [], {}
    for m, (r, kind, C) in enumerate(names):
        for iou in NMS_GRID:
            s = metrics(ds, detections(res, m, iou, prob=(kind == "lr")))
            row = {"round": r, "kind": kind, "C": C, "nms_iou": iou, "AP50": s["AP50"], "mAP": s["mAP"]}
            rows.append(row)
            key = (s["AP50"], s["mAP"])
            if kind not in best or key > best[kind][0]:
                best[kind] = (key, row, s)
    chosen = {kind: dict(best[kind][1], metrics=best[kind][2]) for kind in KINDS}
    write_json(run.out / "select.json", {"grid": rows, "chosen": chosen, "stats": frame_stats(res)})
    for kind in KINDS:
        c = chosen[kind]
        run.log(f"select: {kind} chosen round {c['round']} C {c['C']} NMS {c['nms_iou']}: AP50 {c['AP50']:.4f} "
                f"AP[.5:.95] {c['mAP']:.4f}")


def predictions(ds, dets, gt_path):
    gt = json.loads(Path(gt_path).read_text())
    ids = {im["file_name"]: im["id"] for im in gt["images"]}
    preds = []
    for it, (b, s) in zip(ds.items, dets):
        key = f"{it.get('frame_id') or it['id']}.jpg"
        if key not in ids:
            raise SystemExit(f"{key} is not in {gt_path}")
        for bb, ss in zip(b, s):
            preds.append({"image_id": ids[key], "category_id": 0, "score": round(float(ss), 5),
                          "bbox": [round(float(bb[0]), 2), round(float(bb[1]), 2), round(float(bb[2] - bb[0]), 2),
                                   round(float(bb[3] - bb[1]), 2)]})
    return preds


def eval_stage(run):
    sel = json.loads((run.out / "select.json").read_text())["chosen"]
    names, models = all_models(run)
    t = time.time()
    ds, res = scan_part(run, "eval", models)
    run.log(f"eval: {len(ds)} frames scanned with {len(models)} models ({time.time() - t:.0f} s)")
    out = {"chosen_on_select": sel, "stats": frame_stats(res), "per_round": []}
    for kind in KINDS:
        c = sel[kind]
        m = names.index((c["round"], kind, c["C"]))
        dets = detections(res, m, c["nms_iou"], prob=(kind == "lr"))
        out[kind] = metrics(ds, dets)
        run.log(f"eval {kind}: AP50 {out[kind]['AP50']:.4f} AP[.5:.95] {out[kind]['mAP']:.4f} "
                f"AP50 by height {out[kind]['AP50_by_height']}")
        if run.args.gt:
            p = run.out / f"eval_{kind}"
            p.mkdir(exist_ok=True)
            (p / "predictions.json").write_text(json.dumps(predictions(ds, dets, run.args.gt)))
            write_json(p / "metrics.json", dict(out[kind], choice=c))
        for r in range(run.args.rounds + 1):     # the chosen C and IoU, every round: AP after each mining round
            s = metrics(ds, detections(res, names.index((r, kind, c["C"])), c["nms_iou"]))
            out["per_round"].append({"kind": kind, "round": r, "C": c["C"], "AP50": s["AP50"], "mAP": s["mAP"]})
    write_json(run.out / "eval.json", out)


def camera_priors_from_labels(items, pop):
    """{camera: CameraPrior} fitted on these items' own boxes (the oracle of geometry §e.5)."""
    pri = {}
    for cam, (x, y, h, W, H) in camera_samples(items).items():
        if len(h) >= MIN_BOXES:
            g, s = fit(x, y, h, W, H)
            pri[cam] = CameraPrior(g, W, H, s, "robust", len(h))
        elif len(h) and pop:
            g, s = fit(x, y, h, W, H, np.asarray(pop["mu"]), np.asarray(pop["prec"]), pop["sigma"])
            pri[cam] = CameraPrior(g, W, H, s, "empirical_bayes", len(h))
    return pri


def timing_stage(run):
    sel = json.loads((run.out / "select.json").read_text())["chosen"]
    out = {}
    for part in ("select", "eval"):
        pri = camera_priors_from_labels(run.dataset(part).items, run.cfg["prior_population"])
        prior_of = lambda it: pri.get(camera_of(it["id"]))
        models = [load_model(run, sel[k]["round"], k, sel[k]["C"]) for k in KINDS]
        ds, res = scan_part(run, part, models, prior_of=prior_of)
        out[f"oracle_prior_{part}"] = {"cameras": {c: p.kind for c, p in pri.items()}, "stats": frame_stats(res)}
        for m, kind in enumerate(KINDS):
            out[f"oracle_prior_{part}"][kind] = metrics(ds, detections(res, m, sel[kind]["nms_iou"], prob=(kind == "lr")))
        run.log(f"oracle prior {part}: " + ", ".join(f"{k} AP50 {out[f'oracle_prior_{part}'][k]['AP50']:.4f}" for k in KINDS)
                + f", windows/frame {out[f'oracle_prior_{part}']['stats']['windows_per_frame_median']:.0f}")
    svm = [load_model(run, sel["svm"]["round"], "svm", sel["svm"]["C"])]
    pri = camera_priors_from_labels(run.dataset("eval").items, run.cfg["prior_population"])
    for mode, prior_of in (("pyramid", None), ("oracle_prior", lambda it: pri.get(camera_of(it["id"])))):
        ds, res = scan_part(run, "eval", svm, prior_of=prior_of, workers=1)
        out[f"timing_{mode}"] = frame_stats(res)
        run.log(f"timing {mode}: {out[f'timing_{mode}']['sec_total_median']:.2f} s/frame (median wall), "
                f"{out[f'timing_{mode}']['cpu_sec_median']:.2f} CPU s/frame, "
                f"{out[f'timing_{mode}']['windows_per_frame_median']:.0f} windows/frame")
    write_json(run.out / "timing.json", out)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=2, help="hard-negative mining rounds")
    ap.add_argument("--C", type=lambda s: tuple(float(v) for v in s.split(",")), default=(0.001, 0.01, 0.1))
    ap.add_argument("--neg-per-frame", type=int, default=100)
    ap.add_argument("--jitter", type=int, default=2)
    ap.add_argument("--cap", type=int, default=300, help="hard negatives per frame and round")
    ap.add_argument("--mine-octave", type=int, default=5)
    ap.add_argument("--eval-octave", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--svm-average", type=float, default=0.5, help="share of Pegasos steps averaged (0: last iterate)")
    ap.add_argument("--dual-epochs", type=int, default=20, help="dual coordinate ascent epochs for the SVM "
                                                                  "certificate (0: none)")
    ap.add_argument("--batch", type=int, default=16, help="Pegasos mini-batch (run 1: 256)")
    ap.add_argument("--lr-iters", type=int, default=3000)
    ap.add_argument("--lr-tol", type=float, default=1e-4)
    ap.add_argument("--max-train-frames", type=int, default=0, help="0 = all; else an evenly spaced subset")
    ap.add_argument("--frames", default="", help="a frozen subset file (course/tools/frame_subsets.py): train on the "
                                                  "frames of its --frames-key subset only")
    ap.add_argument("--frames-key", default="100")
    ap.add_argument("--limit", type=int, default=0, help="score only the first n select/eval frames (dry runs)")
    ap.add_argument("--gt", default="", help="the eval ground truth (instances_valfull.json), for predictions.json")
    ap.add_argument("--seed", type=int, default=485)
    ap.add_argument("--stages", default="all", help="comma-separated: prepare,fit,mine,select,eval,timing")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if C_MINE not in args.C:
        raise SystemExit(f"--C must contain C_MINE = {C_MINE}")
    run = Run(args)
    want = set(args.stages.split(",")) if args.stages != "all" else {"prepare", "fit", "mine", "select", "eval", "timing"}
    t0 = time.time()
    if "prepare" in want and not (run.out / "config.json").is_file():
        prepare(run)
    for r in range(args.rounds + 1):
        if r > 0 and "mine" in want and not (run.out / "cache" / f"hard_{r}.npy").is_file():
            mine_round(run, r)
        if "fit" in want and not (run.out / "models" / f"round_{r}.npz").is_file():
            fit_round(run, r)
    if "select" in want and not (run.out / "select.json").is_file():
        select_stage(run)
    if "eval" in want and not (run.out / "eval.json").is_file():
        eval_stage(run)
    if "timing" in want and not (run.out / "timing.json").is_file():
        timing_stage(run)
    run.log(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
