"""Proposals of method 3 for an export of data_tools/export_m3_data.py, and their recall (design m3 §2).

    OPENBLAS_NUM_THREADS=1 python -m course.tools.m3_proposals --data <export> --out <props dir> [--workers 8]

Stages (each skipped when its files exist, so a stopped run resumes):
  background  per camera (forked workers): method 1's mixture (K = 4, 10 EM iterations, course/bgmodel) on the
              camera's background frames; per target frame its foreground blobs and background-difference
              map (bg/<frame>.npz); for a camera whose prior comes from blobs, the blobs shaped like one upright
              player on all its background frames (the zero-label prior samples)
  priors      per camera the size prior of course/hog/prior.py (log-quadratic in the foot point, Huber IRLS;
              fewer than 20 boxes: empirical Bayes towards the training cameras): train cameras from their
              training boxes; val cameras from the labelled boxes of their non-val frames (part "prior",
              geometry §e.5 (ii)), else from blobs (§e.5 (i)); --val-prior blobs takes blobs for every val
              camera; a training camera without a labelled player (empty-pitch frames) gets the population
              mean, so its frames give backgrounds at every scale. Used held constant beyond the foot
              points of its samples (windows.Clamped).
              kappa = the median w/h of the training players (priors.json)
  proposals   per target frame: blob proposals and the geometry windows (fine grid, three scales), with their
              source; train frames also get their labels (frames/<frame>.npz)
  recall      proposal recall per part at IoU 0.5 and 0.7 for the blob boxes alone, all blob proposals, the
              windows (fine grid; coarse grid f_x 0.5 f_y 0.25; one scale) and the union (recall.json)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from course.hog.prior import CameraPrior, camera_samples, fit, fit_cameras, MIN_BOXES
from course.proposals import blobs as BL
from course.proposals.evaluate import proposal_recall
from course.proposals.labels import assign
from course.proposals.windows import Clamped, geometry_windows
from course.tools.train_hog import fork_map

GMM_K, GMM_ITERS = 4, 10


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def camera_of(fid):
    return fid.rsplit("_t", 1)[0]


def load_index(data):
    idx = json.loads((Path(data) / "index.json").read_text())
    return idx, {p: [it for it in idx["items"] if it["part"] == p] for p in ("train", "val", "prior")}


def small(rgb, f):
    if f == 1:
        return np.asarray(rgb)
    from course.centernet.data import half
    return half(rgb)


def background_stage(a, out, idx, parts, blob_prior_cams):
    data = Path(a.data)
    cams = sorted(idx["cameras"])
    items = {it["id"]: it for p in ("train", "val") for it in parts[p]}
    (out / "bg").mkdir(exist_ok=True)

    def job(cam):
        meta = idx["cameras"][cam]
        t = time.time()
        stack = np.load(data / meta["file"])
        gmm, trace = BL.fit_background(stack, GMM_K, GMM_ITERS, seed=0)
        f = meta["factor"]
        nblobs = []
        for fid in meta["targets"]:
            dst = out / "bg" / f"{fid}.npz"
            if dst.is_file():
                continue
            rgb = np.load(data / items[fid]["file"])
            mask, diff = BL.foreground(gmm, small(rgb, f))
            boxes, areas, labels, ids = BL.find_blobs(mask)
            np.savez_compressed(dst.with_suffix(".part.npz"), diff=diff, labels=labels, boxes=boxes, areas=areas,
                                ids=ids, factor=np.int64(f), fg=np.float64(mask.mean()))
            os.replace(dst.with_suffix(".part.npz"), dst)
            nblobs.append(len(boxes))
        sx, sy, sh = [], [], []
        if cam in blob_prior_cams:
            for k in range(len(stack)):
                mask, _ = BL.foreground(gmm, stack[k])
                boxes, areas, _, _ = BL.find_blobs(mask)
                x, y, h = BL.prior_samples(boxes, areas, f, meta["width"], meta["height"])
                sx += list(x)
                sy += list(y)
                sh += list(h)
        return {"x": np.asarray(sx, float), "y": np.asarray(sy, float), "h": np.asarray(sh, float),
                "trace": np.asarray(trace), "seconds": np.float64(time.time() - t),
                "blobs": np.asarray(nblobs, float)}

    res = fork_map(job, cams, a.workers, out / "tmp")
    info = {}
    for cam, r in zip(cams, res):
        info[cam] = {"blob_samples": int(len(r["h"])), "em_loglik": [round(float(v), 4) for v in r["trace"][[0, -1]]],
                     "seconds": round(float(r["seconds"]), 1),
                     "blobs_per_target": [int(v) for v in r["blobs"]]}
        np.savez(out / "bg" / f"_samples_{cam}.npz", x=r["x"], y=r["y"], h=r["h"])
    write_json(out / "background.json", info)


def priors_stage(a, out, idx, parts, blob_prior_cams):
    train = parts["train"]
    kappa = float(np.median([(b[2] - b[0]) / (b[3] - b[1]) for it in train for b, o, g in
                             zip(it["boxes"], it["occ"], it["ignore"]) if o < 2 and not g and b[3] > b[1]]))
    tr = camera_samples(train)
    pri, pop = fit_cameras(tr)
    mu, prec, sigma = np.asarray(pop["mu"]), np.asarray(pop["prec"]), pop["sigma"]
    rows = {c: dict(p.to_json(), source="train labels", x_range=[float(tr[c][0].min()), float(tr[c][0].max())],
                    y_range=[float(tr[c][1].min()), float(tr[c][1].max())]) for c, p in pri.items()}
    for it in train:            # a training camera without a labelled player: the population mean, for windows
        cam = camera_of(it["id"])  # on its (empty) frames, i.e. backgrounds at every scale a player could have
        if cam not in rows:
            rows[cam] = dict(CameraPrior(mu, it["width"], it["height"], sigma, "population", 0).to_json(),
                             source="population mean (no labelled player)", x_range=[0.0, float(it["width"])],
                             y_range=[0.0, float(it["height"])])
    val_cams = sorted({camera_of(it["id"]) for it in parts["val"]})
    lab = camera_samples(parts["prior"])
    for cam in val_cams:
        W, H = idx["cameras"][cam]["width"], idx["cameras"][cam]["height"]
        if cam in blob_prior_cams:
            z = np.load(out / "bg" / f"_samples_{cam}.npz")
            x, y, h, src = z["x"], z["y"], z["h"], "blobs (zero labels)"
        else:
            x, y, h, _, _ = lab[cam]
            src = "labels of non-val frames"
        if len(h) >= MIN_BOXES:
            g, s = fit(x, y, h, W, H)
            kind = "robust"
        elif len(h):
            g, s = fit(x, y, h, W, H, mu, prec, sigma)
            kind = "empirical_bayes"
        else:
            raise SystemExit(f"{cam}: no samples for a prior")
        rows[cam] = dict(CameraPrior(g, W, H, s, kind, len(h)).to_json(), source=src,
                         x_range=[float(np.min(x)), float(np.max(x))], y_range=[float(np.min(y)), float(np.max(y))])
    write_json(out / "priors.json", {"kappa": kappa, "population": pop, "cameras": rows,
                                     "val_prior": a.val_prior, "blob_prior_cameras": sorted(blob_prior_cams)})


def load_priors(out):
    """(kappa, {camera: the prior held constant beyond the foot points it was fitted on})."""
    d = json.loads((Path(out) / "priors.json").read_text())
    return d["kappa"], {c: Clamped(CameraPrior.from_json(v), v["x_range"], v["y_range"])
                        for c, v in d["cameras"].items()}


def proposals_stage(a, out, idx, parts):
    kappa, pri = load_priors(out)
    (out / "frames").mkdir(exist_ok=True)
    win = {}
    counts = []
    for part in ("train", "val"):
        for it in parts[part]:
            fid, cam = it["id"], camera_of(it["id"])
            dst = out / "frames" / f"{fid}.npz"
            if dst.is_file():
                continue
            prior = pri.get(cam)
            if cam not in win:
                win[cam] = geometry_windows(prior, it["width"], it["height"], kappa=kappa) if prior else \
                    (np.zeros((0, 4), np.float32), np.zeros(0, np.int8))
            wb, ws = win[cam]
            z = np.load(out / "bg" / f"{fid}.npz")
            bb, bs = BL.blob_proposals(z["boxes"], z["areas"], z["labels"], z["ids"], int(z["factor"]), prior, kappa)
            boxes = np.concatenate([bb, wb]).astype(np.float32)
            src = np.concatenate([bs, np.full(len(wb), BL.SRC_WINDOW, np.int8)])
            scale = np.concatenate([np.full(len(bb), -1, np.int8), ws])
            extra = {}
            if part == "train":
                lab, match, best = assign(boxes, it["boxes"], it["occ"], it["ignore"])
                extra = {"label": lab, "match": match, "iou": best}
            np.savez(dst.with_suffix(".part.npz"), boxes=boxes, src=src, scale=scale, **extra)
            os.replace(dst.with_suffix(".part.npz"), dst)
            counts.append((part, len(bb), len(wb)))
    return counts


def recall_stage(a, out, idx, parts):
    kappa, pri = load_priors(out)
    rep = {}
    for part in ("train", "val"):
        items = parts[part]
        props = {k: [] for k in ("blob_boxes", "blobs", "windows", "windows_1scale", "windows_coarse", "union",
                                 "union_coarse")}
        coarse = {}
        for it in items:
            z = np.load(out / "frames" / f"{it['id']}.npz")
            b, s, sc = z["boxes"], z["src"], z["scale"]
            cam = camera_of(it["id"])
            if cam not in coarse:
                p = pri.get(cam)
                coarse[cam] = geometry_windows(p, it["width"], it["height"], fx=0.5, fy=0.25, kappa=kappa)[0] \
                    if p else np.zeros((0, 4), np.float32)
            props["blob_boxes"].append(b[s == BL.SRC_BLOB])
            props["blobs"].append(b[s != BL.SRC_WINDOW])
            props["windows"].append(b[s == BL.SRC_WINDOW])
            props["windows_1scale"].append(b[(s == BL.SRC_WINDOW) & (sc == 1)])
            props["windows_coarse"].append(coarse[cam])
            props["union"].append(b)
            props["union_coarse"].append(np.concatenate([b[s != BL.SRC_WINDOW], coarse[cam]]))
        rep[part] = {k: proposal_recall(items, v) for k, v in props.items()}
        rep[part]["frames"] = len(items)
    write_json(out / "recall.json", rep)
    for part, r in rep.items():
        for k in ("blob_boxes", "blobs", "windows_coarse", "windows_1scale", "windows", "union"):
            if r[k]["iou0.5"]["all"]["recall"] is None:
                continue
            print(f"{part} {k:15s} props/frame {r[k]['proposals_per_frame']['mean']:9.0f}  recall@0.5 "
                  f"{r[k]['iou0.5']['all']['recall']:.3f}  @0.7 {r[k]['iou0.7']['all']['recall']:.3f}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--val-prior", choices=("labels", "blobs"), default="labels",
                    help="labels: a val camera's prior from labelled boxes of its non-val frames where it has any")
    ap.add_argument("--limit-cams", type=int, default=0, help="dry runs: the first n cameras only")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    idx, parts = load_index(args.data)
    if args.limit_cams:
        keep = set(sorted(idx["cameras"])[:args.limit_cams])
        idx["cameras"] = {c: v for c, v in idx["cameras"].items() if c in keep}
        for p in ("train", "val"):
            parts[p] = [it for it in parts[p] if camera_of(it["id"]) in keep]
    val_cams = {camera_of(it["id"]) for it in parts["val"]}
    labelled = {c for c, (x, y, h, W, H) in camera_samples(parts["prior"]).items() if len(h)}
    blob_cams = set(val_cams) if args.val_prior == "blobs" else {c for c in val_cams if c not in labelled}
    t0 = time.time()
    if not (out / "background.json").is_file():
        background_stage(args, out, idx, parts, blob_cams)
        print(f"background: {time.time() - t0:.0f} s", flush=True)
    if not (out / "priors.json").is_file():
        priors_stage(args, out, idx, parts, blob_cams)
    proposals_stage(args, out, idx, parts)
    print(f"proposals: {time.time() - t0:.0f} s", flush=True)
    recall_stage(args, out, idx, parts)
    write_json(out / "config.json", {"args": vars(args), "gmm": {"K": GMM_K, "iters": GMM_ITERS},
                                     "blob_rules": {"min_area": BL.MIN_AREA, "fragment": BL.FRAGMENT,
                                                    "split_w": BL.SPLIT_W, "shadow_rows": BL.SHADOW_ROWS,
                                                    "off_sigma": BL.OFF_SIGMA},
                                     "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
