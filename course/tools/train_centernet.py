"""Train the method-4 CenterNet detector (course/centernet) on exported crops, NumPy or CuPy.

    python -m course.tools.train_centernet --data <export dir> --parts train --val-parts val \
        --out <run dir> --steps 20000 --batch 32 [--init <run dir>/best.npz] [--xp cupy]

Optimiser: AdamW (decoupled weight decay 1e-4, none on biases and BatchNorm), linear warm-up then
cosine decay to 2 % of the base rate, global gradient-norm clipping at CLIP. Every --eval-every
steps the model detects the validation images through the pyramid (course/centernet/decode.py) and
the best AP50 so far is kept as best.npz; last.npz is written at every evaluation and at the end.
A non-finite loss skips its step; more than MAX_BAD such steps stop the run with an error.

GIoU (docs/methods/giou_decoded.md, docs/prereg/A3-giou-egitim.md): --giou lam adds lam (1 - GIoU) of the decoded box
at the players' centre cells to the loss (course/centernet/loss.py, L_giou); 0 (the default) leaves the loss and
every step as before, bit for bit.

Fixed budget, no selection (docs/methods/ema_last_step.md, docs/prereg/E2-L6-ema-yeni-taban.md): --select none
writes no best.npz, the evaluations on --val-parts are a diagnostic log only and the run reports its last step.
--ema 0.999[,0.9998w ...] keeps FP32 moving averages of the weights (course/ema.py: constant decay, or the warm-up
variant with a trailing w; on the fast engine they follow the float32 master buffer, and they never feed back
into training, so the steps are bit for bit those of a run without); at every evaluation and at the end each
average gets batch-norm statistics re-estimated on --bn-batches training batches (their own generators, not the
training stream) and is evaluated, and the end writes ema_<decay>.npz, the EMA-last checkpoint (a fine-tuning
run starts from the pretraining's one with --init); --recal-last also writes last_bn.npz, the last weights with
re-estimated statistics. --prereg records the preregistration (path@commit) in config.json and refuses to run
without --select none, so a run of the new protocol cannot fall back on best.npz by a forgotten flag. The defaults
(--select best, no --ema) are the runs before 11 Oct, with the same checkpoints bit for bit.

Motion channel (docs/methods/motion_channel.md, docs/prereg/A1-L2-hareket-kanali.md): --motion <dir> (a
data_tools/export_motion.py output for --data) adds the three-frame difference D as a fourth input channel to the
training and validation images. A new model gets in_ch 4 (the RGB stem weights drawn as without it, the D
column at zero); an --init RGB checkpoint is widened the same way. --motion-drop p zeroes the channel of a sample
with probability p, drawn from its own generator per step (course/centernet/motion.drop_mask), so the batches,
crops and RGB pixels are those of the RGB run with the same seed. Without --motion nothing changes.

Width weights (docs/methods/box_width.md, docs/prereg/A2-L7-kutu-tanisi.md, arm 1): --width-weights <side file of
data_tools/box_sources.py> multiplies each training box's t_r term of the size loss by its weight (course/centernet/
loss.py); config.json records the file and its sha256. The batches, crops and every other loss term are those of
the run without it; with every weight 1 the run is that run bit for bit. Without the flag nothing changes.

Self-training (docs/methods/self_training.md, docs/prereg/S1-L3-oz-egitim-uc-gorus.md): --pseudo <dir> (a
course/tools/pseudo_label.py make output: an export index of pseudo-labelled frames, part "pseudo") appends to every
step's labelled batch round(batch r / (1 - r)) pseudo-labelled images (r = --pseudo-ratio, 0.5: half the images),
drawn by their own stream (course/centernet/data.batch_at tag PSEUDO_TAG), and the loss is L_lab + lambda L_pseudo
(course/centernet/loss.mixed_loss, lambda = --pseudo-weight). The labelled images of a step are those of the run
without the flag, bit for bit; a pseudo set without frames (a gate that accepts nothing) trains that run bit for bit.
Batch-norm re-estimation of the EMAs uses labelled batches only, as without the flag. Without --pseudo nothing
changes.

Writes to --out: config.json (model config, arguments, data info), log.jsonl (one line per
--log-every steps and per evaluation), best.npz, last.npz, summary.json (+ ema_<decay>.npz, last_bn.npz). With --progress, the
{"bitti": step, "toplam": steps} file the GPU queue's watchdog reads.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from course import backend as B
from course import ema as EMA_
from course.centernet.data import CROP, BatchStream, Dataset, batch_at, keep_frames, make_batch
from course.centernet.decode import SCALES
from course.centernet.evaluate import evaluate
from course.centernet.loss import centernet_loss, mixed_loss
from course.centernet.motion import DROP_P, N_EXTRA, drop_channels
from course.centernet.model import CenterNet, build
from course.optim import AdamW, CosineSchedule, clip_grad_norm
from course import provenance

CLIP = 10.0
MAX_BAD = 20
RECAL_STEP0 = 10 ** 9   # batch-norm re-estimation batches: batch_at(seed, RECAL_STEP0 + k), never a training step
PSEUDO_TAG = 0x50534C   # "PSL": the third seed word of the pseudo-labelled stream (data.batch_at tag)


def to_device(T):
    return {k: (B.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in T.items()}


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def width_info(path, ds):
    """What config.json records of a --width-weights side file: path, sha256, the boxes of the training items by
    weight."""
    import hashlib
    from collections import Counter
    c = Counter(float(v) for it in ds.items for v in ds.width_weights[it["id"]])
    return {"file": str(Path(path).resolve()), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "boxes_by_weight": {str(k): n for k, n in sorted(c.items())}}


def pseudo_info(path, ds, ratio, weight, n_ps):
    """What config.json records of a --pseudo set: its index (path, sha256, the gate's params and counts) and how
    many of its images a step adds."""
    import hashlib
    idx = Path(path) / "index.json"
    info = json.loads(idx.read_text())
    return {"dir": str(Path(path).resolve()), "index_sha256": hashlib.sha256(idx.read_bytes()).hexdigest(),
            "frames": len(ds.items) if ds is not None else 0, "ratio": ratio, "weight": weight, "per_step": n_ps,
            "params": info.get("params"), "stats": info.get("stats"), "teacher": info.get("teacher")}


def build_parser():
    """The command line of a run (also read by course/tools/recipe_check.py, which compares a finished run's
    config.json with a recipe)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--parts", default="train", help="comma-separated index parts to train on")
    ap.add_argument("--val-parts", default="", help="comma-separated parts to evaluate on ('' = none)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="", help="checkpoint (.npz) to start from; its config.json sits next to it")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=int, default=CROP)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--c", type=int, default=32)
    ap.add_argument("--head-c", type=int, default=16)
    ap.add_argument("--levels", type=int, default=2)
    ap.add_argument("--skip", action="store_true")
    ap.add_argument("--seed", type=int, default=485)
    ap.add_argument("--xp", default=os.environ.get("HALISAHA_XP", "numpy"))
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-images", type=int, default=0, help="0 = all validation images")
    ap.add_argument("--eval-scales", default=",".join(str(v) for v in SCALES))
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--progress", default="")
    ap.add_argument("--engine", choices=("ref", "fast"), default="ref",
                    help="fast: course/engine's kernels, mixed precision (float16 activations, float32 master weights, "
                         "dynamic loss scale), batch norm + activation fused, one flat AdamW")
    ap.add_argument("--workers", type=int, default=-1,
                    help="-1: one generator for the whole run, batches made in this process (the runs of 29-30 Sep); "
                         ">= 0: each step's batch from its own generator seeded by (seed, step) "
                         "(course/centernet/data.BatchStream), made ahead by that many forked processes")
    ap.add_argument("--frames", default="", help="a frozen subset file (course/tools/frame_subsets.py): train on the "
                                                  "frames of its --frames-key subset only")
    ap.add_argument("--frames-key", default="100")
    ap.add_argument("--select", choices=("best", "none"), default="best",
                    help="best: keep the best AP50 on --val-parts as best.npz (the runs before 11 Oct); none: no "
                         "checkpoint is chosen, evaluations are logged only")
    ap.add_argument("--ema", default="", help="comma-separated EMA decays, e.g. 0.999,0.9998w (trailing w: the "
                                              "warm-up variant min(beta, (1 + n) / (10 + n))); '' = none")
    ap.add_argument("--bn-batches", type=int, default=100, help="training batches that re-estimate batch-norm "
                                                                   "statistics for an EMA (and --recal-last)")
    ap.add_argument("--recal-last", action="store_true", help="also write last_bn.npz: the last weights with "
                                                               "re-estimated batch-norm statistics")
    ap.add_argument("--prereg", default="", help="the preregistration this run belongs to (path@commit), kept in "
                                                 "config.json; it requires --select none")
    ap.add_argument("--motion", default="", help="data_tools/export_motion.py directory for --data: RGB + D input")
    ap.add_argument("--motion-drop", type=float, default=DROP_P, help="probability that a sample's D channel is "
                                                                       "zeroed in training (own generator)")
    ap.add_argument("--width-weights", default="", help="data_tools/box_sources.py side file: a weight per training "
                                                         "box on its t_r (width) loss term; '' = none")
    ap.add_argument("--giou", type=float, default=0.0,
                    help="weight of the GIoU loss on the decoded box (course/centernet/giou.py, "
                         "docs/prereg/A3-giou-egitim.md); 0 = none, the loss of the runs before 12 Oct bit for bit")
    ap.add_argument("--pseudo", default="", help="course/tools/pseudo_label.py output: pseudo-labelled frames added to "
                                                 "every step (self-training, docs/prereg/S1-L3-oz-egitim-uc-gorus.md)")
    ap.add_argument("--pseudo-ratio", type=float, default=0.5, help="share of a step's images that are pseudo-labelled")
    ap.add_argument("--pseudo-weight", type=float, default=0.5, help="lambda: the weight of the pseudo-labelled loss")
    ap.add_argument("--init-unlisted-legacy", action="store_true",
                    help="accept an --init of a run before 11 Oct (no provenance) whose hash is not one of the 1-3 Oct "
                         "baselines' (course/legacy_checkpoints.json), or a best.npz (chosen on a validation part); "
                         "recorded in the provenance")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.prereg and args.select != "none":   # a preregistered run reports its last step, never a chosen one
        raise SystemExit("--prereg needs --select none: a preregistered run chooses no checkpoint on --val-parts")

    B.use(args.xp)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    before = provenance.snapshot(out)   # .npz files already in --out are not this run's (course/provenance.py)
    rng = np.random.default_rng(args.seed)
    train = Dataset(args.data, args.parts.split(","), motion=args.motion or None, width_weights=args.width_weights or None)
    subset = None
    if args.frames:
        sub = json.loads(Path(args.frames).read_text())
        subset = {"file": args.frames, "key": args.frames_key, "sha1": sub.get("sha1"),
                  "frames": len(sub["subsets"][args.frames_key])}
        keep_frames(train, sub["subsets"][args.frames_key])
    val = Dataset(args.data, args.val_parts.split(","), motion=args.motion or None) if args.val_parts else None
    ps_ds, n_ps = None, 0
    if args.pseudo:   # self-training: a second dataset whose images a step appends to the labelled batch
        if args.motion:
            raise SystemExit("--pseudo with --motion: the pseudo-labelled frames carry no motion channel")
        if not 0.0 <= args.pseudo_ratio < 1.0:
            raise SystemExit("--pseudo-ratio must be in [0, 1)")
        n_ps = int(round(args.batch * args.pseudo_ratio / (1.0 - args.pseudo_ratio)))
        items = [it for it in json.loads((Path(args.pseudo) / "index.json").read_text())["items"]
                 if it["part"] == "pseudo"]
        if items and n_ps:
            ps_ds = Dataset(args.pseudo, ["pseudo"])
        else:     # the gate accepted nothing (or no image is added): the supervised run, bit for bit
            print(f"--pseudo {args.pseudo}: {len(items)} frames, {n_ps} per step: training without pseudo-labels",
                  flush=True)
            n_ps = 0
    in_ch = 3 + (N_EXTRA if args.motion else 0)
    try:   # a checkpoint of the product or of anything outside a course run is refused (course/provenance.py)
        init_prov = provenance.check_init(args.init, args.init_unlisted_legacy) if args.init else None
    except provenance.ForeignCheckpoint as e:
        raise SystemExit(str(e)) from None
    if args.init:
        init = Path(init_prov["path"])      # resolved: the file and the config.json check_init verified
        cfg = json.loads((init.parent / "config.json").read_text())["model"]
        model = build(cfg)
        model.load(init)
        if model.in_ch < in_ch:      # an RGB checkpoint fine-tuned with the motion channel: its column starts at 0
            model.widen(in_ch)
    else:
        model = CenterNet(c=args.c, head_c=args.head_c, levels=args.levels, skip=args.skip, seed=args.seed,
                          in_ch=in_ch)
    if model.in_ch != in_ch:
        raise SystemExit(f"the model takes {model.in_ch} input channels, the data gives {in_ch} (--motion)")
    model.to_backend()
    if args.crop % model.multiple:
        raise SystemExit(f"--crop {args.crop} is not a multiple of {model.multiple}")
    params = model.parameters()
    fast = args.engine == "fast"
    if fast:
        from course import engine
        from course.engine.optim import FlatAdamW
        engine.enable()
        engine.fuse(model)
        model.half()
        opt = FlatAdamW(params, lr=args.lr, weight_decay=args.wd, max_norm=CLIP)
    else:
        opt = AdamW(params, lr=args.lr, weight_decay=args.wd)
    sched = CosineSchedule(opt, args.steps, args.lr, warmup=args.warmup, min_lr=0.02 * args.lr)
    emas = []
    if args.ema:
        src = EMA_.sources_of(opt, params)
        emas = [EMA_.EMA(src, b, warmup=w) for b, w in EMA_.parse_specs(args.ema)]

    def recal_batches():  # the same args.bn_batches batches every time, apart from the training stream
        return (B.asarray(batch_at(train, args.seed, RECAL_STEP0 + k, args.batch, args.crop)[0])
                for k in range(args.bn_batches))
    write_json(out / "config.json", {"model": model.config, "args": vars(args), "params": model.num_params(),
                                     "data": {"root": str(train.root), "info": train.info, "train_images": len(train),
                                              "val_images": len(val) if val else 0, "subset": subset,
                                              "stream": "one generator" if args.workers < 0 else
                                              f"per-step generators, {args.workers} worker processes"},
                                     **({"motion": dict(train.motion_info, drop=args.motion_drop,
                                                        val=val.motion_info if val else None)} if args.motion else {}),
                                     **({"width_weights": width_info(args.width_weights, train)}
                                        if args.width_weights else {}),
                                     **({"pseudo": pseudo_info(args.pseudo, ps_ds, args.pseudo_ratio,
                                                               args.pseudo_weight, n_ps)} if args.pseudo else {})})

    provenance.stamp(out / "config.json", provenance.run_provenance(train.root, args.frames, init_prov))
    stream = BatchStream(train, args.seed, args.batch, args.crop, workers=args.workers) if args.workers >= 0 else None
    ps_stream = None
    if ps_ds is not None:   # its own generators (tag): the labelled stream above draws exactly as without --pseudo
        ps_stream = BatchStream(ps_ds, args.seed, n_ps, args.crop, workers=max(args.workers, 0), tag=PSEUDO_TAG)
    log = open(out / "log.jsonl", "a")
    loss_weights = {"giou": args.giou} if args.giou else None
    best, bad, t0, acc = -1.0, 0, time.time(), {}
    eval_scales = tuple(float(v) for v in args.eval_scales.split(","))
    for step in range(args.steps):
        lr = sched.apply(step)
        x, T = stream.next() if stream is not None else make_batch(train, rng, args.batch, args.crop)
        if args.motion and args.motion_drop > 0:
            x, _ = drop_channels(x, args.seed, step, args.motion_drop)
        if ps_stream is not None:
            n_lab = len(x)
            xp_, Tp = ps_stream.next()
            outp = model.forward(B.asarray(np.concatenate([x, xp_], axis=0)))
            loss, parts, dout = mixed_loss(outp, to_device(T), to_device(Tp), n_lab, args.pseudo_weight, loss_weights)
        else:
            outp = model.forward(B.asarray(x))
            loss, parts, dout = centernet_loss(outp, to_device(T), loss_weights)
        loss = float(loss)
        if not math.isfinite(loss):
            bad += 1
            if bad > MAX_BAD:
                raise SystemExit(f"step {step}: {bad} non-finite losses")
            continue
        if fast:  # the loss gradient times the loss scale; FlatAdamW clips, unscales and skips overflowed steps
            opt.zero_grad()
            dout *= opt.scale
            model.backward(dout)
            gnorm = opt.step()
        else:
            model.zero_grad()
            model.backward(dout)
            gnorm = clip_grad_norm(params, CLIP)
            opt.step()
        if emas and (math.isfinite(gnorm) or not fast):  # FlatAdamW skipped an overflowed step: nothing moved
            for e in emas:
                e.update()
        if math.isfinite(gnorm):  # a step the loss scale skipped (float16 overflow) is not averaged in
            for k, v in dict(parts, loss=loss, gnorm=gnorm).items():
                acc[k] = acc.get(k, 0.0) + v
            acc["_n"] = acc.get("_n", 0) + 1
        else:
            acc["skipped"] = acc.get("skipped", 0) + 1
        done = step + 1
        if done % args.log_every == 0 or done == args.steps:
            n, sk = acc.pop("_n", 0), acc.pop("skipped", 0)
            rec = {"step": done, "lr": lr, "sec_per_step": round((time.time() - t0) / done, 4),
                   **({k: round(v / n, 5) for k, v in acc.items()} if n else {})}
            if sk:
                rec["skipped_steps"] = sk
            acc = {}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if args.progress:
                write_json(args.progress, {"bitti": done, "toplam": args.steps})
        if val is not None and (done % args.eval_every == 0 or done == args.steps):
            s = evaluate(model, val, args.eval_images, eval_scales)
            model.save(out / "last.npz")
            ap50 = s["AP50"] if s["AP50"] is not None and math.isfinite(s["AP50"]) else -1.0
            if args.select == "best" and ap50 > best:   # no boxes in the validation images: AP is NaN, keep the last
                best = ap50
                model.save(out / "best.npz")
            rec = {"step": done, "eval": s, "best_AP50": best} if args.select == "best" else {"step": done, "eval": s}
            for e in emas:
                with EMA_.Averaged(model, e, recal_batches):
                    rec.setdefault("eval_ema", {})[e.tag] = evaluate(model, val, args.eval_images, eval_scales)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
    if stream is not None:
        stream.close()
    if ps_stream is not None:
        ps_stream.close()
    model.save(out / "last.npz")
    if args.select == "best" and not (out / "best.npz").is_file():
        model.save(out / "best.npz")
    extra = {}
    for e in emas + ([None] if args.recal_last else []):
        ta = time.time()
        with EMA_.Averaged(model, e, recal_batches) as a:
            name = f"{e.tag}.npz" if e is not None else "last_bn.npz"
            model.save(out / name)
        extra[name] = {"updates": e.n if e is not None else None, "bn_batches": a.n_batches,
                       "seconds": round(time.time() - ta, 1)}
    summary = {"steps": args.steps, "bad_steps": bad, "best_AP50": best, "seconds": round(time.time() - t0, 1)}
    if args.select != "best":
        summary = dict(summary, best_AP50=None, select="none")
    if extra:
        summary["averaged"] = extra
    write_json(out / "summary.json", summary)
    log.close()
    provenance.record_checkpoints(out / "config.json", out, before)


if __name__ == "__main__":
    main()
