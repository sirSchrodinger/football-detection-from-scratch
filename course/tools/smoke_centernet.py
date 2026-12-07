"""GPU smoke test for method 4, run at the head of a GPU queue job before any long training.

The CuPy path of the training step had never run when the jobs were queued, and a device-only
error (a scatter that overwrites instead of adding, a view that is silently a copy) would train a
broken model for hours. Before training:

  1. parity: one fixed small batch - real crops of the training data plus one synthetic image in
     which two players share a centre cell, so that the accumulating scatter of the loss is
     exercised - goes through forward, loss and backward on the reference backend (NumPy) and on
     the device (CuPy), from the same weights. Compared per tensor, as
         err = max |device - reference| / max |reference|:
     the loss, the loss's gradient w.r.t. the network output (per output channel) and every
     parameter gradient. In float64, where both backends agree to ~1e-12 (course/tests/
     test_backend.py) and a logic error shows at O(1): tolerance TOL64. In float32, the training
     precision, where summation order alone moves the last digits: tolerance TOL32. The scatter
     primitive itself is also compared on indices with repeats.
  2. fitting: N_FIT AdamW steps on the device on that one batch. Every loss must be finite and the
     mean of the last five below FALL times the mean of the first five (a working step fits one
     batch; a broken one does not).
  3. timing: N_TIME real training steps (fresh batches of the run's batch and crop size, after
     two warm-up steps that compile the device kernels): the mean seconds per step.

Writes a JSON report (--out); the process exits 1 when 1 or 2 fails, with the reason in "failed".

    python -m course.tools.smoke_centernet --data <export dir> --out smoke.json [--device cupy]
"""
import argparse
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np

from course import backend as B
from course.centernet import loss as CL
from course.centernet.data import CROP, Dataset, make_batch, sample_crop
from course.centernet.decode import to_input
from course.centernet.model import R, CenterNet, build
from course.centernet.targets import batch_targets, image_targets
from course.optim import AdamW, clip_grad_norm

TOL64 = 1e-7
TOL32 = 3e-2
N_FIT, FIT_LR, FALL = 20, 5e-3, 0.8
N_TIME, N_WARM = 10, 2
SEED = 485


class NoHook:
    """The default hook: nothing around the device side (tests pass a broken stand-in instead)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def synthetic_shared_cell(size, rng):
    """A noise image with two players whose centres fall in the same output cell."""
    img = rng.uniform(40, 200, (size, size, 3)).astype(np.float32)
    c = size / 2 + 0.5
    boxes = np.array([[c - 9, c - 21, c + 9, c + 21], [c - 8, c - 18, c + 8, c + 18]])
    t = image_targets(boxes, None, None, None, size // R, size // R)
    assert len({tuple(v) for v in t["cells"]}) == 1
    return to_input(img), t


def fixed_batch(ds, n_real, size, seed=SEED):
    """(x, T) as NumPy: n_real crops of the dataset and one shared-cell synthetic image."""
    rng = np.random.default_rng(seed)
    xs, per = [], []
    for _ in range(n_real):
        crop, b, ign, occ, pose = sample_crop(ds, int(rng.integers(len(ds))), rng, size)
        xs.append(to_input(crop))
        per.append(image_targets(b, ign, occ, pose, size // R, size // R))
    x_syn, t_syn = synthetic_shared_cell(size, rng)
    xs.append(x_syn)
    per.append(t_syn)
    return np.stack(xs), batch_targets(per)


def on_device(T):
    return {k: (B.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in T.items()}


def one_pass(cfg, state, x, T, dtype):
    """Forward, loss, backward on the current backend; everything returned as NumPy."""
    m = build(cfg)
    m.load_state_dict(state)
    m.astype(dtype).to_backend().train()
    out = m.forward(B.asarray(x.astype(dtype)))
    loss, parts, dout = CL.centernet_loss(out, on_device({k: (v.astype(dtype) if isinstance(v, np.ndarray)
                                                               and v.dtype.kind == "f" else v)
                                                           for k, v in T.items()}))
    m.zero_grad()
    m.backward(dout)
    return {"loss": float(loss), "parts": parts, "dout": B.to_numpy(dout),
            "grads": {k: B.to_numpy(p.grad) for k, p in m.named_parameters()}}


def rel_err(dev, ref):
    ref, dev = np.asarray(ref, np.float64), np.asarray(dev, np.float64)
    scale = float(np.abs(ref).max()) if ref.size else 0.0
    diff = float(np.abs(dev - ref).max()) if ref.size else 0.0
    return diff / scale if scale > 0 else diff


def scatter_check(device):
    """The loss's scatter on the device vs NumPy's add.at, with repeated indices."""
    rng = np.random.default_rng(1)
    idx = (rng.integers(0, 2, 50), rng.integers(0, 3, 50), rng.integers(0, 4, 50))
    vals = rng.standard_normal(50)
    ref = np.zeros((2, 3, 4))
    np.add.at(ref, idx, vals)
    B.use(device)
    got = B.xp.zeros((2, 3, 4))
    CL.scatter_add(B.xp, got, tuple(B.asarray(i) for i in idx), B.asarray(vals))
    got = B.to_numpy(got)
    B.use("numpy")
    return rel_err(got, ref)


def parity(cfg, state, x, T, device, dtype, hook):
    B.use("numpy")
    ref = one_pass(cfg, state, x, T, dtype)
    with hook():
        B.use(device)
        try:
            dev = one_pass(cfg, state, x, T, dtype)
        finally:
            B.use("numpy")
    errs = {"loss": abs(dev["loss"] - ref["loss"]) / max(abs(ref["loss"]), 1e-30)}
    for c in range(ref["dout"].shape[1]):
        errs[f"dout[{c}]"] = rel_err(dev["dout"][:, c], ref["dout"][:, c])
    for k in ref["grads"]:
        errs[f"grad {k}"] = rel_err(dev["grads"][k], ref["grads"][k])
    worst = max(errs, key=errs.get)
    return {"worst": worst, "worst_err": errs[worst], "loss_ref": ref["loss"], "loss_dev": dev["loss"],
            "errors": {k: float(f"{v:.3g}") for k, v in errs.items()}}


def fit_one_batch(cfg, state, x, T, device, hook, steps=N_FIT, lr=FIT_LR):
    losses = []
    with hook():
        B.use(device)
        try:
            m = build(cfg)
            m.load_state_dict(state)
            m.to_backend().train()
            opt = AdamW(m.parameters(), lr=lr, weight_decay=0.0)
            xd, Td = B.asarray(x), on_device(T)
            for _ in range(steps):
                out = m.forward(xd)
                loss, _, dout = CL.centernet_loss(out, Td)
                losses.append(float(loss))
                m.zero_grad()
                m.backward(dout)
                clip_grad_norm(m.parameters(), 10.0)
                opt.step()
        finally:
            B.use("numpy")
    return losses


def time_steps(cfg, ds, device, batch, crop, n=N_TIME, warm=N_WARM):
    rng = np.random.default_rng(SEED + 1)
    B.use(device)
    try:
        m = build(cfg).to_backend().train()
        opt = AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        times = []
        for k in range(warm + n):
            t0 = time.perf_counter()
            x, T = make_batch(ds, rng, batch, crop)
            out = m.forward(B.asarray(x))
            loss, _, dout = CL.centernet_loss(out, on_device(T))
            m.zero_grad()
            m.backward(dout)
            clip_grad_norm(m.parameters(), 10.0)
            opt.step()
            float(loss)                     # waits for the device
            if k >= warm:
                times.append(time.perf_counter() - t0)
    finally:
        B.use("numpy")
    return float(np.mean(times)), [round(t, 3) for t in times]


def header_check(device):
    """CuPy compiles its kernels at run time (NVRTC) and needs the CUDA toolkit headers for that; a
    missing CUDA_PATH made the first real run fail inside the scatter (29 Sep 22:14). Checked on the
    CPU, before anything touches the card."""
    if device != "cupy":
        return
    from cupy._core import core
    core.assemble_cupy_compiler_options(())


def run_smoke(data, parts=("train",), device="cupy", n_real=3, size=128, batch=32, crop=CROP,
              model_cfg=None, hook=None, time_it=True):
    hook = hook or NoHook
    with hook():
        header_check(device)
    cfg = dict({"c": 32, "head_c": 16, "levels": 2, "skip": False, "seed": SEED}, **(model_cfg or {}))
    B.use("numpy")
    ds = Dataset(data, list(parts))
    state = CenterNet(**cfg).state_dict()
    x, T = fixed_batch(ds, n_real, size)
    rep = {"device": device, "model": cfg, "batch_images": int(x.shape[0]), "crop": size,
           "shared_cell_players": 2, "failed": None}
    with hook():
        rep["scatter_err"] = scatter_check(device)
    if not rep["scatter_err"] <= TOL64:
        rep["failed"] = f"scatter on {device}: error {rep['scatter_err']:.3g} > {TOL64}"
        return rep
    for name, dtype, tol in (("float64", np.float64, TOL64), ("float32", np.float32, TOL32)):
        p = parity(cfg, state, x, T, device, dtype, hook)
        rep[f"parity_{name}"] = p
        if not p["worst_err"] <= tol:
            rep["failed"] = f"parity {name}: {p['worst']} differs by {p['worst_err']:.3g} (tolerance {tol})"
            return rep
    losses = fit_one_batch(cfg, state, x, T, device, hook)
    first, last = float(np.mean(losses[:5])), float(np.mean(losses[-5:]))
    rep["fit"] = {"losses": [round(v, 5) for v in losses], "first5": first, "last5": last, "ratio": last / first}
    if not all(math.isfinite(v) for v in losses):
        rep["failed"] = "fitting one batch: a non-finite loss"
        return rep
    if not last < FALL * first:
        rep["failed"] = f"fitting one batch: the loss did not fall ({first:.4g} -> {last:.4g}, need < {FALL} x)"
        return rep
    if time_it:
        with hook():
            sec, times = time_steps(cfg, Dataset(data, list(parts)), device, batch, crop)
        rep["timing"] = {"batch": batch, "crop": crop, "sec_per_step": round(sec, 4), "steps": times}
    return rep


def main(argv=None, hook=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--parts", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cupy")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=int, default=CROP)
    ap.add_argument("--no-timing", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    try:
        rep = run_smoke(args.data, args.parts.split(","), args.device, batch=args.batch, crop=args.crop,
                        hook=hook, time_it=not args.no_timing)
    except Exception as e:           # the reason in one line (SMOKE_FAILED), the traceback in the report
        first = (str(e).strip().splitlines() or [""])[0]
        rep = {"device": args.device, "failed": f"{type(e).__name__}: {first}".rstrip(": "),
               "traceback": traceback.format_exc()}
        traceback.print_exc()
    rep["seconds"] = round(time.time() - t0, 1)
    tmp = Path(args.out + ".tmp")
    tmp.write_text(json.dumps(rep, indent=1))
    os.replace(tmp, args.out)
    print(json.dumps({k: rep.get(k) for k in ("device", "failed", "scatter_err", "fit", "timing")}, default=str))
    return 1 if rep["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
