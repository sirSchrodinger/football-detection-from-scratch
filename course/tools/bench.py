"""Speed and memory of the hand-written layers and of full training steps.

Measures what sizing methods 3 and 4 needs: milliseconds per forward and
backward pass for representative convolution shapes, and images per second
of a complete training step (forward, loss, backward, AdamW) for the crop
classifier of method 3 and a stride-4 detector trunk for method 4, together
with the memory the step holds. Timing is the median over repetitions after
warm-up, with the device synchronised before every clock read, so queued GPU
kernels are counted.

    python -m course.tools.bench --backend cupy
    python -m course.tools.bench --backend numpy --mode quick    # CPU reference
"""
import argparse
import json
import os
import platform
import time

import numpy as np

from course import backend as B
from course import nn
from course.nn import losses as L
from course.optim import AdamW


def _clock():
    B.synchronize()
    return time.perf_counter()


def _pool():
    return B.xp.get_default_memory_pool() if B.name() == "cupy" else None


def _pool_reset():
    pool = _pool()
    if pool is not None:
        pool.free_all_blocks()


def _pool_mb():
    pool = _pool()
    return round(pool.total_bytes() / 2 ** 20, 1) if pool is not None else None


def _oom_errors():
    errs = (MemoryError,)
    if B.name() == "cupy":
        errs += (B.xp.cuda.memory.OutOfMemoryError,)
    return errs


def timed(fn, reps, warmup):
    """(median, min) seconds of fn() over `reps` runs after `warmup` runs."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = _clock()
        fn()
        ts.append(_clock() - t0)
    return float(np.median(ts)), min(ts)


def _input(shape, seed=0):
    return B.asarray(np.random.default_rng(seed).standard_normal(shape).astype(np.float32))


# ---- models whose training step is timed -------------------------------------------------

def m3_classifier():
    """Method 3: small CNN that classifies 64x32 candidate crops (player / not)."""
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, 1, 1, bias=False, seed=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, 1, 1, bias=False, seed=2), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, 1, 1, bias=False, seed=3), nn.BatchNorm2d(64), nn.ReLU(),
        nn.GlobalAvgPool2d(), nn.Linear(64, 2, seed=4))


def m4_trunk(c=32):
    """Method 4: single-shot trunk with a stride-4 output of 1 centre-heatmap
    channel and 4 box channels (down to stride 8, one upsampling back to 4)."""
    h = c // 2
    return nn.Sequential(
        nn.Conv2d(3, h, 3, 2, 1, bias=False, seed=1), nn.BatchNorm2d(h), nn.SiLU(),
        nn.Conv2d(h, c, 3, 2, 1, bias=False, seed=2), nn.BatchNorm2d(c), nn.SiLU(),
        nn.Conv2d(c, c, 3, 1, 1, bias=False, seed=3), nn.BatchNorm2d(c), nn.SiLU(),
        nn.Conv2d(c, 2 * c, 3, 2, 1, bias=False, seed=4), nn.BatchNorm2d(2 * c), nn.SiLU(),
        nn.Conv2d(2 * c, 2 * c, 3, 1, 1, bias=False, seed=5), nn.BatchNorm2d(2 * c), nn.SiLU(),
        nn.Upsample(2),
        nn.Conv2d(2 * c, c, 3, 1, 1, bias=False, seed=6), nn.BatchNorm2d(c), nn.SiLU(),
        nn.Conv2d(c, 5, 1, seed=7))


def ce_loss(n):
    y = B.asarray(np.random.default_rng(1).integers(0, 2, n))
    return lambda out: L.softmax_cross_entropy(out, y)


def det_loss(out_shape):
    """Focal loss on the heatmap channel + smooth L1 on the box channels; the
    targets are random (only the cost of the step is measured here)."""
    rng = np.random.default_rng(2)
    N, _, h, w = out_shape
    heat_t = B.asarray((rng.uniform(size=(N, h, w)) < 0.002).astype(np.float32))
    box_t = B.asarray(rng.uniform(0, 4, (N, 4, h, w)).astype(np.float32))
    n_pos = max(1.0, float(B.to_numpy(heat_t).sum()))
    xp = B.xp

    def loss(out):
        lf, gf = L.sigmoid_focal_loss(out[:, 0], heat_t, normalizer=n_pos)
        lb, gb = L.smooth_l1(out[:, 1:], box_t)
        return lf + lb, xp.concatenate([gf[:, None], gb], axis=1)
    return loss


# ---- configurations ----------------------------------------------------------------------

def configs(mode):
    if mode == "dry":
        layers = [("conv 3->8 k3 s2", lambda: nn.Conv2d(3, 8, 3, 2, 1, bias=False), (1, 3, 16, 24)),
                  ("maxpool 2x2", lambda: nn.MaxPool2d(2), (1, 4, 8, 8))]
        steps = [("M3 crop classifier", m3_classifier, (8, 3, 64, 32), "ce"),
                 ("M4 trunk c=8", lambda: m4_trunk(8), (1, 3, 32, 48), "det")]
        return layers, steps, 1, 0
    layers = [
        ("conv 3->16 k3 s2", lambda: nn.Conv2d(3, 16, 3, 2, 1, bias=False), (8, 3, 544, 960)),
        ("conv 16->32 k3 s2", lambda: nn.Conv2d(16, 32, 3, 2, 1, bias=False), (8, 16, 272, 480)),
        ("conv 32->32 k3 s1", lambda: nn.Conv2d(32, 32, 3, 1, 1, bias=False), (8, 32, 136, 240)),
        ("conv 32->64 k3 s2", lambda: nn.Conv2d(32, 64, 3, 2, 1, bias=False), (8, 32, 136, 240)),
        ("conv 64->64 k3 s1", lambda: nn.Conv2d(64, 64, 3, 1, 1, bias=False), (8, 64, 68, 120)),
        ("conv 64->64 k1", lambda: nn.Conv2d(64, 64, 1, bias=False), (8, 64, 68, 120)),
        ("maxpool 2x2", lambda: nn.MaxPool2d(2), (8, 32, 136, 240)),
        ("batchnorm2d 32", lambda: nn.BatchNorm2d(32), (8, 32, 136, 240)),
    ]
    steps = [
        ("M3 crop classifier", m3_classifier, (256, 3, 64, 32), "ce"),
        ("M3 crop classifier", m3_classifier, (1024, 3, 64, 32), "ce"),
        ("M4 trunk c=32", lambda: m4_trunk(32), (16, 3, 288, 512), "det"),
        ("M4 trunk c=32", lambda: m4_trunk(32), (8, 3, 544, 960), "det"),
        ("M4 trunk c=64", lambda: m4_trunk(64), (8, 3, 544, 960), "det"),
        ("M4 trunk c=32", lambda: m4_trunk(32), (2, 3, 1088, 1920), "det"),
        # larger settings, up to what 16 GB holds (out-of-memory is recorded, not fatal)
        ("M3 crop classifier", m3_classifier, (4096, 3, 64, 32), "ce"),
        ("M4 trunk c=32", lambda: m4_trunk(32), (32, 3, 288, 512), "det"),
        ("M4 trunk c=64", lambda: m4_trunk(64), (16, 3, 544, 960), "det"),
        ("M4 trunk c=96", lambda: m4_trunk(96), (8, 3, 544, 960), "det"),
        ("M4 trunk c=32", lambda: m4_trunk(32), (8, 3, 1088, 1920), "det"),
        ("M4 trunk c=64", lambda: m4_trunk(64), (4, 3, 1088, 1920), "det"),
    ]
    if mode == "quick":  # CPU reference: the same models, small batches
        layers = [(n, f, (1,) + s[1:]) for n, f, s in layers]
        steps = [("M3 crop classifier", m3_classifier, (256, 3, 64, 32), "ce"),
                 ("M4 trunk c=32", lambda: m4_trunk(32), (2, 3, 288, 512), "det")]
        return layers, steps, 3, 1
    return layers, steps, 10, 2


def bench_layer(name, make, shape, reps, warmup):
    _pool_reset()
    layer = make()
    x = _input(shape)
    out = layer.forward(x)
    dout = _input(out.shape, seed=1)
    fwd, _ = timed(lambda: layer.forward(x), reps, warmup)

    def fb():
        layer.forward(x)
        layer.zero_grad()
        layer.backward(dout)
    fb_t, _ = timed(fb, reps, warmup)
    row = {"kind": "layer", "name": name, "shape": list(shape), "fwd_ms": round(fwd * 1e3, 3),
           "bwd_ms": round(max(fb_t - fwd, 0.0) * 1e3, 3), "pool_mb": _pool_mb()}
    W = getattr(layer, "W", None)
    if W is not None and hasattr(W, "data"):
        F, C, kh, kw = W.data.shape
        flops = 2.0 * out.size * C * kh * kw          # multiply-adds of the forward GEMM
        row["fwd_gflops"] = round(flops / fwd / 1e9, 1)
        row["fwd_bwd_gflops"] = round(3 * flops / fb_t / 1e9, 1)   # backward = two GEMMs of the same size
    return row


def bench_step(name, make, shape, kind, reps, warmup):
    _pool_reset()
    model = make()
    opt = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    x = _input(shape)
    out_shape = model.forward(x).shape
    loss_fn = ce_loss(shape[0]) if kind == "ce" else det_loss(out_shape)

    def step():
        out = model.forward(x)
        loss, g = loss_fn(out)
        model.zero_grad()
        model.backward(g)
        opt.step()
    med, best = timed(step, reps, warmup)
    return {"kind": "step", "name": name, "shape": list(shape), "params": int(model.num_params()),
            "step_ms": round(med * 1e3, 2), "best_ms": round(best * 1e3, 2),
            "img_per_s": round(shape[0] / med, 1), "pool_mb": _pool_mb()}


def run(backend="cupy", mode="full", progress=None):
    """Run every configuration; returns (environment dict, list of rows).
    progress(i) is called after each configuration."""
    B.use(backend)
    layers, steps, reps, warmup = configs(mode)
    env = {"backend": B.name(), "mode": mode, "host": platform.node(), "numpy": np.__version__,
           "reps": reps, "warmup": warmup, "loadavg": os.getloadavg()}
    if B.name() == "cupy":
        props = B.xp.cuda.runtime.getDeviceProperties(0)
        env["gpu"] = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
        env["cupy"] = B.xp.__version__
        env["cuda_runtime"] = B.xp.cuda.runtime.runtimeGetVersion()
        free, total = B.xp.cuda.runtime.memGetInfo()
        env["mem_free_mb"], env["mem_total_mb"] = free // 2 ** 20, total // 2 ** 20
    rows = []
    jobs = [("layer",) + c for c in layers] + [("step",) + c for c in steps]
    for i, job in enumerate(jobs, 1):
        try:
            if job[0] == "layer":
                rows.append(bench_layer(*job[1:], reps, warmup))
            else:
                rows.append(bench_step(*job[1:], reps, warmup))
        except _oom_errors() as e:
            rows.append({"kind": job[0], "name": job[1], "shape": list(job[-2] if job[0] == "step" else job[-1]),
                         "error": f"out of memory: {str(e)[:120]}"})
        print(json.dumps(rows[-1]), flush=True)
        if progress:
            progress(i, len(jobs))
    return env, rows


def markdown(env, rows):
    lines = [f"backend `{env['backend']}`" + (f" on {env.get('gpu')} (cupy {env.get('cupy')})" if env.get("gpu") else "")
             + f", median of {env['reps']} runs after {env['warmup']} warm-up, host load {env['loadavg'][0]:.1f}", ""]
    lr = [r for r in rows if r["kind"] == "layer"]
    if lr:
        lines += ["| layer | input (N,C,H,W) | forward ms | backward ms | forward GFLOP/s | pool MB |",
                  "|---|---|---|---|---|---|"]
        for r in lr:
            if "error" in r:
                lines.append(f"| {r['name']} | {tuple(r['shape'])} | {r['error']} | | | |")
            else:
                lines.append(f"| {r['name']} | {tuple(r['shape'])} | {r['fwd_ms']} | {r['bwd_ms']} | "
                             f"{r.get('fwd_gflops', '')} | {r['pool_mb'] if r['pool_mb'] is not None else ''} |")
        lines.append("")
    sr = [r for r in rows if r["kind"] == "step"]
    if sr:
        lines += ["| training step (fwd + loss + bwd + AdamW) | input (N,C,H,W) | params | ms / step | images / s | pool MB |",
                  "|---|---|---|---|---|---|"]
        for r in sr:
            if "error" in r:
                lines.append(f"| {r['name']} | {tuple(r['shape'])} | | {r['error']} | | |")
            else:
                lines.append(f"| {r['name']} | {tuple(r['shape'])} | {r['params']:,} | {r['step_ms']} | "
                             f"{r['img_per_s']} | {r['pool_mb'] if r['pool_mb'] is not None else ''} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cupy", choices=["numpy", "cupy"])
    ap.add_argument("--mode", default="full", choices=["full", "quick", "dry"])
    ap.add_argument("--out", default=None, help="JSON output (default course/reports/bench_<backend>.json)")
    args = ap.parse_args()
    env, rows = run(args.backend, args.mode)
    out = args.out or f"course/reports/bench_{args.backend}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({"env": env, "rows": rows}, f, indent=1)
    print(markdown(env, rows))


if __name__ == "__main__":
    main()
