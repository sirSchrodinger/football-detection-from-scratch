"""Tour on a CPU with made-up data: draw a small match, train the detector on it, track the players, score both.

    python -m examples.quickstart [--steps 400] [--seconds 6] [--out runs/quickstart]

Nothing is downloaded and only NumPy is needed. Everything that matters is the repository's own code: the CenterNet
detector with its hand-written backward passes (course/centernet), AP (course/eval), the ByteTrack-style tracker
(tracking/track), HOTA / IDF1 / MOTA (tracking/eval) and the PNG writer (course/io).

The players are little drawn figures, so the scores say that the code learns and tracks. They say nothing about real
football video. The numbers for that are in the README.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from course.centernet.data import Dataset, make_batch
from course.centernet.evaluate import detect_part, score
from course.centernet.loss import centernet_loss
from course.centernet.model import CenterNet
from course.io import png
from course.io.images import draw_boxes
from course.optim import AdamW, CosineSchedule, clip_grad_norm
from tracking.eval import mot
from tracking.track.tracker import track_sequence

W, H = 480, 272                 # both multiples of 8: the network needs no padding
FPS = 12
SHIRTS = np.array([[205, 40, 40], [235, 235, 225]], float)
COLOURS = [(255, 214, 0), (0, 229, 255), (255, 105, 180), (173, 255, 47), (255, 140, 0),
           (186, 85, 211), (127, 255, 212), (255, 99, 71), (135, 206, 250), (240, 230, 140)]


# ------------------------------------------------------------------------------------------- the made-up match
def pitch(rng):
    img = np.empty((H, W, 3), float)
    img[:] = (52, 118, 58)
    img[:, (np.arange(W) // 40) % 2 == 0] += 9
    img[34:37, 12:W - 12] = img[H - 14:H - 11, 12:W - 12] = 225
    img[34:H - 11, 12:15] = img[34:H - 11, W - 15:W - 12] = img[34:H - 11, W // 2 - 1:W // 2 + 2] = 225
    yy, xx = np.mgrid[:H, :W]
    r = np.hypot((xx - W / 2) / 1.6, yy - 146)
    img[(r > 33) & (r < 35.5)] = 225
    return img + rng.normal(0, 4, (H, W, 1))


def height(y_foot):
    """Players further up in the picture are further away, so they are smaller."""
    return 30 + 26 * (y_foot - 60) / (H - 70)


def draw_player(img, x, y_foot, team, step):
    """One figure with its feet at (x, y_foot); returns its box [x1, y1, x2, y2]."""
    h = height(y_foot)
    w = 0.40 * h
    yy, xx = np.mgrid[:H, :W]
    u, v = (xx + 0.5 - x) / w, (y_foot - yy - 0.5) / h              # u in [-0.5, 0.5], v = 0 feet ... 1 head
    img[(u / 0.8) ** 2 + (v * h / (0.2 * w)) ** 2 < 1] *= 0.6                                    # shadow
    s = 0.22 * np.sin(step)
    for side in (-1, 1):                                                                         # legs
        img[(np.abs(u - side * s * (1 - v / 0.45) - side * 0.12) < 0.11) & (v > 0) & (v < 0.45)] = (38, 38, 52)
    img[(np.abs(u) < 0.34) & (v > 0.42) & (v < 0.82)] = SHIRTS[team]
    img[(np.abs(np.abs(u) - 0.42) < 0.08) & (v > 0.45) & (v < 0.78)] = (214, 168, 134)           # arms
    img[(u * w) ** 2 + ((v - 0.91) * h) ** 2 < (0.095 * h) ** 2] = (196, 148, 116)               # head
    return [x - w / 2, y_foot - h, x + w / 2, y_foot]


def render(rng, x, y, step):
    """A frame and its boxes. Far players are drawn first, so near ones cover them."""
    img, boxes = pitch(rng), [None] * len(x)
    for k in np.argsort(y):
        boxes[k] = draw_player(img, x[k], y[k], k % 2, step[k])
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8), boxes


def walk(rng, n_players, n_frames):
    """Smooth random runs between points on the pitch: feet positions (n_frames, n_players, 2)."""
    lo, hi = np.array([40.0, 85.0]), np.array([W - 40.0, H - 22.0])
    pos, goal = rng.uniform(lo, hi, (n_players, 2)), rng.uniform(lo, hi, (n_players, 2))
    vel, out = np.zeros((n_players, 2)), []
    for _ in range(n_frames):
        d = goal - pos
        far = np.linalg.norm(d, axis=1, keepdims=True)
        goal = np.where(far < 15, rng.uniform(lo, hi, (n_players, 2)), goal)
        vel = 0.85 * vel + 0.15 * d / np.maximum(far, 1e-9) * (55.0 / FPS)
        pos = np.clip(pos + vel, lo, hi)
        out.append(pos.copy())
    return np.array(out)


def make_match(root, n_train, n_frames, n_players, seed):
    """Writes the array layout course/centernet reads (the one data_tools/coco_to_centernet.py makes)."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    items = []

    def add(part, k, x, y, step):
        img, boxes = render(rng, x, y, step)
        np.save(root / "images" / f"{part}_{k:04d}.npy", img)
        items.append({"file": f"images/{part}_{k:04d}.npy", "id": f"{part}_{k:04d}", "part": part, "width": W, "height": H,
                      "boxes": np.round(boxes, 2).tolist(), "occ": [0] * len(boxes), "ignore": [False] * len(boxes)})
    for k in range(n_train):                                     # training frames: players placed at random
        add("train", k, rng.uniform(30, W - 30, n_players), rng.uniform(80, H - 18, n_players), rng.uniform(0, 6, n_players))
    for k, p in enumerate(walk(rng, n_players, n_frames)):       # test frames: one continuous clip
        add("clip", k, p[:, 0], p[:, 1], 0.9 * k + np.arange(n_players))
    (root / "index.json").write_text(json.dumps({"source": "synthetic, examples/quickstart.py", "items": items}))


# ------------------------------------------------------------------------------------------- train, detect, track
def train(ds, steps, batch, crop, seed):
    rng = np.random.default_rng(seed)
    model = CenterNet(c=16, head_c=16, levels=3, skip=True, seed=seed)
    params = model.parameters()
    opt = AdamW(params, lr=4e-3, weight_decay=1e-4)
    sched = CosineSchedule(opt, steps, 4e-3, warmup=steps // 10, min_lr=1e-4)
    t0, losses = time.time(), []
    for step in range(steps):
        sched.apply(step)
        x, target = make_batch(ds, rng, batch, crop)
        loss, _, dout = centernet_loss(model.forward(x), target)
        model.zero_grad()
        model.backward(dout)                                     # every derivative in here is written by hand
        clip_grad_norm(params, 10.0)
        opt.step()
        losses.append(float(loss))
        if (step + 1) % max(1, steps // 5) == 0:
            print(f"  step {step + 1:4d}/{steps}  loss {np.mean(losses[-10:]):6.3f}  {time.time() - t0:5.1f} s", flush=True)
    return model


def picture(path, ds, tracks, frame, tail=18):
    """The clip's frame with each track's box and the path of its feet over the last frames."""
    img = np.array(ds.image(frame))
    for k, tid in enumerate(np.unique(tracks[tracks[:, 0] == frame, 1]).astype(int)):
        colour = COLOURS[k % len(COLOURS)]
        t = tracks[(tracks[:, 1] == tid) & (tracks[:, 0] <= frame) & (tracks[:, 0] > frame - tail)]
        feet = np.stack([t[:, 2] + t[:, 4] / 2, t[:, 3] + t[:, 5]], 1)
        for a, b in zip(feet, feet[1:]):
            n = int(np.abs(b - a).max()) + 1
            for q in a + (b - a) * np.linspace(0, 1, n + 1)[:, None]:
                cx, cy = int(q[0]), int(q[1])
                img[max(cy - 1, 0):cy + 1, max(cx - 1, 0):cx + 1] = colour
        x, y, w, h = t[-1, 2:6]
        img = draw_boxes(img, [[x, y, x + w, y + h]], color=colour, thickness=2)
    png.write(path, np.repeat(np.repeat(img, 2, axis=0), 2, axis=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seconds", type=float, default=6.0, help="length of the made-up clip")
    ap.add_argument("--players", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/quickstart")
    a = ap.parse_args(argv)
    out, t0 = Path(a.out), time.time()

    n_frames = int(a.seconds * FPS)
    print(f"1. drawing 40 training frames and a {n_frames}-frame clip with {a.players} players")
    make_match(out / "data", 40, n_frames, a.players, a.seed)
    tr, clip = Dataset(out / "data", ["train"]), Dataset(out / "data", ["clip"])

    print("2. training the detector from zero (NumPy, no autograd)")
    model = train(tr, a.steps, 8, 96, a.seed)

    print("3. detecting the players in the clip")
    res = detect_part(model, clip, scales=(1.0,))
    det = score(res)

    print("4. tracking them")
    rows = [[k, b[0], b[1], b[2] - b[0], b[3] - b[1], s] for k, (_, d) in enumerate(res) for b, s in zip(d["boxes"], d["scores"])]
    tracks = track_sequence(rows, frames=np.arange(len(clip)))
    gt = np.array([[k, i, b[0], b[1], b[2] - b[0], b[3] - b[1]] for k, it in enumerate(clip.items) for i, b in enumerate(it["boxes"])])
    m = mot.summary(mot.evaluate(gt, tracks))
    picture(out / "tracks.png", clip, tracks, len(clip) - 1)

    print(f"\ndetector on the clip   AP50 {det['AP50']:.3f}   mAP {det['mAP']:.3f}   ({det['gt_boxes']} boxes)")
    print(f"tracker on the clip    HOTA {m['HOTA']:.3f}   IDF1 {m['IDF1']:.3f}   MOTA {m['MOTA']:.3f}   "
          f"({m['pred_ids']} tracks for {m['gt_ids']} players)")
    print(f"picture                {out / 'tracks.png'}")
    print(f"done in {time.time() - t0:.0f} s. Drawn players, so these numbers only show that the code learns and tracks.")
    return det, m


if __name__ == "__main__":
    main()
