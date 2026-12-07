"""Method-3 scoring (course/proposals/evaluate.py, detect.py) and the tools end to end on synthetic frames:
windows -> labels -> course.tools.train_m3 -> course.tools.eval_m3, on the CPU."""
import json
import math

import numpy as np
import pytest

from course.eval.ap import coco_map
from course.hog.prior import CameraPrior
from course.proposals import detect as D
from course.proposals.evaluate import aps_of, bootstrap, metrics, per_frame_matches, proposal_recall
from course.proposals.labels import assign
from course.proposals.windows import geometry_windows


def items_and_dets(seed=0, n=6):
    rng = np.random.default_rng(seed)
    items, dets = [], []
    for k in range(n):
        g = rng.uniform(0, 200, (5, 2))
        gt = np.c_[g, g + rng.uniform(10, 40, (5, 2))]
        items.append({"id": f"v{k % 3}_cam0_t{k}", "venue": f"v{k % 3}", "boxes": gt.tolist(), "occ": [0, 0, 1, 2, 0],
                      "ignore": [False, False, False, False, True]})
        d = np.r_[gt[:4] + rng.normal(0, 2, (4, 4)), rng.uniform(0, 200, (6, 4))]
        d[:, 2:] = np.maximum(d[:, 2:], d[:, :2] + 5)
        dets.append({"boxes": d, "scores": rng.uniform(0, 1, len(d))})
    return items, dets


def test_per_frame_matching_gives_coco_map_on_the_identity_resample():
    items, dets = items_and_dets()
    gts = [np.asarray(it["boxes"]) for it in items]
    ign = [np.asarray(it["ignore"]) for it in items]
    ref = coco_map([(d["boxes"], d["scores"]) for d in dets], gts, gt_ignore=ign)
    a50, amap = aps_of(per_frame_matches(items, dets), list(range(len(items))))
    assert abs(a50 - ref["AP50"]) < 1e-12 and abs(amap - ref["mAP"]) < 1e-12
    ci = bootstrap(items, dets, "venue", n=200)
    assert ci["n_units"] == 3 and ci["AP50"][0] <= ref["AP50"] <= ci["AP50"][1]


def test_ground_truth_as_detections_scores_one():
    items, _ = items_and_dets()
    dets = [{"boxes": np.asarray(it["boxes"]), "scores": np.linspace(1, 0.5, 5)} for it in items]
    m = metrics(items, dets)
    assert m["AP50"] == pytest.approx(1.0) and m["mAP"] == pytest.approx(1.0)
    assert m["occ2_ignored"]["gt_boxes"] == 3 * len(items)


def test_proposal_recall_counts():
    items, _ = items_and_dets(n=2)
    props = [np.asarray(it["boxes"])[:2] for it in items]          # the first two players exactly
    r = proposal_recall(items, props)
    assert r["iou0.5"]["all"]["n"] == 6 and r["iou0.5"]["all"]["recall"] == pytest.approx(4 / 6)
    assert r["iou0.5"]["occ2"]["recall"] == 0.0 and r["proposals_per_frame"]["mean"] == 2


def test_decode_thresholds_clips_and_suppresses():
    P = np.array([[0, 0, 10, 20], [1, 0, 11, 20], [50, 50, 60, 70], [-5, 0, 5, 20]], float)
    p = np.array([0.9, 0.8, 0.02, 0.7])
    d = np.zeros((4, 4))
    out = D.decode(P, p, d, np.zeros(4), np.ones(4), 100, 100)
    assert len(out["scores"]) == 2                                # one of the twins, and the clipped one
    assert out["boxes"][:, 0].min() >= 0 and out["scores"].tolist() == [0.9, 0.7]


# ---------------------------------------------------------------- end to end

H, W = 96, 144


def prior():
    b = math.log(48 / 18)
    return CameraPrior([math.log(18) + b / 2, b, 0, 0, 0, 0], W, H, 0.05)


def synth_frame(rng, p, n_players):
    img = np.zeros((H, W, 3), np.float32)
    img[..., 1] = 110 + 15 * ((np.arange(W) // 24) % 2)[None, :]
    img[..., 0], img[..., 2] = 50, 45
    img += rng.normal(0, 6, img.shape)
    for _ in range(2):                                             # distractors: pitch lines
        y = int(rng.uniform(5, H - 5))
        img[y:y + 2, :] = 230
    boxes = []
    for _ in range(n_players):
        for _ in range(50):
            xf, yf = rng.uniform(12, W - 12), rng.uniform(36, H - 1)
            h = float(p.h(xf, yf)) * math.exp(rng.normal(0, 0.05))
            w = 0.42 * h
            b = [xf - w / 2, yf - h, xf + w / 2, yf]
            if all(min(b[2], c[2]) - max(b[0], c[0]) < 0 or min(b[3], c[3]) - max(b[1], c[1]) < 0 for c in boxes):
                break
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        shirt = rng.uniform(0, 255, 3)
        img[y1:y1 + max(2, (y2 - y1) // 6), x1 + (x2 - x1) // 4:x2 - (x2 - x1) // 4] = (230, 180, 150)   # head
        img[y1 + (y2 - y1) // 6:y1 + (y2 - y1) // 2, x1:x2] = shirt                                        # shirt
        img[y1 + (y2 - y1) // 2:y2, x1 + 1:x2 - 1] = 30                                                    # legs
        boxes.append([x1, y1, x2, y2])
    return np.clip(img, 0, 255).astype(np.uint8), boxes


def make_dataset(tmp_path, n_train=8, n_val=2, seed=0):
    rng = np.random.default_rng(seed)
    p = prior()
    data, props = tmp_path / "data", tmp_path / "props"
    (data / "images").mkdir(parents=True)
    (props / "frames").mkdir(parents=True)
    wb, ws = geometry_windows(p, W, H, fx=0.5, fy=0.25, kappa=0.42)
    items = []
    for k in range(n_train + n_val):
        part = "train" if k < n_train else "val"
        img, boxes = synth_frame(rng, p, int(rng.integers(3, 6)))
        fid = f"9{k % 3}_cam0_t{k}.0"
        np.save(data / "images" / f"{fid}.npy", img)
        it = {"file": f"images/{fid}.npy", "id": fid, "part": part, "venue": f"venue{k % 3}", "width": W, "height": H,
              "boxes": boxes, "occ": [0] * len(boxes), "ignore": [False] * len(boxes), "image_id": k + 1}
        extra = {}
        if part == "train":
            lab, match, best = assign(wb, boxes)
            extra = {"label": lab, "match": match, "iou": best}
        np.savez(props / "frames" / f"{fid}.npz", boxes=wb, src=np.zeros(len(wb), np.int8), scale=ws, **extra)
        items.append(it)
    (data / "index.json").write_text(json.dumps({"items": items}))
    return data, props


def test_end_to_end_on_synthetic_frames(tmp_path):
    from course.tools import eval_m3, train_m3
    data, props = make_dataset(tmp_path)
    common = ["--data", str(data), "--props", str(props), "--batch", "32", "--frames", "4", "--lr", "3e-3",
              "--warmup", "10", "--log-every", "50", "--xp", "numpy"]
    train_m3.main(common + ["--out", str(tmp_path / "run"), "--steps", "200"])
    train_m3.main(common + ["--out", str(tmp_path / "run0"), "--steps", "1"])
    res = eval_m3.evaluate_run(tmp_path / "run", data, props, "val", boot=50)
    res0 = eval_m3.evaluate_run(tmp_path / "run0", data, props, "val", boot=50)
    trained, raw, untrained = res["with_regression"], res["without_regression"], res0["with_regression"]
    # deterministic (fixed seeds); on 11 Oct: AP50 0.79, AP[.5:.95] 0.65 with the box head, 0.17 without it
    assert trained["AP50"] >= 0.7, trained["AP50"]
    assert trained["mAP"] >= raw["mAP"] + 0.2                       # the box head moves the windows onto the players
    assert untrained["AP50"] < trained["AP50"] - 0.3                # negative control: one step learns nothing
    pred = json.loads((tmp_path / "run" / "eval_val" / "predictions.json").read_text())
    assert {d["image_id"] for d in pred} <= {9, 10} and all(len(d["bbox"]) == 4 for d in pred)
    cfg = json.loads((tmp_path / "run" / "config.json").read_text())
    assert cfg["params"] == 28446 and cfg["proposals"]["player"] > 0
