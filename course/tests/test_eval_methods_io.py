"""course/tools/eval_methods.py's input side: the run format and its refusals (no record, a skipped or foreign
frame, a test frame, a checkpoint chosen on the scored frames), the COCO adapter for methods 2 and 4, and the
command line end to end on synthetic files."""
import json

import numpy as np
import pytest

from course.tools import eval_methods as em

FRAMES = ["111_cam0_t00010.0", "111_cam0_t00020.0", "222_cam1_t00030.0"]
TEST_IDS = {"venueA_alt1c0_t001.00"}


def write_gt(path, frames=FRAMES, boxes=None):
    boxes = boxes or {0: [[10, 10, 30, 70]], 1: [[50, 20, 70, 90], [100, 20, 120, 60]], 2: []}
    images = [{"id": k + 1, "file_name": f"{f}.jpg", "frame_id": f, "venue": f"venue-{f[:3]}", "width": 1280,
               "height": 720} for k, f in enumerate(frames)]
    ann = [{"id": n + 1, "image_id": k + 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "iscrowd": 0}
           for n, (k, b) in enumerate((k, b) for k, bs in boxes.items() for b in bs)]
    path.write_text(json.dumps({"images": images, "annotations": ann, "categories": [{"id": 0}]}))
    return path


def write_run(path, method="m", seed=0, selection="fixed", frames=FRAMES, dets=None, record=None):
    dets = dets if dets is not None else {FRAMES[0]: ([[10, 10, 30, 70]], [0.9]), FRAMES[1]: ([[50, 20, 70, 90]], [0.8])}
    rec = dict({"method": method, "seed": seed, "selection": selection, "frames": frames}, **(record or {}))
    path.write_text(em.run_lines(rec, {f: (np.asarray(b, float), np.asarray(s, float)) for f, (b, s) in dets.items()}))
    return path


def test_round_trip_and_frame_order(tmp_path):
    gt = em.load_gt(write_gt(tmp_path / "gt.json"), test_ids=TEST_IDS)
    runs = em.load_runs([write_run(tmp_path / "a.jsonl")], gt, test_ids=TEST_IDS)
    (b0, s0), (b1, s1), (b2, s2) = runs[("m", 0)]["dets"]
    assert b0.tolist() == [[10, 10, 30, 70]] and s1.tolist() == [0.8] and b2.shape == (0, 4)  # frame 3: none
    assert gt["venues"] == ["venue-111", "venue-111", "venue-222"]
    res = em.score_runs(runs, gt, boot=0)
    assert res["methods"]["m"]["recall50"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("text, why", [
    ('{"frame_id": "x", "box": [0, 0, 1, 1], "score": 1}\n', "before the run record"),
    ("", "no run record"),
    ('{"run": {"method": "m", "seed": 0, "selection": "fixed", "frames": []}}\n' * 2, "second run record"),
    ('{"run": {"method": "m", "seed": 0, "selection": "best", "frames": []}}\n', "selection optimism"),
    ('{"run": {"method": "m", "seed": 0, "frames": []}}\n', "no 'selection'"),
    ('{"run": {"method": "m", "seed": 0, "selection": "fixed", "frames": ["a"]}}\n'
     '{"frame_id": "a", "box": [0, 0, 1, 1], "score": 1, "method": "other", "seed": 0}\n', "differ"),
    ('{"run": {"method": "m", "seed": 0, "selection": "fixed", "frames": ["a"]}}\n'
     '{"frame_id": "a", "box": [5, 0, 1, 1], "score": 1}\n', "x2 > x1"),
    ('{"run": {"method": "m", "seed": 0, "selection": "fixed", "frames": ["a"]}}\n'
     '{"frame_id": "b", "box": [0, 0, 1, 1], "score": 1}\n', "does not list"),
])
def test_malformed_runs_are_refused(tmp_path, text, why):
    p = tmp_path / "r.jsonl"
    p.write_text(text)
    with pytest.raises(em.RefusedRun, match=why):
        em.read_run(p)


def test_runs_must_cover_the_ground_truth_and_nothing_else(tmp_path):
    gt = em.load_gt(write_gt(tmp_path / "gt.json"), test_ids=TEST_IDS)
    with pytest.raises(em.RefusedRun, match="skipped 1 ground-truth frame"):
        em.load_runs([write_run(tmp_path / "a.jsonl", frames=FRAMES[:2])], gt, test_ids=TEST_IDS)
    with pytest.raises(em.RefusedRun, match="does not hold"):
        em.load_runs([write_run(tmp_path / "b.jsonl", frames=FRAMES + ["333_cam0_t1.0"])], gt, test_ids=TEST_IDS)
    with pytest.raises(em.RefusedRun, match="test frame"):
        em.load_runs([write_run(tmp_path / "c.jsonl", frames=FRAMES + sorted(TEST_IDS))], gt, test_ids=TEST_IDS)
    with pytest.raises(em.RefusedRun, match="also in"):
        em.load_runs([write_run(tmp_path / "d.jsonl"), write_run(tmp_path / "e.jsonl")], gt, test_ids=TEST_IDS)
    ok = em.load_runs([write_run(tmp_path / "f.jsonl"), write_run(tmp_path / "g.jsonl", seed=1)], gt, test_ids=TEST_IDS)
    assert set(ok) == {("m", 0), ("m", 1)}


def test_ground_truth_with_a_test_frame_is_refused(tmp_path):
    p = write_gt(tmp_path / "gt.json", frames=FRAMES[:2] + sorted(TEST_IDS))
    with pytest.raises(em.RefusedRun, match="test split"):
        em.load_gt(p, test_ids=TEST_IDS)
    assert len(em.load_gt(p, test_ids=set())["frames"]) == 3      # the guard is the only thing refusing it


def test_the_repository_test_manifest_guards_by_default():
    ids = em.test_frame_ids()
    assert ids == em.test_frame_ids(em.TEST_MANIFEST) and (len(ids) > 0) == em.TEST_MANIFEST.is_file()


def coco_preds(path, rows):
    path.write_text(json.dumps([{"image_id": i, "category_id": 0, "score": s, "bbox": b} for i, b, s in rows]))
    return path


def test_coco_adapter(tmp_path):
    """predictions.json (xywh, image ids of its GT) -> the run format; the ids map to frame ids through that GT,
    every frame of it is listed, zero-size boxes are dropped, an unknown image id is refused."""
    gt_path = write_gt(tmp_path / "gt.json")
    pred = coco_preds(tmp_path / "predictions.json", [(1, [10, 10, 20, 60], 0.9), (2, [50, 20, 20, 70], 0.4),
                                                      (2, [0, 0, 0, 5], 0.3)])
    out = tmp_path / "m2.jsonl"
    out.write_text(em.convert_coco(pred, gt_path, "m2_svm", 0, "train_internal", selected_on="select"))
    rec, dets = em.read_run(out)
    assert rec["frames"] == FRAMES and rec["selection"] == "train_internal" and rec["selected_on"] == "select"
    assert dets[FRAMES[0]][0].tolist() == [[10, 10, 30, 70]] and len(dets[FRAMES[1]][1]) == 1
    gt = em.load_gt(gt_path, test_ids=TEST_IDS)
    assert em.score_runs(em.load_runs([out], gt, test_ids=TEST_IDS), gt, boot=0)["methods"]["m2_svm"]["recall50"] \
        == pytest.approx(2 / 3)
    bad = coco_preds(tmp_path / "bad.json", [(9, [0, 0, 5, 5], 0.1)])
    with pytest.raises(em.RefusedRun, match="image id 9"):
        em.convert_coco(bad, gt_path, "m", 0, "last")


def test_coco_adapter_reads_how_a_best_checkpoint_was_chosen(tmp_path):
    """A checkpoint kept for its AP (train_centernet.py's best.npz) is scored only as a training-side choice:
    the adapter reads the run's val_parts; chosen on the select part it passes, chosen on the scored part
    (or declared "last") it is refused."""
    gt_path = write_gt(tmp_path / "gt.json")
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    pred = coco_preds(run / "eval" / "predictions.json", [(1, [10, 10, 20, 60], 0.9)])
    (run / "eval" / "metrics.json").write_text(json.dumps({"ckpt": "best.npz", "run": str(run)}))
    (run / "config.json").write_text(json.dumps({"args": {"val_parts": "select"}}))
    text = em.convert_coco(pred, gt_path, "m4_cn", 485, "train_internal")
    assert json.loads(text.splitlines()[0])["run"]["selected_on"] == "select"
    with pytest.raises(em.RefusedRun, match="chosen by its AP"):
        em.convert_coco(pred, gt_path, "m4_cn", 485, "last")
    (run / "config.json").write_text(json.dumps({"args": {"val_parts": "select,eval"}}))
    with pytest.raises(em.RefusedRun, match="selection optimism"):
        em.convert_coco(pred, gt_path, "m4_cn", 485, "train_internal")
    (run / "eval" / "metrics.json").write_text(json.dumps({"ckpt": "last.npz", "run": str(run)}))
    assert "last.npz" in em.convert_coco(pred, gt_path, "m4_cn", 485, "last")


def test_command_line(tmp_path, capsys):
    gt = write_gt(tmp_path / "gt.json")
    d = tmp_path / "runs"
    d.mkdir()
    for s in (0, 1, 2):
        write_run(d / f"a_s{s}.jsonl", "a", s)
        write_run(d / f"b_s{s}.jsonl", "b", s, dets={FRAMES[0]: ([[10, 10, 30, 70]], [0.9])})
    em.main(["score", "--gt", str(gt), "--dets", str(d), "--pair", "a:b", "--boot", "100",
             "--out", str(tmp_path / "s.json"), "--md", str(tmp_path / "s.md")])
    res = json.loads((tmp_path / "s.json").read_text())
    assert res["methods"]["a"]["seeds"] == [0, 1, 2] and res["pairs"]["a - b"]["recall50"]["diff"] == pytest.approx(1 / 3)
    assert "| a | 3 |" in (tmp_path / "s.md").read_text() and "a - b" in capsys.readouterr().out
