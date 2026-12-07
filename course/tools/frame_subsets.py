"""Frozen, nested training subsets drawn by frame, for label-efficiency curves.

    python -m course.tools.frame_subsets --index <export>/index.json --part train --seed 485 \
        --fracs 10,25,50,100 --out <dir>/subsets_seed485.json

The part's frame ids (an item's frame_id, else its id) are sorted, permuted with a NumPy generator seeded by
--seed, and every subset is a prefix of that one permutation, of ceil(frac / 100 * n) frames: the 10 % subset
lies inside the 25 % one, which lies inside the 50 % one, and so on. The file records the permutation, the
subsets and a SHA-1 of its content, and is written once: an existing file is never overwritten (frozen), so a
run reads exactly the frames it was planned with (course/tools/train_centernet.py --frames ... --frames-key 25).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def draw(frame_ids, seed, fracs):
    ids = sorted(set(frame_ids))
    order = [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))]
    subsets = {str(f): order[:math.ceil(f / 100 * len(ids))] for f in fracs}
    return order, subsets


def build(index, part, seed, fracs):
    idx = json.loads(Path(index).read_text())
    frames = [it.get("frame_id") or it["id"] for it in idx["items"] if it["part"] == part]
    order, subsets = draw(frames, seed, fracs)
    body = {"index": str(index), "part": part, "seed": seed, "fracs": list(fracs), "n_frames": len(order),
            "sizes": {k: len(v) for k, v in subsets.items()}, "order": order, "subsets": subsets}
    body["sha1"] = hashlib.sha1(json.dumps({k: body[k] for k in ("order", "subsets")}, sort_keys=True)
                                .encode()).hexdigest()
    return body


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--part", default="train")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--fracs", default="10,25,50,100")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: subsets are frozen once written")
    body = build(a.index, a.part, a.seed, tuple(int(v) for v in a.fracs.split(",")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, indent=1))
    print(json.dumps({k: body[k] for k in ("seed", "n_frames", "sizes", "sha1")}))


if __name__ == "__main__":
    main()
