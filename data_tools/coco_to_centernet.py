#!/usr/bin/env python3
"""COCO-format boxes + images -> the array layout course/centernet reads.

Output: <out>/images/<id>.npy (H, W, 3) uint8 RGB and <out>/index.json {source, created, items: [{file, id,
part, width, height, boxes [[x1, y1, x2, y2]], occ, ignore}]}. One COCO file per part:

    python -m data_tools.coco_to_centernet --out data/my_export \
        --part train=annotations/train.json:images/train --part val=annotations/val.json:images/val

Boxes marked iscrowd, or touching the image border (a player cut by the frame or a tile edge), are kept as
"ignore": neither a target nor a negative. Every annotation is treated as one class (player). This file may
use OpenCV: it is data preparation, outside course/, which only reads the arrays.
"""
import argparse
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

BORDER = 1.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", action="append", required=True, help="name=coco.json:image_dir (repeatable)")
    ap.add_argument("--source", default="", help="free text kept in index.json (dataset name, licence)")
    a = ap.parse_args(argv)
    import cv2
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; export to a new directory")
    (out / "images").mkdir(parents=True)
    items = []
    for spec in a.part:
        name, _, rest = spec.partition("=")
        ann, _, imdir = rest.partition(":")
        coco = json.loads(Path(ann).read_text())
        by_img = defaultdict(list)
        for x in coco["annotations"]:
            by_img[x["image_id"]].append(x)
        for im in coco["images"]:
            W, H = im["width"], im["height"]
            iid = f"{name}_{Path(im['file_name']).stem}"
            img = cv2.imread(str(Path(imdir) / im["file_name"]))
            if img is None:
                raise FileNotFoundError(im["file_name"])
            if img.shape[:2] != (H, W):
                raise ValueError(f"{im['file_name']}: {img.shape[:2]} != {(H, W)}")
            np.save(out / "images" / f"{iid}.npy", np.ascontiguousarray(img[:, :, ::-1]))
            boxes, ignore = [], []
            for x in by_img[im["id"]]:
                bx, by, bw, bh = x["bbox"]
                boxes.append([round(bx, 2), round(by, 2), round(bx + bw, 2), round(by + bh, 2)])
                ignore.append(bool(x.get("iscrowd")) or bx <= BORDER or by <= BORDER
                              or bx + bw >= W - BORDER or by + bh >= H - BORDER)
            items.append({"file": f"images/{iid}.npy", "id": iid, "part": name, "width": W, "height": H,
                          "boxes": boxes, "occ": [0] * len(boxes), "ignore": ignore})
    info = {"source": a.source, "created": datetime.now().isoformat(timespec="seconds"),
            "parts": {p: sum(1 for i in items if i["part"] == p) for p in sorted({i["part"] for i in items})}}
    tmp = out / "index.json.tmp"
    tmp.write_text(json.dumps(dict(info, items=items)))
    os.replace(tmp, out / "index.json")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
