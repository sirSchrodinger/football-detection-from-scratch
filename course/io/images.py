"""Frame input and figure output with NumPy and the standard library only.

course/ decodes compressed images only with its own code (course/io/jpeg.py,
course/io/png.py; converted frames live in course/io/frames.py's container)
and never decodes video: video frames are exported once to .npz arrays by
data_tools/export_frames.py (outside the course code) and read here with
numpy.load. Figures are written as PNG with zlib. Every import in course/
therefore stays inside NumPy/CuPy and the Python standard library
(tests/test_rules.py).
"""
import struct
import zlib

import numpy as np

from course import backend as B

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def load_frames(path):
    """Frames written by data_tools/export_frames.py.
    Returns (frames, meta): frames is (T, H, W, 3) uint8 RGB, meta holds the
    source video, the timestamps in seconds and the (W, H) size."""
    with np.load(path, allow_pickle=False) as z:
        frames = z["frames"]
        meta = {"video": str(z["video"]), "times": z["times"].astype(float),
                "size": tuple(int(v) for v in z["size"])}
    return frames, meta


def _chunk(tag, data):
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def encode_png(img, level=6):
    """PNG bytes for an (H, W) gray or (H, W, 3) RGB uint8 image: 8 bits per
    sample, no interlacing, filter type 0 (None) on every row."""
    a = B.to_numpy(img)
    if a.dtype != np.uint8:
        raise TypeError(f"encode_png expects uint8, got {a.dtype}")
    if a.ndim == 2:
        color_type, a = 0, a[..., None]
    elif a.ndim == 3 and a.shape[2] == 3:
        color_type = 2
    else:
        raise ValueError(f"unsupported image shape {a.shape}")
    h, w, c = a.shape
    rows = np.zeros((h, 1 + w * c), dtype=np.uint8)  # first byte of each row = filter type 0
    rows[:, 1:] = a.reshape(h, w * c)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    return (PNG_SIGNATURE + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(rows.tobytes(), level)) + _chunk(b"IEND", b""))


def write_png(path, img, level=6):
    with open(path, "wb") as f:
        f.write(encode_png(img, level))


def draw_boxes(img, boxes, color=(0, 255, 0), thickness=1):
    """Box outlines drawn into a copy of an (H, W, 3) uint8 image.
    Boxes are [x1, y1, x2, y2] in pixels with x2/y2 exclusive; the part of a
    box outside the image is clipped."""
    out = np.array(B.to_numpy(img), dtype=np.uint8, copy=True)
    H, W = out.shape[:2]
    col = np.asarray(color, dtype=np.uint8)
    t = int(thickness)
    for x1, y1, x2, y2 in np.rint(np.asarray(boxes, dtype=float).reshape(-1, 4)).astype(int):
        x1, x2 = max(x1, 0), min(x2, W)
        y1, y2 = max(y1, 0), min(y2, H)
        if x1 >= x2 or y1 >= y2:
            continue
        out[y1:min(y1 + t, y2), x1:x2] = col
        out[max(y2 - t, y1):y2, x1:x2] = col
        out[y1:y2, x1:min(x1 + t, x2)] = col
        out[y1:y2, max(x2 - t, x1):x2] = col
    return out


def gray_to_rgb(mask):
    """(H, W) bool/0-1 mask or uint8 image -> (H, W, 3) uint8 for panels."""
    m = B.to_numpy(mask)
    if m.dtype == bool:
        m = m.astype(np.uint8) * 255
    return np.repeat(m.astype(np.uint8)[..., None], 3, axis=-1)
