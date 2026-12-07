"""Frame loading and figure output (course/io/images.py), NumPy + stdlib only."""
import struct
import zlib

import numpy as np
import pytest

from course.io.images import PNG_SIGNATURE, draw_boxes, encode_png, gray_to_rgb, load_frames


def parse_png(data):
    """Minimal reader for what encode_png writes: checks the signature and every
    chunk CRC, then undoes filter type 0. Returns (header fields, pixel rows)."""
    assert data[:8] == PNG_SIGNATURE
    pos, chunks = 8, []
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        tag, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        (crc,) = struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])
        assert crc == zlib.crc32(tag + body) & 0xFFFFFFFF, tag
        chunks.append((tag, body))
        pos += 12 + n
    assert [c[0] for c in chunks] == [b"IHDR", b"IDAT", b"IEND"]
    w, h, depth, ctype, comp, filt, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
    c = {0: 1, 2: 3}[ctype]
    rows = np.frombuffer(zlib.decompress(chunks[1][1]), dtype=np.uint8).reshape(h, 1 + w * c)
    assert (rows[:, 0] == 0).all()  # filter type None on every row
    return (w, h, depth, ctype, comp, filt, interlace), rows[:, 1:].reshape(h, w, c)


def test_png_rgb_roundtrip():
    img = np.random.default_rng(0).integers(0, 256, (7, 5, 3), dtype=np.uint8)
    header, pix = parse_png(encode_png(img))
    assert header == (5, 7, 8, 2, 0, 0, 0)
    np.testing.assert_array_equal(pix, img)


def test_png_gray_roundtrip():
    img = np.arange(12, dtype=np.uint8).reshape(3, 4) * 20
    header, pix = parse_png(encode_png(img))
    assert header[:4] == (4, 3, 8, 0)
    np.testing.assert_array_equal(pix[..., 0], img)


def test_png_rejects_wrong_dtype_and_shape():
    with pytest.raises(TypeError):
        encode_png(np.zeros((2, 2, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        encode_png(np.zeros((2, 2, 4), dtype=np.uint8))


def test_draw_boxes_outline_only():
    img = np.zeros((20, 30, 3), dtype=np.uint8)
    out = draw_boxes(img, [[5, 4, 15, 12]], color=(0, 255, 0), thickness=1)
    assert img.sum() == 0  # input untouched
    on = (out == [0, 255, 0]).all(-1)
    expect = np.zeros((20, 30), dtype=bool)
    expect[4, 5:15] = expect[11, 5:15] = True   # x2/y2 exclusive: last row 11, last column 14
    expect[4:12, 5] = expect[4:12, 14] = True
    np.testing.assert_array_equal(on, expect)


def test_draw_boxes_clips_and_skips_empty():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    out = draw_boxes(img, [[-5, -5, 4, 4], [8, 8, 8, 12], [20, 20, 30, 30]], thickness=2)
    on = out.any(-1)
    assert on[0:4, 0:4].any() and not on[5:, 5:].any()


def test_gray_to_rgb():
    m = np.array([[True, False]])
    np.testing.assert_array_equal(gray_to_rgb(m), [[[255, 255, 255], [0, 0, 0]]])


def test_load_frames(tmp_path):
    frames = np.random.default_rng(1).integers(0, 256, (3, 4, 6, 3), dtype=np.uint8)
    p = tmp_path / "f.npz"
    np.savez_compressed(p, frames=frames, times=np.array([1.0, 2.5, 4.0]),
                        video=np.array("raw/x.mp4"), size=np.array([6, 4]))
    got, meta = load_frames(p)
    np.testing.assert_array_equal(got, frames)
    assert meta["video"] == "raw/x.mp4" and meta["size"] == (6, 4)
    np.testing.assert_allclose(meta["times"], [1.0, 2.5, 4.0])
