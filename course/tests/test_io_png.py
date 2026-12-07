"""course.io.png: lossless round trips (grey, grey + alpha, RGB, RGBA; 8 and 16 bit; sizes down to 1x1), cv2 decodes
our files to the same pixels, and we decode cv2-written files (its default Sub filter and the adaptive filters of
IMWRITE_PNG_COMPRESSION 0/3/9, which use Average and Paeth) to the same pixels. Low bit depths and palettes are
checked against cv2.imread's expansion. Negative controls: a corrupted byte is refused by the CRC check, and a wrong
filter byte changes the decoded image."""
import struct
import zlib

import numpy as np
import pytest

from course.io import png

cv2 = pytest.importorskip("cv2")


def to_cv(a):
    if a.ndim == 2:
        return a
    return a[..., ::-1] if a.shape[2] == 3 else a[..., [2, 1, 0, 3]]


def arrays(seed=0, n=24):
    rng = np.random.default_rng(seed)
    for i in range(n):
        H, W = int(rng.integers(1, 70)), int(rng.integers(1, 70))
        for C in (1, 3, 4):
            for dt in (np.uint8, np.uint16):
                a = rng.integers(0, 256 if dt == np.uint8 else 65536, (H, W, C) if C > 1 else (H, W)).astype(dt)
                yield cv2.GaussianBlur(a, (0, 0), 2) if i % 2 else a


def test_round_trip_and_cv2_reads_ours():
    for a in arrays():
        enc = png.encode(a)
        assert np.array_equal(png.decode(enc), a)
        assert np.array_equal(cv2.imdecode(np.frombuffer(enc, np.uint8), cv2.IMREAD_UNCHANGED), to_cv(a))


def test_grey_alpha_round_trip():
    a = np.random.default_rng(1).integers(0, 256, (17, 23, 2), dtype=np.uint8)
    assert np.array_equal(png.decode(png.encode(a)), a)


@pytest.mark.parametrize("params", [[], [cv2.IMWRITE_PNG_COMPRESSION, 0], [cv2.IMWRITE_PNG_COMPRESSION, 3],
                                    [cv2.IMWRITE_PNG_COMPRESSION, 9]])
def test_we_read_cv2(params):
    for a in arrays(2, 10):
        ok, buf = cv2.imencode(".png", to_cv(a), params)
        assert ok and np.array_equal(png.decode(buf.tobytes()), a)


def _chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _png(w, h, depth, ctype, rows, extra=b""):
    ihdr = struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0)
    raw = b"".join(b"\x00" + r for r in rows)
    return png.SIGNATURE + _chunk(b"IHDR", ihdr) + extra + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")


def test_low_bit_depth_and_palette_like_cv2():
    rng = np.random.default_rng(3)
    for depth in (1, 2, 4):
        vals = rng.integers(0, 1 << depth, (5, 13))
        rows = [np.packbits(np.unpackbits(v.astype(np.uint8)[:, None], axis=1)[:, 8 - depth:].ravel()).tobytes()
                for v in vals]
        data = _png(13, 5, depth, 0, rows)
        assert np.array_equal(png.decode(data), cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED))
    pal = rng.integers(0, 256, (7, 3), dtype=np.uint8)
    idx = rng.integers(0, 7, (6, 9), dtype=np.uint8)
    data = _png(9, 6, 8, 3, [r.tobytes() for r in idx], _chunk(b"PLTE", pal.tobytes()))
    assert np.array_equal(png.decode(data)[..., ::-1], cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))


def test_negative_controls():
    a = np.random.default_rng(4).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    enc = bytearray(png.encode(a))
    bad = enc.copy()
    bad[40] ^= 0xFF                      # inside the IDAT chunk
    with pytest.raises(ValueError):
        png.decode(bytes(bad))
    # rebuild the file with every row's filter byte forced to Up: valid CRC, different pixels
    idat = b"".join(body for tag, body in png._chunks(bytes(enc)) if tag == b"IDAT")
    raw = np.frombuffer(zlib.decompress(idat), np.uint8)
    rows = raw.reshape(20, -1).copy()
    rows[:, 0] = 2
    ihdr = struct.pack(">IIBBBBB", 30, 20, 8, 2, 0, 0, 0)
    forged = png.SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(rows.tobytes())) + \
        _chunk(b"IEND", b"")
    assert not np.array_equal(png.decode(forged), a)
