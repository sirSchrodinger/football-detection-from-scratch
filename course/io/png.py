"""PNG encode and decode with the standard library's zlib (no image library).

    encode(img, level=6) -> bytes      img uint8 or uint16: (H, W) grey, (H, W, 2) grey + alpha, (H, W, 3) RGB,
                                       (H, W, 4) RGBA. Each row gets the filter among None, Sub and Up whose output
                                       has the smallest sum of absolute values as signed bytes (libpng's heuristic,
                                       limited to the filters our decoder undoes at NumPy speed).
                                       Lossless: decode(encode(img)) == img.
    decode(data) -> ndarray            any non-interlaced PNG: bit depths 1, 2, 4, 8, 16; grey, grey + alpha, RGB,
                                       RGBA and palette (expanded to RGB, or RGBA when it has a tRNS chunk); all five
                                       filters. Channels in the file's order (RGB, not cv2's BGR); 16-bit stays uint16;
                                       grey of 1, 2 or 4 bits is scaled to 0..255 as libpng expands it.
    write(path, img, level=6) / read(path)

Undoing the filters: None and Up are elementwise; Sub is a cumulative sum modulo 256 along the row (per byte of a
pixel); Average and Paeth depend on the reconstructed byte to the left and run byte by byte in Python (about 1 s
for a 720p RGB image written entirely with them). Each chunk's CRC is checked. Adam7-interlaced files are refused
(neither cv2 nor our encoder writes them).
"""
import struct
import zlib

import numpy as np

SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_COLOR_TYPE = {1: 0, 2: 4, 3: 2, 4: 6}


def _chunk(tag, data):
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


# ------------------------------------------------------------------------------------------------ encode
def _filter_rows(raw, bpp):
    """raw (H, stride) uint8 -> (H, 1 + stride) with a filter byte per row (None / Sub / Up, adaptive)."""
    H, stride = raw.shape
    r = raw.astype(np.int16)
    sub = r.copy()
    sub[:, bpp:] -= r[:, :-bpp]
    up = r.copy()
    up[1:] -= r[:-1]
    cands = np.stack([r, sub, up]).astype(np.uint8)            # modulo 256
    cost = np.abs(cands.view(np.int8).astype(np.int32)).sum(axis=2)
    choice = cost.argmin(axis=0)
    out = np.empty((H, 1 + stride), np.uint8)
    out[:, 0] = choice
    out[:, 1:] = cands[choice, np.arange(H)]
    return out


def encode(img, level=6):
    a = np.asarray(img)
    if a.dtype not in (np.uint8, np.uint16):
        raise TypeError(f"PNG encode expects uint8 or uint16, got {a.dtype}")
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3 or a.shape[2] not in _COLOR_TYPE:
        raise ValueError(f"unsupported image shape {np.asarray(img).shape}")
    H, W, C = a.shape
    depth = 16 if a.dtype == np.uint16 else 8
    bpp = C * depth // 8
    if depth == 16:
        raw = a.astype(">u2").view(np.uint8).reshape(H, W * bpp)
    else:
        raw = np.ascontiguousarray(a).reshape(H, W * bpp)
    rows = _filter_rows(raw, bpp)
    ihdr = struct.pack(">IIBBBBB", W, H, depth, _COLOR_TYPE[C], 0, 0, 0)
    return (SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(rows.tobytes(), level))
            + _chunk(b"IEND", b""))


def write(path, img, level=6):
    with open(path, "wb") as f:
        f.write(encode(img, level))


# ------------------------------------------------------------------------------------------------ decode
def _chunks(data):
    if data[:8] != SIGNATURE:
        raise ValueError("not a PNG file")
    pos = 8
    while pos + 12 <= len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        if zlib.crc32(tag + body) & 0xFFFFFFFF != crc:
            raise ValueError(f"PNG chunk {tag!r}: CRC mismatch")
        yield tag, body
        pos += 12 + length
        if tag == b"IEND":
            return
    raise ValueError("PNG ends without IEND")


def _unfilter_slow(ftype, line, prev, bpp):
    """Average (3) or Paeth (4), byte by byte."""
    out = bytearray(line)
    n = len(out)
    if ftype == 3:
        for i in range(n):
            a = out[i - bpp] if i >= bpp else 0
            out[i] = (out[i] + ((a + prev[i]) >> 1)) & 0xFF
    else:
        for i in range(n):
            if i >= bpp:
                a, c = out[i - bpp], prev[i - bpp]
            else:
                a = c = 0
            b = prev[i]
            p = a + b - c
            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            out[i] = (out[i] + pred) & 0xFF
    return np.frombuffer(bytes(out), np.uint8)


def _unfilter(buf, H, stride, bpp):
    rows = np.frombuffer(buf, np.uint8)
    if rows.size < H * (stride + 1):
        raise ValueError("PNG image data is truncated")
    rows = rows[:H * (stride + 1)].reshape(H, stride + 1)
    ftypes = rows[:, 0]
    if ftypes.max(initial=0) > 4:
        raise ValueError(f"unknown PNG filter type {int(ftypes.max())}")
    data = rows[:, 1:].astype(np.uint8)
    out = np.empty((H, stride), np.uint8)
    prev = np.zeros(stride, np.uint8)
    for y in range(H):
        t = int(ftypes[y])
        line = data[y]
        if t == 0:
            cur = line
        elif t == 1:
            cur = np.empty(stride, np.uint8)
            for k in range(bpp):
                cur[k::bpp] = np.cumsum(line[k::bpp], dtype=np.uint64).astype(np.uint8)  # wraps modulo 256
        elif t == 2:
            cur = line + prev                      # uint8 arithmetic wraps
        else:
            cur = _unfilter_slow(t, line.tobytes(), prev.tobytes(), bpp)
        out[y] = cur
        prev = out[y]
    return out


def _unpack_bits(rows, W, depth):
    """Samples of 1, 2 or 4 bits (big-endian within each byte) -> uint8 values."""
    bits = np.unpackbits(rows, axis=1)
    H = rows.shape[0]
    bits = bits[:, :W * depth].reshape(H, W, depth)
    weights = (1 << np.arange(depth - 1, -1, -1)).astype(np.uint8)
    return (bits * weights).sum(axis=2).astype(np.uint8)


def decode(data):
    ihdr, plte, trns, idat = None, None, None, []
    for tag, body in _chunks(bytes(data)):
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif tag == b"PLTE":
            plte = np.frombuffer(body, np.uint8).reshape(-1, 3)
        elif tag == b"tRNS":
            trns = body
        elif tag == b"IDAT":
            idat.append(body)
    if ihdr is None:
        raise ValueError("PNG without IHDR")
    W, H, depth, ctype, comp, filt, interlace = ihdr
    if comp != 0 or filt != 0:
        raise ValueError("unknown PNG compression or filter method")
    if interlace:
        raise ValueError("interlaced (Adam7) PNG is not supported")
    if ctype not in _CHANNELS:
        raise ValueError(f"unknown PNG colour type {ctype}")
    C = _CHANNELS[ctype]
    bits_pp = C * depth
    stride = (W * bits_pp + 7) // 8
    bpp = max(1, bits_pp // 8)
    raw = _unfilter(zlib.decompress(b"".join(idat)), H, stride, bpp)
    if depth == 16:
        img = raw.view(">u2").reshape(H, W, C).astype(np.uint16)
    elif depth == 8:
        img = raw.reshape(H, W, C)
    else:
        img = _unpack_bits(raw, W, depth)[..., None]
        if ctype == 0:      # grey of 1, 2 or 4 bits is scaled to 0..255 (libpng's expand, as cv2.imread does)
            img = (img * (255 // ((1 << depth) - 1))).astype(np.uint8)
    if ctype == 3:
        if plte is None:
            raise ValueError("palette PNG without PLTE")
        idx = img[..., 0]
        rgb = plte[idx]
        if trns is not None:
            alpha = np.full(len(plte), 255, np.uint8)
            t = np.frombuffer(trns, np.uint8)
            alpha[:len(t)] = t
            return np.concatenate([rgb, alpha[idx][..., None]], axis=2)
        return rgb
    return img[..., 0] if C == 1 else img


def read(path):
    with open(path, "rb") as f:
        return decode(f.read())
