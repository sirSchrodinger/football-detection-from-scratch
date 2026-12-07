"""course/io/yuv.py: the fixed-point conversion against a float64 reference of
the ITU formulas, the chroma siting phases, and the name mapping."""
import numpy as np
import pytest

from course.io import yuv


def reference(y, u, v, matrix, rng, chroma, upsample):
    kr, kb = yuv.MATRICES[matrix]
    kg = 1 - kr - kb

    def up(c, axis, phase):
        n = c.shape[axis]
        idx = np.arange(n)
        prev = np.take(c, np.maximum(idx - 1, 0), axis=axis)
        nxt = np.take(c, np.minimum(idx + 1, n - 1), axis=axis)
        even, odd = (c, (c + nxt) / 2) if phase == "cosited" else ((3 * c + prev) / 4, (3 * c + nxt) / 4)
        out = np.stack([even, odd], axis=axis + 1)
        shape = list(c.shape)
        shape[axis] *= 2
        return out.reshape(shape)

    H, W = y.shape
    cs = []
    for c in (u.astype(float), v.astype(float)):
        if upsample == "nearest":
            c = np.repeat(np.repeat(c, 2, 0), 2, 1)
        else:
            c = up(c, 0, "cosited" if chroma == "topleft" else "center")
            c = up(c, 1, "center" if chroma == "center" else "cosited")
        cs.append(c[:H, :W])
    y = y.astype(float)
    if rng == "limited":
        yy, cb, cr = (y - 16) * 255 / 219, (cs[0] - 128) * 255 / 224, (cs[1] - 128) * 255 / 224
    else:
        yy, cb, cr = y.astype(float), cs[0] - 128, cs[1] - 128
    r = yy + 2 * (1 - kr) * cr
    b = yy + 2 * (1 - kb) * cb
    g = yy - 2 * kb * (1 - kb) / kg * cb - 2 * kr * (1 - kr) / kg * cr
    return np.clip(np.floor(np.stack([r, g, b], -1) + 0.5), 0, 255)


@pytest.mark.parametrize("matrix", ["bt601", "bt709", "bt2020"])
@pytest.mark.parametrize("rng", ["limited", "full"])
@pytest.mark.parametrize("chroma,upsample", [("left", "linear"), ("center", "linear"),
                                             ("topleft", "linear"), ("left", "nearest")])
def test_matches_float_reference(matrix, rng, chroma, upsample):
    g = np.random.default_rng(0)
    H, W = 23, 34
    y = g.integers(0, 256, (H, W), dtype=np.uint8)
    u = g.integers(0, 256, (12, 17), dtype=np.uint8)
    v = g.integers(0, 256, (12, 17), dtype=np.uint8)
    got = yuv.yuv_to_rgb(y, u, v, matrix, rng, chroma, upsample).astype(int)
    ref = reference(y, u, v, matrix, rng, chroma, upsample)
    d = np.abs(got - ref)
    assert d.max() <= 1                       # fixed-point constants: off by one only near .5
    assert (d > 0).mean() < 0.01


def test_known_values():
    y = np.array([[16, 235], [126, 126]], np.uint8)
    c = np.full((1, 1), 128, np.uint8)
    out = yuv.yuv_to_rgb(y, c, c, "bt709", "limited")
    np.testing.assert_array_equal(out[0, 0], [0, 0, 0])
    np.testing.assert_array_equal(out[0, 1], [255, 255, 255])
    # BT.709 limited red: Y 63, Cb 102, Cr 240
    red = yuv.yuv_to_rgb(np.full((2, 2), 63, np.uint8), np.full((1, 1), 102, np.uint8),
                         np.full((1, 1), 240, np.uint8), "bt709", "tv")
    assert abs(int(red[0, 0, 0]) - 255) <= 1 and red[0, 0, 1] <= 1 and red[0, 0, 2] <= 2


def test_siting_phase():
    """A chroma step: 'left' keeps even output columns on the chroma samples
    themselves, 'center' blends them 3:1."""
    y = np.full((2, 8), 128, np.uint8)
    u = np.full((1, 4), 128, np.uint8)
    v = np.array([[128, 128, 228, 228]], np.uint8)
    left = yuv.yuv_to_rgb(y, u, v, "bt601", "full", "left")[0, :, 0].astype(int)
    center = yuv.yuv_to_rgb(y, u, v, "bt601", "full", "center")[0, :, 0].astype(int)
    assert left[4] == left[5] == left[6]           # x = 4 is co-sited with chroma column 2
    assert left[3] < left[4] and left[2] == left[0]
    assert center[3] < center[4] < center[5]       # 3:1 blend on both sides of the step


def test_canonical_names():
    assert yuv.canonical("bt470bg", "tv") == ("bt601", "limited")
    assert yuv.canonical("unknown", None) == ("bt601", "limited")
    assert yuv.canonical("bt709", "pc") == ("bt709", "full")
    assert yuv.canonical("bt2020nc", "jpeg") == ("bt2020", "full")
