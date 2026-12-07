"""Kit-colour vectors (tracking/track/colour.py): histograms of the chroma and luma of a box's shirt and shorts regions."""
import numpy as np

from tracking.track import colour as CO


def planes(h=96, w=128, y=110, u=128, v=128):
    return (np.full((h, w), y, np.uint8), np.full((h // 2, w // 2), u, np.uint8), np.full((h // 2, w // 2), v, np.uint8))


def paint(pl, box, shirt, shorts):
    """Fill the box's two regions (the same rows as colour.REGIONS, whole width) with (y, u, v) colours."""
    y, u, v = pl
    x1, y1, x2, y2 = box
    h = y2 - y1
    for (ra, rb), (cy, cu, cv) in zip(CO.REGIONS, (shirt, shorts)):
        ya, yb = int(y1 + ra * h) - 1, int(y1 + rb * h) + 1
        y[ya:yb, x1:x2] = cy
        u[ya // 2:yb // 2 + 1, x1 // 2:x2 // 2 + 1] = cu
        v[ya // 2:yb // 2 + 1, x1 // 2:x2 // 2 + 1] = cv


RED, BLUE, WHITE = (110, 90, 200), (60, 200, 90), (220, 128, 128)
DARK = (40, 100, 150)


def test_vectors_are_unit_length_and_have_the_documented_size():
    pl = planes()
    paint(pl, (10, 10, 30, 70), RED, WHITE)
    d = CO.box_colour(*pl, [[10, 10, 30, 70], [50, 10, 70, 70]])
    assert d.shape == (2, CO.dim()) == (2, 2 * (8 * 8 + 4))
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-5)
    assert d.dtype == np.float32


def test_same_kit_is_close_other_kit_is_far():
    """Each region contributes half of the cosine, its chroma and luma histograms a half of that: a kit that agrees
    in one region only scores 0.5, one that agrees in nothing 0."""
    pl = planes()
    paint(pl, (10, 10, 30, 70), RED, WHITE)
    paint(pl, (40, 12, 60, 72), RED, WHITE)
    paint(pl, (70, 10, 90, 70), BLUE, DARK)
    paint(pl, (100, 10, 120, 70), RED, DARK)                              # same shirt, other shorts
    d = CO.box_colour(*pl, [[10, 10, 30, 70], [40, 12, 60, 72], [70, 10, 90, 70], [100, 10, 120, 70]])
    s = CO.similarity(d, d)
    assert s[0, 1] > 0.99                                                 # the same kit
    assert s[0, 2] < 0.05                                                 # nothing in common
    assert abs(s[0, 3] - 0.5) < 0.05                                      # the shirt only


def test_chroma_ignores_a_brightness_change_luma_does_not():
    a, b = planes(), planes()
    paint(a, (10, 10, 30, 70), (110, 90, 200), (110, 90, 200))
    paint(b, (10, 10, 30, 70), (150, 90, 200), (150, 90, 200))            # the same kit under a brighter light
    da, db = CO.box_colour(*a, [[10, 10, 30, 70]]), CO.box_colour(*b, [[10, 10, 30, 70]])
    assert abs(float((da @ db.T)[0, 0]) - 0.5) < 0.02   # luma cells differ (110 -> cell 1, 150 -> cell 2), chroma agrees
    dc = CO.box_colour(*b, [[10, 10, 30, 70]], luma_bins=1)
    dd = CO.box_colour(*a, [[10, 10, 30, 70]], luma_bins=1)
    assert float((dc @ dd.T)[0, 0]) > 0.999             # without luma cells the vectors are the same


def test_degenerate_and_outside_boxes_give_zeros_not_errors():
    pl = planes()
    d = CO.box_colour(*pl, [[10, 10, 10, 50], [5, 20, 4, 30], [500, 500, 520, 560], [-30, -30, -5, -2]])
    assert d.shape == (4, CO.dim()) and np.all(np.isfinite(d))
    assert np.allclose(d, 0.0)
    assert CO.box_colour(*pl, np.zeros((0, 4))).shape == (0, CO.dim())


def test_a_box_cut_by_the_picture_border_is_read_on_the_pixels_inside():
    pl = planes()
    paint(pl, (0, 0, 20, 60), RED, WHITE)
    full = CO.box_colour(*pl, [[0, 0, 20, 60]])
    cut = CO.box_colour(*pl, [[-10, 0, 20, 60]])      # columns 25-75 % of the wider box: part of it outside the picture
    assert float((full @ cut.T)[0, 0]) > 0.95


def test_team_labels_find_the_two_kits_and_are_deterministic():
    rng = np.random.default_rng(3)
    pl = planes()
    boxes = []
    for i in range(12):
        x = 5 + 9 * i
        paint(pl, (x, 8, x + 8, 70), RED if i % 2 == 0 else BLUE, WHITE)
        boxes.append([x, 8, x + 8, 70])
    d = CO.box_colour(*pl, boxes)
    d = d + 0.01 * rng.normal(size=d.shape).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    lab, cen = CO.team_labels(d, k=2, seed=0)
    assert len(set(lab[::2])) == 1 and len(set(lab[1::2])) == 1 and lab[0] != lab[1]
    lab2, _ = CO.team_labels(d, k=2, seed=0)
    assert np.array_equal(lab, lab2)
    z = np.vstack([d, np.zeros((1, d.shape[1]))])
    assert CO.team_labels(z, k=2, seed=0)[0][-1] == -1          # a row of zeros has no team
    assert np.allclose(np.linalg.norm(cen, axis=1), 1.0, atol=1e-6)


def test_full_resolution_chroma_reads_the_same_kit():
    """4:4:4 planes (chroma as large as the luma) give the vector of the same picture in 4:2:0 (a flat colour)."""
    pl = planes()
    paint(pl, (10, 10, 30, 70), RED, WHITE)
    y, u, v = pl
    full = (y, np.repeat(np.repeat(u, 2, axis=0), 2, axis=1), np.repeat(np.repeat(v, 2, axis=0), 2, axis=1))
    a = CO.box_colour(*pl, [[10, 10, 30, 70]])
    b = CO.box_colour(*full, [[10, 10, 30, 70]])
    assert float((a @ b.T)[0, 0]) > 0.98
