"""course/engine/resize.py keeps its bilinear tables per array module. The cache used to be keyed without it: after a CuPy
call a NumPy caller got CuPy tables, which made test_engine_index fail (order-dependent) once GPU tests had run (H03 review).
Runs on the CPU: a stand-in module with another __name__ plays the second array module."""
import numpy as np

from course.engine import resize


class _FakeXp:
    def __init__(self):
        self.__name__ = "fake_xp"

    def asarray(self, x):
        return ("fake_xp", x)


def test_axis_tables_are_cached_per_array_module():
    resize._TAB.clear()
    a = resize._axis(5, 3, np.float32, np)
    fake = _FakeXp()
    b = resize._axis(5, 3, np.float32, fake)
    assert isinstance(a[0], np.ndarray)
    assert b[0][0] == "fake_xp"
    assert resize._axis(5, 3, np.float32, np)[0] is a[0]      # cached for the same module
    assert resize._axis(5, 3, np.float32, fake)[0] is b[0]
    resize._TAB.clear()
