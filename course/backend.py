"""Array backend switch: NumPy (CPU) or CuPy (GPU).

Every model in course/ is written against the NumPy API and runs unchanged on
CuPy. No autograd library is used anywhere; every derivative is hand-written
and verified by course/gradcheck.py.

Usage:
    from course import backend as B
    B.use("cupy")          # or env HALISAHA_XP=cupy; default is numpy
    x = B.xp.zeros(3)      # always go through B.xp, never `from ... import xp`

Code that receives arrays should call B.xp_of(x) so it follows the array's
device instead of the global default.
"""
import os

import numpy as np

try:  # CuPy is optional; CPU-only machines must still run every test
    import cupy as _cp
except Exception:  # ImportError, or CUDA driver/runtime missing
    _cp = None

xp = np
_name = "numpy"


def use(name):
    """Set the default backend used to create new arrays and parameters."""
    global xp, _name
    name = name.lower()
    if name == "numpy":
        xp = np
    elif name == "cupy":
        if _cp is None:
            raise RuntimeError("HALISAHA_XP=cupy but cupy is not importable")
        xp = _cp
    else:
        raise ValueError(f"unknown backend {name!r} (numpy|cupy)")
    _name = name
    return xp


def name():
    return _name


def cupy_available():
    if _cp is None:
        return False
    try:
        return _cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def xp_of(*arrays):
    """Array module of the given arrays (cupy if any of them lives on GPU)."""
    if _cp is not None:
        for a in arrays:
            if isinstance(a, _cp.ndarray):
                return _cp
    return np


def to_numpy(a):
    if _cp is not None and isinstance(a, _cp.ndarray):
        return _cp.asnumpy(a)
    return np.asarray(a)


def asarray(a, dtype=None):
    """Move/convert to the current default backend."""
    if _cp is not None and xp is np and isinstance(a, _cp.ndarray):
        a = _cp.asnumpy(a)
    return xp.asarray(a, dtype=dtype)


def randn(rng, shape, dtype=np.float32):
    """Normal samples drawn on CPU with a NumPy Generator, then moved to the
    current backend. Parameter init is therefore bit-identical on NumPy and
    CuPy for the same seed, which the parity tests rely on."""
    return asarray(rng.standard_normal(shape).astype(dtype))


def synchronize():
    if _cp is not None and xp is _cp:
        _cp.cuda.Stream.null.synchronize()


use(os.environ.get("HALISAHA_XP", "numpy"))
