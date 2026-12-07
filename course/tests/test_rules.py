"""Course rule enforcement: every module in course/ imports only NumPy/CuPy and
the Python standard library. No ML/autograd library, and no image/video library
either: OpenCV ships HOG, SVM and a GMM background subtractor (the very methods
this project implements), so it is banned outright. Video is decoded once,
outside course/, by data_tools/export_frames.py into .npz arrays."""
import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

CORE_ALLOWED = {
    "numpy", "cupy", "cupyx", "math", "os", "sys", "time", "json", "dataclasses", "typing",
    "functools", "itertools", "collections", "pathlib", "argparse", "warnings", "copy",
    "pytest", "course", "__future__", "ast", "platform", "hashlib", "csv", "datetime", "random", "re",
    "zlib", "struct", "traceback",
}
FORBIDDEN = {"torch", "torchvision", "jax", "jaxlib", "tensorflow", "keras", "sklearn", "scipy",
             "autograd", "chainer", "mxnet", "paddle", "ultralytics", "timm", "onnxruntime",
             "tinygrad", "mlx", "flax", "optax", "skimage", "xgboost", "lightgbm",
             "cv2", "PIL", "av", "imageio", "pandas"}


def imported_roots(path):
    """(top-level module, line) for every import statement, plus dynamic
    imports through __import__(...) or importlib.import_module(...)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name.split(".")[0], node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module.split(".")[0], node.lineno
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name in ("__import__", "import_module"):
                arg = node.args[0] if node.args else None
                mod = arg.value.split(".")[0] if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                    else "<dynamic>"
                yield mod, node.lineno


def violations(path):
    return [(mod, line) for mod, line in imported_roots(path)
            if mod in FORBIDDEN or mod not in CORE_ALLOWED]


def test_no_forbidden_or_unlisted_imports():
    bad = [f"{p.relative_to(ROOT)}:{line} imports {mod}"
           for p in sorted(ROOT.rglob("*.py")) for mod, line in violations(p)]
    assert not bad, "\n".join(bad)


def test_rule_checker_flags_violations(tmp_path):
    """Negative controls: the scanner must see each kind of violation."""
    f = tmp_path / "bad.py"
    f.write_text("import numpy as np\n"
                 "from torch import nn\n"
                 "import cv2\n"
                 "from PIL import Image\n"
                 "m = __import__('sklearn.svm')\n"
                 "import importlib\n"
                 "g = importlib.import_module('scipy')\n"
                 "h = __import__(name)\n")
    found = set(violations(f))
    for expected in [("torch", 2), ("cv2", 3), ("PIL", 4), ("sklearn", 5), ("importlib", 6),
                     ("scipy", 7), ("<dynamic>", 8)]:
        assert expected in found, expected
    assert ("numpy", 1) not in found
