"""Run every gradient check in this folder and write results.md.

    cd <repo root> && .venv/bin/python docs/methods/checks/run_all.py

Exit status 1 if any entry fails or any negative control passes. The cross-check against course/nn/losses.py
is included when the course package is importable.
"""
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import check_classification  # noqa: E402
import check_iou  # noqa: E402
import check_linear_models  # noqa: E402
import check_prior_fit  # noqa: E402
import check_regression  # noqa: E402
from fd import HEADER, row  # noqa: E402


def main():
    groups = [("classification (methods 2-4)", check_classification),
              ("linear models (method 2)", check_linear_models),
              ("size / offset regression (methods 3-4, geometry prior)", check_regression),
              ("IoU-type box losses (methods 3-4)", check_iou),
              ("per-camera height prior fit (geometry_regression.md)", check_prior_fit)]
    lines = [f"# Gradient checks for docs/methods (float64, central differences, eps = 1e-6)", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} on {platform.node()}, "
             f"Python {platform.python_version()}, NumPy {np.__version__}.", ""]
    all_ok = True
    for title, mod in groups:
        lines += [f"## {title}", "", HEADER]
        for name, wrt, res in mod.run():
            lines.append(row(name, wrt, res))
            all_ok &= res["ok"]
        lines.append("")
    import negative_controls
    lines += ["## negative controls (deliberately wrong gradients: every one must be caught)", "",
              "| wrong gradient | max rel. err | caught |", "|---|---|---|"]
    for name, res in negative_controls.cases():
        lines.append(f"| {name} | {res['max_rel']:.1e} | {'yes' if not res['ok'] else 'NO (checker too weak)'} |")
        all_ok &= not res["ok"]
    lines.append("")
    try:
        import cross_check_course
        rows = cross_check_course.run()
        lines += ["## agreement with course/nn/losses.py", "",
                  "| loss | max abs diff, value | max abs diff, gradient |", "|---|---|---|"]
        lines += [f"| {n} | {a:.1e} | {b:.1e} |" for n, a, b in rows]
        lines.append("")
    except ImportError as e:
        lines += [f"(cross-check with course/ skipped: {e})", ""]
    lines.append(f"Overall: {'PASS' if all_ok else 'FAIL'}")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(HERE, "results.md"), "w") as f:
        f.write(text)
    print(text)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
