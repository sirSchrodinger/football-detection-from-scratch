"""Probability maps of a trained course PitchLineNet (NumPy/CuPy).

predict_tta(net, x): softmax, averaged with the mirror image's (the product's evaluate.predict).

    python -m course.pitchlines.infer --ckpt <best.npz> --serve [--xp cupy]
        a pipe server for the product's evaluation (train/pitchlines/course_net.py): reads arrays in NumPy's
        .npy format from stdin (send / recv), x (N, 3, H, W) float32 RGB in [0, 1] (decoded and resized on the product
        side, course/ decodes no images), and writes predict_tta(x) (N, 8, H, W) float32 to stdout, until
        stdin closes (--plain: the softmax alone, no mirror average). Nothing but the arrays goes to stdout;
        messages go to stderr.
"""
import argparse
import os
import sys

import numpy as np

from course import backend as B


def predict_tta(net, x):
    """x (N, 3, H, W) on any backend -> NumPy (N, K, H, W): 0.5 (p(x) + mirror(p(mirror(x))))."""
    xb = B.asarray(x)
    p = net.predict(xb)
    q = net.predict(B.xp_of(xb).ascontiguousarray(xb[..., ::-1]))[..., ::-1]
    return B.to_numpy(0.5 * (p + q)).astype(np.float32)


def predict_plain(net, x):
    """x (N, 3, H, W) -> NumPy softmax (N, K, H, W), no mirror average (train.py's select evaluation)."""
    return B.to_numpy(net.predict(B.asarray(x))).astype(np.float32)


def send(fp, a):
    """One array in NumPy's .npy format to a stream (a pipe: no seeking, so not np.save)."""
    a = np.ascontiguousarray(a)
    np.lib.format.write_array_header_2_0(fp, {"descr": np.lib.format.dtype_to_descr(a.dtype),
                                              "fortran_order": False, "shape": a.shape})
    fp.write(a.tobytes())
    fp.flush()


def recv(fp):
    """One array written by send(); EOFError when the stream has ended."""
    try:
        version = np.lib.format.read_magic(fp)
    except ValueError as e:  # NumPy reports an empty stream as a ValueError
        raise EOFError(str(e))
    read_header = np.lib.format.read_array_header_2_0 if version == (2, 0) else np.lib.format.read_array_header_1_0
    shape, fortran, dtype = read_header(fp)
    n = int(np.prod(shape)) * dtype.itemsize
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = fp.readinto(view[got:])
        if not k:
            raise EOFError(f"stream ended after {got} of {n} bytes")
        got += k
    return np.frombuffer(buf, dtype=dtype).reshape(shape)


def serve(ckpt, plain=False):
    from course.pitchlines.model import load
    net, meta = load(ckpt)
    net.eval()
    print(f"course PitchLineNet {ckpt} (step {meta.get('step')}) on {B.name()}", file=sys.stderr, flush=True)
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    n = 0
    while True:
        try:
            x = recv(inp)
        except EOFError:
            break
        send(out, (predict_plain if plain else predict_tta)(net, x.astype(np.float32)))
        n += 1
    print(f"served {n} arrays", file=sys.stderr, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--plain", action="store_true", help="serve plain softmax maps (no mirror average)")
    ap.add_argument("--xp", choices=("numpy", "cupy"), default=os.environ.get("HALISAHA_XP", "numpy"))
    a = ap.parse_args(argv)
    B.use(a.xp)
    if a.serve:
        serve(a.ckpt, plain=a.plain)


if __name__ == "__main__":
    main()
