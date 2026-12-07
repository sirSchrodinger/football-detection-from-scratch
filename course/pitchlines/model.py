"""PitchLineNet, the pitch-line role network, wired by hand (forward and backward) in course/ layers.

The same network as the product's train/pitchlines/model.py (PyTorch): input RGB in [0, 1] plus two
coordinate channels (x, y in [-1, 1]); encoder to stride 32 of ConvBN (3x3 conv without bias, batch norm,
SiLU) and residual blocks; at stride 32 a pyramid pooling module (adaptive average pooling to 1, 2 and 4
cells, 1x1 conv with bias + SiLU on each, bilinear back to the map's size, concatenated with the map, 1x1
ConvBN); a U-Net decoder (bilinear up to the skip's size, concatenated with the skip, a residual block);
a 1x1 head to 8 classes; bilinear to the input size. Widths (24, 48, 96, 160, 256): 4,913,440 parameters.

Parameter names follow the PyTorch module's structure (stem.0, e4.2.proj.1, d0.skip, ...), and
torch_key() maps each to the PyTorch state_dict key, so a checkpoint of either can be read by the other
side's tools and the two forward passes compared (train/pitchlines/course_net.py check-port).

Backward is the chain rule in reverse, written out: a residual block sends its gradient through both
branches and adds; a concatenation's gradient is split back to its inputs; the skip tensors' gradients
are added to the gradient coming down the encoder.

On the engine (course/engine; net.half() for mixed precision) the same wiring runs the fused kernels: ConvBN is
the conv kernel then one batch-norm + SiLU pass, Res fuses BN_b + skip (+ BN_skip) + SiLU into one pass; the
reference code below each branch is what the gradient checks and the parity tests compare them with.
"""
import json
import re

import numpy as np

from course import backend as B
from course import engine
from course.nn.layers import BatchNorm2d, Identity, SiLU
from course.nn.module import Module
from course.pitchlines.layers import AdaptiveAvgPool2d, LeanConv2d, Resize, concat, split

ORIGIN = "course.pitchlines.PitchLineNet"


class ConvBN(Module):
    """conv (k x k, stride s, padding k//2, no bias) -> BatchNorm2d -> SiLU (act=True)."""

    def __init__(self, cin, cout, k=3, s=1, act=True, seed=0):
        self.conv = LeanConv2d(cin, cout, k, stride=s, pad=k // 2, bias=False, seed=seed)
        self.bn = BatchNorm2d(cout)
        self.act = SiLU() if act else None

    def forward(self, x):
        self._fused = None
        if engine.active(x):  # conv kernel, then statistics + normalise + affine + SiLU in one pass
            from course.engine import bn as EB
            y, self._fused = EB.forward(self.bn, self.conv.forward(x), "silu" if self.act is not None else None)
            return y
        y = self.bn.forward(self.conv.forward(x))
        return self.act.forward(y) if self.act is not None else y

    def backward(self, dy):
        if getattr(self, "_fused", None) is not None:
            from course.engine import bn as EB
            dz, _ = EB.backward(dy, self._fused)
            self._fused = None
            return self.conv.backward(dz)
        if self.act is not None:
            dy = self.act.backward(dy)
        return self.conv.backward(self.bn.backward(dy))


class Res(Module):
    """y = SiLU(b(a(x)) + skip(x)); skip = identity, or a 1x1 ConvBN (no SiLU) when the width or stride
    changes. dx = a'(b'(dz)) + skip'(dz) with dz = SiLU'(dy)."""

    def __init__(self, cin, cout, s=1, seed=0):
        self.a = ConvBN(cin, cout, s=s, seed=seed)
        self.b = ConvBN(cout, cout, act=False, seed=seed + 1)
        self.skip = Identity() if (cin == cout and s == 1) else ConvBN(cin, cout, k=1, s=s, act=False, seed=seed + 2)
        self.act = SiLU()

    def forward(self, x):
        self._fused = None
        if engine.active(x):  # SiLU(BN_b(conv_b) + skip) in one pass, the skip's BN included
            from course.engine import bn as EB
            zb = self.b.conv.forward(self.a.forward(x))
            if isinstance(self.skip, Identity):
                y, self._fused = EB.forward(self.b.bn, zb, "silu", x2=x)
            else:
                y, self._fused = EB.forward(self.b.bn, zb, "silu", x2=self.skip.conv.forward(x), bn2=self.skip.bn)
            return y
        return self.act.forward(self.b.forward(self.a.forward(x)) + self.skip.forward(x))

    def backward(self, dy):
        if getattr(self, "_fused", None) is not None:
            from course.engine import bn as EB
            dzb, d2 = EB.backward(dy, self._fused)
            self._fused = None
            dx = self.a.backward(self.b.conv.backward(dzb))
            return dx + (d2 if isinstance(self.skip, Identity) else self.skip.conv.backward(d2))
        dz = self.act.backward(dy)
        return self.a.backward(self.b.backward(dz)) + self.skip.backward(dz)


class ProjAct(Module):
    """PPM cell projection: 1x1 conv with bias (no batch norm: at 1x1 it would normalise over the batch
    alone), then SiLU."""

    def __init__(self, cin, cout, seed=0):
        self.conv = LeanConv2d(cin, cout, 1, bias=True, seed=seed)
        self.act = SiLU()

    def forward(self, x):
        return self.act.forward(self.conv.forward(x))

    def backward(self, dy):
        return self.conv.backward(self.act.backward(dy))


class PPM(Module):
    """Pyramid pooling: out(concat[x, up(proj_b(pool_b(x))) for b in bins]).
    dx = dcat[x part] + sum_b pool_b'(proj_b'(up_b'(dcat[b part])))."""

    def __init__(self, c, bins=(1, 2, 4), seed=0):
        self.bins = tuple(bins)
        self.proj = [ProjAct(c, c // 4, seed=seed + i) for i in range(len(bins))]
        self.out = ConvBN(c + len(bins) * (c // 4), c, k=1, seed=seed + 10)
        self.pools = [AdaptiveAvgPool2d(b) for b in bins]
        self.ups = [Resize() for _ in bins]

    def forward(self, x):
        h, w = x.shape[-2:]
        xb = x.astype(np.float32) if x.dtype == np.float16 else x  # the pooled branches are tiny: float32
        feats = [x] + [up.forward(p.forward(pool.forward(xb)), (h, w)).astype(x.dtype)
                       for pool, p, up in zip(self.pools, self.proj, self.ups)]
        y, self._sizes = concat(feats)
        return self.out.forward(y)

    def backward(self, dy):
        parts = split(self.out.backward(dy), self._sizes)
        dx = parts[0].astype(np.float32) if parts[0].dtype == np.float16 else parts[0].copy()
        for d, pool, p, up in zip(parts[1:], self.pools, self.proj, self.ups):
            dx += pool.backward(p.backward(up.backward(d.astype(dx.dtype))))
        return dx.astype(parts[0].dtype)


def _run(mods, x):
    for m in mods:
        x = m.forward(x)
    return x


def _back(mods, d):
    for m in reversed(mods):
        d = m.backward(d)
    return d


class PitchLineNet(Module):
    def __init__(self, n_classes=8, widths=(24, 48, 96, 160, 256), seed=0):
        w0, w1, w2, w3, w4 = widths
        s = seed * 1000
        self.stem = [ConvBN(5, w0, s=2, seed=s + 1), Res(w0, w0, seed=s + 10)]                      # 1/2
        self.e1 = [Res(w0, w1, s=2, seed=s + 20), Res(w1, w1, seed=s + 30)]                          # 1/4
        self.e2 = [Res(w1, w2, s=2, seed=s + 40), Res(w2, w2, seed=s + 50)]                          # 1/8
        self.e3 = [Res(w2, w3, s=2, seed=s + 60), Res(w3, w3, seed=s + 70)]                          # 1/16
        self.e4 = [Res(w3, w4, s=2, seed=s + 80), Res(w4, w4, seed=s + 90), PPM(w4, seed=s + 100)]  # 1/32
        self.d3 = Res(w4 + w3, w3, seed=s + 200)
        self.d2 = Res(w3 + w2, w2, seed=s + 210)
        self.d1 = Res(w2 + w1, w1, seed=s + 220)
        self.d0 = Res(w1 + w0, w0, seed=s + 230)
        self.head = LeanConv2d(w0, n_classes, 1, bias=True, seed=s + 300)
        self.ups = [Resize() for _ in range(5)]  # d3, d2, d1, d0 inputs, and the output
        self.config = {"n_classes": n_classes, "widths": list(widths)}

    @staticmethod
    def coords(x):
        """[x, xs, ys]: xs, ys = linspace(-1, 1) across the width and down the height."""
        xp = B.xp_of(x)
        n, _, h, w = x.shape
        ys = xp.asarray(np.linspace(-1, 1, h), dtype=x.dtype).reshape(1, 1, h, 1)
        xs = xp.asarray(np.linspace(-1, 1, w), dtype=x.dtype).reshape(1, 1, 1, w)
        return xp.concatenate([x, xp.broadcast_to(xs, (n, 1, h, w)), xp.broadcast_to(ys, (n, 1, h, w))], axis=1)

    def half(self, on=True):
        """Mixed precision on the engine: float16 activations from the input on, float32 logits (the head writes
        float32), no input gradient (the first convolution skips its backward-data pass). Parameters stay float32."""
        self.mixed = bool(on)
        self.head.out_dtype = np.float32 if on else None
        self.stem[0].conv.need_dx = not on
        return self

    def forward(self, x):
        H, W = x.shape[-2:]
        xin = self.coords(x)
        if getattr(self, "mixed", False):
            xin = xin.astype(np.float16)
        s = _run(self.stem, xin)
        e1 = _run(self.e1, s)
        e2 = _run(self.e2, e1)
        e3 = _run(self.e3, e2)
        e4 = _run(self.e4, e3)
        self._cat = []
        d = e4
        for up, dec, skip in zip(self.ups[:4], (self.d3, self.d2, self.d1, self.d0), (e3, e2, e1, s)):
            y, sizes = concat([up.forward(d, skip.shape[-2:]), skip])
            self._cat.append(sizes)
            d = dec.forward(y)
        return self.ups[4].forward(self.head.forward(d), (H, W))

    def backward(self, dout):
        """dL/d(logits) -> fills every parameter's grad; returns dL/d(RGB input)."""
        dd = self.head.backward(self.ups[4].backward(dout))
        dskips = []
        for up, dec, sizes in zip(reversed(self.ups[:4]), (self.d0, self.d1, self.d2, self.d3), reversed(self._cat)):
            du, dskip = split(dec.backward(dd), sizes)
            dskips.append(dskip)
            dd = up.backward(du)
        ds_, de1_, de2_, de3_ = dskips  # the skips s, e1, e2, e3 in the order the decoder met them backwards
        de3 = _back(self.e4, dd) + de3_
        de2 = _back(self.e3, de3) + de2_
        de1 = _back(self.e2, de2) + de1_
        ds = _back(self.e1, de1) + ds_
        dx = _back(self.stem, ds)
        return None if dx is None else dx[:, :3]

    def predict(self, x):
        """Softmax probabilities (eval mode is the caller's choice)."""
        z = self.forward(x)
        xp = B.xp_of(z)
        e = xp.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------------------ PyTorch key names
_RULES = [(r"\.conv\.W$", ".0.weight"), (r"\.conv\.b$", ".0.bias"), (r"\.bn\.gamma$", ".1.weight"),
          (r"\.bn\.beta$", ".1.bias"), (r"\.bn\.running_(mean|var)$", r".1.running_\1"),
          (r"^head\.W$", "head.weight"), (r"^head\.b$", "head.bias")]


def torch_key(name):
    """This model's parameter/buffer name -> the PyTorch PitchLineNet state_dict key."""
    for pat, rep in _RULES:
        new, n = re.subn(pat, rep, name)
        if n:
            return new
    raise KeyError(name)


def from_torch_state(sd, model):
    """A PyTorch state_dict (as NumPy arrays) -> this model's state dict (same values, course names)."""
    names = [k for k, _ in model.named_parameters()] + [k for k, _ in model.named_buffers()]
    return {k: np.asarray(sd[torch_key(k)]) for k in names}


def save(model, path, **meta):
    """Weights and buffers (.npz) with the origin, the config and any metadata as JSON."""
    sd = model.state_dict()
    np.savez(path, __meta__=np.array(json.dumps({"origin": ORIGIN, "config": model.config, **meta})), **sd)


def load(path):
    """(model, meta) from save(); anything else is refused."""
    with np.load(path) as f:
        meta = json.loads(str(f["__meta__"]))
        if meta.get("origin") != ORIGIN:
            raise ValueError(f"{path}: not a {ORIGIN} checkpoint")
        m = PitchLineNet(**meta["config"])
        m.load_state_dict({k: f[k] for k in f.files if k != "__meta__"})
    return m, meta
