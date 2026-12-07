"""Method 4: CenterNet ("Objects as Points", Zhou et al. 2019) on the benchmarked stride-4 trunk
(docs/methods/m4_single_shot.md), with the paper's human-pose extension cut down to the three
points a 20-50 px player shows: the head and the two feet.

Output (N, 15, H/R, W/R), R = 4, in this channel order:
  HEAT      0       centre heat-map logit
  OFF       1:3     sub-cell offset of the centre (x, y), in cells
  SIZE      3:5     t_h = log(h / H_ANCHOR), t_r = log(w / (KAPPA h))
  KP        5:11    head, foot A, foot B relative to the centre, in units of the box height
                    (the feet are an unordered pair: A is the one further left in the image)
  KP_HEAT   11:13   head and foot heat-map logits
  KP_OFF    13:15   sub-cell offset of a head or foot peak (x, y), in cells, shared by both kinds

Trunk (m4_trunk of course/tools/bench.py, without its 1x1 output conv): stem to stride 4, two
convs at stride 8, nearest x2 upsampling back to stride 4. Two options make it stronger at a small
cost: levels=3 adds a stride-16 stage whose upsampled output is added at stride 8 (a wider receptive
field: context around a player), skip=True adds the stride-4 stem features back after the
upsampling (a U-Net skip) and fuses them with one more conv. Each head is conv 3x3, ReLU, conv 1x1,
as in CenterNet. The heat-map biases start at -log((1 - pi) / pi), pi = 0.01 (RetinaNet).

Backward is wired by hand: the heads' input gradients are summed, a skip or a stride-16 branch
sends its gradient back to where its input was taken, and additions pass the gradient to both
summands. Input height and width must be multiples of 8 (levels=2) or 16 (levels=3), so that
the upsampled maps line up with the ones they are added to.

in_ch = 4: RGB + the motion channel (course/centernet/motion.py). The stem's RGB weights are drawn exactly as for
in_ch = 3 and the extra channel's start at zero, so the two models start as the same function.
"""
import math

import numpy as np

from course import backend as B
from course.nn.layers import BatchNorm2d, Conv2d, ReLU, SiLU, Upsample
from course.nn.module import Module, Sequential

R = 4                 # output stride
H_ANCHOR = 48.0       # t_h = log(h / H_ANCHOR): players are trained at ~28-64 px
KAPPA = 0.43          # t_r = log(w / (KAPPA h)): players are ~2.3x taller than wide
PRIOR = 0.01          # initial heat-map probability

HEAT, OFF, SIZE, KP, KP_HEAT, KP_OFF = 0, slice(1, 3), slice(3, 5), slice(5, 11), slice(11, 13), slice(13, 15)
HEAD_SIZES = (1, 4, 10)   # heat | offset + size | pose (kp, kp heat, kp offset)
N_OUT = sum(HEAD_SIZES)


class CenterNet(Module):
    def __init__(self, c=32, head_c=16, levels=2, skip=False, seed=0, dtype=np.float32, in_ch=3):
        if levels not in (2, 3):
            raise ValueError("levels is 2 (stride 8, as benchmarked) or 3 (adds stride 16)")
        if in_ch < 3:
            raise ValueError("in_ch is 3 (RGB) or more (RGB + extra channels, course/centernet/motion.py)")
        self.config = {"c": c, "head_c": head_c, "levels": levels, "skip": bool(skip), "seed": seed}
        if in_ch != 3:          # an RGB model's config stays as it was
            self.config["in_ch"] = in_ch
        seeds = iter(range(1000 * seed + 1, 1000 * seed + 1000))
        h = c // 2

        def cbs(c_in, c_out, stride):
            return [Conv2d(c_in, c_out, 3, stride, 1, bias=False, seed=next(seeds), dtype=dtype),
                    BatchNorm2d(c_out, dtype=dtype), SiLU()]

        self.stem = Sequential(*cbs(3, h, 2), *cbs(h, c, 2), *cbs(c, c, 1))
        if in_ch != 3:  # the RGB weight drawn as above (its seed, fan_in 27), then zero columns for the extra channels
            from course.centernet.motion import widen_conv
            widen_conv(self.stem[0], in_ch)
        self.down = Sequential(*cbs(c, 2 * c, 2), *cbs(2 * c, 2 * c, 1))
        self.deep = Sequential(*cbs(2 * c, 4 * c, 2), *cbs(4 * c, 4 * c, 1)) if levels == 3 else None
        self.deep_up = (Sequential(Upsample(2), Conv2d(4 * c, 2 * c, 1, bias=False, seed=next(seeds), dtype=dtype),
                                   BatchNorm2d(2 * c, dtype=dtype)) if levels == 3 else None)
        self.up = Sequential(Upsample(2), *cbs(2 * c, c, 1))
        self.fuse = Sequential(*cbs(c, c, 1)) if skip else None
        self.heads = [Sequential(Conv2d(c, head_c, 3, 1, 1, seed=next(seeds), dtype=dtype), ReLU(),
                                 Conv2d(head_c, k, 1, init="lecun", seed=next(seeds), dtype=dtype))
                      for k in HEAD_SIZES]
        b0 = -math.log((1 - PRIOR) / PRIOR)
        self.heads[0][2].b.data[...] = b0
        # the pose head's channel 0 is output channel KP.start
        self.heads[2][2].b.data[KP_HEAT.start - KP.start:KP_HEAT.stop - KP.start] = b0

    def half(self, on=True):
        """Mixed precision on course/engine: float16 activations from the input on, float32 outputs (the loss
        reads them), no input gradient (the first convolution skips its backward-data pass)."""
        self.mixed = bool(on)
        self.stem[0].need_dx = not on
        return self

    @property
    def in_ch(self):
        return int(self.stem[0].W.data.shape[1])

    def widen(self, in_ch):
        """Extra input channels on a loaded RGB model (fine-tuning an RGB pretraining with the motion channel):
        zero columns in the stem's first weight, the config records in_ch."""
        from course.centernet.motion import widen_conv
        widen_conv(self.stem[0], in_ch)
        if in_ch != 3:
            self.config["in_ch"] = in_ch
        return self

    @property
    def multiple(self):
        return 8 if self.deep is None else 16

    def forward(self, x):
        m = self.multiple
        if x.shape[2] % m or x.shape[3] % m:
            raise ValueError(f"input {x.shape[2]}x{x.shape[3]}: height and width must be multiples of {m}")
        if getattr(self, "mixed", False):
            x = x.astype(np.float16)
        f4 = self.stem.forward(x)
        f8 = self.down.forward(f4)
        if self.deep is not None:
            f8 = f8 + self.deep_up.forward(self.deep.forward(f8))
        u = self.up.forward(f8)
        if self.fuse is not None:
            u = self.fuse.forward(u + f4)
        outs = [hd.forward(u) for hd in self.heads]
        out = B.xp_of(u).concatenate(outs, axis=1)
        return out.astype(np.float32) if out.dtype == np.float16 else out

    def backward(self, dout):
        du, i = None, 0
        for hd, k in zip(self.heads, HEAD_SIZES):
            g = hd.backward(dout[:, i:i + k])
            du = g if du is None else du + g
            i += k
        df4_skip = None
        if self.fuse is not None:
            du = self.fuse.backward(du)
            df4_skip = du
        df8 = self.up.backward(du)
        if self.deep is not None:
            df8 = df8 + self.deep.backward(self.deep_up.backward(df8))
        df4 = self.down.backward(df8)
        if df4_skip is not None:
            df4 = df4 + df4_skip
        return self.stem.backward(df4)


def build(config):
    """A model from a saved config dict (config.json next to a checkpoint)."""
    keys = ("c", "head_c", "levels", "skip", "seed", "in_ch")
    return CenterNet(**{k: config[k] for k in keys if k in config})
