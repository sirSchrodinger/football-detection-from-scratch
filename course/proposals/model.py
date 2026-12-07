"""The method-3 network: the benchmarked 64 x 32 crop classifier (course/tools/bench.py, m3_classifier) and a
box head on its spatial features (design m3 §1, §6.2).

  trunk  conv 3x3 (C_in -> 16) BN ReLU, max-pool 2, conv 3x3 (16 -> 32) BN ReLU, max-pool 2,
         conv 3x3 (32 -> 64) BN ReLU                                  -> F (N, 64, 16, 8)
  cls    global average pool, Linear(64, 2)                           -> two logits
  box    conv 1x1 (64 -> 8), flatten (1,024), Linear(1024, 4)         -> four normalised R-CNN deltas
Output (N, 6): logits in columns 0-1, deltas in 2-5. With 3 input channels the classifier part has 23,826
parameters (the benchmark's count) and the box head 4,620. Global pooling makes the class head nearly
translation-invariant, which is why the box head reads the 16 x 8 map before pooling.

Backward by hand: the two heads' gradients with respect to F are summed and sent through the trunk.
The box head's last layer starts at a tenth of its LeCun scale, so the first boxes are close to the
proposals ("sensible zero", geometry §b.2).
"""
import numpy as np

from course import backend as B
from course.nn.layers import BatchNorm2d, Conv2d, Flatten, GlobalAvgPool2d, Linear, MaxPool2d, ReLU
from course.nn.module import Module, Sequential

CROP_H, CROP_W = 64, 32


class M3Net(Module):
    def __init__(self, in_ch=3, seed=0, dtype=np.float32, crop=(CROP_H, CROP_W)):
        self.config = {"in_ch": in_ch, "seed": seed}
        if tuple(crop) != (CROP_H, CROP_W):       # smaller inputs for gradient checks (fewer ReLU / pool kinks)
            self.config["crop"] = list(crop)
        s = 10 * seed
        self.trunk = Sequential(
            Conv2d(in_ch, 16, 3, 1, 1, bias=False, seed=s + 1, dtype=dtype), BatchNorm2d(16, dtype=dtype), ReLU(),
            MaxPool2d(2),
            Conv2d(16, 32, 3, 1, 1, bias=False, seed=s + 2, dtype=dtype), BatchNorm2d(32, dtype=dtype), ReLU(),
            MaxPool2d(2),
            Conv2d(32, 64, 3, 1, 1, bias=False, seed=s + 3, dtype=dtype), BatchNorm2d(64, dtype=dtype), ReLU())
        self.gap = GlobalAvgPool2d()
        self.cls = Linear(64, 2, seed=s + 4, dtype=dtype)
        self.box_conv = Conv2d(64, 8, 1, init="lecun", seed=s + 5, dtype=dtype)
        self.flat = Flatten()
        self.box = Linear(8 * (crop[0] // 4) * (crop[1] // 4), 4, init="lecun", seed=s + 6, dtype=dtype)
        self.box.W.data *= 0.1

    def forward(self, x):
        xp = B.xp_of(x)
        f = self.trunk.forward(x)
        z = self.cls.forward(self.gap.forward(f))
        d = self.box.forward(self.flat.forward(self.box_conv.forward(f)))
        return xp.concatenate([z, d.astype(z.dtype)], axis=1)

    def backward(self, dout):
        df = self.gap.backward(self.cls.backward(dout[:, :2]))
        df = df + self.box_conv.backward(self.flat.backward(self.box.backward(dout[:, 2:])))
        return self.trunk.backward(df)

    def classifier_params(self):
        return int(sum(p.data.size for p in self.trunk.parameters() + self.cls.parameters()))


def build(cfg):
    return M3Net(in_ch=cfg.get("in_ch", 3), seed=cfg.get("seed", 0), crop=tuple(cfg.get("crop", (CROP_H, CROP_W))))
