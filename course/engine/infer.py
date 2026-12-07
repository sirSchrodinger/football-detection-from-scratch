"""Inference on the engine: networks with batch norm folded into their convolutions, run by the kernels of
kernels/infer.cu and kernels/decode.cu, every launch through cuda.Kernel (so course/engine/plan.py can record a
forward pass and runtime/ can replay it).

Layout and precision: activations NHWC in float16 (kernels/infer.cu says why NHWC), weights float16 as a row-major
F x Kp matrix with k = (i kw + j) Cp + c (Cp: the input's channels in memory, a power of two >= 4; Kp: K = kh kw Cp
rounded up to 32, zero-padded), biases float32, every product accumulated in float32 on the tensor cores; head
outputs float32.

Folding (the export rule of docs/system_v2.md §7): a convolution W, b followed by batch norm in eval mode
(gamma, beta, running mean mu, running variance v, eps) is the convolution
    W'[f] = W[f] s[f],   b'[f] = (b[f] - mu[f]) s[f] + beta[f],   s = gamma / sqrt(v + eps)
computed in float64 from the float32 parameters, W' rounded once to float16, b' to float32. The folded network
computes the trained function up to these roundings and float16 storage at other points than the training path's
(tests/test_engine_infer.py measures the difference).

    Conv(W, b, stride, pad, act, cin)    y = act(conv(x) + b [+ residual]); residual of the output's size, or the
                                         nearest x2 upsampling of a map half the size (rs = 1: a neck's top-down
                                         step, y = lateral(x) + up2(y_prev), in one pass)
    Heads(W1, b1, W2, b2, sizes)         the five heads (3 x 3 conv, ReLU, 1 x 1 conv each) in one pass
    maxpool3s2(x), colour(...)           max-pool 3 x 3 s2 p1; YUV 4:2:0 pictures -> the normalised input
    Decoder(cfg)                         halisaha/nets/detector_decode.decode + clip_to_frame on the device

Every array these functions create comes from empty(), which plan.trace watches; nothing here runs a CuPy
operation on the device, so a traced forward is all launches of our kernels.
"""
import numpy as np

from course.engine import cuda as EC

SRC, DSRC = "infer.cu", "decode.cu"
DEC_OPTIONS = ("--fmad=false",)
ALLOC = None          # plan.trace's recorder of allocations: ALLOC(array) after each empty()
ACTS = {None: 0, "identity": 0, "silu": 1, "relu": 2}

# conv tile configurations: (BM, BN, warps along M, warps along N, pipeline stages). Every configuration adds the
# products of an output element in the same order (K tiles of 32 in order, two k16 steps each), so all give the
# same bits: tune() may choose per layer by speed alone.
CONFIGS = {"128x128": (128, 128, 2, 4, 3), "128x64": (128, 64, 4, 2, 4), "128x128w4": (128, 128, 2, 2, 3),
           "256x128": (256, 128, 4, 2, 3), "64x64": (64, 64, 2, 2, 4), "256x64": (256, 64, 4, 2, 3)}
RECORD = None         # tune()'s recorder of convolution calls
HEADS_CONFIGS = {"128x8w": (128, 2, 4, 3), "128x4w": (128, 2, 2, 3), "256x8w": (256, 4, 2, 3)}
MEAN = (0.485, 0.456, 0.406)   # detector_decode's normalisation (float32 there)
STD = (0.229, 0.224, 0.225)


def _dev(a):
    """a on the device when CuPy has one (else left in NumPy: the CPU checks build the same objects)."""
    try:
        import cupy
        if cupy.cuda.is_available():
            return cupy.asarray(a)
    except Exception:
        pass
    return a


def ref_conv(x, W, b, stride, pad, act=0, res=None, rs=0):
    """float64 NHWC reference of Conv: x (N, H, W, cin) with cin >= C, W (F, C, kh, kw)."""
    x = np.asarray(x, np.float64)
    N, H, Wd, _ = x.shape
    F, C, kh, kw = W.shape
    Ho, Wo = (H + 2 * pad - kh) // stride + 1, (Wd + 2 * pad - kw) // stride + 1
    xp = np.zeros((N, H + 2 * pad, Wd + 2 * pad, C))
    xp[:, pad:pad + H, pad:pad + Wd] = x[..., :C]
    y = np.zeros((N, Ho, Wo, F))
    for i in range(kh):
        for j in range(kw):
            win = xp[:, i:i + stride * (Ho - 1) + 1:stride, j:j + stride * (Wo - 1) + 1:stride, :]
            y += win @ np.asarray(W[:, :, i, j], np.float64).T
    if b is not None:
        y += b
    if res is not None:
        y += np.repeat(np.repeat(np.asarray(res, np.float64), 1 << rs, 1), 1 << rs, 2)[:, :Ho, :Wo]
    if act == 2:
        y = np.maximum(y, 0)
    elif act == 1:
        y = y / (1 + np.exp(-y))
    return y


def ref_maxpool3s2(x):
    N, H, W, C = x.shape
    Ho, Wo = (H - 1) // 2 + 1, (W - 1) // 2 + 1
    xp = np.full((N, H + 2, W + 2, C), -np.inf)
    xp[:, 1:H + 1, 1:W + 1] = x
    y = np.full((N, Ho, Wo, C), -np.inf)
    for i in range(3):
        for j in range(3):
            y = np.maximum(y, xp[:, i:i + 2 * (Ho - 1) + 1:2, j:j + 2 * (Wo - 1) + 1:2])
    return y


def empty(shape, dtype):
    import cupy
    a = cupy.empty(shape, dtype)
    if ALLOC is not None:
        ALLOC(a)
    return a


def smem_bytes(cfg):
    bm, bn, _, _, st = CONFIGS[cfg]
    return st * (bm + bn) * 32 * 2


def conv_name(kh, kw, cfg, vec, out32):
    bm, bn, wm, wn, st = CONFIGS[cfg]
    return f"eng::conv_nhwc<{kh},{kw},{bm},{bn},{wm},{wn},{st},{vec},{int(out32)}>"


def heads_name(cfg):
    return "eng::heads_nhwc<{},{},{},{}>".format(*HEADS_CONFIGS[cfg])


def heads_smem(cfg):
    bm, wm, wn, st = HEADS_CONFIGS[cfg]
    return max(st * (bm + 128) * 32 * 2, (bm + 8) * (128 + 8) * 2)


# The instantiations compiled together (one NVRTC call); anything else compiles on its own.
GROUP = sorted({conv_name(k, k, c, v, o) for k, v in ((7, 4), (3, 8), (1, 8)) for c in CONFIGS for o in (0, 1)
                if k != 7 or CONFIGS[c][1] == 64}
               | {heads_name(c) for c in HEADS_CONFIGS} | {"eng::maxpool3s2_nhwc", "eng::yuv_norm_nhwc4", "eng::fill_u32"})
DGROUP = ["eng::cand_hm", "eng::topk_nms"]


def kernel(name):
    if name in GROUP:
        return EC.plan_kernel(SRC, name, group=GROUP)
    if name in DGROUP:
        return EC.plan_kernel(DSRC, name, group=DGROUP, options=DEC_OPTIONS)
    return EC.plan_kernel(SRC, name)


def i32(*v):
    return tuple(np.int32(int(a)) for a in v)


def _log2(c):
    s = int(c).bit_length() - 1
    if (1 << s) != c:
        raise ValueError(f"{c} channels: a power of two is needed")
    return s


# ------------------------------------------------------------------------------------------ weights
def fold_bn(W, b, bn):
    """(W', b') of a convolution (W (F, C, kh, kw), bias b or None) followed by an eval-mode BatchNorm; float64."""
    W = np.asarray(_np(W), np.float64)
    g, beta = _np(bn.gamma.data).astype(np.float64), _np(bn.beta.data).astype(np.float64)
    mu, var = _np(bn.running_mean).astype(np.float64), _np(bn.running_var).astype(np.float64)
    s = g / np.sqrt(var + float(bn.eps))
    b0 = np.zeros(W.shape[0]) if b is None else _np(b).astype(np.float64)
    return W * s[:, None, None, None], (b0 - mu) * s + beta


def _np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def weight_matrix(W, cin):
    """W (F, C, kh, kw) -> (F, Kp) float16, k = (i kw + j) cin + c, channels C..cin-1 and K..Kp-1 zero."""
    W = np.asarray(W, np.float64)
    F, C, kh, kw = W.shape
    if cin < C:
        raise ValueError(f"cin {cin} < {C}")
    Wt = np.zeros((F, kh, kw, cin))
    Wt[..., :C] = W.transpose(0, 2, 3, 1)
    K = kh * kw * cin
    Kp = -(-K // 32) * 32
    m = np.zeros((F, Kp), np.float16)
    m[:, :K] = Wt.reshape(F, K).astype(np.float16)
    return m, K, Kp


# ------------------------------------------------------------------------------------------- layers
class Conv:
    """A folded convolution: y = act(conv(x) + b [+ r]) on NHWC float16 x (N, H, W, cin)."""

    def __init__(self, W, b, stride, pad, act=None, cin=None, name=""):
        W = np.asarray(W, np.float64)
        self.F, C, self.kh, self.kw = W.shape
        if self.F % 2:
            raise ValueError("an even number of output channels is needed")
        self.cin = int(cin or C)
        self.vec = 8 if self.cin >= 8 else 4
        self.stride, self.pad, self.act, self.name = int(stride), int(pad), ACTS[act], name
        wk, self.K, self.Kp = weight_matrix(W, self.cin)
        self.W64, self.b64 = W, (None if b is None else np.asarray(b, np.float64))
        self.wk = _dev(wk)
        self.bias = _dev(np.asarray(b, np.float32)) if b is not None else None
        self.cfg = "128x128" if self.F % 128 == 0 else "128x64"

    def reference(self, x, res=None, rs=0):
        """float64 twin: the folded convolution in exact arithmetic."""
        return ref_conv(x, self.W64, self.b64, self.stride, self.pad, self.act, res, rs)

    def weights(self):
        out = [(self.name + ".wk", self.wk)]
        if self.bias is not None:
            out.append((self.name + ".b", self.bias))
        return out

    def out_hw(self, H, W):
        return (H + 2 * self.pad - self.kh) // self.stride + 1, (W + 2 * self.pad - self.kw) // self.stride + 1

    def candidates(self):
        """The tile configurations that fit this layer's output channels."""
        return [c for c, v in CONFIGS.items() if v[1] <= max(64, self.F) and (self.F % v[1] == 0 or v[1] == 64)]

    def __call__(self, x, res=None, rs=0, out32=False):
        N, H, W, C = x.shape
        if C != self.cin or x.dtype != np.float16:
            raise ValueError(f"{self.name}: input {x.shape} {x.dtype}, expected {self.cin} float16 channels")
        if RECORD is not None:
            RECORD.append((self, (x, res, rs, out32)))
        Ho, Wo = self.out_hw(H, W)
        if res is not None and tuple(res.shape) != (N, Ho >> rs, Wo >> rs, self.F):
            raise ValueError(f"{self.name}: residual {res.shape} for output {(N, Ho, Wo, self.F)} at rs {rs}")
        y = empty((N, Ho, Wo, self.F), np.float32 if out32 else np.float16)
        k = kernel(conv_name(self.kh, self.kw, self.cfg, self.vec, out32))
        smem = smem_bytes(self.cfg)
        k.need_smem(smem)
        bm, bn = CONFIGS[self.cfg][:2]
        M = N * Ho * Wo
        grid = (-(-M // bm), -(-self.F // bn), 1)
        nt = CONFIGS[self.cfg][2] * CONFIGS[self.cfg][3] * 32
        args = (x, self.wk, self.bias if self.bias is not None else self.wk, res if res is not None else x, y) + \
            i32(N, H, W, _log2(self.cin), self.F, Ho, Wo, self.stride, self.pad, self.K, self.Kp,
                self.bias is not None, res is not None, rs, self.act)
        k(grid, (nt, 1, 1), args, shared_mem=smem)
        return y


class Heads:
    """The detector's heads: W1 (n_heads * 128, C, 3, 3) and b1 (one 3 x 3 conv per head, stacked), W2 (CO, n *
    128, 1, 1) block-diagonal and b2 (one 1 x 1 conv per head), sizes [channels of each head]. Output (N, H, W, CO)
    float32: the heads' channels side by side."""

    def __init__(self, W1, b1, W2, b2, sizes, name="heads"):
        W1, W2 = np.asarray(W1, np.float64), np.asarray(W2, np.float64)
        n = len(sizes)
        if n != 5 or W1.shape[0] != 5 * 128 or W1.shape[2:] != (3, 3) or max(sizes) > 8:
            raise ValueError("five heads of 128 hidden channels and at most 8 outputs each")
        self.cin = W1.shape[1]
        wk, self.K, self.Kp = weight_matrix(W1, self.cin)
        self.W1_64, self.b1_64 = W1, np.asarray(b1, np.float64)
        self.W2_64, self.b2_64 = W2, np.asarray(b2, np.float64)
        self.wk = _dev(wk)
        self.b1 = _dev(np.asarray(b1, np.float32))
        self.CO = int(sum(sizes))
        off = np.cumsum([0] + list(sizes))
        w2 = np.zeros((self.CO, 128), np.float64)
        for h in range(n):
            w2[off[h]:off[h + 1]] = W2[off[h]:off[h + 1], h * 128:(h + 1) * 128, 0, 0]
        self.w2 = _dev(w2.astype(np.float16))
        self.b2 = _dev(np.asarray(b2, np.float32))
        self.ho, self.hn = [int(v) for v in off[:-1]], [int(v) for v in sizes]
        self.name = name
        self.cfg = "128x8w"

    def candidates(self):
        return list(HEADS_CONFIGS)

    def weights(self):
        return [(self.name + ".wk", self.wk), (self.name + ".b1", self.b1), (self.name + ".w2", self.w2),
                (self.name + ".b2", self.b2)]

    def reference(self, x):
        """float64 twin (the hidden map unrounded)."""
        hid = ref_conv(x, self.W1_64, self.b1_64, 1, 1, 2)
        return hid @ self.W2_64[:, :, 0, 0].T + self.b2_64

    def __call__(self, x):
        N, H, W, C = x.shape
        if C != self.cin or x.dtype != np.float16:
            raise ValueError(f"heads: input {x.shape} {x.dtype}")
        if RECORD is not None:
            RECORD.append((self, (x,)))
        y = empty((N, H, W, self.CO), np.float32)
        k = kernel(heads_name(self.cfg))
        smem = heads_smem(self.cfg)
        k.need_smem(smem)
        bm, wm, wn, _ = HEADS_CONFIGS[self.cfg]
        M = N * H * W
        args = (x, self.wk, self.b1, self.w2, self.b2, y) + i32(N, H, W, _log2(C), self.Kp, self.CO, *self.ho,
                                                                *self.hn)
        k((-(-M // bm), 5, 1), (wm * wn * 32, 1, 1), args, shared_mem=smem)
        return y


def tune(forward, x, reps=10):
    """Choose each convolution's (and the heads') tile configuration by its measured time on the shapes forward(x)
    gives it (CUDA events, median of reps after two warm-up launches). Returns {layer name: (configuration, ms)}."""
    import cupy
    global RECORD
    RECORD = []
    try:
        forward(x)
    finally:
        calls, RECORD = RECORD, None
    chosen = {}
    for layer, args in calls:
        best = None
        for cfg in layer.candidates():
            layer.cfg = cfg
            ts = []
            for r in range(reps + 2):
                e0, e1 = cupy.cuda.Event(), cupy.cuda.Event()
                e0.record()
                layer(*args)
                e1.record()
                e1.synchronize()
                if r >= 2:
                    ts.append(cupy.cuda.get_elapsed_time(e0, e1))
            ms = float(np.median(ts))
            if best is None or ms < best[1]:
                best = (cfg, ms)
        layer.cfg = best[0]
        chosen[layer.name] = best
    return chosen


def maxpool3s2(x):
    N, H, W, C = x.shape
    if C % 8 or x.dtype != np.float16:
        raise ValueError("max-pool: float16 with channels a multiple of 8")
    Ho, Wo = (H - 1) // 2 + 1, (W - 1) // 2 + 1
    y = empty((N, Ho, Wo, C), np.float16)
    total = N * Ho * Wo * (C // 8)
    kernel("eng::maxpool3s2_nhwc")((max(1, min(8192, -(-total // 256))), 1, 1), (256, 1, 1),
                                   (x, y) + i32(N, H, W, C, Ho, Wo))
    return y


def colour(yuv, coef, ms, B, H, W, Hp, Wp, pic_stride):
    """yuv: uint8 device buffer of B pictures (Y, U, V packed, pic_stride bytes apart); coef (B, 6) int32 of
    swscale_table; ms (6,) float32 mean, std. -> (B, Hp, Wp, 4) float16."""
    if H % 2 or W % 2:
        raise ValueError("colour: even picture sizes")
    y = empty((B, Hp, Wp, 4), np.float16)
    total = B * Hp * Wp
    kernel("eng::yuv_norm_nhwc4")((max(1, min(16384, -(-total // 256))), 1, 1), (256, 1, 1),
                                  (yuv, np.int64(pic_stride), coef, ms, y) + i32(B, H, W, Hp, Wp))
    return y


def swscale_table(matrix, range_):
    """The 6 int32 constants of yuv_norm_nhwc4 for a stream: course/io/yuv.swscale_coefficients' yc, yoff, vr, ub,
    ug, vg."""
    from course.io.yuv import swscale_coefficients
    c = swscale_coefficients(matrix, range_)
    return np.array([c["yc"], c["yoff"], c["vr"], c["ub"], c["ug"], c["vg"]], np.int32)


def mean_std():
    return np.array(list(MEAN) + list(STD), np.float32)


def fill_u32(a, v=0):
    n = int(a.size)
    kernel("eng::fill_u32")((max(1, min(1024, -(-n // 256))), 1, 1), (256, 1, 1), (a, np.uint32(v), np.int32(n)))


class Decoder:
    """detector_decode.decode + clip_to_frame on the device. __call__(logits (B, Ho, Wo, 13) float32, frame (H, W))
    -> (count (B,) int32, dets (B, k, 13) float32: x1 y1 x2 y2 score kp(6) ori(2), records past count zero)."""

    DEFAULT = {"peak": 0.01, "hi": 0.3, "nms": 0.6, "k": 100}
    MAX_CAND = 400

    def __init__(self, cfg=None, stride=4):
        self.cfg = {**self.DEFAULT, **(cfg or {})}
        self.stride = stride

    def __call__(self, logits, frame_hw):
        B, Ho, Wo, CO = logits.shape
        if CO != 13 or logits.dtype != np.float32:
            raise ValueError("decoder: (B, Ho, Wo, 13) float32 head outputs")
        cap = Ho * Wo
        count = empty((B,), np.uint32)
        keys = empty((B, cap), np.uint64)
        n_out = empty((B,), np.int32)
        dets = empty((B, self.cfg["k"], 13), np.float32)
        fill_u32(count, 0)
        kernel("eng::cand_hm")((max(1, min(64, -(-cap // 256))), B, 1), (256, 1, 1),
                               (logits, np.int32(CO), np.int32(Ho), np.int32(Wo), np.float32(self.cfg["peak"]),
                                np.float32(self.cfg["hi"]), keys, count, np.int32(cap)))
        H, W = frame_hw
        kernel("eng::topk_nms")((B, 1, 1), (1024, 1, 1),
                                (logits, np.int32(CO), np.int32(Ho), np.int32(Wo), keys, count, np.int32(cap),
                                 np.int32(self.MAX_CAND), np.int32(self.cfg["k"]), np.float32(self.cfg["nms"]),
                                 np.float32(self.stride), np.float32(W), np.float32(H), n_out, dets))
        return n_out, dets
