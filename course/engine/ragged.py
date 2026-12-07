"""Ragged convolutions (kernels/rconv.cu): one launch computes a device-side list of output blocks of many pictures
("slots", each with its own sizes and weights), in float16, INT8 or FP8 (e4m3) on the tensor cores. Dense inference
lists every block; change-based inference (halisaha/incremental) the blocks whose inputs changed. Every launch goes
through cuda.plan_kernel and every array a caller passes comes from its own buffers, so course/engine/plan.py records
a forward made of these launches.

Layouts. Activations NHWC with C = a power of two of channels in memory (>= 4), float16 (2 bytes), or one byte: u8 /
s8 (INT8, a per-tensor scale s: value = q s) or e4m3 (FP8, value = e4m3(q) s). Weights: a row-major F x Kp matrix,
k = (i KW + j) C + c, float16 (Kp = K rounded up to 32) or one byte (Kp rounded up to 64), zero-padded.

Quantisation (INT8, FP8): weights per output channel, symmetric: s_w[f] = max |W[f]| / 127 (INT8) or / 448 (e4m3);
activations per tensor with the scale a calibration chose (train/efficiency/quant.py: the camera's own pictures).
The kernel's per-channel factor m[f] = s_in s_w[f] turns the integer (or e4m3) sum into the float value:

    v = act(((float) acc m[f] + b[f]) + (float) r s_res)     each step rounded once (float32)
    q = clamp(round_half_even(v / s_out))                    u8 [0, 255], s8 [-127, 127]; e4m3: saturating at 448

INT8 is exact up to that epilogue (int32 sums), so ref_conv8 reproduces it bit for bit; FP8 sums in float32 inside
the tensor core, so its reference agrees to rounding.

    L = RConv.fp16(conv)                         from course/engine/infer.Conv (folded float64 weights)
    L = RConv.int8(conv, s_in, s_out, in_signed, out_fmt)   out_fmt "u8", "s8", "f32"
    L = RConv.fp8(conv, s_in, s_out, out_fmt)               out_fmt "e4m3", "f32"
    L.launch(src, res, out, wbuf, bbuf, mbuf, slots, lists, count, grid, res_fmt)
"""
import numpy as np

from course.engine import cuda as EC

SRC = "rconv.cu"
BH = BW = 8
STAGES, WARPS_M = 3, 4
RSLOT_N = 12
RS_IN, RS_OUT, RS_RES, RS_W, RS_B, RS_H, RS_WD, RS_HO, RS_WO, RS_M, RS_QOUT, RS_QRES = range(12)
KINDS = {"fp16": 0, "u8": 1, "s8": 2, "e4m3": 3}
OUTS = {"fp16": 0, "f32": 1, "u8": 2, "s8": 3, "e4m3": 4}
RES_FMT = OUTS
E4M3_MAX = 448.0


def bn_of(F):
    return 8 if F <= 8 else 16 if F <= 16 else 32


def vecb(cin, kind):
    """Bytes of one A chunk: a pixel's run of channels (at most 16 bytes)."""
    es = 2 if kind == 0 else 1
    return min(16, cin * es)


def conv_name(k, bn, vb, kind, out):
    return f"eng::rconv<{k},{k},{BH},{BW},{bn},{WARPS_M},1,{STAGES},{vb},{kind},{out}>"


def smem_bytes(bn):
    return STAGES * (BH * BW + bn) * 64


# the direct (CUDA-core) shapes compiled: (kernel size, F, cin, float32 out) of the students' narrow layers
DIRECT_SHAPES = sorted({(3, 8, 4, 0), (3, 8, 8, 0), (3, 16, 8, 0), (3, 16, 16, 0), (3, 32, 8, 0), (1, 8, 8, 0),
                        (1, 8, 16, 0), (1, 8, 32, 0), (1, 26, 8, 1), (3, 8, 16, 0), (1, 16, 16, 0)})


# INT8 on the CUDA cores (dp4a): (kernel size, F, cin, signed input, out 1 f32 / 2 u8 / 3 s8)
DIRECT8_SHAPES = sorted({(3, 8, 4, 1, 2), (3, 8, 8, 0, 2), (3, 16, 8, 0, 2), (3, 16, 16, 0, 2), (3, 32, 16, 0, 2),
                         (3, 32, 32, 0, 2), (1, 8, 32, 0, 3), (1, 8, 16, 0, 3), (1, 8, 8, 0, 3), (3, 8, 8, 1, 2),
                         (1, 26, 8, 0, 1)})


def direct8_name(k, F, cin, sa, out):
    return f"eng::rconv_dq<{k},{k},{F},{cin},{int(sa)},{int(out)}>"


def direct_name(k, F, cin, out32):
    return f"eng::rconv_d<{k},{k},{F},{cin},{int(out32)}>"


def direct_fits(F, cin, k):
    """A layer runs on the CUDA cores when its float32 weights for four groups fit in 48 KB of shared memory."""
    return (k, F, cin, 0) in DIRECT_SHAPES or (k, F, cin, 1) in DIRECT_SHAPES


def direct_smem(F, cin, k):
    return 4 * k * k * cin * ((F + 3) // 4) * 16


def sparse_name(k, nrb, vb, out, sel):
    return f"eng::rconv_sp<{k},{k},{BH},{BW},{nrb},{STAGES},{vb},{out},{sel}>"


def sparse_smem(nrb):
    return max(STAGES * BH * BW * 64, 4 * 16 * (nrb * 16 + 4) * 4)


def _group():
    names = set()
    for k in (1, 3):
        for bn in (8, 16, 32):
            for vb in (8, 16):                       # float16: 4 or >= 8 channels
                for out in (0, 1):
                    names.add(conv_name(k, bn, vb, 0, out))
            for kind in (1, 2):                      # INT8: u8 or s8 inputs; 4, 8 or >= 16 channels
                for vb in (4, 8, 16):
                    for out in (1, 2, 3):
                        names.add(conv_name(k, bn, vb, kind, out))
            for vb in (4, 8, 16):                    # FP8
                for out in (1, 4):
                    names.add(conv_name(k, bn, vb, 3, out))
    for k in (1, 3):
        for nrb in (1, 2, 4):
            for vb in (8, 16):
                for out in (0, 1):
                    for sel in (0, 1):
                        names.add(sparse_name(k, nrb, vb, out, sel))
    for k, F, cin, o32 in DIRECT_SHAPES:
        names.add(direct_name(k, F, cin, o32))
    for k, F, cin, sa, out in DIRECT8_SHAPES:
        names.add(direct8_name(k, F, cin, sa, out))
    return sorted(names) + ["eng::rc_to_e4m3", "eng::rc_from_e4m3"]


GROUP = _group()


def fp8_supported():
    """The e4m3 tensor-core mma needs PTX ISA 8.4 (NVRTC 12.4 or later) on sm_89."""
    try:
        import cupy
        return tuple(cupy.cuda.nvrtc.getVersion()) >= (12, 4)
    except Exception:  # noqa: BLE001
        return False


def kernel(name):
    """One instantiation, compiled on its own when first asked for (NVRTC's output is kept on disk, cuda.Module)."""
    if name not in GROUP:
        raise ValueError(f"{name}: not an instantiation of {SRC}")
    return EC.plan_kernel(SRC, name)


# ------------------------------------------------------------------------------------------------- e4m3 (NumPy)
def e4m3_decode(b):
    """uint8 e4m3 bytes -> float32 (S.EEEE.MMM, bias 7, no infinities, 0x7f / 0xff NaN)."""
    b = np.asarray(b, np.uint8).astype(np.int32)
    s = np.where(b & 0x80, -1.0, 1.0)
    e = (b >> 3) & 15
    m = b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1.0 + m / 8.0) * 2.0 ** (e - 7.0))
    v = np.where((e == 15) & (m == 7), np.nan, v)
    return (s * v).astype(np.float32)


_E4M3_VALS = None


def e4m3_encode(x):
    """float32 -> e4m3 bytes as cvt.rn.satfinite: round to nearest, ties to the even code, |x| saturated at 448, the
    sign kept (-0.0 -> 0x80), NaN -> 0x7f."""
    global _E4M3_VALS
    if _E4M3_VALS is None:
        _E4M3_VALS = e4m3_decode(np.arange(0, 127, dtype=np.uint8)).astype(np.float64)   # codes 0x00..0x7e, increasing
    vals = _E4M3_VALS
    x = np.asarray(x, np.float32).astype(np.float64)
    a = np.minimum(np.abs(np.nan_to_num(x)), E4M3_MAX)
    i = np.clip(np.searchsorted(vals, a, side="left"), 0, 126)
    hi = vals[i]
    lo = vals[np.maximum(i - 1, 0)]
    take_lo = (i > 0) & (a != hi) & ((a - lo < hi - a) | ((a - lo == hi - a) & ((i - 1) % 2 == 0)))
    code = np.where(take_lo, i - 1, i).astype(np.uint8)
    code = code | np.where(np.signbit(x), 0x80, 0).astype(np.uint8)
    return np.where(np.isnan(x), np.uint8(0x7f), code).astype(np.uint8)


# ------------------------------------------------------------------------------------------------- weights
def weight_bytes(W, cin, kind):
    """(F x Kp matrix of the kernel's element type, K, Kp, per-channel scale s_w or None). W (F, C, kh, kw) float64."""
    W = np.asarray(W, np.float64)
    F, C, kh, kw = W.shape
    if cin < C:
        raise ValueError(f"cin {cin} < {C}")
    Wt = np.zeros((F, kh, kw, cin))
    Wt[..., :C] = W.transpose(0, 2, 3, 1)
    K = kh * kw * cin
    flat = Wt.reshape(F, K)
    if kind == 0:
        Kp = -(-K // 32) * 32
        m = np.zeros((F, Kp), np.float16)
        m[:, :K] = flat.astype(np.float16)
        return m, K, Kp, None
    Kp = -(-K // 64) * 64
    amax = np.abs(flat).max(1)
    if kind in (1, 2):
        s = np.where(amax > 0, amax / 127.0, 1.0)
        q = np.clip(np.rint(flat / s[:, None]), -127, 127).astype(np.int8)
        m = np.zeros((F, Kp), np.int8)
        m[:, :K] = q
        return m.view(np.uint8), K, Kp, s
    s = np.where(amax > 0, amax / E4M3_MAX, 1.0)
    m = np.zeros((F, Kp), np.uint8)
    m[:, :K] = e4m3_encode((flat / s[:, None]).astype(np.float32))
    return m, K, Kp, s


def _dev(a):
    try:
        import cupy
        if cupy.cuda.is_available():
            return cupy.asarray(a)
    except Exception:  # noqa: BLE001
        pass
    return a


def f32bits(v):
    return int(np.array(v, np.float32).view(np.int32))


class RConv:
    """A folded convolution for ragged launches in one precision. kind 0 float16, 1 INT8 with u8 inputs, 2 INT8 with
    s8 inputs, 3 e4m3. out: "fp16", "f32", "u8", "s8", "e4m3"."""

    def __init__(self, conv, kind, out, s_in=1.0, s_out=1.0):
        self.conv = conv
        self.F, self.cin, self.kh, self.kw = conv.F, conv.cin, conv.kh, conv.kw
        self.stride, self.pad, self.act = conv.stride, conv.pad, conv.act
        self.kind, self.out = int(kind), str(out)
        self.s_in, self.s_out = float(s_in), float(s_out)
        wm, self.K, self.Kp, s_w = weight_bytes(conv.W64, self.cin, self.kind)
        self.wmat = wm
        self.w_unit = 2 if self.kind == 0 else 1          # bytes of one unit of the slot records' weight offsets
        b = np.zeros(self.F) if conv.b64 is None else np.asarray(conv.b64, np.float64)
        self.has_bias = conv.b64 is not None or self.kind != 0
        self.b = b.astype(np.float32)
        self.s_w = s_w
        self.m = (np.ones(self.F) if s_w is None else self.s_in * s_w).astype(np.float32)
        self.inv_out = np.float32(1.0) / np.float32(self.s_out) if self.out in ("u8", "s8", "e4m3") else np.float32(1)

    @classmethod
    def fp16(cls, conv, out="fp16"):
        return cls(conv, 0, out)

    @classmethod
    def int8(cls, conv, s_in, s_out, in_signed, out):
        return cls(conv, 2 if in_signed else 1, out, s_in, s_out)

    @classmethod
    def fp8(cls, conv, s_in, s_out, out):
        return cls(conv, 3, out, s_in, s_out)

    def es(self):
        return 2 if self.kind == 0 else 1

    def name(self):
        return conv_name(self.kh, bn_of(self.F), vecb(self.cin, self.kind), self.kind, OUTS[self.out])

    def ny(self):
        """Blocks of output channels: the grid's second dimension (and the counters the launch takes)."""
        return -(-self.F // bn_of(self.F))

    def launch(self, src, res, out, wbuf, bbuf, mbuf, slots, lists, count, nxt, grid, has_res, res_fmt, rs):
        """nxt: ny() int32 counters, zero before the launch (the blocks of threads take list entries from them)."""
        k = kernel(self.name())
        bn = bn_of(self.F)
        sm = smem_bytes(bn)
        k.need_smem(sm)
        args = (src, wbuf, bbuf, mbuf, res, out, slots, lists, count, nxt) + tuple(np.int32(int(v)) for v in (
            int(self.cin).bit_length() - 1, self.F, self.stride, self.pad, self.K, self.Kp, self.has_bias, has_res,
            RES_FMT[res_fmt] if has_res else 0, rs, self.act))
        k((int(grid), self.ny(), 1), (WARPS_M * 32, 1, 1), args, shared_mem=sm)


# ------------------------------------------------------------------------------------------------- 2:4 sparse
# Where mma.sp m16n8k32 (.f16) reads its compressed A values and metadata (the probe in
# a probe of the instruction on the 4060 Ti decides; the packer follows it):
#   A: lane (g = lane >> 2, t = lane & 3): a0 = rows g, compressed columns 2t, 2t+1; a1 = row g+8; a2 = row g, columns
#      2t+8, 2t+9; a3 = row g+8 (the dense m16n8k16 layout over the 16 compressed columns; compressed column 2q + j is
#      the j-th kept value of group q of 4 k)
#   metadata (SPARSE_META): "H1": with selector 0 lanes t = 0, 1 (selector 1: t = 2, 3) hold rows g and g+8: t' = 0
#      groups 0-3, t' = 1 groups 4-7; per row 16 bits, row g in the low half; per group 4 bits, the two kept
#      positions (ascending) as i0 | i1 << 2, group 0 lowest
SPARSE_META = {"layout": "H1", "sel": 0}


def sparse_groups(W, cin):
    """(F x K values in k order (float64), the kept positions per group (F, K/4, 2)) of a 2:4 weight W (F, C, kh, kw);
    ValueError when a group of 4 holds more than 2 non-zeros."""
    W = np.asarray(W, np.float64)
    F, C, kh, kw = W.shape
    Wt = np.zeros((F, kh, kw, cin))
    Wt[..., :C] = W.transpose(0, 2, 3, 1)
    K = kh * kw * cin
    Kp = -(-K // 32) * 32
    flat = np.zeros((F, Kp))
    flat[:, :K] = Wt.reshape(F, K)
    g = flat.reshape(F, Kp // 4, 4)
    nz = (g != 0).sum(2)
    if nz.max() > 2:
        raise ValueError(f"not 2:4: a group of 4 holds {int(nz.max())} non-zeros")
    pos = np.zeros((F, Kp // 4, 2), np.int64)
    for f in range(F):
        for q in range(Kp // 4):
            idx = list(np.nonzero(g[f, q])[0])
            for c in range(4):            # fewer than two non-zeros: fill with zero positions, ascending
                if len(idx) >= 2:
                    break
                if c not in idx:
                    idx.append(c)
            pos[f, q] = sorted(idx[:2])
    return flat, pos, K, Kp


def sparse_pack(W, cin, layout=None):
    """The packed weights of a 2:4 layer: bytes of NRB x KS x 32 uint4 (each lane's compressed A registers) then
    NRB x KS x 32 uint32 (each lane's metadata); and (NRB, KS, K, Kp)."""
    layout = layout or SPARSE_META
    flat, pos, K, Kp = sparse_groups(W, cin)
    F = flat.shape[0]
    nrb, ks_n = -(-F // 16), Kp // 32
    Fp = nrb * 16
    vals = np.zeros((Fp, Kp // 2))
    nib = np.zeros((Fp, Kp // 4), np.int64)
    for f in range(F):
        q = flat[f].reshape(Kp // 4, 4)
        vals[f] = np.take_along_axis(q, pos[f], 1).ravel()
        nib[f] = pos[f, :, 0] | (pos[f, :, 1] << 2)
    for f in range(F, Fp):
        nib[f] = 0 | (1 << 2)                     # padded channels: positions 0, 1 of zeros
    a = np.zeros((nrb, ks_n, 32, 4), np.uint32)
    e = np.zeros((nrb, ks_n, 32), np.uint32)

    def h2(x, y):
        return int(np.array([x, y], np.float16).view(np.uint32)[0])

    def word(r, ks, groups):
        w = 0
        for i, gq in enumerate(groups):
            w |= int(nib[r, ks * 8 + gq]) << (4 * i)
        return w
    s0 = 2 * layout["sel"]
    for rb in range(nrb):
        for ks in range(ks_n):
            c = vals[rb * 16:rb * 16 + 16, ks * 16:ks * 16 + 16]
            for lane in range(32):
                g, t = lane >> 2, lane & 3
                a[rb, ks, lane] = [h2(c[g, 2 * t], c[g, 2 * t + 1]), h2(c[g + 8, 2 * t], c[g + 8, 2 * t + 1]),
                                   h2(c[g, 2 * t + 8], c[g, 2 * t + 9]), h2(c[g + 8, 2 * t + 8], c[g + 8, 2 * t + 9])]
                tp = t - s0
                if tp not in (0, 1):
                    continue
                r0, r1 = rb * 16 + g, rb * 16 + g + 8
                if layout["layout"] == "H1":
                    gs = list(range(4 * tp, 4 * tp + 4))
                    e[rb, ks, lane] = word(r0, ks, gs) | (word(r1, ks, gs) << 16)
                elif layout["layout"] == "H1b":
                    gs = list(range(4 * tp, 4 * tp + 4))
                    e[rb, ks, lane] = word(r1, ks, gs) | (word(r0, ks, gs) << 16)
                elif layout["layout"] == "H2":
                    e[rb, ks, lane] = word(r0 if tp == 0 else r1, ks, list(range(8)))
                elif layout["layout"] == "H2b":
                    e[rb, ks, lane] = word(r1 if tp == 0 else r0, ks, list(range(8)))
                else:
                    gs = [2 * tp, 2 * tp + 1, 2 * tp + 4, 2 * tp + 5]
                    e[rb, ks, lane] = word(r0, ks, gs) | (word(r1, ks, gs) << 16)
    packed = np.concatenate([a.view(np.uint8).ravel(), e.view(np.uint8).ravel()])
    return packed, nrb, ks_n, K, Kp


class RConvSparse:
    """A folded float16 convolution with 2:4 weights on the sparse tensor cores (rconv_sp). out "fp16" or "f32"."""

    def __init__(self, conv, out="fp16", layout=None):
        self.conv = conv
        self.F, self.cin, self.kh, self.kw = conv.F, conv.cin, conv.kh, conv.kw
        self.stride, self.pad, self.act = conv.stride, conv.pad, conv.act
        self.kind, self.out = 0, str(out)
        self.layout = layout or SPARSE_META
        self.wmat, self.nrb, self.ks, self.K, self.Kp = sparse_pack(conv.W64, self.cin, self.layout)
        self.w_unit = 16
        b = np.zeros(self.F) if conv.b64 is None else np.asarray(conv.b64, np.float64)
        self.has_bias = conv.b64 is not None
        self.b = b.astype(np.float32)
        self.m = np.ones(self.F, np.float32)
        self.s_w, self.inv_out, self.s_in, self.s_out = None, np.float32(1), 1.0, 1.0

    def ny(self):
        return 1

    def name(self):
        return sparse_name(self.kh, self.nrb, vecb(self.cin, 0), OUTS[self.out], self.layout["sel"])

    def launch(self, src, res, out, wbuf, bbuf, mbuf, slots, lists, count, nxt, grid, has_res, res_fmt, rs):
        k = kernel(self.name())
        sm = sparse_smem(self.nrb)
        k.need_smem(sm)
        args = (src, wbuf, bbuf, res, out, slots, lists, count, nxt) + tuple(np.int32(int(v)) for v in (
            int(self.cin).bit_length() - 1, self.F, self.stride, self.pad, self.K, self.Kp, self.has_bias, has_res,
            rs, self.act))
        k((int(grid), 1, 1), (128, 1, 1), args, shared_mem=sm)


class RConvDirect:
    """A folded float16 convolution on the CUDA cores (rconv_d): float16 storage, float32 FMAs in k order, the line's
    epilogue order. out "fp16" or "f32"."""

    def __init__(self, conv, out="fp16"):
        self.conv = conv
        self.F, self.cin, self.kh, self.kw = conv.F, conv.cin, conv.kh, conv.kw
        self.stride, self.pad, self.act = conv.stride, conv.pad, conv.act
        self.kind, self.out = 0, str(out)
        if (self.kh, self.F, self.cin, int(self.out == "f32")) not in DIRECT_SHAPES:
            raise ValueError(f"no direct kernel for k {self.kh}, F {self.F}, cin {self.cin}, out {self.out}")
        m16, self.K, self.Kp, _ = weight_bytes(conv.W64, self.cin, 0)
        fv = (self.F + 3) // 4
        wf = np.zeros((self.K, fv * 4), np.float32)
        wf[:, :self.F] = m16[:, :self.K].astype(np.float32).T          # [k][f], the float16 weights widened
        self.wmat = wf
        self.w_unit = 4
        b = np.zeros(self.F) if conv.b64 is None else np.asarray(conv.b64, np.float64)
        self.has_bias = conv.b64 is not None
        self.b = b.astype(np.float32)
        self.m = np.ones(self.F, np.float32)
        self.s_w, self.inv_out, self.s_in, self.s_out = None, np.float32(1), 1.0, 1.0

    def ny(self):
        return 1

    def name(self):
        return direct_name(self.kh, self.F, self.cin, int(self.out == "f32"))

    def launch(self, src, res, out, wbuf, bbuf, mbuf, slots, lists, count, nxt, grid, has_res, res_fmt, rs):
        k = kernel(self.name())
        sm = direct_smem(self.F, self.cin, self.kh)
        k.need_smem(sm)
        args = (src, wbuf, bbuf, res, out, slots, lists, count, nxt) + tuple(np.int32(int(v)) for v in (
            self.stride, self.pad, self.has_bias, has_res, rs, self.act))
        k((int(grid), 1, 1), (256, 1, 1), args, shared_mem=sm)


class RConvDirect8:
    """An INT8 RConv (the same quantisation, weights per output channel, the same epilogue, so ref_conv8 is its
    reference bit for bit) on the CUDA cores with dp4a: u8 / s8 activations, s8 weights as words [tap][4 channels]
    [F]."""

    def __init__(self, conv, s_in, s_out, in_signed, out):
        q = RConv.int8(conv, s_in, s_out, in_signed, out)
        self.__dict__.update({k: v for k, v in q.__dict__.items() if k != "wmat"})
        self.q = q
        cin, F = q.cin, q.F
        if cin % 4 or (q.kh, F, cin, int(in_signed), OUTS[out]) not in DIRECT8_SHAPES:
            raise ValueError(f"no INT8 direct kernel for k {q.kh}, F {F}, cin {cin}, signed {in_signed}, out {out}")
        taps = q.kh * q.kw
        b = q.wmat.view(np.int8)[:, :q.K].reshape(F, taps, cin // 4, 4)
        words = np.ascontiguousarray(b.transpose(1, 2, 0, 3)).view(np.uint32)[..., 0]    # [tap][c4][F]
        self.wmat = np.ascontiguousarray(words).reshape(-1)
        self.w_unit = 4
        self.sa = int(in_signed)

    def ny(self):
        return 1

    def name(self):
        return direct8_name(self.kh, self.F, self.cin, self.sa, OUTS[self.out])

    def launch(self, src, res, out, wbuf, bbuf, mbuf, slots, lists, count, nxt, grid, has_res, res_fmt, rs):
        k = kernel(self.name())
        sm = 4 * self.wmat.size * 4
        k.need_smem(sm)
        args = (src, wbuf, bbuf, mbuf, res, out, slots, lists, count, nxt) + tuple(np.int32(int(v)) for v in (
            self.stride, self.pad, has_res, RES_FMT[res_fmt] if has_res else 0, rs, self.act))
        k((int(grid), 1, 1), (256, 1, 1), args, shared_mem=sm)


def ref_direct(x, layer, res=None, rs=0):
    """NumPy reference of RConvDirect on one picture, the same float32 operations in the same order (bit for bit):
    x (H, W, cin) float16, res (Ho >> rs, Wo >> rs, F) float16 or None -> (Ho, Wo, F) float32 before the store."""
    f32 = np.float32
    x = np.asarray(x, np.float16).astype(f32)
    H, W, C = x.shape
    k, s, p = layer.kh, layer.stride, layer.pad
    Ho, Wo = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    wf = layer.wmat[:, :layer.F]
    acc = np.zeros((Ho, Wo, layer.F), f32)
    oy, ox = np.mgrid[0:Ho, 0:Wo]
    for i in range(k):
        iy = oy * s - p + i
        for j in range(k):
            ix = ox * s - p + j
            ok = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
            xs = np.zeros((Ho, Wo, C), f32)
            xs[ok] = x[iy[ok], ix[ok]]
            for c in range(C):
                w = wf[(i * k + j) * C + c]
                prod = (xs[..., c:c + 1] * w[None, None, :]).astype(f32)      # exact (float16 x float16)
                acc = np.where(ok[..., None], (acc + prod).astype(f32), acc)
    v = acc
    if layer.has_bias:
        v = (v + layer.b.astype(f32)).astype(f32)
    if res is not None:
        r = np.repeat(np.repeat(np.asarray(res, np.float16).astype(f32), 1 << rs, 0), 1 << rs, 1)[:Ho, :Wo]
        v = (v + r).astype(f32)
    if layer.act == 2:
        v = np.maximum(v, f32(0))
    return v


# ------------------------------------------------------------------------------------------------- references
def ref_conv8(xq, layer, res=None, res_fmt="u8", s_res=1.0, rs=0):
    """NumPy reference of an INT8 RConv on one picture: xq (H, W, cin) uint8 bytes of u8 / s8 values, res (Ho >> rs,
    Wo >> rs, F) bytes; returns the output's bytes (u8 / s8) or float32 values, exactly as the kernel."""
    f32 = np.float32
    x = np.asarray(xq, np.uint8)
    xi = x.view(np.int8).astype(np.int64) if layer.kind == 2 else x.astype(np.int64)
    H, W, C = xi.shape
    kh, s, p = layer.kh, layer.stride, layer.pad
    Ho, Wo = (H + 2 * p - kh) // s + 1, (W + 2 * p - kh) // s + 1
    wq = layer.wmat.view(np.int8)[:, :layer.K].astype(np.int64).reshape(layer.F, kh, kh, C)
    xp = np.zeros((H + 2 * p, W + 2 * p, C), np.int64)
    xp[p:p + H, p:p + W] = xi
    acc = np.zeros((Ho, Wo, layer.F), np.int64)
    for i in range(kh):
        for j in range(kh):
            win = xp[i:i + s * (Ho - 1) + 1:s, j:j + s * (Wo - 1) + 1:s]
            acc += win @ wq[:, i, j, :].T
    v = (acc.astype(f32) * layer.m.astype(f32)).astype(f32) + layer.b.astype(f32)
    if res is not None:
        r = np.asarray(res, np.uint8)
        rv = (r.view(np.int8) if res_fmt == "s8" else r).astype(f32)
        rv = np.repeat(np.repeat(rv, 1 << rs, 0), 1 << rs, 1)[:Ho, :Wo]
        v = (v + (rv * f32(s_res)).astype(f32)).astype(f32)
    if layer.act == 2:
        v = np.maximum(v, f32(0))
    elif layer.act == 1:
        raise ValueError("SiLU is not in the INT8 networks")
    if layer.out == "f32":
        return v.astype(f32)
    q = np.rint((v * layer.inv_out).astype(f32))
    if layer.out == "s8":
        return np.clip(q, -127, 127).astype(np.int8).view(np.uint8)
    return np.clip(q, 0, 255).astype(np.uint8)


def ref_conv_f8(xb, layer, res=None, s_res=1.0, rs=0):
    """NumPy reference of an FP8 RConv: e4m3 bytes in, float64 sums of the exact e4m3 products, then the float32
    epilogue; returns e4m3 bytes or float32 values (agrees with the kernel to the tensor core's float32 summation)."""
    f32 = np.float32
    x = e4m3_decode(xb).astype(np.float64)
    H, W, C = x.shape
    kh, s, p = layer.kh, layer.stride, layer.pad
    Ho, Wo = (H + 2 * p - kh) // s + 1, (W + 2 * p - kh) // s + 1
    w = e4m3_decode(layer.wmat[:, :layer.K]).astype(np.float64).reshape(layer.F, kh, kh, C)
    xp = np.zeros((H + 2 * p, W + 2 * p, C))
    xp[p:p + H, p:p + W] = x
    acc = np.zeros((Ho, Wo, layer.F))
    for i in range(kh):
        for j in range(kh):
            win = xp[i:i + s * (Ho - 1) + 1:s, j:j + s * (Wo - 1) + 1:s]
            acc += win @ w[:, i, j, :].T
    v = (acc.astype(f32) * layer.m.astype(f32)).astype(f32) + layer.b.astype(f32)
    if res is not None:
        rv = e4m3_decode(res).astype(f32)
        rv = np.repeat(np.repeat(rv, 1 << rs, 0), 1 << rs, 1)[:Ho, :Wo]
        v = (v + (rv * f32(s_res)).astype(f32)).astype(f32)
    if layer.act == 2:
        v = np.maximum(v, f32(0))
    if layer.out == "f32":
        return v
    return e4m3_encode((v * layer.inv_out).astype(f32))
