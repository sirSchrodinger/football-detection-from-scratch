"""Plans: a forward pass on the engine, recorded launch by launch, for runtime/ (C on the CUDA driver API only) to
replay or to capture as a CUDA graph (docs/system_v2.md §8.3).

    plan = trace(run, inputs, weights, name)    run(inputs) -> {name: output array}; one forward of the network
    plan = trace(..., state=[(name, array)])    a forward that keeps arrays between calls (change-based inference:
                                                references, cached activations): "state" buffers, read and written
    plan.replay(inputs)                         the record launched again from Python on fresh memory
    write(directory, [plan, ...])               plan.txt (read by runtime/src/plan.c), plan.json, weights.bin,
                                                the cubins

What a trace records, for every launch: the kernel (its module's cubin, the lowered name), grid, block, dynamic
shared memory, and each argument as a pointer into one of three spaces (the weights blob, an external buffer: an
input, an output or a state buffer, or the activation arena) at a byte offset, or as a typed scalar. A state buffer
belongs to its caller like an input, persists from one call to the next (the runtime keeps one per camera), and is
both read and written; the replay check starts from the state the traced call started from and must reproduce the
state it ended with, bit for bit, as well as the outputs. Activations are the arrays
infer.empty() made during the forward; the arena places them by liveness (first-fit by decreasing size, 256-byte
aligned), so two buffers share bytes only when no launch between their uses needs both.

What has no plan form, and is refused (Refused, with what it was):
  - an allocation that does not come from infer.empty() (a CuPy operation making an array: elementwise
    arithmetic, astype, a copy, a reduction, cuBLAS through @): the trace runs with an allocator that admits
    only infer.empty;
  - any kernel the GPU ran that is not one of the recorded launches (a CuPy kernel writing in place, cuBLAS, a
    copy or a memset): the forward is run once more under CUDA stream capture and every node of the captured
    graph must be a kernel node of one of our launches, in number and name;
  - an argument that is neither one of our arrays nor a NumPy scalar, or a pointer outside every known buffer.
Every trace ends with the record replayed on fresh memory (the arena filled with 0xff, so a read of a byte no
launch wrote shows as NaN): the outputs must equal the traced forward's bit for bit, or the plan is refused.
"""
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np

from course.engine import cuda as EC
from course.engine import infer as EI

ALIGN = 256
VERSION = 1
_SCALARS = {np.dtype(np.int32): "i32", np.dtype(np.uint32): "u32", np.dtype(np.int64): "i64",
            np.dtype(np.uint64): "u64", np.dtype(np.float32): "f32", np.dtype(np.float64): "f64"}


class Refused(RuntimeError):
    """The forward did something a plan cannot hold."""


def _up(n, a=ALIGN):
    return -(-int(n) // a) * a


class _Guard:
    """CuPy allocator admitting only infer.empty's allocations."""

    def __init__(self):
        import cupy
        self.prev = cupy.cuda.get_allocator()
        self.open = 0

    def __call__(self, size):
        if not self.open:
            import traceback
            where = "".join(traceback.format_stack(limit=8)[:-1])
            raise Refused(f"an allocation of {size} bytes outside infer.empty (a CuPy operation, not one of our "
                          f"kernels):\n{where}")
        return self.prev(size)


class Plan:
    def __init__(self, name):
        self.name = name
        self.launches = []        # (kernel, grid, block, smem, [arg])
        self.ext = []             # [{"name", "role", "nbytes", "dtype", "shape"}]
        self.arena = 0
        self.weights = []         # [(name, array)] in blob order
        self.wofs = {}            # weight name -> offset in the blob
        self.wbytes = 0
        self.outputs = {}         # name -> traced output (CuPy array), for replay checks
        self.check = None

    # ---------------------------------------------------------------- replay from Python
    def replay(self, inputs, blob=None, fill=0xFF, state=None):
        """Launch the record on fresh memory: inputs {name: array}; state {name: array}, copied (the caller's arrays
        are not written); returns {output name: array}, and for each state buffer "state:<name>": its final bytes."""
        import cupy
        blob = self.blob_device() if blob is None else blob
        arena = cupy.full(max(self.arena, 1), fill, np.uint8)
        ext = []
        for e in self.ext:
            if e["role"] in ("in", "state"):
                src = inputs if e["role"] == "in" else (state or {})
                if e["name"] not in src:
                    raise ValueError(f"{e['role']} {e['name']} not given")
                a = cupy.ascontiguousarray(src[e["name"]])
                if a.nbytes != e["nbytes"]:
                    raise ValueError(f"{e['role']} {e['name']}: {a.nbytes} bytes, the plan has {e['nbytes']}")
                a = a.view(np.uint8).ravel()
                ext.append(a.copy() if e["role"] == "state" else a)
            else:
                ext.append(cupy.full(e["nbytes"], fill, np.uint8))
        spaces = {"w": blob, "a": arena}
        for kern, grid, block, smem, args in self.launches:
            vals = []
            for a in args:
                if a[0] == "ptr":
                    base = ext[a[2]] if a[1] == "x" else spaces[a[1]]
                    vals.append(base[a[3]:])
                else:
                    vals.append(np.dtype(_dtype_of(a[0])).type(a[1]))
            kern.need_smem(smem)
            kern.fn(grid, block, tuple(vals), shared_mem=smem)
        out = {}
        for e, buf in zip(self.ext, ext):
            if e["role"] == "out":
                out[e["name"]] = buf.view(np.dtype(e["dtype"])).reshape(e["shape"])
            elif e["role"] == "state":
                out["state:" + e["name"]] = buf.view(np.dtype(e["dtype"])).reshape(e["shape"])
        return out

    def blob(self):
        """The weights blob as bytes (each weight at its offset)."""
        b = bytearray(self.wbytes)
        for name, a in self.weights:
            raw = EI._np(a).tobytes()
            o = self.wofs[name]
            b[o:o + len(raw)] = raw
        return bytes(b)

    def blob_device(self):
        import cupy
        return cupy.asarray(np.frombuffer(self.blob(), np.uint8))

    def modules(self):
        mods = []
        for k, *_ in self.launches:
            if all(m is not k.module for m in mods):
                mods.append(k.module)
        return mods


def _dtype_of(tag):
    return {"i32": np.int32, "u32": np.uint32, "i64": np.int64, "u64": np.uint64, "f32": np.float32,
            "f64": np.float64}[tag]


def trace(run, inputs, weights, name, audit=True, check=True, state=None):
    """Record one forward: run(inputs) -> {output name: array}. inputs {name: CuPy array}; weights [(name, array)]
    (every array the network reads that is not an input or an activation); state [(name, array)] (arrays the forward
    keeps between calls). Returns a Plan or raises Refused."""
    import cupy
    plan = Plan(name)
    allocs, launches = [], []
    state = list(state.items()) if isinstance(state, dict) else list(state or [])
    before = {sname: a.copy() for sname, a in state}           # the state this call starts from (for the replay)

    def on_alloc(a):
        allocs.append(a)

    def on_launch(k, grid, block, args, smem):        # before the launch: a bad argument never reaches CuPy
        for a in args:
            if not (isinstance(a, cupy.ndarray) or (isinstance(a, np.generic) and a.dtype in _SCALARS)):
                raise Refused(f"launch {len(launches)} ({k.name}): argument {type(a).__name__} is neither an array "
                              f"nor a NumPy scalar")
        launches.append((k, grid, block, smem, args))

    guard = _Guard()
    EI.ALLOC, EC.HOOK = on_alloc, on_launch
    real_empty = EI.empty

    def empty_admitted(shape, dtype):
        guard.open += 1
        try:
            return real_empty(shape, dtype)
        finally:
            guard.open -= 1

    EI.empty = empty_admitted
    cupy.cuda.set_allocator(guard)
    try:
        outs = run(inputs)
        cupy.cuda.Device().synchronize()
    finally:
        cupy.cuda.set_allocator(guard.prev)
        EI.ALLOC, EC.HOOK, EI.empty = None, None, real_empty

    # buffers: weights, external, arena
    for wname, a in weights:
        plan.wofs[wname] = plan.wbytes
        plan.weights.append((wname, a))
        plan.wbytes = _up(plan.wbytes + a.nbytes)
    regions = []                                   # (start, end, space, index)
    for wname, a in weights:
        regions.append((a.data.ptr, a.data.ptr + a.nbytes, "w", wname))
    out_ids = {id(a) for a in outs.values()}
    for iname, a in inputs.items():
        plan.ext.append({"name": iname, "role": "in", "nbytes": int(a.nbytes), "dtype": a.dtype.str,
                         "shape": list(a.shape)})
        regions.append((a.data.ptr, a.data.ptr + a.nbytes, "x", len(plan.ext) - 1))
    for oname, a in outs.items():
        plan.ext.append({"name": oname, "role": "out", "nbytes": int(a.nbytes), "dtype": a.dtype.str,
                         "shape": list(a.shape)})
        regions.append((a.data.ptr, a.data.ptr + a.nbytes, "x", len(plan.ext) - 1))
    for sname, a in state:
        if not a.flags.c_contiguous:
            raise Refused(f"state {sname}: not contiguous")
        plan.ext.append({"name": sname, "role": "state", "nbytes": int(a.nbytes), "dtype": a.dtype.str,
                         "shape": list(a.shape)})
        regions.append((a.data.ptr, a.data.ptr + a.nbytes, "x", len(plan.ext) - 1))
    act = [a for a in allocs if id(a) not in out_ids]
    for i, a in enumerate(act):
        regions.append((a.data.ptr, a.data.ptr + max(a.nbytes, 1), "a", i))

    def resolve(ptr):
        hits = [r for r in regions if r[0] <= ptr < r[1]]
        if not hits:
            raise Refused(f"a pointer argument 0x{ptr:x} outside every weight, input, output and activation")
        r = min(hits, key=lambda r: r[1] - r[0])
        return r, ptr - r[0]

    recs, first, last = [], {}, {}
    for li, (k, grid, block, smem, args) in enumerate(launches):
        if not isinstance(k, EC.Kernel):
            raise Refused(f"launch {li}: not a plan kernel")
        rec = []
        for a in args:
            if isinstance(a, cupy.ndarray):
                r, off = resolve(a.data.ptr)
                if r[2] == "a":
                    first.setdefault(r[3], li)
                    last[r[3]] = li
                rec.append(("ptr", r[2], r[3], off))
            elif isinstance(a, np.generic) and a.dtype in _SCALARS:
                rec.append((_SCALARS[a.dtype], a.item()))
            else:
                raise Refused(f"launch {li} ({k.name}): argument {type(a).__name__} is neither an array nor a "
                              f"NumPy scalar")
        recs.append((k, grid, block, smem, rec))

    # arena: first-fit by decreasing size among buffers alive at the same time
    offs, placed = {}, []
    order = sorted((i for i in first), key=lambda i: (-act[i].nbytes, i))
    for i in order:
        size, lo, hi = _up(max(act[i].nbytes, 1)), first[i], last[i]
        clash = sorted((o, o + s) for (j, o, s) in placed if not (last[j] < lo or first[j] > hi))
        pos = 0
        for a0, a1 in clash:
            if pos + size <= a0:
                break
            pos = max(pos, a1)
        offs[i] = pos
        placed.append((i, pos, size))
        plan.arena = max(plan.arena, pos + size)
    for j, (i, o, s) in enumerate(placed):              # no two live buffers overlap
        for (i2, o2, s2) in placed[j + 1:]:
            live = not (last[i] < first[i2] or first[i] > last[i2])
            if live and o < o2 + s2 and o2 < o + s:
                raise AssertionError("arena overlap")
    for k, grid, block, smem, rec in recs:
        args = []
        for a in rec:
            if a[0] == "ptr":
                space, idx, off = a[1], a[2], a[3]
                if space == "w":
                    args.append(("ptr", "w", 0, plan.wofs[idx] + off))
                elif space == "x":
                    args.append(("ptr", "x", idx, off))
                else:
                    args.append(("ptr", "a", 0, offs[idx] + off))
            else:
                args.append(a)
        plan.launches.append((k, grid, block, smem, args))
    plan.outputs = outs
    if audit:
        audit_capture(run, inputs, plan)
    if check:
        after = {sname: a.copy() for sname, a in state}
        got = plan.replay(inputs, state=before)
        bad = [n for n in outs if not _same_bits(outs[n], got[n])]
        bad += ["state:" + sn for sn in after if not _same_bits(after[sn], got["state:" + sn])]
        if bad:
            raise Refused(f"the record replayed does not reproduce {bad} bit for bit")
        plan.check = {"replay_bit_exact": True, "outputs": sorted(outs), "state": sorted(after)}
    return plan


def _same_bits(a, b):
    import cupy
    return a.shape == b.shape and a.dtype == b.dtype and bool(
        cupy.array_equal(cupy.ascontiguousarray(a).view(np.uint8), cupy.ascontiguousarray(b).view(np.uint8)))


DOT_KERNEL = 1 << 2 | 1     # cudaGraphDebugDotFlagsVerbose | KernelNodeParams
_NODE_TYPES = ("KERNEL", "MEMCPY", "MEMSET", "HOST", "EMPTY", "WAIT_EVENT", "EVENT_RECORD", "EXT_SEMAS_SIGNAL",
               "EXT_SEMAS_WAIT", "MEM_ALLOC", "MEM_FREE", "BATCH_MEM_OP", "CONDITIONAL")


def captured_nodes(run, inputs):
    """Run the forward under stream capture; [(node type, label text)] of the captured graph (from its DOT dump)."""
    import re
    import cupy
    s = cupy.cuda.Stream(non_blocking=True)
    with s:
        s.begin_capture()
        try:
            run(inputs)
        finally:
            g = s.end_capture()
    dot = g.debug_dot_str(DOT_KERNEL)
    nodes = []
    for m in re.finditer(r'\[[^\[\]]*?label="((?:[^"\\]|\\.)*)"', dot, re.S):
        label = m.group(1)
        t = next((t for t in _NODE_TYPES if re.search(r"\b" + t + r"\b", label)), None)
        if t is not None:
            nodes.append((t, label))
    return nodes, dot


def audit_capture(run, inputs, plan):
    """Every node of the captured forward is a kernel node of a recorded launch, as many as were recorded."""
    check_nodes(*captured_nodes(run, inputs), plan)


def check_nodes(nodes, dot, plan):
    if not nodes:
        raise Refused("stream capture: no node found in the graph's DOT dump; its head:\n" + dot[:3000])
    ours = {}
    for k, *_ in plan.launches:
        ours[k.lowered] = ours.get(k.lowered, 0) + 1
    seen = {}
    for t, label in nodes:
        if t != "KERNEL":
            raise Refused(f"stream capture: a {t} node, not one of our kernels:\n{label[:400]}")
        flat = label.replace(" ", "")
        hit = [n for n in ours if n in label] or [k.lowered for k, *_ in plan.launches
                                                  if k.name.replace(" ", "") in flat]
        if not hit:
            raise Refused(f"stream capture: a kernel that is not one of ours:\n{label[:600]}")
        name = max(hit, key=len)
        seen[name] = seen.get(name, 0) + 1
    if seen != ours:
        raise Refused(f"stream capture: launches {sum(seen.values())} against {len(plan.launches)} recorded")
    plan.audit = {"captured_kernel_nodes": len(nodes)}


# ------------------------------------------------------------------------------------------- files
def write(directory, plans, provenance=None):
    """Write plans of one network (several batch shapes; the same weights and modules) to directory."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    p0 = plans[0]
    for p in plans[1:]:
        if [n for n, _ in p.weights] != [n for n, _ in p0.weights] or p.wbytes != p0.wbytes:
            raise ValueError("plans of one directory share their weights")
    blob = p0.blob()
    (d / "weights.bin").write_bytes(blob)
    mods, funcs = [], []
    for p in plans:
        for m in p.modules():
            if all(m is not x for x in mods):
                mods.append(m)
        for k, *_ in p.launches:
            if all(k is not f for f in funcs):
                funcs.append(k)
    arch = mods[0].arch
    lines = [f"hsplan {VERSION}", f"arch {arch}",
             f"weights weights.bin {len(blob)} {hashlib.sha256(blob).hexdigest()}"]
    for mi, m in enumerate(mods):
        fn = f"{Path(m.path).stem}.{m.digest[:12]}.{m.arch}.cubin"
        (d / fn).write_bytes(m.cubin)
        lines.append(f"module {mi} {fn} {m.digest}")
    for fi, k in enumerate(funcs):
        mi = next(i for i, m in enumerate(mods) if m is k.module)
        smem = max([s for p in plans for (kk, _, _, s, _) in p.launches if kk is k] + [0])
        lines.append(f"func {fi} {mi} {k.lowered} {smem} {k.carveout}")
    meta = {"version": VERSION, "arch": arch, "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "weights": {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(),
                        "entries": [{"name": n, "offset": p0.wofs[n], "nbytes": int(a.nbytes), "dtype": a.dtype.str,
                                     "shape": list(a.shape)} for n, a in p0.weights]},
            "modules": [{"file": f"{Path(m.path).stem}.{m.digest[:12]}.{m.arch}.cubin", "source": Path(m.path).name,
                         "source_sha256": m.source_digest, "cubin_sha256": m.digest, "options": list(m.options),
                         "names": {n: m.lowered[n] for n in m.names}} for m in mods],
            "graphs": [], "provenance": provenance or {}}
    for gi, p in enumerate(plans):
        lines.append(f"graph {gi} {p.name} {p.arena} {len(p.ext)} {len(p.launches)}")
        for xi, e in enumerate(p.ext):
            lines.append(f"ext {xi} {e['name']} {e['role']} {e['nbytes']} {e['dtype']} "
                         + "x".join(str(s) for s in e["shape"]))
        for k, grid, block, smem, args in p.launches:
            fi = next(i for i, f in enumerate(funcs) if f is k)
            lines.append(f"launch {fi} {grid[0]} {grid[1]} {grid[2]} {block[0]} {block[1]} {block[2]} {smem} "
                         f"{len(args)}")
            for a in args:
                if a[0] == "ptr":
                    lines.append(f"arg ptr {a[1]} {a[2]} {a[3]}")
                elif a[0] in ("f32", "f64"):
                    bits = struct.unpack("<I", struct.pack("<f", a[1]))[0] if a[0] == "f32" else \
                        struct.unpack("<Q", struct.pack("<d", a[1]))[0]
                    lines.append(f"arg {a[0]} {bits:#x}")
                else:
                    lines.append(f"arg {a[0]} {int(a[1])}")
        lines.append("end")
        meta["graphs"].append({"name": p.name, "arena": p.arena, "launches": len(p.launches), "ext": p.ext,
                               "check": p.check, "audit": getattr(p, "audit", None)})
    (d / "plan.txt").write_text("\n".join(lines) + "\n")
    (d / "plan.json").write_text(json.dumps(meta, indent=1))
    return d
