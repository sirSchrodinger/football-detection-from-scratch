"""Compiling and launching the engine's CUDA sources (course/engine/kernels/*.cu) with CuPy's NVRTC.

kernel(src, name) returns one template instantiation (a C++ name expression such as
"eng::conv_fwd<__half,float,3,3,false,64>"). The instantiations the layers use are listed in EAGER, in groups: the
first request for any of them compiles its whole group in one NVRTC call (one parse of the headers instead of one per
kernel); anything else (the loss for another number of classes) compiles on its own when asked for.
CuPy keeps compiled modules in its on-disk cache, so later processes load them without compiling. Compiled with
-std=c++17 (if constexpr) against the toolkit headers CuPy finds through CUDA_PATH.
"""
import os
from pathlib import Path

import numpy as np

KDIR = Path(__file__).resolve().parent / "kernels"
OPTIONS = ("--std=c++17",)
CTYPE = {np.dtype(np.float16): "__half", np.dtype(np.float32): "float", np.dtype(np.float64): "double"}
THREADS = 256


def _conv_names(pipe=False):
    out = []
    fwd, wg = ("conv_fwd_pipe", "conv_wgrad_pipe") if pipe else ("conv_fwd", "conv_wgrad")
    for T, TOs in (("__half", ("__half", "float")), ("float", ("float",)), ("double", ("double",))):
        for TO in TOs:
            for k in (1, 3):
                for tr in ("false", "true"):
                    for bn in (32, 64):
                        out.append(f"eng::{fwd}<{T},{TO},{k},{k},{tr},{bn}>")
        for k in (1, 3):
            for bf in ((32,) if (pipe and T == "double") else (32, 64)):  # double-buffered double tiles: 32 rows
                out.append(f"eng::{wg}<{T},{k},{k},{bf}>")
    return out


def _bn_names():
    out = []
    for T, P in (("__half", "float"), ("float", "float"), ("double", "double")):
        out += [f"eng::bn_stats<{T},{P}>", f"eng::bn_act_fwd<{T},{P}>", f"eng::bn_act_reduce<{T},{P}>",
                f"eng::bn_act_apply<{T},{P}>", f"eng::act_fwd<{T},{P}>", f"eng::act_bwd<{T},{P}>"]
    return out + ["eng::bn_finalize<float>", "eng::bn_finalize<double>"]


def _resize_names():
    out = []
    for T, TO, P in (("__half", "__half", "float"), ("float", "float", "float"), ("double", "double", "double")):
        out += [f"eng::bilinear_fwd<{T},{TO},{P}>", f"eng::bilinear_bwd<{T},{TO},{P}>"]
    return out


EAGER = {"conv.cu": [_conv_names(), _conv_names(pipe=True)], "bn.cu": [_bn_names()], "resize.cu": [_resize_names()],
         "optim.cu": [["eng::sumsq", "eng::adamw_step"]]}
_K = {}
_SRC = {}


def ctype(dtype):
    return CTYPE[np.dtype(dtype)]


def _compile(src, names):
    import cupy
    if src not in _SRC:
        _SRC[src] = (KDIR / src).read_text()
    mod = cupy.RawModule(code=_SRC[src], options=OPTIONS, name_expressions=list(names))
    for n in names:
        _K[(src, n)] = mod.get_function(n)


def kernel(src, name):
    k = _K.get((src, name))
    if k is None:
        group = next((g for g in EAGER.get(src, ()) if name in g), [name])
        _compile(src, group)
        k = _K[(src, name)]
    return k


def i32(*v):
    return tuple(np.int32(int(a)) for a in v)


def plane_grid(hw, planes, per_thread=8):
    """Grid of the per-plane kernels: (chunks of the H*W plane, N*C planes)."""
    chunks = max(1, min(1024, -(-hw // (THREADS * per_thread))))
    return (chunks, planes)


def flat_grid(n, per_thread=4, cap=4096):
    return (max(1, min(cap, -(-n // (THREADS * per_thread)))),)


# ------------------------------------------------------------------------------------------- plan kernels
# The inference path (course/engine/infer.py) and every kernel a plan may hold compile here instead: NVRTC is
# called directly and the cubin it returns is kept (Module.cubin), so course/engine/plan.py can export the exact
# binary the engine ran and runtime/ (C, the CUDA driver API) loads the same bytes. Every launch goes through
# Kernel.__call__, where a recorder can watch it: HOOK(kernel, grid, block, args, shared_mem) is called before
# the launch when set (plan.trace sets it). This is the one launch path for kernels that reach the line,
# course's and the product's (halisaha/kernels: plan_kernel(src, name, kdir=<their directory>)).
#
# Options: CuPy's own for RawModule (cupy/cuda/compiler.py: -arch=sm_XX for a cubin, -ftz=true,
# --device-as-default-execution-space) plus --std=c++17; a module may add more (decode.cu: --fmad=false). The
# plan kernels include no header, so no include path enters the compilation.
PLAN_OPTIONS = ("--std=c++17", "-ftz=true", "--device-as-default-execution-space")
HOOK = None
_PMODS = {}


def device_arch():
    """'sm_89' for the current device."""
    import cupy
    return "sm_" + cupy.cuda.Device().compute_capability


def _cache_dir():
    return Path(os.environ.get("HALISAHA_KERNEL_CACHE") or Path.home() / ".cache" / "halisaha-plan-kernels")


class Module:
    """One NVRTC compilation: the source, its options, the cubin and the lowered (mangled) names. Compilations are
    kept on disk (HALISAHA_KERNEL_CACHE, default ~/.cache/halisaha-plan-kernels) under the sha256 of the source, the
    names, the options and NVRTC's version: a later process loads NVRTC's own output for the same inputs."""

    def __init__(self, path, names, options, arch):
        import hashlib
        import json
        import cupy
        nv = cupy.cuda.nvrtc
        self.path, self.names, self.arch = Path(path), list(names), arch
        self.source = self.path.read_text()
        self.options = tuple(options) + (f"-arch={arch}",)
        self.source_digest = hashlib.sha256(self.source.encode()).hexdigest()
        key = hashlib.sha256(json.dumps([self.source_digest, sorted(self.names), list(self.options),
                                         list(nv.getVersion())]).encode()).hexdigest()
        cdir = _cache_dir()
        cub, meta = cdir / f"{key}.cubin", cdir / f"{key}.json"
        if cub.is_file() and meta.is_file():
            self.cubin = cub.read_bytes()
            self.lowered = json.loads(meta.read_text())["lowered"]
        else:
            prog = nv.createProgram(self.source, self.path.name, (), ())
            try:
                for n in self.names:
                    nv.addNameExpression(prog, n)
                try:
                    nv.compileProgram(prog, self.options)
                except Exception as e:
                    raise RuntimeError(f"NVRTC failed on {self.path.name}:\n{nv.getProgramLog(prog)}") from e
                self.cubin = nv.getCUBIN(prog)
                self.lowered = {n: nv.getLoweredName(prog, n) for n in self.names}
            finally:
                nv.destroyProgram(prog)
            try:
                cdir.mkdir(parents=True, exist_ok=True)
                tmp = cub.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_bytes(self.cubin)
                os.replace(tmp, cub)
                tmp = meta.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps({"source": str(self.path), "options": list(self.options),
                                           "nvrtc": list(nv.getVersion()), "lowered": self.lowered}))
                os.replace(tmp, meta)
            except OSError:
                pass
        self.digest = hashlib.sha256(self.cubin).hexdigest()
        self._mod = None

    def function(self, name):
        """The cupy Function of a name expression (loads the cubin on the current device once)."""
        if self._mod is None:
            import cupy
            m = cupy.cuda.Module()
            m.load(self.cubin)
            self._mod = m
        return self._mod.get_function(self.lowered[name])


class Kernel:
    """A launchable instantiation of a plan module: k(grid, block, args, shared_mem=0)."""

    def __init__(self, module, name):
        self.module, self.name, self.lowered = module, name, module.lowered[name]
        self.fn = module.function(name)
        self.max_dynamic_smem = 0
        self.carveout = -1          # preferred shared-memory carveout in percent (-1: the driver's default)

    def need_smem(self, nbytes):
        """Opt the kernel in to nbytes of dynamic shared memory (over the default 48 KB); a kernel holding 32 KB or
        more prefers the largest shared-memory carveout, so two blocks fit on a multiprocessor."""
        import cupy
        if nbytes > 48 * 1024 and nbytes > self.max_dynamic_smem:
            cupy.cuda.driver.funcSetAttribute(self.fn.ptr, 8, int(nbytes))  # MAX_DYNAMIC_SHARED_SIZE_BYTES
            self.max_dynamic_smem = int(nbytes)
        if nbytes >= 32 * 1024 and self.carveout != 100:
            cupy.cuda.driver.funcSetAttribute(self.fn.ptr, 9, 100)          # PREFERRED_SHARED_MEMORY_CARVEOUT
            self.carveout = 100

    def __call__(self, grid, block, args, shared_mem=0):
        if HOOK is not None:
            HOOK(self, tuple(grid), tuple(block), tuple(args), int(shared_mem))
        self.fn(tuple(grid), tuple(block), tuple(args), shared_mem=int(shared_mem))


def plan_module(src, names, options=(), kdir=None, arch=None):
    """The compiled module of kdir/src holding `names` (cached per source, names, options, arch)."""
    kdir = Path(kdir) if kdir is not None else KDIR
    arch = arch or device_arch()
    opts = PLAN_OPTIONS + tuple(options)
    key = (str(kdir / src), tuple(names), opts, arch)
    m = _PMODS.get(key)
    if m is None:
        m = _PMODS[key] = Module(kdir / src, names, opts, arch)
    return m


def plan_kernel(src, name, group=None, options=(), kdir=None):
    """A Kernel for one name expression of kdir/src; `group` (a list holding name) compiles those together."""
    names = list(group) if group is not None else [name]
    if name not in names:
        raise ValueError(f"{name} not in its group")
    m = plan_module(src, names, options, kdir)
    key = ("k", id(m), name)
    k = _PMODS.get(key)
    if k is None:
        k = _PMODS[key] = Kernel(m, name)
    return k
