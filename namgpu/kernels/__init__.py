"""Kernel loader: one .cu per unit, compiled once per process with NVRTC through CuPy.

Convention (CONTRACT.md section 3):
- File ``kernels/<unit_id_with_underscores>.cu``; every ``extern "C" __global__`` function in it
  is a kernel of that unit.  Include ``nmmb_common.cuh`` for the index macros and constants.
- Fast numerics: NVRTC default FMA contraction ON (``--fmad=true``), IEEE division/sqrt default,
  no ``--use_fast_math`` (it changes expf/logf accuracy; units may opt in with a reason).
- Single precision throughout (``float``), as NMMB kfpt=single; double only where the Fortran
  declares kdbl.
- ``get(unit, kernel)`` returns a cached ``cupy.RawKernel``; ``launch_2d``/``launch_cols`` give
  the standard grid shapes.  No host synchronisation anywhere in a wrapper.
"""
from __future__ import annotations

from namgpu import cores as _cores

from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPTIONS = ("-std=c++17", "--fmad=true", f"-I{HERE}")


@lru_cache(maxsize=None)
def module(unit: str):
    check_compiler()
    import cupy as cp
    src = (HERE / f"{unit}.cu").read_text()
    return cp.RawModule(code=src, options=options(), name_expressions=None)


#: The opt-in switch of the guarded kernels (experimental, off by default): the BMJ table lookups range-checked in
#: float before the int conversion (phys_bmj_ttblex, phys_bmj_col_cloudtop, phys_bmj_col_deep_ref) and the guards of
#: the RRTM short-wave two-stream adding (phys_rrtm_sw_spcvrtc: table index, asymmetry factor, the diffuse
#: denominators, rd + td <= 1, 1 - r r' kept above its floor). THE BREAKAGE IT IS FOR: on a B200 (sm_100) the
#: released source crashed at step 0 under NVRTC 13.0.88 (short-wave fluxes of -1.77e9 W/m2, then an illegal address
#: in the BMJ lookup); NVRTC below 13.5 on 10.x is refused by default (REFUSED_NVRTC_BELOW below), and whether the
#: unguarded source also holds there under 13.5 has not been run. The guarded code sits in each file as
#: ``#ifdef NAMGPU_KERNEL_GUARDS`` blocks: with the switch off the compiler reads the released text byte for byte
#: (default_text below), so the forecast and the adjoint's pins are the released ones. With it on the forecast moves on
#: healthy cards too (CHANGELOG 0.3.1: on a 3 km nest over 3 h only the top-of-atmosphere short-wave, on the 12 km
#: parent over 6 h the forecast itself), and namgpu.ad refuses to record (its kernels follow the released text). Only
#: exactly "1" (surrounding spaces ignored) turns it on.
KERNEL_GUARDS_ENV = "NAMGPU_KERNEL_GUARDS"
KERNEL_GUARDS_DEFINE = "NAMGPU_KERNEL_GUARDS"


def kernel_guards() -> bool:
    import os
    return os.environ.get(KERNEL_GUARDS_ENV, "").strip() == "1"


def options() -> tuple:
    """The NVRTC options of a forward kernel: OPTIONS, plus the guards' define under NAMGPU_KERNEL_GUARDS=1."""
    return OPTIONS + ((f"-D{KERNEL_GUARDS_DEFINE}",) if kernel_guards() else ())


def default_text(text: str) -> str:
    """A kernel file as the compiler reads it with the guards off: each ``#ifdef NAMGPU_KERNEL_GUARDS`` block
    replaced by its ``#else`` part. Equal to the released file for every kernel the guards touch (the pins of the
    generated adjoint kernels are checked against this text)."""
    out, mode = [], None
    for ln in text.splitlines(keepends=True):
        s = ln.strip()
        if s == f"#ifdef {KERNEL_GUARDS_DEFINE}" and mode is None:
            mode = "new"
            continue
        if s == f"#else  // {KERNEL_GUARDS_DEFINE}" and mode == "new":
            mode = "old"
            continue
        if s == f"#endif  // {KERNEL_GUARDS_DEFINE}" and mode == "old":
            mode = None
            continue
        if mode != "new":
            out.append(ln)
    if mode is not None:
        raise ValueError("an #ifdef NAMGPU_KERNEL_GUARDS block is not closed")
    return "".join(out)


#: One optional launch hook, None in every forecast. namgpu.ad fills it while it records a step:
#: ``LAUNCH_HOOK(unit, kernel, function, kind)`` returns the callable to launch ("raw" kernels here,
#: "elementwise" for phys_fer_driver's one). With the slot empty, get() returns CuPy's own kernel object.
LAUNCH_HOOK = None


#: The one opt-in switch of the experimental fast-kernel paths (boundary launch, dyn-vsound's 60-level kernel,
#: the short-wave transpose and per-band spcvrtc, the long-wave direct planes). Every path reads it through
#: fast_kernels() below.
FAST_KERNELS_ENV = "NAMGPU_FAST_KERNELS"


def fast_kernels() -> bool:
    """NAMGPU_FAST_KERNELS=1: experimental faster kernels and layouts, off by default.

    Each user keeps its old code as the default branch and gives the same words with the switch on (the fold
    records' identity nests). Callers also keep the old branch while namgpu.ad records (LAUNCH_HOOK set), so
    the adjoint never meets a kernel it has no rule for. Only exactly "1" (surrounding spaces ignored) turns
    it on."""
    import os
    return os.environ.get(FAST_KERNELS_ENV, "").strip() == "1"


# ---------------------------------------------------------------------------------------------------------------
# The compiler and card pair a forecast is refused on (on by default). THE BREAKAGE: on a compute capability 10.0
# card (sm_100), NVRTC 13.0.88 builds the forecast's kernels so that the 12 km CONUS case (954 x 835 x 60,
# 2025-03-14 12Z) goes wrong at its first forward filter step: the short-wave heating rate peaks at twice the other
# compiler's and the turbulence stage leaves temperatures of -18,951 K to 3,969 K, against 190 K to 301 K under
# NVRTC 13.5.37; the uninstrumented run had 793,016 non-finite columns at hour 0. Under NVRTC 13.5.37 the same case
# ran its 864 steps with a finite end state. Measured on sm_100 only; the whole 10.x family is refused below 13.5,
# since every 10.x card takes the same compiler back end and no 13.1-13.4 run exists. Cards of other compute
# capabilities are not affected (12.0 and 8.9 run the released bytes under 13.5.37; nothing older has been read).
REFUSED_NVRTC_BELOW = {10: (13, 5)}


def compiler_refusal(compute_capability, nvrtc_version) -> str | None:
    """The one-line reason this card and NVRTC pair is refused, or None when it runs.

    ``compute_capability`` as CuPy or nvidia-smi gives it ("100" or "10.0" for 10.0); ``nvrtc_version`` as
    ``cupy.cuda.nvrtc.getVersion()`` gives it, (major, minor)."""
    cc = int(str(compute_capability).replace(".", ""))
    major = cc // 10
    floor = REFUSED_NVRTC_BELOW.get(major)
    nv = tuple(int(x) for x in tuple(nvrtc_version)[:2])
    if floor is None or nv >= floor:
        return None
    return (f"NVRTC {nv[0]}.{nv[1]} on a compute capability {major}.{cc % 10} card (sm_{cc}): this compiler builds "
            f"the forecast's kernels wrong on this card generation (the 12 km parent run over North America left temperatures of "
            f"-18,951 K in the turbulence stage at its first filter step; under NVRTC {floor[0]}.{floor[1]} the same "
            f"case ran its 6 hours with a finite end state). Install NVRTC {floor[0]}.{floor[1]} or newer "
            f"(pip install 'nvidia-cuda-nvrtc>={floor[0]}.{floor[1]}') and run again")


def card_pair(index: str | None = None) -> tuple[str, tuple]:
    """(compute capability, NVRTC version) of the visible card, read without a CUDA context (nvidia-smi and NVRTC's
    own version call), so a door can refuse before it asks for the card."""
    import os
    import subprocess

    from cupy.cuda import nvrtc
    idx = index or (os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip() or "0")
    try:
        cc = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", idx],
                            capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        cc = []
    cc = cc[0].strip().replace(".", "") if cc else ""
    return (cc if cc.isdigit() else ""), tuple(nvrtc.getVersion())


_COMPILER_CHECKED = False


def check_compiler(index: str | None = None) -> None:
    """Refuse (SystemExit, one line) on a card and NVRTC pair in REFUSED_NVRTC_BELOW; checked once a process."""
    global _COMPILER_CHECKED
    if _COMPILER_CHECKED:
        return
    cc, nv = card_pair(index)
    if cc:
        why = compiler_refusal(cc, nv)
        if why:
            raise SystemExit(f"woof-nam: refused: {why}")
    _COMPILER_CHECKED = True


def get(unit: str, kernel: str):
    fn = module(unit).get_function(kernel)
    if LAUNCH_HOOK is None:
        return fn
    return LAUNCH_HOOK(unit, kernel, fn, "raw")


def compile_all() -> dict[str, str]:
    """Compile every .cu here; returns {unit: 'ok' | error text}.  Used by the done rule."""
    out = {}
    for cu in sorted(HERE.glob("*.cu")):
        try:
            module(cu.stem).compile()
            out[cu.stem] = "ok"
        except Exception as e:  # noqa: BLE001
            out[cu.stem] = f"{type(e).__name__}: {e}"
    return out


# Standard launch shapes.  Block sizes are tuning knobs; keep them here, not in wrappers.
BLOCK_2D = (32, 8, 1)
BLOCK_COL = (128, 1, 1)


def grid_2d(im: int, jm: int, lm: int = 1):
    """One thread per (i, j[, l]) point: grid.z runs over levels."""
    bx, by, _ = BLOCK_2D
    return ((im + bx - 1) // bx, (jm + by - 1) // by, lm)


def grid_cols(im: int, jm: int):
    """One thread per column (vertical recurrences, physics columns)."""
    n = im * jm
    return ((n + BLOCK_COL[0] - 1) // BLOCK_COL[0], 1, 1)


# The step-loop kernels with the largest per-thread frames (local memory). The device local-memory reservation is
# the largest frame launched x every resident thread (SMs x threads/SM), so the step loop needs the max of these.
# Scan 2026-11-05 (tools/kernel_report.py, RTX 5090): phys_gwd_driver 10,016 B, phys_bmj_bmjdrv_column 9,840 B,
# fer_hires 9,216 B, phys_rrtm_sw_mcica_subcol 5,088 B, phys_myj_myjpbl_column (10,920 B while its arrays were sized
# for 128 levels); every other step kernel is smaller. Read from the compiled kernels, so a frame that changes moves
# the reservation with it.
STEP_FRAME_KERNELS = (
    ("phys_gwd_driver", "phys_gwd_driver"),
    ("phys_bmj_bmjdrv", "phys_bmj_bmjdrv_column"),
    ("phys_fer_fer_hires", "fer_hires"),
    ("phys_myj_myjpbl", "phys_myj_myjpbl_column"),
    ("phys_rrtm_sw_mcica_subcol", "phys_rrtm_sw_mcica_subcol"),
)


def step_frame_bytes() -> int:
    """Largest per-thread local-memory frame among STEP_FRAME_KERNELS (bytes, rounded up to 16)."""
    b = max(int(get(u, k).attributes["local_size_bytes"]) for u, k in STEP_FRAME_KERNELS)
    return (b + 15) // 16 * 16


def trim_local_memory(reason: str = "") -> dict:
    """Set the device local-memory (stack) reservation to exactly what the step loop needs, now.

    The CUDA driver keeps ONE local-memory reservation for the whole device (bytes per thread x every
    resident thread), sized to the largest per-thread stack any launched kernel needed, until the stack
    limit is set again. Set here while the CuPy pool is still small: if the driver had to GROW the reservation
    later, at a launch, the pool may already hold the free memory and the launch fails with
    CUDA_ERROR_OUT_OF_MEMORY (poison run, phys_rrtm_lw_rtrnmr at 23.5 GiB of pool). Before the init-only table
    builds moved their work arrays to global memory this also gave back ~7 GiB (phys_myj_tablett 28.8 KB/thread);
    now it usually GROWS the reservation from the init kernels' frames to the step loop's.
    Bytes per thread: step_frame_bytes() (the compiled step kernels); NAMGPU_LMEM_RESERVE overrides.
    Results are unchanged (local memory is per-thread scratch).
    Returns {bytes_per_thread, reserved_gib (bytes x resident threads), delta_gib (device used change, + = grew)}.
    """
    import os

    import cupy as cp
    rt = cp.cuda.runtime
    keep = int(os.environ.get("NAMGPU_LMEM_RESERVE", "0")) or step_frame_bytes()
    cp.cuda.Device().synchronize()
    f0, _ = rt.memGetInfo()
    rt.deviceSetLimit(getattr(rt, "cudaLimitStackSize", 0), keep)
    f1, _ = rt.memGetInfo()
    props = rt.getDeviceProperties(cp.cuda.Device().id)
    threads = int(props["multiProcessorCount"]) * int(props["maxThreadsPerMultiProcessor"])
    return {"bytes_per_thread": keep, "reserved_gib": round(keep * threads / 2**30, 3),
            "delta_gib": round((f0 - f1) / 2**30, 3)}


# ---------------------------------------------------------------------------------------------------------------
# Parallel warm-up of the NVRTC cache (nest door, 2026-11-04). A cold first run compiled every .cu in the step and
# init chain one after another on one core, about 7 min while the card waited (STATUS 18:36Z). warm() compiles
# every module across processes into CuPy's on-disk kernel cache through the same RawModule path module() uses, so
# the cache keys are the ones the run looks up; the run then only loads cubins. The workers never open a CUDA
# context (no VRAM on a shared card): the arch comes from the parent and CuPy's Module.load is skipped there.

def _warm_worker(units, arch):
    import time

    import cupy.cuda.compiler as C

    class _NoLoadModule:                      # compile + cache save only; loading would need a CUDA context
        mapping = {}

        def load(self, *a, **k):
            pass

        def _set_mapping(self, m):
            self.mapping = m

    class _Function:
        Module = _NoLoadModule

    C.function = _Function
    C._get_arch = lambda: arch
    import cupy as cp
    out = {}
    for u in units:
        t = time.perf_counter()
        try:
            cp.RawModule(code=(HERE / f"{u}.cu").read_text(), options=options(), name_expressions=None).compile()
            out[u] = ("ok", round(time.perf_counter() - t, 2))
        except TypeError as e:
            # CuPy saves the cubin to the cache, then returns the module object; its Cython return type refuses the
            # stand-in, after the save. That is the end of a successful compile here.
            ok = "_NoLoadModule" in str(e)
            out[u] = ("ok" if ok else f"TypeError: {str(e)[:300]}", round(time.perf_counter() - t, 2))
        except Exception as e:  # noqa: BLE001
            out[u] = (f"{type(e).__name__}: {str(e)[:300]}", round(time.perf_counter() - t, 2))
    return out


def card_arch(index: str | None = None) -> str:
    """sm major+minor of the visible card from nvidia-smi (no CUDA context), clipped to NVRTC's maximum the way
    cupy.cuda.compiler._get_arch does."""
    import os
    import subprocess

    import cupy.cuda.compiler as C
    idx = index or (os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip() or "0")
    cc = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", idx],
                        capture_output=True, text=True, timeout=20).stdout.strip().replace(".", "")
    return min(cc, C._get_max_compute_capability(), key=int)


def warm(workers: int | None = None, units=None, log=print) -> dict:
    """Compile every kernel module into the on-disk cache on all cores. Modules already cached only cost a cache
    read. Returns {"wall_s", "workers", "compiled": n, "failed": {...}, "slowest": [...]}."""
    import multiprocessing as mp
    import os
    import time
    from concurrent.futures import ProcessPoolExecutor
    units = sorted(units or [p.stem for p in HERE.glob("*.cu")])
    # 32 at most: 16 compile all 269 modules cold in ~21 s, and a 96-core rented container (2026-11-04)
    # ran out of threads when 96 workers each started a 64-thread OpenBLAS pool on import.
    workers = max(1, min(workers or min(_cores.usable(), 32), len(units)))
    arch = card_arch()
    # biggest sources first so the long compiles start at once
    units.sort(key=lambda u: -(HERE / f"{u}.cu").stat().st_size)
    chunks = [units[k::workers] for k in range(workers)]
    t0 = time.perf_counter()
    res = {}
    # the workers only compile: one BLAS thread each (spawn copies this environment); restored afterwards
    blas = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    saved = {k: os.environ.get(k) for k in blas}
    os.environ.update({k: "1" for k in blas})
    try:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            for part in ex.map(_warm_worker, chunks, [arch] * len(chunks)):
                res.update(part)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    wall = round(time.perf_counter() - t0, 1)
    failed = {u: v[0] for u, v in res.items() if v[0] != "ok"}
    slow = sorted(((v[1], u) for u, v in res.items()), reverse=True)[:5]
    rec = {"wall_s": wall, "workers": workers, "arch": arch, "modules": len(units), "failed": failed,
           "compile_s_sum": round(sum(v[1] for v in res.values()), 1), "slowest": slow}
    log(f"kernels.warm: {len(units)} modules on {workers} processes in {wall} s "
        f"(sum of per-module time {rec['compile_s_sum']} s), {len(failed)} failed")
    return rec

