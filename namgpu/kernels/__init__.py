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
def _module_cached(unit: str, opts: tuple):
    check_compiler()
    import cupy as cp
    src = (HERE / f"{unit}.cu").read_text()
    return cp.RawModule(code=src, options=opts, name_expressions=None)


def module(unit: str):
    """The unit's compiled module under the options in force now (cached per option set: a step recorded by
    namgpu.ad compiles without the fast defines while a forecast in the same process keeps them)."""
    return _module_cached(unit, options())


module.cache_clear = _module_cached.cache_clear       # the callers that drop every compiled module (tools, tests)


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


#: Always defined: the released kernels' expressions whose fused multiply-add NVRTC versions choose differently, written
#: out as the released words have them (``#ifdef NAMGPU_PINNED_FMA`` blocks; default_text() keeps the 0.3.1 text, which
#: the adjoint's generated kernels pin). THE BREAKAGE: for compute capability 12.x, NVRTC 13.5.37 fused another product
#: in the released BMJ column's six efficiency slopes (the proof mode's) than 13.4.92, so NAMGPU_FAST_KERNELS=0 no
#: longer wrote the default's (and published 0.3.1's) words on the 12 km parent from its first hour. On 8.9 both write
#: the released words with the released text, and the 12.x pins would move them, so the pins are for 12.x only.
PINNED_FMA_DEFINE = "NAMGPU_PINNED_FMA"


def options() -> tuple:
    """The NVRTC options of a forward kernel: OPTIONS and the pinned contractions, plus the guards' define under
    NAMGPU_KERNEL_GUARDS=1, plus NAMGPU_FAST_KERNELS and NAMGPU_FAST_MATH (both the default) outside a recorded
    step."""
    extra = (f"-D{PINNED_FMA_DEFINE}",)
    if kernel_guards():
        extra += (f"-D{KERNEL_GUARDS_DEFINE}",)
    if fast_kernels() and LAUNCH_HOOK is None:
        extra += (f"-D{FAST_KERNELS_DEFINE}",)
        if fast_math():
            extra += (f"-D{FAST_MATH_DEFINE}",)
            if all32():
                extra += (f"-D{ALL32_DEFINE}",)
    return OPTIONS + extra


def default_text(text: str) -> str:
    """A kernel file as the compiler reads it with the guards and the fast defines off (a step recorded by namgpu.ad,
    and NAMGPU_FAST_KERNELS=0): each ``#ifdef D`` block, D one of MARKED_DEFINES, replaced by its ``#else  // D``
    part (nothing when it has none), closed by ``#endif  // D``; blocks may nest. Equal to the released file for every
    kernel these blocks touch (the pins of the generated adjoint kernels are checked against this text, and
    tests/test_fast_kernels_released_text.py checks it against 0.3.1)."""
    out, stack = [], []                       # stack of [define, "new" | "old"]
    for ln in text.splitlines(keepends=True):
        s = ln.strip()
        hit = None
        for d in MARKED_DEFINES:
            if s == f"#ifdef {d}":
                stack.append([d, "new"])
                hit = True
            elif s == f"#else  // {d}" and stack and stack[-1] == [d, "new"]:
                stack[-1][1] = "old"
                hit = True
            elif s == f"#endif  // {d}" and stack and stack[-1][0] == d:
                stack.pop()
                hit = True
            if hit:
                break
        if hit:
            continue
        if all(m == "old" for _, m in stack):
            out.append(ln)
    if stack:
        raise ValueError(f"an #ifdef {stack[-1][0]} block is not closed")
    return "".join(out)


#: One optional launch hook, None in every forecast. namgpu.ad fills it while it records a step:
#: ``LAUNCH_HOOK(unit, kernel, function, kind)`` returns the callable to launch ("raw" kernels here,
#: "elementwise" for phys_fer_driver's one). With the slot empty, get() returns CuPy's own kernel object.
LAUNCH_HOOK = None


#: The switch of the fast-kernel paths that write the same words as the released kernels (boundary launch,
#: dyn-vsound's 60-level kernel, the short-wave transpose and per-band spcvrtc, the long-wave direct planes, and
#: from 0.3.2 the fused dynamics, the fused lateral boundary blend, the radiation layouts, Ferrier without
#: diagnostics and the step graphs). On by default from 0.3.2; NAMGPU_FAST_KERNELS=0 runs the released kernels, the
#: proof mode the identity of the fast paths is measured against. Every path reads it through fast_kernels() below.
FAST_KERNELS_ENV = "NAMGPU_FAST_KERNELS"
FAST_KERNELS_DEFINE = "NAMGPU_FAST_KERNELS"


def fast_kernels() -> bool:
    """The fast kernels and layouts, on unless NAMGPU_FAST_KERNELS is exactly "0" (surrounding spaces ignored).

    Each user keeps the released code as the other branch and gives the same words either way (tests and the
    identity runs in README "Speed and memory"). Callers also keep the released branch while namgpu.ad records (LAUNCH_HOOK
    set), so the adjoint never meets a kernel it has no rule for."""
    import os
    return os.environ.get(FAST_KERNELS_ENV, "").strip() != "0"


#: The switch of the binary32 physics, on by default from 0.3.3: Ferrier-Aligo condensation and
#: deposition, the gravity-wave drag columns, MYJ, BMJ, the T/Q adjustment, the RRTM short-wave two-stream with an
#: analytic exponential, the long-wave transfer with analytic exponentials and per-column overlap flags, the aerosol
#: optics in two stages, the radiation driver's powers, the fused Coriolis and horizontal momentum advection, and
#: the optional schemes' (Grell-Freitas, YSU, the revised surface layer, UGWP orography) binary64 arithmetic made
#: binary32. Every one of them moves the forecast (README "Speed and memory" gives by how much, and the scores
#: against observations it became the default on). "0" is the switch back: the run is 0.3.2's default run, word for
#: word. "1" (surrounding spaces ignored) asks for it; "2" asks for it with the long-step profile of the 12 km parent
#: (namgpu/fast_profile.py). Any other value is "0". Not set (or empty), a run takes FAST_MATH_DEFAULT, except where
#: the released words are the point: the proof mode (NAMGPU_FAST_KERNELS=0) and a process namgpu.ad has opened
#: (select_released_path()). Asked for by name, both refuse it.
#: FAST_MATH_MEMBERS below is the one list of what each level turns on (README "Speed and memory" lists the same
#: names; tests/test_fast_profile.py checks both ways).
FAST_MATH_ENV = "NAMGPU_FAST_MATH"
FAST_MATH_DEFINE = "NAMGPU_FAST_MATH"
FAST_MATH_LEVELS = {"1": 1, "2": 2}
FAST_MATH_DEFAULT = 1

#: The rest of the forecast in 32 bits, on by default with the fast switch above: the forecast loop, its GRIB2
#: products and the start (what the start keeps in 64 bits is named, with the reason, in F64_KEPT). The members marked
#: ALL32_MEMBERS below. NAMGPU_ALL32=0 is the one setting back: the run is then 0.3.5's default run, word for word.
#: Surrounding spaces are ignored; anything but "0" is on. Read through all32() alone, by the kernels' options and by
#: the callers that size a buffer.
ALL32_ENV = "NAMGPU_ALL32"
ALL32_DEFINE = "NAMGPU_ALL32"

#: Every member of the one fast switch, as (name, level): level 1 is NAMGPU_FAST_MATH=1, level 2 adds the long-step
#: profile (=2 runs both). A member is named here, in README "Speed and memory" (the line that starts with its
#: name in backticks), and in the code that reads fast_math() / fast_profile.level(). Each moves the forecast.
FAST_MATH_MEMBERS = (
    ("fer-binary32", 1),           # Ferrier-Aligo condensation and deposition in binary32
    ("gwd-binary32", 1),           # gravity-wave drag columns in binary32, early exit over flat columns
    ("myj-64-thread", 1),          # MYJ's 64-thread copy (not the released words even without its intrinsics)
    ("myj-bmj-intrinsics", 1),     # MYJ's and BMJ's exponentials and powers as fast intrinsics
    ("tqadjust-streamed", 1),      # the T/Q adjustment in one streamed pass
    ("sw-analytic-exp", 1),        # short-wave two-stream: analytic exponential, per-band surface terms
    ("lw-analytic-exp", 1),        # long-wave transfer: analytic exponentials, overlap flags once a column
    ("aerosol-two-stage", 1),      # aerosol optics in two stages
    ("rad-driver-powers", 1),      # the radiation driver's powers in binary32
    ("coriolis-uv-fused", 1),      # fused Coriolis and horizontal momentum advection
    ("optional-schemes-binary32", 1),  # Grell-Freitas, YSU, revised surface layer, UGWP orography in binary32
    ("tracer-sums-binary32", 1),   # the tracer limiter's domain sums as pairs of floats, its rescale in binary32
    ("sines-binary32", 1),         # sines and cosines of the loop without the library's binary64 branch (trig32.cuh)
    ("tables-binary32", 1),        # solar constant, aerosol climatology, short-wave table, GRIB2 values on the card
    ("products-binary32", 1),      # membrane sea-level pressure and precipitation type of the GRIB2 products
    ("long-step", 2),              # 12 km parent: dt 27 3/11 s in place of 25 s
    ("physics-every-6", 2),        # 12 km parent: turbulence, surface, convection, microphysics every 6 steps
    ("advection-every-4", 2),      # 12 km parent: tracer and passive advection every 4 steps
    ("radiation-40min", 2),        # 12 km parent: radiation every 88 steps (40 min)
    ("radiation-coarse-2x2", 2),   # radiation on every second row and column, heating and fluxes interpolated back
)

#: The defines whose blocks are written ``#ifdef D`` / ``#else  // D`` / ``#endif  // D`` in the kernel files, so that
#: default_text() reads the released text with all of them off. FER_NODSS is defined by phys_fer_fer_hires_fast.cu
#: alone (the Ferrier column without its diagnostics, for the fast kernels' d_ss == 1 call).
MARKED_DEFINES = (KERNEL_GUARDS_DEFINE, FAST_KERNELS_DEFINE, FAST_MATH_DEFINE, "FER_NODSS", PINNED_FMA_DEFINE,
                  ALL32_DEFINE)

#: The members NAMGPU_ALL32=0 takes back (each is also off wherever the binary32 physics is).
ALL32_MEMBERS = ("tracer-sums-binary32", "sines-binary32", "tables-binary32", "products-binary32")

_SINE = "the library's sine and cosine: their binary64 branch is for arguments above 105,615 and never runs here; "
#: What the default build keeps in binary64, kernel file -> reason. None of it is in the forecast loop or its products
#: (tests/test_forecast_is_32bit.py: any other kernel with a 64-bit instruction fails by name).
F64_KEPT = {
    "init_static_build": "once per surface file: where each model point lies in the 30-arcsecond land and terrain "
                         "data; binary32 moves the points by metres, and one beside a pixel's edge takes other land",
    "init_vcoord_recover": "once per start: the least-squares fit of the model levels, sums over 800,000 columns",
    "init_grid_consts": _SINE + "kept so that the grid keeps its words",
    "init_grid_geo": _SINE + "kept so that the grid keeps its words",
    "init_gwd_orog": _SINE + "kept so that the terrain statistics keep their words",
    "phys_gwd_init": _SINE + "kept so that the wind rotation keeps its words",
    "phys_ugwp_oro": _SINE + "an option (--gwd ugwp)",
    "phys_rad_radconst": "no forecast launches it",
}


#: Set by select_released_path(): the default level is 0 for the rest of this process.
_RELEASED_PATH = False


def select_released_path() -> None:
    """The default arithmetic of this process is the released one from here on (namgpu.ad's doors call it: their
    derivatives are of the released step, so the steps they run between the recorded ones must be too). A level asked
    for by name is not changed; namgpu.ad.suite.check refuses it."""
    global _RELEASED_PATH
    _RELEASED_PATH = True


def fast_math_asked() -> int | None:
    """The level NAMGPU_FAST_MATH asks for: 1 or 2 (FAST_MATH_LEVELS), 0 for any other value, None when not set."""
    import os
    v = os.environ.get(FAST_MATH_ENV, "").strip()
    return FAST_MATH_LEVELS.get(v, 0) if v else None


def fast_math_level_set() -> int:
    """The level in force before the proof mode has its say: the one asked for, else the default of this process."""
    asked = fast_math_asked()
    if asked is not None:
        return asked
    return 0 if _RELEASED_PATH or not fast_kernels() else FAST_MATH_DEFAULT


def fast_math() -> bool:
    """The binary32 physics: level 1 or 2 with the fast kernels on (the default, see FAST_MATH_ENV). Callers test
    ``fast_math() and LAUNCH_HOOK is None``; fast_math_refusal() names the one combination that is refused."""
    return fast_math_level_set() > 0 and fast_kernels()


def all32() -> bool:
    """The rest of the forecast in 32 bits: on with the binary32 physics unless NAMGPU_ALL32 is exactly "0" or
    NAMGPU_AS_RELEASE asks for an earlier version's words, and never while namgpu.ad records (its kernels follow the
    released text)."""
    import os
    from namgpu import config
    return (fast_math() and LAUNCH_HOOK is None and os.environ.get(ALL32_ENV, "").strip() != "0"
            and not config.as_release())


def fast_math_refusal() -> str | None:
    """The one-line reason a run is refused for its fast switches, or None. NAMGPU_FAST_MATH=1 or 2 asked for with
    NAMGPU_FAST_KERNELS=0: the proof mode runs the released kernels, and the binary32 physics is not them."""
    lv = fast_math_asked()
    if lv and not fast_kernels():
        return (f"{FAST_MATH_ENV}={lv} with {FAST_KERNELS_ENV}=0: {FAST_KERNELS_ENV}=0 is the proof mode (the released "
                f"kernels) and {FAST_MATH_ENV}={lv} changes the forecast; unset one of them")
    return None


def check_fast_switches() -> None:
    """Refuse (SystemExit, one line) on the combination fast_math_refusal() names."""
    why = fast_math_refusal()
    if why:
        raise SystemExit(f"woof-nam: refused: {why}")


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


#: The NVRTC versions the identity runs were measured under (README "Speed and memory": NAMGPU_FAST_MATH=0 and the
#: proof mode NAMGPU_FAST_KERNELS=0 against published 0.3.1). Under another NVRTC (the [torch] extra installs
#: the CUDA 13.2 wheels) nothing was measured: `woof-nam doctor` and a proof-mode run say so. THE BREAKAGE: 0.3.2's
#: proof mode ran the released BMJ column, whose words NVRTC 13.5's ptxas changed (another FMA contraction choice in
#: two-product differences), while the README claimed the same words with no NVRTC named.
IDENTITY_NVRTC = {(13, 4): "13.4.92", (13, 5): "13.5.37"}


def identity_note(nvrtc_version) -> str | None:
    """One line when this NVRTC is not one the identity runs were measured under, else None."""
    nv = tuple(int(x) for x in tuple(nvrtc_version or ())[:2])
    if len(nv) < 2 or nv in IDENTITY_NVRTC:
        return None
    seen = " and ".join(IDENTITY_NVRTC.values())
    return (f"NVRTC {nv[0]}.{nv[1]}: the words of NAMGPU_FAST_MATH=0 and of the proof mode (NAMGPU_FAST_KERNELS=0) were measured "
            f"equal to published 0.3.1 under NVRTC {seen} only; under this NVRTC they were not checked and may "
            f"differ (the [torch] extra installs the CUDA 13.2 wheels)")


_COMPILER_CHECKED = False


def check_compiler(index: str | None = None) -> None:
    """Refuse (SystemExit, one line) on a card and NVRTC pair in REFUSED_NVRTC_BELOW; checked once a process."""
    global _COMPILER_CHECKED
    if _COMPILER_CHECKED:
        return
    check_fast_switches()
    cc, nv = card_pair(index)
    if cc:
        why = compiler_refusal(cc, nv)
        if why:
            raise SystemExit(f"woof-nam: refused: {why}")
    note = identity_note(nv)
    if note and not fast_kernels() and "NAMGPU_RANK" not in __import__("os").environ:
        # the proof mode is asked for to check words: never a silent difference under an unmeasured NVRTC
        print(f"woof-nam: proof mode: {note}", flush=True)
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

