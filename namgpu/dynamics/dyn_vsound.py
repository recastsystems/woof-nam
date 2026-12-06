"""dyn-vsound: implicit vertically propagating sound waves (NMMB VSOUND).

Ported from nmm/module_DYNAMICS_ROUTINES.F90:3904-4234 (NAM nam.v4.2.11, 83df4e13c1).
Kernel: namgpu/kernels/dyn_vsound.cu (vsound_col, one thread per column, l-loops inside).

Reads : PD [JM,IM], CW, Q, RTOP, DWDT, T, W, BARO [JM,IM], PINT [LM+1,JM,IM] from ctx.st;
        DSG2 [LM] from ctx.st; PDSG1 [LM] from ctx.grid (device copy cached in ctx.tables).
Writes: PINT, W, T, DWDT (inout) and W_TOT (out) in ctx.st. RTOP and BARO are state-owned
        scratch added with st.add (written by dyn-pgforce-geopot / dyn-cdzdt-extmode).
Gates : the Fortran returns at once when hydro is on or ntsd < 2, so the wrapper launches nothing then.
        ntsd is abs(ctx.ntimestep) (the driver counts from 0: the first step is ntimestep 0, as Fortran NTSD is 0 on the first step).
Flags : single process, regional (global = false): all four BDY flags are true, so the boundary
        override [H] applies on every strip. Global runs pass global_flag = 1 and skip [H].
Launch: one kernel on ctx.stream, no host sync, no per-step allocation after the first call.
Fast  : on by default from 0.3.2 (NAMGPU_FAST_KERNELS=0 runs vsound_col). The fast kernels launch vsound_col60
        (namgpu/kernels/dyn_vsound_col60.cu) when LM = 60: the same solve, eliminating each row as soon as
        its two layers are known, so the per-thread frame keeps five level arrays in place of eleven. It
        writes the same bits as vsound_col (tests/test_vsound_col60.py). A recorded or tangent
        launch (namgpu.ad, kernels.LAUNCH_HOOK set) always takes vsound_col, whose adjoint exists.
"""
from __future__ import annotations

import contextlib

import numpy as np

from namgpu import kernels

UNIT = "dyn_vsound"
KERNEL = "vsound_col"
VS_LMAX = 64   # must match VS_LMAX in kernels/dyn_vsound.cu
FAST_UNIT = "dyn_vsound_col60"
FAST_KERNEL = "vsound_col60"
FAST_LM = 60   # the only LM vsound_col60 solves (it returns at once for any other)


def use_fast_kernel(lm: int) -> bool:
    """True when this launch takes vsound_col60: the fast kernels on, LM = 60, and no recorded launch."""
    return lm == FAST_LM and kernels.LAUNCH_HOOK is None and kernels.fast_kernels()


def _device_vector(ctx, key: str, host):
    """Upload a small host vector once and keep it in ctx.tables."""
    if key not in ctx.tables:
        import cupy as cp
        ctx.tables[key] = cp.asarray(np.ascontiguousarray(host, dtype=np.float32))
    return ctx.tables[key]


def run(ctx):
    cfg = ctx.cfg
    if cfg.hydro:
        return
    if abs(int(ctx.ntimestep)) < 2:
        return
    st = ctx.st
    g = ctx.grid
    im, jm, lm = int(g.im), int(g.jm), int(g.lm)
    if lm > VS_LMAX:
        raise RuntimeError(
            f"dyn-vsound: LM={lm} exceeds VS_LMAX={VS_LMAX} (per-column work arrays in the kernel)")
    if getattr(g, "pdsg1", None) is None:
        raise RuntimeError(
            "dyn-vsound: vertical coordinate not set (grid.set_vcoord); pdsg1 missing")

    rtop = st.add("RTOP", (lm, jm, im))
    baro = st.add("BARO", (jm, im))
    pdsg1 = _device_vector(ctx, "pdsg1", g.pdsg1)
    global_flag = 1 if cfg.global_ else 0

    # Recorded launches replay the original adjoint and tangent for vsound_col.
    if use_fast_kernel(lm):
        kern = kernels.get(FAST_UNIT, FAST_KERNEL)
    else:
        kern = kernels.get(UNIT, KERNEL)
    grid = kernels.grid_cols(im, jm)
    block = kernels.BLOCK_COL
    args = (
        np.int32(im), np.int32(jm), np.int32(lm),
        np.float32(ctx.dt), np.float32(g.pt),
        np.int32(1), np.int32(1), np.int32(1), np.int32(1),   # s/n/w/e boundary flags (regional, 1 task)
        np.int32(global_flag),
        st["DSG2"], pdsg1, st["PD"], st["CW"], st["Q"], rtop, baro,
        st["DWDT"], st["T"], st["W"], st["W_TOT"], st["PINT"],
    )
    scope = ctx.stream if ctx.stream is not None else contextlib.nullcontext()
    with scope:
        kern(grid, block, args)
