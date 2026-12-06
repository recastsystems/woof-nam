# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# RRTMG radiation: Copyright (c) 2002-2020, Atmospheric and Environmental Research, Inc. (AER).
# BSD-3-Clause; see NOTICE. NCEP's modifications (NMMB RRTM package, NAM nam.v4.2.11) are US
# Government work (NOAA/NCEP/EMC). The WOOF-NAM port of this file is Apache-2.0.
"""Long-wave rtrnmr over (column, band): with the fast kernels (on by default from 0.3.2; NAMGPU_FAST_KERNELS=0 is off).

The released phys_rrtm_lw_rtrnmr_sf runs one thread per column through 16 bands and 140 g-points in turn. On the
radiation chunks of a 12 km run (tens of thousands of columns a launch) that leaves most of the card idle. Here
kernels/rrtm_lw_rtrnmr_bands.cu runs one thread per (column, band) and stores each band's four flux accumulators;
a second kernel adds them in band order from zero, as the released totals loop does, so the outputs are the
released words (see the kernel header for the one case, a layer with cloud fraction exactly 1e-6, where a column
runs its bands in turn on one thread to keep the released carried scalars).

lw_core.seam calls run() only with the fast kernels on, no launch hook (namgpu.ad never records this kernel) and
lhlwb off (per-band heating is not produced here); otherwise the released kernel runs.
"""
from __future__ import annotations

import contextlib

import numpy as np

from namgpu import kernels

UNIT = "rrtm_lw_rtrnmr_bands"
NBANDS = 16
MAXL = 64
BLOCK = (64, 1, 1)
_OV_SCRATCH: dict = {}


def part_floats(nlay: int, jm: int, im: int) -> int:
    """Words of the band accumulators: [NBANDS, 4, nlay + 1, jm, im] float32."""
    return NBANDS * 4 * (nlay + 1) * jm * im


def run(*, semiss, secdif, delp, cldfrc, taucld, tautot, fracs, pklay, pklev, tables, out, nlay: int,
        heatfac: float, fluxfac: float, lhlw0: bool, part, stream=None):
    """Surface-first arrays exactly as phys_rrtm_lw_rtrnmr.rtrnmr(..., surface_first=True) takes them; `part` is a
    float32 scratch of at least part_floats() words (its values are dead on return). Writes `out` in place."""
    jm, im = int(semiss.shape[1]), int(semiss.shape[2])
    nlay = int(nlay)
    if nlay > MAXL:
        raise ValueError(f"rrtm-lw-rtrnmr-bands: nlay {nlay} exceeds the kernel limit {MAXL}")
    n = jm * im
    need = part_floats(nlay, jm, im)
    if part.size < need or part.dtype != np.float32:
        raise ValueError(f"rrtm-lw-rtrnmr-bands: part scratch holds {part.size} words, needs {need} float32")
    scope = stream if stream is not None else contextlib.nullcontext()
    if kernels.fast_math() and kernels.LAUNCH_HOOK is None:
        import cupy as cp
        global _OV_SCRATCH
        key = (n, nlay)
        ov = _OV_SCRATCH.get(key)
        if ov is None:
            _OV_SCRATCH.clear()
            ov = {
                "flags": cp.empty((n,), dtype=cp.uint8),
                "lstd": cp.empty((n,), dtype=cp.uint64),
                "lstu": cp.empty((n,), dtype=cp.uint64),
                "fac": cp.empty((12, nlay + 2, n), dtype=cp.float32),
            }
            _OV_SCRATCH[key] = ov
        blk_fast = (128, 1, 1)
        nb = (n + blk_fast[0] - 1) // blk_fast[0]
        with scope:
            kernels.get(UNIT, "rrtm_lw_overlap_prep")((nb, 1, 1), blk_fast, (
                np.int32(im), np.int32(jm), np.int32(nlay), cldfrc,
                ov["flags"], ov["lstd"], ov["lstu"], ov["fac"]))
            kernels.get(UNIT, "rrtm_lw_rtrnmr_bands_sf_fast")((nb, NBANDS, 1), blk_fast, (
                np.int32(im), np.int32(jm), np.int32(nlay),
                semiss, cldfrc, taucld, tautot, pklay, pklev, fracs, secdif,
                ov["flags"], ov["lstd"], ov["lstu"], ov["fac"], part))
            kernels.get(UNIT, "rrtm_lw_rtrnmr_sum_sf")(kernels.grid_cols(im, jm), kernels.BLOCK_COL, (
                np.int32(im), np.int32(jm), np.int32(nlay), np.int32(1 if lhlw0 else 0),
                np.float32(heatfac), np.float32(fluxfac), delp, part,
                out["totuflux"], out["totdflux"], out["htr"], out["totuclfl"], out["totdclfl"], out["htrcl"]))
        return out
    nb = (n + BLOCK[0] - 1) // BLOCK[0]
    with scope:
        kernels.get(UNIT, "rrtm_lw_rtrnmr_bands_sf")((nb, NBANDS, 1), BLOCK, (
            np.int32(im), np.int32(jm), np.int32(nlay),
            tables["exp_tbl"], tables["tfn_tbl"], tables["tau_tbl"],
            semiss, cldfrc, taucld, tautot, pklay, pklev, fracs, secdif, part))
        kernels.get(UNIT, "rrtm_lw_rtrnmr_sum_sf")(kernels.grid_cols(im, jm), kernels.BLOCK_COL, (
            np.int32(im), np.int32(jm), np.int32(nlay), np.int32(1 if lhlw0 else 0),
            np.float32(heatfac), np.float32(fluxfac), delp, part,
            out["totuflux"], out["totdflux"], out["htr"], out["totuclfl"], out["totdclfl"], out["htrcl"]))
    return out
