# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# RRTMG radiation: Copyright (c) 2002-2020, Atmospheric and Environmental Research, Inc. (AER).
# BSD-3-Clause; see NOTICE. NCEP's modifications (NMMB RRTM package, NAM nam.v4.2.11) are US
# Government work (NOAA/NCEP/EMC). The WOOF-NAM port of this file is Apache-2.0.
"""Short-wave spcvrtc with all 14 bands in one launch: experimental, off by default (NAMGPU_FAST_KERNELS=1).

The released path launches the single-g-point routine 112 times a short-wave chunk; NAMGPU_FAST_KERNELS=1 already
made that 14 launches (one a band, kernels/rrtm_sw_spcvrtc_band.cuh). Here the 14 bands run side by side in one
launch, one thread per (column, band), through the same routine, and a second launch adds the four surface
components over the g-points in their released order and runs the released last-g-point section
(kernels/rrtm_sw_spcvrtc_bands.cuh). The outputs are the released words (tests/test_sw_spcvrtc_bands_gpu.py).

sw_seam.spcvrtc calls run() only with NAMGPU_FAST_KERNELS=1 and no launch hook (namgpu.ad never records it).
"""
from __future__ import annotations

import contextlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from namgpu import kernels
from namgpu.physics.rrtm import phys_rrtm_sw_spcvrtc as m

NBANDS = 14


@lru_cache(maxsize=None)
def _module():
    import cupy as cp

    source = (kernels.HERE / f"{m.UNIT}.cu").read_text()
    entry = 'extern "C" __global__ void phys_rrtm_sw_spcvrtc('
    if source.count(entry) != 1:
        raise RuntimeError("Cannot identify the single-g-point shortwave entry")
    source = source.replace(entry, "__device__ __noinline__ void swc_one_gpoint(")
    header = Path(kernels.HERE) / "rrtm_sw_spcvrtc_bands.cuh"
    return cp.RawModule(code=source + "\n" + header.read_text(), options=kernels.options())


def scratch_floats(jm: int, im: int) -> int:
    """Words of the per-g-point surface-component slices: 4 x [112, 2, jm, im] float32."""
    return 4 * m.NGPTSW * 2 * jm * im


def run(inp: dict, out: dict, tg, tr, opt: dict, exp_tbl, sfluxzen, gs=None, stream=None) -> dict:
    """inp, exp_tbl, sfluxzen as phys_rrtm_sw_spcvrtc.spcvrtc takes them; tg, tr contiguous float32 [112, nlay, jm, im];
    opt the six band optics, each contiguous float32 [14, nlay, jm, im]; out from alloc_outputs (zeroed); gs an
    optional float32 scratch of scratch_floats() words (zeroed here)."""
    import cupy as cp

    cosz = inp["cosz"]
    jm, im = cosz.shape
    nlay = inp["cldfrc"].shape[0]
    if nlay > m.NLAY_MAX:
        raise ValueError(f"rrtm-sw-spcvrtc-bands: NLAY {nlay} > kernel limit {m.NLAY_MAX}")
    for a in (tg, tr):
        if a.shape != (m.NGPTSW, nlay, jm, im) or a.dtype != cp.float32 or not a.flags.c_contiguous:
            raise ValueError("rrtm-sw-spcvrtc-bands: depths must be contiguous float32 [112, nlay, jm, im]")
    for n in ("tauae", "ssaae", "asyae", "taucw", "ssacw", "asycw"):
        a = opt[n]
        if a.shape[0] != NBANDS or a.size != NBANDS * nlay * jm * im or a.dtype != cp.float32 \
                or not a.flags.c_contiguous:
            raise ValueError(f"rrtm-sw-spcvrtc-bands: {n} must be contiguous float32 [14, nlay, jm, im]")
    n = jm * im
    need = scratch_floats(jm, im)
    scope = stream if stream is not None else contextlib.nullcontext()
    with scope:
        if gs is None or gs.size < need:
            gs = cp.zeros((need,), dtype=cp.float32)
        else:
            gs = gs[:need]
            gs.fill(0)
        q = m.NGPTSW * 2 * n
        g4 = [gs[i * q:(i + 1) * q] for i in range(4)]
        for name in ("fxupc", "fxdnc", "fxup0", "fxdn0"):
            out[name].fill(0)
        mod = _module()
        nb = (n + kernels.BLOCK_COL[0] - 1) // kernels.BLOCK_COL[0]
        mod.get_function("rrtm_sw_spcvrtc_bands")((nb, NBANDS, 1), kernels.BLOCK_COL, (
            inp["ssolar"], inp["cosz"], inp["sntz"], inp["albbm"], inp["albdf"], inp["cldfrc"],
            inp["cf1"], inp["cf0"], tg, tr,
            opt["tauae"], opt["ssaae"], opt["asyae"], opt["taucw"], opt["ssacw"], opt["asycw"],
            exp_tbl,
            out["fxupc"], out["fxdnc"], out["fxup0"], out["fxdn0"],
            out["ftoadc"], out["ftoauc"], out["ftoau0"],
            out["fsfcuc"], out["fsfcu0"], out["fsfcdc"], out["fsfcd0"],
            g4[0], g4[1], g4[2], g4[3],
            out["suvbfc"], out["suvbf0"],
            sfluxzen, np.int32(nlay), np.int32(nlay + 1), np.int32(jm), np.int32(im), np.int32(m.ISWMODE)))
        mod.get_function("rrtm_sw_spcvrtc_finish")(kernels.grid_cols(im, jm), kernels.BLOCK_COL, (
            inp["cf1"], inp["cf0"],
            out["fxupc"], out["fxdnc"], out["fxup0"], out["fxdn0"],
            out["ftoadc"], out["ftoauc"], out["ftoau0"],
            out["fsfcuc"], out["fsfcu0"], out["fsfcdc"], out["fsfcd0"],
            out["sfbmc"], out["sfdfc"], out["sfbm0"], out["sfdf0"],
            out["suvbfc"], out["suvbf0"],
            g4[0], g4[1], g4[2], g4[3],
            np.int32(m.NGPTSW), np.int32(nlay), np.int32(nlay + 1), np.int32(jm), np.int32(im)))
    return out
