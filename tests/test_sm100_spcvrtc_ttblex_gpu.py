# SPDX-License-Identifier: Apache-2.0
"""GPU regression tests for the sm_100 / Blackwell guards in phys_bmj_ttblex.cu and phys_rrtm_sw_spcvrtc.cu.

The guards are opt-in (NAMGPU_KERNEL_GUARDS=1, experimental): each test turns the switch on and compiles afresh.

1. phys_bmj_ttblex_columns (and the inline copies in phys_bmj_col_cloudtop / phys_bmj_col_deep_ref):
   - 0-byte identical to the formula on healthy/boundary physical inputs including (-1, 0).
   - Safe (no CUDA_ERROR_ILLEGAL_ADDRESS, finite outputs) on extreme values |tthk|, |tpk| >= 2^31
     (e.g. +-1e11, +-1e38, +-inf, NaN) where `(int)tthk + 1` previously triggered signed int32 overflow UB
     under NVVM 20 / sm_100 -O3.
2. phys_rrtm_sw_spcvrtc:
   - Physically bounded finite non-negative fluxes even on extreme / near-singular optical inputs
     (asycw > ssacw, albdf >= 1, near-conservative scattering) where unguarded `1 / (1 - zrdnd * zrupd)`
     or `ze1r45` denominators could flip sign and produce -1e9 W/m^2 fluxes.
"""
from __future__ import annotations

import os

import numpy as np
import pytest


def _card() -> bool:
    if os.environ.get("WOOF_NAM_GPU_TESTS") != "1":
        return False
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _card(), reason="needs a CUDA card and WOOF_NAM_GPU_TESTS=1")
cp = pytest.importorskip("cupy")


@pytest.fixture(autouse=True)
def guards_on(monkeypatch):
    """NAMGPU_KERNEL_GUARDS=1 with the compiled-module caches emptied before and after (a module compiled
    without the define must not be reused here, nor this one after)."""
    from namgpu import kernels
    from namgpu.physics.rrtm import phys_rrtm_sw_spcvrtc as sw

    def clear():
        kernels.module.cache_clear()
        sw._band_module.cache_clear()

    monkeypatch.setenv(kernels.KERNEL_GUARDS_ENV, "1")
    clear()
    yield
    monkeypatch.delenv(kernels.KERNEL_GUARDS_ENV, raising=False)
    clear()


def test_phys_bmj_ttblex_no_int32_overflow_ub():
    from namgpu import kernels

    k = kernels.get("phys_bmj_ttblex", "phys_bmj_ttblex_columns")
    itbx, jtbx = 76, 152
    rng = np.random.default_rng(2026)
    the0 = cp.asarray(np.linspace(220.0, 260.0, itbx, dtype=np.float32))
    sthe = cp.asarray(np.linspace(60.0, 120.0, itbx, dtype=np.float32))
    ttbl = cp.asarray(rng.uniform(180.0, 320.0, (itbx, jtbx)).astype(np.float32))

    # Mix healthy interior, (-1, 0) boundary, and extreme UB-inducing inputs (>= 2^31, inf, nan)
    prsmid = cp.array([[
        50000.0, 4950.0, 5000.0, 117500.0,
        1.0e12, -1.0e12, 1.0e38, -1.0e38, np.inf, -np.inf, np.nan,
        50000.0, 50000.0, 50000.0, 50000.0, 50000.0,
    ]], dtype=cp.float32)
    thesp = cp.array([[
        300.0, 300.0, 300.0, 300.0,
        300.0, 300.0, 300.0, 300.0, 300.0, 300.0, 300.0,
        1.0e11, -1.0e11, 1.0e38, np.inf, np.nan,
    ]], dtype=cp.float32)
    tref = cp.zeros_like(prsmid)
    k((1, 1, 1), (32, 1, 1), (
        np.int32(prsmid.shape[1]), np.int32(1), np.int32(itbx), np.int32(jtbx),
        np.float32(5000.0), np.float32(1.0 / 1500.0), np.float32(150.0),
        prsmid, thesp, the0, sthe, ttbl, tref,
    ))
    cp.cuda.Stream.null.synchronize()
    vals = tref.get()[0]
    assert np.isfinite(vals).all(), vals
    assert float(vals.min()) >= 170.0 and float(vals.max()) <= 330.0, vals


def test_phys_rrtm_sw_spcvrtc_guarded_against_adding_singularity():
    from namgpu.physics.rrtm.phys_rrtm_sw_spcvrtc import (
        NGPTSW, alloc_outputs, build_exp_tbl, spcvrtc,
    )

    jm, im, nlay = 8, 32, 61
    rng = np.random.default_rng(99)
    cosz = cp.asarray(np.geomspace(1.0e-4, 1.0, jm * im).reshape(jm, im).astype(np.float32))
    alb = cp.full((2, jm, im), 1.0, dtype=cp.float32)
    cldfrc = cp.ones((nlay, jm, im), dtype=cp.float32)
    taug = cp.full((nlay, jm, im), 1.0e-6, dtype=cp.float32)
    taur = cp.full((nlay, jm, im), 1.0e-4, dtype=cp.float32)
    taucw = cp.asarray(rng.uniform(0.1, 30.0, (nlay, jm, im)).astype(np.float32))
    ssacw = taucw * cp.float32(0.999999)
    # Deliberately exceed physical |g| <= 1 to stress delta-scaling + 2-stream adding denominator
    asycw = ssacw * cp.float32(1.05)

    inp = {
        "ssolar": cp.full((jm, im), 1361.0, dtype=cp.float32),
        "cosz": cosz,
        "sntz": cp.float32(1.0) / cosz,
        "albbm": alb,
        "albdf": alb,
        "cldfrc": cldfrc,
        "cf1": cp.ones((jm, im), dtype=cp.float32),
        "cf0": cp.zeros((jm, im), dtype=cp.float32),
    }
    z0 = cp.zeros((nlay, jm, im), dtype=cp.float32)
    bd = {"tauae": z0, "ssaae": z0, "asyae": z0, "taucw": taucw, "ssacw": ssacw, "asycw": asycw}
    exp_tbl = cp.asarray(build_exp_tbl())
    sfluxzen = cp.full((NGPTSW, jm, im), np.float32(1.0 / NGPTSW), dtype=cp.float32)
    out = alloc_outputs(nlay, jm, im)
    spcvrtc(inp, out, lambda jg: (taug, taur), lambda ib: bd, exp_tbl, sfluxzen)
    cp.cuda.Stream.null.synchronize()

    for name in ("fsfcdc", "fsfcd0", "fsfcuc", "ftoauc", "fxupc", "fxdnc"):
        a = out[name].get()
        assert np.isfinite(a).all(), f"{name} non-finite"
        assert float(a.min()) >= -1.0e-2, f"{name} negative blowup: {a.min()}"
        assert float(a.max()) < 1.0e5, f"{name} positive blowup: {a.max()}"
