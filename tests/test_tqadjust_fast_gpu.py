# SPDX-License-Identifier: Apache-2.0
"""Bit-exact default-ON drv_tqadjust fast path vs released kernel and NAMGPU_FAST_MATH gating. Needs a CUDA card."""
from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest

from namgpu import kernels


def _card() -> bool:
    if os.environ.get("WOOF_NAM_GPU_TESTS") != "1":
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _card(), reason="needs a CUDA card and WOOF_NAM_GPU_TESTS=1")


def _make_state(im=128, jm=128, lm=60, seed=101):
    rng = np.random.default_rng(seed)
    T = (np.linspace(210.0, 296.0, lm, dtype=np.float32)[:, None, None]
         + rng.uniform(-4.0, 4.0, (lm, jm, im)).astype(np.float32))
    Q = rng.uniform(1e-5, 0.004, (lm, jm, im)).astype(np.float32)
    # 1) supersaturated columns (r == 1, exercises unchanged-layer Q round-trip)
    Q[35:45, rng.random((jm, im)) < 0.12] = 0.035
    # 2) lapse-rate unstable columns (LRFilt == 1, exercises Pass 2)
    T[20:26, rng.random((jm, im)) < 0.06] -= 18.0
    # 3) extreme supersaturation columns (r == 2, iteration runs out in Pass 1)
    Q[10:15, rng.random((jm, im)) < 0.04] = 0.25
    # 4) cloudy sub-saturated columns (QCW > EPSQ && SSat < SUBSAT)
    CW = np.where(rng.random((lm, jm, im)) > 0.80, rng.uniform(1e-5, 2e-3, (lm, jm, im)), 0.0).astype(np.float32)
    QC = (CW * 0.5).astype(np.float32)
    FI = rng.uniform(0.0, 0.5, (lm, jm, im)).astype(np.float32)
    FR = rng.uniform(0.0, 0.5, (lm, jm, im)).astype(np.float32)
    PD = rng.uniform(85000.0, 102000.0, (jm, im)).astype(np.float32)
    DSG2 = np.full(lm, 1.0 / lm, dtype=np.float32)
    PDSG1 = np.zeros(lm, dtype=np.float32)
    PSGML1 = np.full(lm, 5000.0, dtype=np.float32)
    SGML2 = np.linspace(0.01, 0.99, lm, dtype=np.float32)
    return dict(T=T, Q=Q, QC=QC, CW=CW, FI=FI, FR=FR, PD=PD, DSG2=DSG2, PDSG1=PDSG1, PSGML1=PSGML1, SGML2=SGML2)


def _run_mode(state, spec_adv, extra_opts):
    import cupy as cp
    here = pathlib.Path(kernels.__file__).resolve().parent
    src = (here / "drv_tqadjust.cu").read_text()
    mod = cp.RawModule(code=src, options=kernels.OPTIONS + tuple(extra_opts))
    kern = mod.get_function("drv_tqadjust")
    im, jm, lm = state["T"].shape[2], state["T"].shape[1], state["T"].shape[0]
    g = {k: cp.asarray(v.copy()) for k, v in state.items()}
    ncol = im * jm
    kern(((ncol + 127) // 128, 1, 1), (128, 1, 1), (
        g["T"], g["Q"], g["QC"], g["CW"], g["FI"], g["FR"],
        g["PD"], g["DSG2"], g["PDSG1"], g["PSGML1"], g["SGML2"],
        np.int32(spec_adv), np.float32(0.98), np.int32(im), np.int32(jm), np.int32(lm),
    ))
    cp.cuda.Device().synchronize()
    return {k: g[k].get() for k in ("T", "Q", "QC", "CW", "FI", "FR")}


@pytest.mark.parametrize("spec_adv", [0, 1])
def test_tqadjust_fast_kernels_matches_released_word_for_word(spec_adv):
    st = _make_state()
    ref = _run_mode(st, spec_adv, ())
    fk = _run_mode(st, spec_adv, ("-DNAMGPU_FAST_KERNELS",))
    for k in ref:
        diff = int(np.count_nonzero(ref[k].view(np.uint32) != fk[k].view(np.uint32)))
        assert diff == 0, f"SPEC_ADV={spec_adv} {k}: {diff} words differ"
    # Ensure active columns actually changed state (the test is not vacuous)
    assert int(np.count_nonzero(ref["T"].view(np.uint32) != st["T"].view(np.uint32))) > 0


@pytest.mark.parametrize("spec_adv", [0, 1])
def test_tqadjust_fast_math_stays_gated_and_finite(spec_adv):
    st = _make_state()
    ref = _run_mode(st, spec_adv, ())
    fm = _run_mode(st, spec_adv, ("-DNAMGPU_FAST_KERNELS", "-DNAMGPU_FAST_MATH"))
    diffs = 0
    for k in ref:
        assert np.isfinite(fm[k]).all(), (spec_adv, k)
        diffs += int(np.count_nonzero(ref[k].view(np.uint32) != fm[k].view(np.uint32)))
    assert diffs > 0, "NAMGPU_FAST_MATH=1 did not reach the binary32 streamed path"
