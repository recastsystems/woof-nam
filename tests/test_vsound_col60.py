"""dyn-vsound's 60-level kernel (vsound_col60, NAMGPU_FAST_KERNELS: on by default from 0.3.2).

- without a card: the switch is on by default (NAMGPU_FAST_KERNELS=0 is off), takes vsound_col60 only at LM = 60 with no recorded launch, and
  the kernel file ships with its NMMB notice;
- on a card (WOOF_NAM_GPU_TESTS=1): vsound_col60 writes the same bits as vsound_col in DWDT, T, W, W_TOT and
  PINT, regional (each boundary strip on and off) and global, with a forward and a backward step.

Run: python -m pytest tests/test_vsound_col60.py   (WOOF_NAM_GPU_TESTS=1 adds the card cases)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(ROOT))

from namgpu import kernels  # noqa: E402
from namgpu.dynamics import dyn_vsound  # noqa: E402


def test_switch_is_on_by_default(monkeypatch):
    monkeypatch.delenv("NAMGPU_FAST_KERNELS", raising=False)
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", None)
    assert dyn_vsound.use_fast_kernel(60)
    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "0")
    assert not dyn_vsound.use_fast_kernel(60)


def test_switch_takes_the_60_level_kernel_only_where_it_applies(monkeypatch):
    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "1")
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", None)
    assert dyn_vsound.use_fast_kernel(60)
    for lm in (35, 45, 59, 61, 64):
        assert not dyn_vsound.use_fast_kernel(lm), lm
    # a recorded or tangent launch (namgpu.ad) keeps vsound_col, whose adjoint exists
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", lambda unit, kernel, fn, kind: fn)
    assert not dyn_vsound.use_fast_kernel(60)


def test_kernel_file_ships_with_its_notice():
    src = (kernels.HERE / f"{dyn_vsound.FAST_UNIT}.cu").read_text()
    assert f'void {dyn_vsound.FAST_KERNEL}(' in src
    assert "NOTICE: NOAA/NCEP NMMB source" in src
    assert "module_DYNAMICS_ROUTINES.F90:3904-4234" in src
    assert "if (LM != 60) return;" in src


def _card() -> bool:
    if os.environ.get("WOOF_NAM_GPU_TESTS") != "1":
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _card(), reason="needs a CUDA card and WOOF_NAM_GPU_TESTS=1")
@pytest.mark.parametrize("im,jm,dt,edges,global_flag", [
    (31, 13, 25.0, (1, 1, 1, 1), 0),
    (51, 42, -8.0, (1, 1, 1, 1), 0),
    (191, 117, 8.0, (0, 1, 1, 0), 0),
    (258, 131, 25.0, (0, 0, 0, 0), 1),
])
def test_col60_is_vsound_col_bit_for_bit(im, jm, dt, edges, global_flag):
    import cupy as cp
    rng = np.random.default_rng(3080060 + im)
    lm = 60
    sh = (lm, jm, im)

    def r(shape, mean, scale):
        return cp.asarray(rng.standard_normal(shape, dtype=np.float32) * np.float32(scale) + np.float32(mean))

    dsg2 = cp.linspace(0.005, 0.025, lm, dtype=cp.float32)
    pdsg1 = cp.linspace(25.0, 125.0, lm, dtype=cp.float32)
    pd = r((jm, im), 84000.0, 5000.0)
    cw, q, rtop = cp.abs(r(sh, 0.003, 0.001)), cp.abs(r(sh, 0.01, 0.004)), r(sh, 1.0, 0.1)
    baro = r((jm, im), 0.1, 0.05)
    pint = cp.concatenate((cp.full((1, jm, im), 2000.0, cp.float32),
                           2000.0 + cp.cumsum(dsg2[:, None, None] * pd + pdsg1[:, None, None], axis=0,
                                              dtype=cp.float32)))
    pint += r(pint.shape, 0.0, 2.0)
    start = [r(sh, 1.0, 0.017), r(sh, 264.0, 15.0), r(sh, 1.0, 1.5), r(sh, 0.6, 0.7), pint]   # DWDT T W W_TOT PINT
    head = (np.int32(im), np.int32(jm), np.int32(lm), np.float32(dt), np.float32(2000.0),
            *(np.int32(e) for e in edges), np.int32(global_flag), dsg2, pdsg1, pd, cw, q, rtop, baro)
    out = []
    for unit, name in ((dyn_vsound.UNIT, dyn_vsound.KERNEL), (dyn_vsound.FAST_UNIT, dyn_vsound.FAST_KERNEL)):
        state = [a.copy() for a in start]
        kernels.module(unit).get_function(name)(kernels.grid_cols(im, jm), kernels.BLOCK_COL, head + tuple(state))
        out.append(state)
    cp.cuda.Device().synchronize()
    for field, a, b in zip(("DWDT", "T", "W", "W_TOT", "PINT"), *out):
        assert bool(cp.isfinite(a).all()), field
        assert int((a.view(cp.uint32) != b.view(cp.uint32)).sum()) == 0, field
