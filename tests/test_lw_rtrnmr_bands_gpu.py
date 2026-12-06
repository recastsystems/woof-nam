"""Long-wave rtrnmr over (column, band) (NAMGPU_FAST_KERNELS=1) against the released one-thread-a-column kernel, word for word.

Mixed clear, overcast and broken-cloud columns at 61 layers, thick and thin gas optical depths (both table and series
branches), and columns with a layer at cloud fraction exactly 1e-6 (the case that runs its bands on one thread).
Skipped without a CUDA card. Run: WOOF_NAM_GPU_TESTS=1 python -m pytest tests/test_lw_rtrnmr_bands_gpu.py
"""
from __future__ import annotations

import os

import numpy as np
import pytest


def _card() -> bool:
    if os.environ.get("WOOF_NAM_GPU_TESTS") != "1":
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _card(), reason="needs a CUDA card and WOOF_NAM_GPU_TESTS=1")


def _case(jm=3, im=257, nlay=61, seed=7):
    import cupy as cp
    from namgpu.physics.rrtm import phys_rrtm_lw_rtrnmr as r

    rng = np.random.default_rng(seed)
    nb, ng, nlp1 = r.NBANDS, r.NGPTLW, nlay + 1

    def u(shape, lo, hi):
        return cp.asarray(rng.uniform(lo, hi, size=shape).astype(np.float32))

    cf = rng.uniform(0.0, 1.0, size=(nlay + 2, jm, im)).astype(np.float32)
    cf[rng.uniform(size=cf.shape) < 0.55] = 0.0          # clear layers between cloud blocks
    cf[:, 0, ::5] = 0.0                                   # clear columns
    cf[1:-1, 1, ::7] = 1.0                                # overcast columns
    cf[:, 2, 3::11] = 0.0
    cf[20, 2, 3::11] = np.float32(1.0e-6)                 # cloudy branch with no block reset (one-thread columns)
    cf[21, 2, 3::11] = np.float32(0.4)
    cf[nlay, 2, 5::13] = np.float32(1.0e-6)
    cf[0] = 0.0
    cf[-1] = 0.0
    tautot = u((ng, nlay, jm, im), 0.0, 0.2)
    thick = cp.asarray(rng.uniform(size=(ng, nlay, jm, im)) < 0.4)
    tautot = cp.where(thick, tautot * 60.0, tautot)       # table branch (odepth > 0.06) and series branch
    pk = u((nlp1, nb, jm, im), 0.05, 0.4)
    a = dict(semiss=u((nb, jm, im), 0.9, 1.0), secdif=u((nb, jm, im), 1.5, 1.9), delp=u((nlay, jm, im), 2.0, 30.0),
             cldfrc=cp.asarray(cf), taucld=u((nb, nlay, jm, im), 0.0, 8.0), tautot=tautot,
             fracs=u((ng, nlay, jm, im), 0.0, 0.3), pklay=pk, pklev=pk * u((nlp1, nb, jm, im), 0.9, 1.1))
    return r, a, nlay


def _outs(nlay, jm, im):
    import cupy as cp
    nlp1 = nlay + 1
    o = {n: cp.full((nlp1, jm, im), cp.nan, dtype=cp.float32) for n in ("totuflux", "totdflux", "totuclfl", "totdclfl")}
    o["htr"] = cp.full((nlay, jm, im), cp.nan, dtype=cp.float32)
    o["htrcl"] = cp.full((nlay, jm, im), cp.nan, dtype=cp.float32)
    o["htrb"] = cp.zeros((16, nlay, jm, im), dtype=cp.float32)
    return o


@pytest.mark.parametrize("lhlw0", [False, True])
def test_bands_equal_released_words(lhlw0):
    import cupy as cp
    from namgpu.physics.rrtm import lw_rtrnmr_bands as rtb

    r, a, nlay = _case()
    jm, im = a["semiss"].shape[1:]
    tables = r._device_tables()
    common = dict(tables=tables, nlay=nlay, heatfac=float(r.heatfac_value()), fluxfac=float(r.fluxfac_value()),
                  lhlw0=lhlw0)
    ref = r.rtrnmr(**a, out=_outs(nlay, jm, im), lhlwb=False, surface_first=True, **common)
    part = cp.full((rtb.part_floats(nlay, jm, im) + 5,), cp.nan, dtype=cp.float32)
    got = rtb.run(**a, out=_outs(nlay, jm, im), part=part, **common)
    names = ["totuflux", "totdflux", "totuclfl", "totdclfl", "htr"] + (["htrcl"] if lhlw0 else [])
    for n in names:
        x, y = cp.asnumpy(ref[n]), cp.asnumpy(got[n])
        assert np.isfinite(x).all(), n
        diff = int(np.count_nonzero(x.view(np.uint32) != y.view(np.uint32)))
        assert diff == 0, f"{n}: {diff} of {x.size} words differ"


def test_one_thread_columns_are_exercised():
    """The fixture holds columns with a layer at exactly 1e-6, so the carried-scalar path is compared above."""
    r, a, _ = _case()
    cf = a["cldfrc"].get()
    assert int(np.count_nonzero(cf[1:-1] == np.float32(1.0e-6))) > 0


def test_seam_takes_bands_only_with_the_switch(monkeypatch):
    """lw_core picks the band kernel only with the fast kernels on (the default; NAMGPU_FAST_KERNELS=0 is off), no launch hook and lhlwb off."""
    import inspect
    from namgpu.physics.rrtm import lw_core
    src = inspect.getsource(lw_core.seam)
    assert "kernels.fast_kernels() and kernels.LAUNCH_HOOK is None and not lhlwb" in src
