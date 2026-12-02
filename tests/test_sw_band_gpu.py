"""Per-band short-wave spcvrtc (NAMGPU_FAST_KERNELS=1) against the released per-g-point launches, word for word.

Mixed clear, cloudy, day and night columns at 61 levels. Skipped without a CUDA card.
Run: WOOF_NAM_GPU_TESTS=1 python -m pytest tests/test_sw_band_gpu.py
"""
from __future__ import annotations

import os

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


def _case(columns, layers=61, seed=132):
    import cupy as cp
    from namgpu.physics.rrtm import phys_rrtm_sw_spcvrtc as m

    rng = cp.random.RandomState(seed)
    jm, im = 1, columns

    def rand(shape, lo, hi):
        return rng.uniform(lo, hi, size=shape, dtype=cp.float32)

    cosz = rand((jm, im), .12, .95)
    cosz[:, ::9] = 0
    cf1 = rand((jm, im), .05, .82)
    cf1[:, 1::4] = 0
    inp = dict(cosz=cosz, cf1=cf1, cf0=1 - cf1, sntz=1 / cp.maximum(cosz, cp.float32(.05)),
               ssolar=rand((jm, im), 900., 1400.), albbm=rand((2, jm, im), .03, .4),
               albdf=rand((2, jm, im), .03, .4), cldfrc=rand((layers, jm, im), .1, .7))
    tg = rand((m.NGPTSW, layers, jm, im), .003, .15)
    tr = rand((m.NGPTSW, layers, jm, im), .0005, .012)
    ae, cw = rand((14, layers, jm, im), .005, .12), rand((14, layers, jm, im), .01, .8)
    opt = dict(tauae=ae, ssaae=ae * .7, asyae=ae * .7 * .3, taucw=cw, ssacw=cw * .8, asycw=cw * .8 * .3)
    exp_tbl = cp.asarray(m.build_exp_tbl())
    sz = rand((m.NGPTSW, jm, im), .001, .05)
    return m, inp, tg, tr, opt, exp_tbl, sz


def _both(m, inp, tg, tr, opt, exp_tbl, sz, tg_band=None):
    import cupy as cp

    def band(ib):
        return {k: v[ib - 1] for k, v in opt.items()}

    nlay, jm, im = inp["cldfrc"].shape
    per_point, per_band = m.alloc_outputs(nlay, jm, im), m.alloc_outputs(nlay, jm, im)
    m.spcvrtc(inp, per_point, lambda jg: (tg[jg - 1], tr[jg - 1]), band, exp_tbl, sz)
    tgb = tg if tg_band is None else tg_band
    m.spcvrtc(inp, per_band, lambda jg: (tgb[jg - 1], tr[jg - 1]), band, exp_tbl, sz, packed_depths=(tgb, tr))
    cp.cuda.get_current_stream().synchronize()
    differ = {k: int(cp.count_nonzero(per_point[k].view(cp.uint32) != per_band[k].view(cp.uint32))) for k in per_point}
    nonfinite = sum(int(cp.count_nonzero(~cp.isfinite(per_band[k]))) for k in per_band)
    return differ, nonfinite


@pytest.mark.parametrize("columns", [286, 8192])
def test_per_band_equals_per_gpoint(columns):
    differ, nonfinite = _both(*_case(columns))
    assert len(differ) == 17
    assert nonfinite == 0
    assert all(n == 0 for n in differ.values()), differ


def test_comparison_can_fail():
    """One optical depth changed in the band arm only must show in the fluxes (the comparison above can fail)."""
    m, inp, tg, tr, opt, exp_tbl, sz = _case(286)
    tg2 = tg.copy()
    tg2[40, 30, 0, 5] *= 2
    differ, _ = _both(m, inp, tg, tr, opt, exp_tbl, sz, tg_band=tg2)
    assert sum(differ.values()) > 0
