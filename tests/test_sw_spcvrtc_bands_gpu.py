"""Short-wave spcvrtc with the 14 bands in one launch (NAMGPU_FAST_KERNELS=1) against the released per-g-point
launches, word for word, on all 17 outputs.

Mixed clear, cloudy, day and night columns at 61 layers, every surface split (idxsfc 0, 1, 2). Skipped without a
CUDA card. Run: WOOF_NAM_GPU_TESTS=1 python -m pytest tests/test_sw_spcvrtc_bands_gpu.py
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


def _both(m, inp, tg, tr, opt, exp_tbl, sz, tg_bands=None):
    import cupy as cp
    from namgpu.physics.rrtm import sw_spcvrtc_bands as swb

    def band(ib):
        return {k: v[ib - 1] for k, v in opt.items()}

    nlay, jm, im = inp["cldfrc"].shape
    ref, got = m.alloc_outputs(nlay, jm, im), m.alloc_outputs(nlay, jm, im)
    m.spcvrtc(inp, ref, lambda jg: (tg[jg - 1], tr[jg - 1]), band, exp_tbl, sz)
    for v in got.values():
        v.fill(cp.nan)                           # every output must be written (the caller's arrays come zeroed)
    for n in ("fxupc", "fxdnc", "fxup0", "fxdn0", "sfbmc", "sfdfc", "sfbm0", "sfdf0"):
        got[n].fill(0)
    gs = cp.full((swb.scratch_floats(jm, im) + 3,), cp.nan, dtype=cp.float32)
    swb.run(inp, got, tg if tg_bands is None else tg_bands, tr, opt, exp_tbl, sz, gs=gs)
    cp.cuda.get_current_stream().synchronize()
    differ = {k: int(cp.count_nonzero(ref[k].view(cp.uint32) != got[k].view(cp.uint32))) for k in ref}
    nonfinite = sum(int(cp.count_nonzero(~cp.isfinite(got[k]))) for k in got)
    return differ, nonfinite


@pytest.mark.parametrize("columns", [286, 8192])
def test_bands_equal_per_gpoint(columns):
    differ, nonfinite = _both(*_case(columns))
    assert len(differ) == 17
    assert nonfinite == 0
    assert all(n == 0 for n in differ.values()), differ


def test_comparison_can_fail():
    """One optical depth changed in the band arm only must show in the fluxes (the comparison above can fail)."""
    m, inp, tg, tr, opt, exp_tbl, sz = _case(286)
    tg2 = tg.copy()
    tg2[40, 30, 0, 5] *= 2
    differ, _ = _both(m, inp, tg, tr, opt, exp_tbl, sz, tg_bands=tg2)
    assert sum(differ.values()) > 0
