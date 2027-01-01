# SPDX-License-Identifier: Apache-2.0
"""Run the actual tracer plan with whole arrays and two-species views."""
from __future__ import annotations

import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

from namgpu import compact, devmem, driver, kernels, state
from namgpu.steps.drv_tracer_index import host_index

pytestmark = pytest.mark.skipif(os.environ.get("WOOF_NAM_GPU_TESTS") != "1", reason="needs a CUDA card")


def _make_driver(advected):
    """Use both real tracer layouts and a strip width that leaves partial warps."""
    import cupy as cp

    im, jm, lm = 67, 39, 60
    micro = "fer_hires" if advected == 3 else "tempo"
    tab = host_index(micro, 0)
    nt = tab["NUM_TRACERS_TOTAL"]
    cfg = NS(im=im, jm=jm, global_=False, lnsh=5, idtadt=2, microphysics=micro,
             raw={"spec_adv": advected == 15, "use_allreduce": True})
    dx = np.linspace(11500, 12000, jm, dtype=np.float32)
    dy = np.float32(12000)
    pds = np.linspace(900, 1, lm, dtype=np.float32)
    dsg2 = np.linspace(0.004, 0.028, lm, dtype=np.float32)
    grid = NS(im=im, jm=jm, lm=lm, pdsg1=pds, dsg1=pds / np.float32(30000),
              dsg2=dsg2, dxh=dx, dyh=dy)
    st = state.State(grid, xp=cp, ntracers=nt, forecast=cfg)
    rng = cp.random.default_rng(712)

    def rand(*shape):
        return rng.random(shape, dtype=cp.float32)

    shape = (lm, jm, im)
    tr = st.TRACERS
    tr[...] = rand(*tr.shape) * cp.float32(0.002) * (rand(*tr.shape) > 0.6)
    tr[0] = 0.002 + 0.01 * rand(*shape)
    tr[2] = 0.2 + rand(*shape)
    prev = cp.sqrt(cp.maximum(tr * (0.9 + 0.2 * rand(*tr.shape)), cp.float32(1e-20)))
    st.TRACERS_PREV[...] = prev[:len(st.TRACERS_PREV)]
    st.fields.update(PD=60000 + 30000 * rand(jm, im), PSGDT=(rand(lm + 1, jm, im) - 0.5) * 4,
                     DSG2=cp.asarray(dsg2), EPSQ2=cp.full(lm, 0.02, cp.float32))
    st.fields["PDO"] = st.PD + (rand(jm, im) - 0.5) * 50
    for name in ("PFX", "PFY", "PFNE", "PFNW", "UP", "VP"):
        scale = cp.float32(20 if name in ("UP", "VP") else 4e5)
        st.fields[name] = (rand(*shape) - cp.float32(0.5)) * scale
    ctx = driver.Ctx(cfg, grid, st, stream=cp.cuda.get_current_stream(), ntimestep=4, first_step=False, dt=25)
    ctx.tables.update(indx=tab, EPSQ2=st.EPSQ2,
                      grid={"fah": cp.asarray(np.float32(-4e-4) / (dx * dy)), "dare": cp.asarray(dx * dy)})
    return driver.Driver(ctx)


def _run(monkeypatch, advected, small):
    import cupy as cp

    monkeypatch.setenv("NAMGPU_COMPACT", "1" if small else "0")
    drv = _make_driver(advected)
    ctx = drv.ctx
    st = ctx.st
    tracers, prev, index = st.TRACERS, st.TRACERS_PREV, ctx.tables["indx"]
    assert len(prev) == (advected if small else len(tracers))
    assert drv._resolve("KSE_TRACERS") == advected
    # Use the real plan, including regional strips, Q2 back-interpolation,
    # the Q-only cadence and both species sums. Exclude unrelated dynamics.
    entries = [e for e in driver.DYNAMICS if e[1] in ("q_tracer", "tracers") and e[0].startswith("dyn-")]
    drv._last_use = {}   # the shortened plan has different positions
    halo = NS(HALO_ALL=False, UNIT_HASH=False)
    result = {}
    before = tracers.copy()
    for n, dt in ((4, -8), (6, 25)):
        ctx.ntimestep, ctx.dt = n, dt
        reductions = {"MONO_XSUMS": [], "SFAC": []}
        widths = []

        def observe(uid, module, c, kw):
            out = module.run(c, **kw)
            if uid == "dyn-mono-global-sum":
                widths.append(len(c.st.TRACERS_TEND))
                assert len(c.st.TRACERS_SQRT) == widths[-1]
                pair = slice(2 * (kw["kss"] - 1), 2 * kw["kse"])
                for name, parts in reductions.items():
                    parts.append(c.tables[name][pair].copy())
            return out

        monkeypatch.setattr(driver, "UNIT_RUNNER", observe)
        drv._run_entries_eager(entries, None, True, False, halo, "dyn")
        assert st.TRACERS is tracers and st.TRACERS_PREV is prev and ctx.tables["indx"] is index
        if small:
            assert widths == [1] + [2] * ((advected - 1) // 2)
            assert not {"TRACERS_SQRT", "TRACERS_TEND"}.intersection(st.fields)
        else:
            assert widths == [len(tracers)] * 2
        for name, parts in reductions.items():
            result[n, name] = cp.asnumpy(cp.concatenate(parts))
        result[n, "state"] = cp.asnumpy(tracers)
        result[n, "history"] = cp.asnumpy(prev[:advected])
    changed = cp.asnumpy(cp.any(tracers != before, axis=(1, 2, 3)))
    np.testing.assert_array_equal(changed, np.arange(len(tracers)) < advected)
    return result


@pytest.mark.parametrize("advected", [3, 15])
@pytest.mark.parametrize("fast", ["1", "0"])
def test_batched_tracers_are_bitwise_identical(monkeypatch, advected, fast):
    # Keep this test from replacing the process allocator for the other card tests.
    monkeypatch.setattr(devmem, "setup", lambda: {})
    for key in (kernels.FAST_KERNELS_ENV, kernels.FAST_MATH_ENV, kernels.ALL32_ENV):
        monkeypatch.setenv(key, fast)
    monkeypatch.setenv("NAMGPU_SCRATCH_EMPTY", "1")
    reference = _run(monkeypatch, advected, False)
    actual = _run(monkeypatch, advected, True)
    for key, expected in reference.items():
        assert np.isfinite(expected).all(), key
        assert actual[key].dtype == expected.dtype
        np.testing.assert_array_equal(actual[key].view(np.uint32), expected.view(np.uint32), err_msg=str(key))


def test_failed_tracer_launch_restores_full_state(monkeypatch):
    monkeypatch.setattr(devmem, "setup", lambda: {})
    monkeypatch.setenv("NAMGPU_COMPACT", "1")
    drv = _make_driver(15)
    ctx = drv.ctx
    tracers, prev = ctx.st.TRACERS, ctx.st.TRACERS_PREV
    ctx.tables.pop("indx")  # exercise the host index fallback

    def fail(uid, c, kw):
        assert len(c.st.TRACERS) == 2
        raise RuntimeError("launch failed")

    monkeypatch.setattr(drv, "_run_unit", fail)
    entries = [e for e in driver.DYNAMICS if e[0] == "dyn-adv2-q2-mid" and e[1] == "tracers"]
    with pytest.raises(RuntimeError, match="launch failed"):
        compact.tracer_batches(drv, entries, dict(kss=2, kse=15))
    assert ctx.st.TRACERS is tracers and ctx.st.TRACERS_PREV is prev
    assert "indx" not in ctx.tables
