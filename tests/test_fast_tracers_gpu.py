# SPDX-License-Identifier: Apache-2.0
"""The fast kernels of tracer transport against the released ones, word for word, on a 3 km nest's shape. Needs a card.

THE BREAKAGE THIS PREVENTS: a fused kernel that rounds otherwise, drops a species or its rim, or loses a NaN in the sums of the
limiter changes every forecast, and a forecast gone wrong would go on as if nothing had happened."""
from __future__ import annotations

import os
from types import SimpleNamespace as NS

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
IM, JM, LM, NTR = 343, 200, 60, 13


class _St(dict):
    fields = property(lambda self: self)

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None

    def add(self, name, shape, dtype="float32"):
        import cupy as cp
        return self.setdefault(name, None) if self.get(name) is not None else self.__setitem__(name, cp.zeros(shape, dtype)) or self[name]


def _ctx(nan=False):
    """A state with clouds that start and end between cells, so that the limiter works in some places and not in others."""
    import cupy as cp
    rng = cp.random.default_rng(7)
    r = lambda *s: rng.random(s, dtype=cp.float32)      # noqa: E731
    s = r(NTR, LM, JM, IM) * cp.float32(2e-3) * (r(NTR, LM, JM, IM) > 0.6)
    s[0] = 0.002 + 0.01 * r(LM, JM, IM)
    s[2] = 0.2 + r(LM, JM, IM)
    prev = cp.sqrt(cp.maximum(s * (0.9 + 0.2 * r(NTR, LM, JM, IM)), 1e-20)).astype(cp.float32)
    if nan:
        s[7, 20, 100, 100] = cp.nan
        prev[4, 30, 150, 50] = cp.nan
    flux = lambda: (r(LM, JM, IM) - cp.float32(0.5)) * cp.float32(4e5)      # noqa: E731
    dsg2 = np.linspace(0.004, 0.028, LM).astype(np.float32)
    pdsg1 = np.linspace(900.0, 1.0, LM).astype(np.float32)
    dxh = (3000.0 * np.cos(np.linspace(-0.1, 0.1, JM))).astype(np.float32)
    dare = cp.asarray(dxh * np.float32(3000.0))
    st = _St(TRACERS=s.astype(cp.float32), TRACERS_PREV=prev, PD=60000 + 30000 * r(JM, IM), PSGDT=(r(LM + 1, JM, IM) - 0.5) * 40,
             PFX=flux(), PFY=flux(), PFNE=flux(), PFNW=flux(), DSG2=cp.asarray(dsg2), PDSG1=cp.asarray(pdsg1))
    st["PDO"] = st.PD + 50 * (r(JM, IM) - cp.float32(0.5))
    grid = NS(im=IM, jm=JM, lm=LM, pdsg1=pdsg1, dsg2=dsg2, dxh=dxh, dyh=np.float32(3000.0), epsq2=np.full(LM, 0.02, np.float32))
    cfg = NS(raw={"use_allreduce": True}, global_=False, lnsh=2, im=IM, jm=JM, idtadt=2)
    fah = cp.asarray((-0.4 / (dxh * 3000.0)).astype(np.float32) * np.float32(1e-3))
    return NS(st=st, grid=grid, cfg=cfg, stream=None, dt=6.25, ntimestep=4,
              tables={"grid": {"dare": dare, "fah": fah}, "EPSQ2": cp.full(LM, 0.02, cp.float32), "indx": {"INDX_Q2": 3, "NUM_TRACERS_TOTAL": NTR}})


def _advect(ctx, kss, kse, idt):
    import cupy as cp
    from namgpu.dynamics import (dyn_adv2_horiz, dyn_adv2_q2_mid, dyn_adv2_vert, dyn_mono_fix, dyn_mono_global_sum,
                                 dyn_updates)
    out = {}
    dyn_adv2_q2_mid.run(ctx, kss=kss, kse=kse)
    out["floors"] = cp.asnumpy(ctx.st.TRACERS), cp.asnumpy(ctx.st.TRACERS_SQRT), cp.asnumpy(ctx.st.PDOP)
    dyn_adv2_vert.run(ctx, kss=kss, kse=kse, idtadt=idt)
    out["vertical"] = (cp.asnumpy(ctx.st.TRACERS_TEND),)
    dyn_adv2_horiz.run(ctx, kss=kss, kse=kse, idtadt=idt)
    out["horizontal"] = cp.asnumpy(ctx.st.TRACERS_TEND), cp.asnumpy(ctx.st.TRACERS_PREV)
    sums = dyn_mono_fix.run(ctx, kss=kss, kse=kse, idtadt=idt)
    out["limiter"] = cp.asnumpy(ctx.st.TRACERS_TEND), cp.asnumpy(sums)
    dyn_mono_global_sum.run(ctx, kss=kss, kse=kse)
    out["rescale"] = (cp.asnumpy(ctx.st.TRACERS_TEND),)
    dyn_updates.run(ctx, kss=kss, kse=kse)
    out["update"] = cp.asnumpy(ctx.st.TRACERS), cp.asnumpy(ctx.st.TRACERS_TEND)
    return out


@pytest.mark.parametrize("kss,kse,idt,nan", [(1, 1, 1, False), (2, NTR, 2, False), (3, 3, 2, False), (4, NTR, 2, False),
                                             (2, NTR, 2, True)])
def test_the_same_words(monkeypatch, kss, kse, idt, nan):
    launched = []
    real = kernels.get
    monkeypatch.setenv("NAMGPU_ALL32", "0")        # the 64-bit sums; the 32-bit ones against them: test_all32_gpu.py
    monkeypatch.setattr(kernels, "get", lambda u, k: launched.append(k) or real(u, k))
    new = _advect(_ctx(nan), kss, kse, idt)
    fast = set(launched)
    assert {"adv2_h_fused_all", "adv2_q2_mid_q2_pdop_fast", "adv2_vert_fast", "dyn_mono_fix_fast", "mono_global_sum_rescale_fast",
            "dyn_updates_fast"} <= fast
    launched.clear()
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", lambda unit, kernel, fn, kind: fn)      # as namgpu.ad: the released kernels
    old = _advect(_ctx(nan), kss, kse, idt)
    assert not [k for k in launched if "fast" in k or "fused" in k]
    for stage in old:
        for a, b in zip(old[stage], new[stage]):
            same = (a.view(np.uint32 if a.dtype == np.float32 else np.uint64) == b.view(np.uint32 if a.dtype == np.float32 else np.uint64))
            assert (same | (np.isnan(a) & np.isnan(b))).all(), (stage, int((~same).sum()), a[~same][:4], b[~same][:4])
    sums = old["limiter"][1]
    if nan:
        assert np.isnan(sums).any()                        # a forecast that has a NaN says so in its sums
    else:
        assert np.isfinite(sums).all() and np.abs(sums[2 * (kss - 1):2 * kse]).min() > 0
        moved = old["horizontal"][0] != old["vertical"][0]
        assert moved[kss - 1:kse].mean() > 0.5 and not moved[:kss - 1].any()
