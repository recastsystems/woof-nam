# SPDX-License-Identifier: Apache-2.0
"""bnd-bocoh-blend: the fused four-side blend (the fast kernels, on by default from 0.3.2) against the released strip
kernels (NAMGPU_FAST_KERNELS=0), word for word, through the unit's own wrapper. Needs a card and WOOF_NAM_GPU_TESTS=1.

The fused kernels blend T, Q and CW on all four sides and every level in one launch, PD and PINT in another, then the
corners and the outer PINT, in the released expressions. What it prevents: a fused blend that rounds anything
differently from the released kernels. Before 0.3.2 shipped, the weight wh(k) was left to the compiler in the fused
T/Q/CW kernel and rounded twice there, once (one fused multiply-add) in the strip kernel: T, Q and CW were 1-2 ULP
apart in about 600 boundary cells per level, and the 3 km nest drifted from the released words. The shapes are the
3 km nest (328 x 330), the 700 km nest (201 x 234) and the 12 km parent (954 x 835), 60 levels, lnsh 7; the fields
are random around real magnitudes, with T, Q and CW also near the blend's values (strip values close to the
interior), where a 1-ULP weight shows. Each case also checks that the path it judges was taken.
"""
from __future__ import annotations

import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("WOOF_NAM_GPU_TESTS") != "1", reason="set WOOF_NAM_GPU_TESTS=1")

SHAPES = [(328, 330, 60, 7), (201, 234, 60, 7), (954, 835, 60, 7)]


def _case(im, jm, lm, lnsh, seed):
    rng = np.random.default_rng(seed)
    t = (250.0 + 40.0 * rng.random((lm, jm, im))).astype(np.float32)
    q = (0.02 * rng.random((lm, jm, im))).astype(np.float32)
    cw = (1e-4 * rng.random((lm, jm, im))).astype(np.float32)
    pd = (90000.0 + 1000.0 * rng.standard_normal((jm, im))).astype(np.float32)
    pint = (5000.0 + 95000.0 * rng.random((lm + 1, jm, im))).astype(np.float32)
    bc = {}
    for s in "SNWE":
        s2, s3 = ((lnsh, im), (lm, lnsh, im)) if s in "SN" else ((jm, lnsh), (lm, jm, lnsh))
        near = rng.random(s3).astype(np.float32)
        bc[f"{s}_PD"] = np.stack([(90000.0 + 1000.0 * rng.standard_normal(s2)).astype(np.float32)] * 2)
        bc[f"{s}_T"] = np.stack([(250.0 + 40.0 * near).astype(np.float32)] * 2)
        bc[f"{s}_Q"] = np.stack([(0.02 * rng.random(s3)).astype(np.float32)] * 2)
        bc[f"{s}_CW"] = np.stack([(1e-4 * rng.random(s3)).astype(np.float32)] * 2)
    dsg2 = (rng.random(lm) / lm).astype(np.float32)
    pdsg1 = (100.0 * rng.random(lm)).astype(np.float32)
    return dict(T=t, Q=q, CW=cw, PD=pd, PINT=pint, DSG2=dsg2), bc, pdsg1


def _run(monkeypatch, fast, im, jm, lm, lnsh, seed, seen):
    import cupy as cp
    from namgpu import kernels
    from namgpu.boundary import bnd_bocoh_blend
    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "1" if fast else "0")
    monkeypatch.delenv("NAMGPU_FAST_MATH", raising=False)
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", None)
    st, bc, pdsg1 = _case(im, jm, lm, lnsh, seed)
    ctx = NS(st={k: cp.asarray(v) for k, v in st.items()}, bc={k: cp.asarray(v) for k, v in bc.items()},
             grid=NS(im=im, jm=jm, lm=lm, pdsg1=pdsg1, pt=np.float32(5000.0)), cfg=NS(lnsh=lnsh), tables={},
             stream=cp.cuda.Stream(non_blocking=False), slab=None)
    real = kernels.get

    def get(unit, kernel):
        seen.append(kernel)
        return real(unit, kernel)
    monkeypatch.setattr(kernels, "get", get)
    bnd_bocoh_blend.run(ctx)
    monkeypatch.setattr(kernels, "get", real)
    ctx.stream.synchronize()
    return {k: cp.asnumpy(ctx.st[k]) for k in ("PD", "T", "Q", "CW", "PINT")}


@pytest.mark.parametrize("im,jm,lm,lnsh", SHAPES)
def test_fused_blend_writes_the_released_words(monkeypatch, im, jm, lm, lnsh):
    seen_ref, seen_fast = [], []
    ref = _run(monkeypatch, False, im, jm, lm, lnsh, 20261206, seen_ref)
    got = _run(monkeypatch, True, im, jm, lm, lnsh, 20261206, seen_fast)
    assert "bnd_bocoh_blend_strip" in seen_ref and "bnd_bocoh_blend_3d_all" not in seen_ref, seen_ref
    assert "bnd_bocoh_blend_3d_all" in seen_fast and "bnd_bocoh_blend_strip" not in seen_fast, seen_fast
    for k in ref:
        a, b = ref[k].view(np.uint32), got[k].view(np.uint32)
        bad = np.argwhere(a != b)
        assert len(bad) == 0, f"{im}x{jm}: {k}: {len(bad)} words differ, first at {tuple(bad[0])}"
