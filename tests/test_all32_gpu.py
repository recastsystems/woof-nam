# SPDX-License-Identifier: Apache-2.0
"""The 32-bit forms of NAMGPU_ALL32 (the default) against the 64-bit ones they stand in for. Needs a card.

THE BREAKAGE THIS PREVENTS: a limiter whose sums drift creates or loses water in every step, everywhere at once and too
little a time to see in one forecast hour; a sine that is wrong for some angles turns the sun or the wind."""
from __future__ import annotations

import numpy as np
import pytest

from namgpu import kernels
from test_fast_tracers_gpu import NTR, _advect, _ctx, pytestmark  # noqa: F401  (the same state, the same skip)


@pytest.fixture(autouse=True)
def _default(monkeypatch):                       # conftest.py runs the suite with the released arithmetic
    for k in ("NAMGPU_FAST_KERNELS", "NAMGPU_FAST_MATH", "NAMGPU_KERNEL_GUARDS", "NAMGPU_ALL32"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", None)
    assert kernels.all32()


@pytest.mark.parametrize("kss,kse,idt", [(1, 1, 1), (4, NTR, 2)])
def test_the_limiter_conserves_as_the_64_bit_sums_do(monkeypatch, kss, kse, idt):
    new = _advect(_ctx(), kss, kse, idt)
    monkeypatch.setenv("NAMGPU_ALL32", "0")
    old = _advect(_ctx(), kss, kse, idt)
    s32 = new["limiter"][1].astype(np.float64).sum(axis=-1)[2 * (kss - 1):2 * kse]        # the two floats of each sum
    s64 = old["limiter"][1][2 * (kss - 1):2 * kse]
    assert np.abs(s32 / s64 - 1.0).max() < 1e-12
    a, b = new["rescale"][0][kss - 1:kse], old["rescale"][0][kss - 1:kse]
    assert (np.abs(a - b) <= np.spacing(np.maximum(np.abs(a), np.abs(b)))).all()          # one last digit at most
    assert (a == b).mean() > 0.99


def test_a_nan_reaches_the_sums():
    assert np.isnan(_advect(_ctx(nan=True), 2, NTR, 2)["limiter"][1]).any()


def test_the_sines():
    import cupy as cp
    src = '#include "nmmb_common.cuh"\n#include "trig32.cuh"\nextern "C" __global__ void k(const float* x, float* s, float* c,' \
          ' float* t, const int n)\n{ const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;' \
          ' s[i] = sinf(x[i]); c[i] = cosf(x[i]); t[i] = tanf(x[i]); }'
    x = np.concatenate([np.linspace(-1000.0, 1000.0, 4_000_001), np.linspace(-7.0, 7.0, 4_000_001),
                        np.arange(-300, 301) * (np.pi / 2)]).astype(np.float32)
    d = [cp.asarray(x)] + [cp.empty(x.size, cp.float32) for _ in range(3)]
    f = cp.RawModule(code=src, options=kernels.OPTIONS).get_function("k")
    f(((x.size + 255) // 256, 1, 1), (256, 1, 1), (*d, np.int32(x.size)))
    s, c, t = (cp.asnumpy(a).astype(np.float64) for a in d[1:])
    X = x.astype(np.float64)
    assert np.abs(s - np.sin(X)).max() < 2e-7 and np.abs(c - np.cos(X)).max() < 2e-7
    ok = np.abs(np.cos(X)) > 0.05
    assert np.abs(t / np.tan(X) - 1.0)[ok & (np.abs(np.sin(X)) > 0.05)].max() < 1e-5


def test_the_short_wave_table_is_the_same():
    """rswinit's exponential table to its last digits."""
    import cupy as cp

    def table():
        e, h = cp.empty(10001, cp.float32), cp.empty(1, cp.float32)
        kernels.get("phys_rrtm_sw_rswinit", "rswinit_tables")((10001, 1, 1), (1, 1, 1), (e, h, np.int32(2)))
        return cp.asnumpy(e).astype(np.float64), float(h[0])

    new, hf = table()
    mp = pytest.MonkeyPatch()
    mp.setenv("NAMGPU_ALL32", "0")
    try:
        old, hf0 = table()
    finally:
        mp.undo()
    big = old > 1e-30
    assert hf == hf0 and np.abs(new[big] / old[big] - 1.0).max() < 2.5e-7
