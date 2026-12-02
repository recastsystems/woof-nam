"""NAMGPU_FAST_KERNELS=1 (experimental, off by default): long-wave bands 3 and 5 write straight into their
g-point planes of the canonical pair. All 16 real band units on a seeded synthetic state, off against on: the same
bits in taug and fracs, and bands 3 and 5 write into the pair's own planes only when the switch is on."""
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


def _bands(monkeypatch, on: bool):
    from types import SimpleNamespace

    import cupy as cp

    from namgpu.physics.rrtm import lw_core
    from namgpu.physics.rrtm import phys_rrtm_lw_setcoef as setcoef
    from namgpu.physics.rrtm import phys_rrtm_lw_taugb03 as b03, phys_rrtm_lw_taugb05 as b05

    jm, im, nlay = 5, 31, 61
    shape = (nlay, jm, im)
    rng = np.random.default_rng(7143)

    def uniform(s, lo, hi):
        return cp.asarray(rng.uniform(lo, hi, s).astype(np.float32))

    pavel = cp.asarray(np.geomspace(1000.0, 2.0, nlay, dtype=np.float32))[:, None, None]
    sin = {"pavel": pavel * uniform(shape, 0.99, 1.01), "tavel": uniform(shape, 210, 300),
           "tz": uniform((nlay + 1, jm, im), 210, 300), "stemp": uniform((jm, im), 275, 295),
           "h2ovmr": uniform(shape, 1e-6, 1e-2), "coldry": uniform(shape, 1e22, 5e22)}
    vmr = cp.asarray([0.01, 0.000395, 1e-6, 325e-9, 1.75e-6, 0.2095, 1e-7], dtype=cp.float32)
    sin["colamt7"] = sin["coldry"][None] * vmr.reshape(7, 1, 1, 1) * uniform((7, *shape), 0.8, 1.2)
    sin["colamt"] = sin["colamt7"][:6]
    sin["colbrd"] = cp.asarray(sin["coldry"] * cp.float32(0.77))
    wx = uniform((4, *shape), 1e8, 1e12)
    table = setcoef.load_tables()
    sc = setcoef.setcoef(sin, table, setcoef.alloc_outputs(nlay, jm, im))
    ctx = SimpleNamespace(grid=SimpleNamespace(im=im, jm=jm, lm=nlay - 1), stream=cp.cuda.Stream.null,
                          tables={setcoef.TAB_KEY: table}, cfg=SimpleNamespace())
    pair = tuple(cp.full((lw_core.NGPTLW, *shape), cp.nan, dtype=cp.float32) for _ in range(2))
    into_pair = {}

    def watch(module, band, names):
        original = module.run

        def wrapper(*args, **kwargs):
            out = original(*args, **kwargs)
            writes = [out[n] for n in names] if names else out
            into_pair[band] = all(a.data.ptr == p[lw_core.NS[band - 1]].data.ptr for a, p in zip(writes, pair))
            return out
        return wrapper

    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "1" if on else "0")
    monkeypatch.setattr(b03, "run", watch(b03, 3, b03.OUTPUTS))
    monkeypatch.setattr(b05, "run", watch(b05, 5, ()))
    lw_core._bands(ctx, sin, sc, wx, *pair, nlay, jm, im)
    cp.cuda.Stream.null.synchronize()
    return tuple(cp.asnumpy(a) for a in pair), into_pair


def test_direct_planes_same_bits_as_the_copies(monkeypatch):
    (tg0, fr0), off = _bands(monkeypatch, False)
    (tg1, fr1), on = _bands(monkeypatch, True)
    assert off == {3: False, 5: False}
    assert on == {3: True, 5: True}
    for before, after in ((tg0, tg1), (fr0, fr1)):
        assert np.isfinite(before).all() and np.isfinite(after).all()
        assert np.array_equal(before.view(np.uint32), after.view(np.uint32))
