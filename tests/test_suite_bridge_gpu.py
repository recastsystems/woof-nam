# SPDX-License-Identifier: Apache-2.0
"""The arithmetic between the halves of a suite call: the kernels of suite_column_bridge.cu against the array statements they
stand for, word for word, signs of zero and NaN included. Needs a card.

THE BREAKAGE THIS PREVENTS: every run with an ArWen suite goes through these sums; one that rounds otherwise, or turns a NaN
into a zero, changes the released forecasts or hides that one has gone wrong."""
from __future__ import annotations

import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

from namgpu import kernels
from namgpu.physics import suite_column


def _card() -> bool:
    if os.environ.get("WOOF_NAM_GPU_TESTS") != "1":
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _card(), reason="needs a CUDA card and WOOF_NAM_GPU_TESTS=1")
NZ, N = 60, 343 * 400
ODD = np.array([0.0, -0.0, np.nan, np.inf, -np.inf, 1e-40, -1e-40, 1e-12, 9.9e-13, 3e38], np.float32)


def _field(rng, scale, base=0.0):
    x = (base + scale * (rng.random((NZ, N), np.float32) - np.float32(0.4))).astype(np.float32)
    x[rng.random(x.shape) < 0.3] = 0.0
    at = rng.integers(0, x.size, 4000)
    x.reshape(-1)[at] = rng.choice(ODD, at.size)
    return x


def _both(monkeypatch, run):
    import cupy as cp
    calls = []
    real = kernels.get
    monkeypatch.setattr(kernels, "get", lambda u, k: calls.append(k) or real(u, k))
    new = [cp.asnumpy(x) for x in run()]
    assert calls and all(k.startswith("suite_") for k in calls)
    n = len(calls)
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", lambda *a: a[2])
    old = [cp.asnumpy(x) for x in run()]
    assert len(calls) == n                                  # the array statements
    for i, (a, b) in enumerate(zip(old, new)):
        same = a.view(np.uint32) == b.view(np.uint32)
        assert (same | (np.isnan(a) & np.isnan(b))).all(), (i, int((~same).sum()), a[~same][:5], b[~same][:5])


def test_the_rates_of_phase_one(monkeypatch):
    import cupy as cp
    names = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "ng", "volg")
    me = NS(cp=cp)
    dt = float(np.float32(6.25) * np.float32(2))

    def run():
        rng = np.random.default_rng(3)
        f = lambda s, b=0.0: cp.asarray(_field(rng, s, b))      # noqa: E731
        th, u, v = f(9, 300), f(30), f(30)
        sp = {n: f(1e6 if n[0] == "n" else 1e-3) for n in names}
        t1 = NS(dtheta=f(1e-2), du=f(1e-2), dv=f(1e-2), **{f"d{q}": f(1e-6) for q in names[:6]}, scalar_rates={"ni": f(1e3), "nr": f(1e3)})
        suite_column.SuiteColumn._forced(me, th, u, v, sp, t1, dt)
        return [th, u, v, *sp.values()]
    _both(monkeypatch, run)


def test_the_condensate_of_the_dynamics(monkeypatch):
    import cupy as cp

    def run():
        rng = np.random.default_rng(4)
        spc = {q: cp.asarray(_field(rng, 1e-3)) for q in ("qc", "qr", "qi", "qs", "qg")}
        st = {k: cp.full((NZ, 400, 343), 7.0, cp.float32) for k in ("CW", "F_ICE", "F_RAIN")}
        me = NS(cp=cp, nz=NZ, N=N, ctx=NS(st=st), im=343, jm=400)
        me._flat3 = lambda x: suite_column.SuiteColumn._flat3(me, x)
        suite_column.SuiteColumn._condensate(me, spc)
        return list(st.values())
    _both(monkeypatch, run)


def test_tiled_gather_scatter_across_a_split_row():
    import cupy as cp
    from namgpu.physics.arwen_adapter import ArwenColumn, BITS, SPECIES

    # Prime dimensions. Every tile boundary splits a row. The last tile has
    # repeated columns which must never be written to the state.
    im, jm, nz, width = 31, 23, 60, 139
    shape = (nz, jm, im)
    n = im * jm
    levels = np.linspace(0, 1, nz + 1, dtype=np.float32)
    g = NS(im=im, jm=jm, lm=nz, sg2=levels, psg1=np.full(nz + 1, 1000, np.float32),
           sgml2=(levels[1:] + levels[:-1]) * np.float32(0.5), psgml1=np.full(nz, 1000, np.float32))
    indx = {f"INDX_{k.upper()}": i + 2 for i, k in enumerate(SPECIES)}
    indx["INDX_Q2"] = indx.pop("INDX_QKE")

    class State(dict):
        @property
        def fields(self):
            return self

    def setup(columns):
        x = cp.arange(nz * n, dtype=cp.float32).reshape(shape)
        st = State(T=270 + x * np.float32(1e-4), FIS=x[0], PD=np.float32(95000) + x[0],
                   U=x * np.float32(0.001), V=-x * np.float32(0.0002), W=x * np.float32(1e-6),
                   TRACERS=cp.stack([(x + i) * np.float32(1e-7) for i in range(1 + len(SPECIES))]))
        st["Q"] = st["TRACERS"][0]
        for name in ("CW", "F_ICE", "F_RAIN"):
            st[name] = cp.zeros_like(st["T"])
        ctx = NS(st=st, cfg=NS(microphysics="thompson"), grid=g, tables={"indx": indx})
        adapter = ArwenColumn(ctx, read=BITS, write=("u", "v", "th", "qv", *SPECIES), columns=columns)
        return st, adapter

    def advance(col):
        col.u[...] += col.v * np.float32(0.2)
        col.v[...] -= col.u * np.float32(0.1)
        for name in ("th", "qv", *SPECIES):
            col.a[name] *= np.float32(1.03)
        col.scatter()

    expected, whole = setup(None)
    actual, part = setup(width)
    assert part.nbytes() < whole.nbytes()
    whole.gather()
    for a in range(0, n, width):
        part.gather(a)
        for name, src in whole.a.items():
            want = suite_column.fill(src.reshape(src.shape[0], n), a, min(n, a + width), width)
            cp.testing.assert_array_equal(part.a[name][:, 0].view(cp.uint32), want.view(cp.uint32))
        advance(part)
    advance(whole)
    for name in actual:
        cp.testing.assert_array_equal(actual[name].view(cp.uint32), expected[name].view(cp.uint32))


def test_tiled_condensate_including_padding(monkeypatch):
    import cupy as cp

    def run():
        nz, nc, width = 60, 31 * 23, 139
        st = {k: cp.full((nz, 23, 31), -1, cp.float32) for k in ("CW", "F_ICE", "F_RAIN")}
        me = suite_column.SuiteColumn.__new__(suite_column.SuiteColumn)
        me.cp, me.nz, me.N, me.ctx = cp, nz, nc, NS(st=st)
        x = cp.arange(nz * nc, dtype=cp.float32).reshape(nz, nc)
        sp = {k: (x + i) * np.float32(1e-7) for i, k in enumerate(("qc", "qr", "qi", "qs", "qg"))}
        me._condensate(sp)
        reference = [x.copy() for x in st.values()]
        for x in st.values():
            x.fill(-2)
        for a in range(0, nc, width):
            me._condensate({k: suite_column.fill(x, a, min(nc, a + width), width) for k, x in sp.items()}, first=a)
        for expected, actual in zip(reference, st.values()):
            cp.testing.assert_array_equal(expected.view(cp.uint32), actual.view(cp.uint32))
        return list(st.values())

    _both(monkeypatch, run)


def test_host_held_state_survives_tile_reuse():
    import cupy as cp
    from namgpu.physics.suite_storage import TileStore

    blocks = {}
    pairs = []
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        for label in (1, 2, 3):
            store = TileStore(cp, 139, 60)
            shape = (60, 139)
            with store.build(blocks):
                cp.empty(shape, cp.float32)  # constructor temporary
                field = cp.full(shape, label, cp.float32)
                scratch = cp.empty(shape, cp.float32)
                rate = cp.full(shape, 10 * label, cp.float32)
            seam = NS(_state=NS(w=scratch, alt=scratch, php=scratch), _in={}, _species_buffers={},
                      _out={}, _gf_rthdynten=scratch, _gf_rqvdynten=scratch,
                      _driver=NS(pbl_tendencies=NS(rtheta=rate)),
                      _restart_manifest=lambda x=field, y=rate: dict(field=x, rate=y))
            store.bind(seam)
            assert scratch.data.ptr not in store.images and len(store.images) == 2
            pairs.append((store, seam, field, label))
        assert len(blocks) == 4
        for _ in range(2):
            for store, seam, field, label in pairs:
                with store.active(seam):
                    field += np.float32(4)
                    seam._driver.pbl_tendencies = NS(rtheta=seam._driver.pbl_tendencies.rtheta + np.float32(5))
        for store, seam, field, label in pairs:
            cp.testing.assert_array_equal(store.view(field[:, 1:]), cp.full_like(field[:, 1:], label + 8))
            rate = seam._driver.pbl_tendencies.rtheta
            cp.testing.assert_array_equal(store.view(rate), cp.full_like(rate, 10 * label + 10))


def test_tile_transfers_skip_replaced_fields_and_cold_outputs():
    import cupy as cp
    from namgpu.physics.suite_storage import TileStore

    store = TileStore(cp, 139, 60)
    shape = (60, 139)
    with store.build({}):
        out = cp.empty(shape, cp.float32)
        initial = cp.zeros_like(out)
        keep = cp.ones_like(out)
    seam = NS(_state=NS(w=out, alt=out, php=out), _in={}, _species_buffers={},
              _out=dict(dtheta=out), _gf_rthdynten=out, _gf_rqvdynten=out,
              _driver=NS(), _restart_manifest=lambda: dict(dtheta=out, field=keep))
    store.bind(seam, keep_outputs=False)
    assert len(store.load) == len(store.save) == 2
    assert out.data.ptr not in store.images
    with store.active(seam):
        del initial
        keep += np.float32(3)
    assert len(store.load) == len(store.save) == 1
    cp.testing.assert_array_equal(store.view(keep), cp.full_like(keep, 4))
    with pytest.raises(ValueError, match="phase-one outputs"):
        store.view(out)
