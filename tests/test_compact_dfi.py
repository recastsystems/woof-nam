"""Compact digital filter storage and the zero-hour reflectivity band edges."""
from types import SimpleNamespace

import numpy as np
import pytest

from namgpu import kernels, mapped, state
from namgpu.steps import drv_dfi_dyn_init as dyn
from namgpu.steps import drv_dfi_phy_init as init
from namgpu.steps import drv_dfi_phy_restore as restore
from namgpu.steps import drv_dfi_phy_save as save
from namgpu.steps import drv_dfi_refl_restore as refl
from namgpu.steps import drv_dfi_tdfi_driver as driver


def test_mapped_sums_are_reused_and_never_spilled_twice(monkeypatch):
    monkeypatch.setattr(state, "compact_on", lambda: True)
    arrays = []

    def allocate(shape):
        a = SimpleNamespace(device=0, shape=shape, nbytes=4 * np.prod(shape))
        arrays.append(a)
        return a

    monkeypatch.setattr(mapped, "empty", allocate)
    monkeypatch.setattr(mapped, "is_mapped", lambda x: any(x is a for a in arrays))
    sums = {"sum2d": dyn._buf({}, "sum2d", (1, 5, 6), np),
            "sum3d": dyn._buf({}, "sum3d", (7, 61, 5, 6), np)}
    ctx = SimpleNamespace(filt=sums, tables={"DFI": {"sum_2d": sums["sum2d"], "sum_3d": sums["sum3d"]}})
    assert driver.spill_sums(ctx) == driver.unspill_sums(ctx) == 0
    for name, a in sums.items():
        assert dyn._buf(sums, name, a.shape, np) is a
    assert len(arrays) == 2
    assert "dfi_spilled" not in ctx.tables


@pytest.mark.parametrize("restart", [True, False])
def test_physics_snapshot_uses_actual_levels_and_restores_bits(monkeypatch, restart):
    monkeypatch.setattr(state, "compact_on", lambda: True)
    monkeypatch.setattr(mapped, "empty", lambda shape: np.empty(shape, np.float32))

    def copy(grid, block, args):
        im, jm, nl, src, dst = args
        assert grid == kernels.grid_2d(im, jm, nl)
        assert src.size == dst.size == im * jm * nl
        dst[...] = src

    monkeypatch.setattr(kernels, "get", lambda unit, name: copy)
    grid = SimpleNamespace(im=8, jm=7, lm=60)
    specs = state.all_specs()
    rng = np.random.default_rng(9)
    fields = {}
    for name in restore.restore_names(restart):
        shape = state.shape_of(specs[name], grid.im, grid.jm, grid.lm, 1)
        fields[name] = rng.integers(2**32, size=shape, dtype=np.uint32).view(np.float32)
    before = {k: a.tobytes() for k, a in fields.items()}
    fields["ACPREC_TOT"] = np.ones((7, 8), np.float32)
    ctx = SimpleNamespace(grid=grid, cfg=SimpleNamespace(restart=restart), tables={},
                          st=SimpleNamespace(fields=fields), stream=None)
    init.run(ctx)
    with pytest.raises(RuntimeError, match="snapshot missing"):
        restore.run(ctx)
    save.run(ctx)
    snapshot = ctx.tables["dfi_phy_init"]["snapshot"]
    assert sum(a.nbytes for a in snapshot.values()) == sum(map(len, before.values()))
    assert all(k not in fields for k in driver.PHY_SAVE_NAMES)
    for k in before:
        fields[k] = np.zeros_like(fields[k])
    restore.run(ctx)
    assert all(fields[k].tobytes() == b for k, b in before.items())
    assert not fields["ACPREC_TOT"].any()


def test_only_reflectivity_leaves_each_band(monkeypatch):
    from namgpu.physics import band

    t = np.arange(3 * 33 * 6, dtype=np.float32).reshape(3, 33, 6)
    class Fields(dict):
        @property
        def fields(self):
            return self

    st = Fields(T=t.copy(), REFL_10CM=np.full(t.shape, -20, np.float32))
    ctx = SimpleNamespace(grid=SimpleNamespace(jm=33), st=st, tables={"fer": {}})

    class Bands:
        def __init__(self, parent, width, scratch, windows):
            self.st = self.tables = self

        def begin(self, start, stop):
            self.fields = {k: a[:, start:stop].copy() for k, a in st.items()}

        def __getitem__(self, key):
            return self.fields[key]

        def release(self):
            pass

    def body(bc):
        bc.st["REFL_10CM"][:, 1:-1, 1:-1] = bc.st["T"][:, 1:-1, 1:-1]
        bc.st["T"].fill(-1)

    monkeypatch.setattr(band, "BandCtx", Bands)
    expected = st["REFL_10CM"].copy()
    expected[:, 1:-1, 1:-1] = t[:, 1:-1, 1:-1]
    refl._banded_refl(ctx, SimpleNamespace(_SCRATCH3=(), _run=body))
    np.testing.assert_array_equal(st["T"], t)
    np.testing.assert_array_equal(st["REFL_10CM"], expected)
