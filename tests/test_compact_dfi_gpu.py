"""Exercise the CUDA filter kernels with ordinary and host-mapped storage."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from namgpu import mapped, state
from namgpu.steps import drv_dfi_dyn_average as average
from namgpu.steps import drv_dfi_dyn_init as init
from namgpu.steps import drv_dfi_dyn_sum as accumulate
from namgpu.steps import drv_dfi_phy_restore as restore
from namgpu.steps import drv_dfi_tdfi_driver as driver

pytestmark = pytest.mark.skipif(os.environ.get("WOOF_NAM_GPU_TESTS") != "1", reason="needs a CUDA card")


def test_mapped_owner_lives_through_a_view():
    import cupy as cp

    view = mapped.zeros((4, 7), dtype="int32")[1:]
    assert mapped.is_mapped(view)
    assert not mapped.is_mapped(cp.empty_like(view))
    cp.add(view, cp.int32(11), out=view)
    np.testing.assert_array_equal(cp.asnumpy(view.copy()), np.full((3, 7), 11, np.int32))


def test_mapped_physics_snapshot_copies_all_bits():
    import cupy as cp

    grid = SimpleNamespace(im=29, jm=13, lm=60)
    rng = np.random.default_rng(0)
    expected = {k: rng.integers(2**32, size=shape, dtype=np.uint32)
                for k, shape in (("TSKIN", (13, 29)), ("STC", (4, 13, 29)), ("CW", (60, 13, 29)))}
    fields = {k: cp.asarray(a.view(np.float32)) for k, a in expected.items()}
    ctx = SimpleNamespace(grid=grid, st=SimpleNamespace(fields=fields), stream=None)
    snapshot = {}
    restore.copy_snapshot(ctx, snapshot, fields, save=True)
    assert all(mapped.is_mapped(a) for a in snapshot.values())
    for a in fields.values():
        a.fill(0)
    restore.copy_snapshot(ctx, snapshot, fields, save=False)
    for k, a in fields.items():
        np.testing.assert_array_equal(cp.asnumpy(a.view(cp.uint32)), expected[k])


def test_mapped_filter_sums_match_both_legs(monkeypatch):
    import cupy as cp

    def run(compact):
        monkeypatch.setattr(state, "compact_on", lambda: compact)
        g = SimpleNamespace(im=49, jm=35, lm=60)
        fields = [("PD", 2), ("T", 3), ("PINT", 3)]
        rng = np.random.default_rng(7)
        specs = state.all_specs()
        st = {name: cp.asarray(rng.random(state.shape_of(specs[name], g.im, g.jm, g.lm, 1), dtype=np.float32))
              for name, _ in fields}
        tables = {"indx": {"NUM_TRACERS_MET": 1, "NUM_TRACERS_CHEM": 0}}
        ctx = SimpleNamespace(grid=g, cfg=SimpleNamespace(filt_dt=8), st=st, stream=None, tables=tables, filt=None)
        outputs = []
        for _ in range(2):
            init.run(ctx, ndfistep=2, dyn_vars=fields)
            assert mapped.is_mapped(ctx.filt["sum3d"]) == compact
            for k in range(4):
                for a in st.values():
                    a += cp.float32(k * 0.01)
                accumulate.run(ctx)
            average.run(ctx)
            outputs.extend(cp.asnumpy(x).tobytes() for x in st.values())
        ctx.st = SimpleNamespace(fields=st)
        driver.release(ctx)
        return outputs

    assert run(True) == run(False)
