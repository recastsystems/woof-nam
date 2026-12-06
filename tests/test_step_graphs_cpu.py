# SPDX-License-Identifier: Apache-2.0
"""Where the driver runs its step groups as CUDA graphs (namgpu.driver, on by default with the fast kernels). CPU only.

What it prevents: a graph taken where a replay would not repeat the eager step (several cards, the fit memory path,
a recorded step, per-unit halo hashing, the first two steps, a physics plan whose units decide on the host from the
step number), a timing stamp captured into a graph (replayed into one slot), and a replay that leaves the host flag
of CDWDT other than the eager step leaves it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(ROOT))

from namgpu import driver, kernels  # noqa: E402
from namgpu.steps import drv_timing_receipt as timing  # noqa: E402


def _drv(**ctx_kw):
    ctx = dict(stream=object(), first_step=False, ntimestep=10,
               cfg=SimpleNamespace(convection="bmj"))
    ctx.update(ctx_kw)
    return SimpleNamespace(ctx=SimpleNamespace(**ctx), physics=list(driver.PHYSICS))


@pytest.fixture
def clean(monkeypatch):
    for k in ("NAMGPU_FAST_KERNELS", "NAMGPU_CUDA_GRAPHS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", None)
    return monkeypatch


HALO = SimpleNamespace(UNIT_HASH=False)


def test_on_where_a_replay_repeats_the_step(clean):
    assert driver.Driver._graphs_enabled(_drv(), None, False, HALO)


@pytest.mark.parametrize("why", ["several cards", "fit path", "recorded", "hashing", "first step", "step 1",
                                 "proof mode", "switch off", "no stream"])
def test_off_where_it_does_not(clean, why):
    d, multi, fit, halo = _drv(), None, False, HALO
    if why == "several cards":
        multi = object()
    elif why == "fit path":
        fit = True
    elif why == "recorded":
        clean.setattr(kernels, "LAUNCH_HOOK", lambda *a: a[2])
    elif why == "hashing":
        halo = SimpleNamespace(UNIT_HASH=True)
    elif why == "first step":
        d = _drv(first_step=True)
    elif why == "step 1":
        d = _drv(ntimestep=1)
    elif why == "proof mode":
        clean.setenv("NAMGPU_FAST_KERNELS", "0")
    elif why == "switch off":
        clean.setenv("NAMGPU_CUDA_GRAPHS", "0")
    elif why == "no stream":
        d = _drv(stream=None)
    assert not driver.Driver._graphs_enabled(d, multi, fit, halo), why


def test_physics_graph_only_in_the_nam_base_plan(clean):
    assert driver.Driver._phys_graph_plan(_drv())
    assert driver.Driver._phys_graph_plan(_drv(cfg=SimpleNamespace(convection="none")))
    for conv in ("gf", "ntiedtke"):
        assert not driver.Driver._phys_graph_plan(_drv(cfg=SimpleNamespace(convection=conv))), conv
    other = _drv()
    other.physics = list(driver.PHYSICS)[1:]
    assert not driver.Driver._phys_graph_plan(other)


def test_no_stamp_while_capturing():
    ctx = SimpleNamespace(capturing=True, timings={}, tables={}, stream=None)
    timing.stamp(ctx, "dyn-anything/every")       # returns before it touches a card
    assert ctx.timings == {} and ctx.tables == {}


class _Arr:
    """Stands in for a device array: only its address is read."""
    def __init__(self, ptr):
        self.data = SimpleNamespace(ptr=ptr)


def _graphed_driver(monkeypatch, fields):
    stamps, launched, eager = [], [], []
    monkeypatch.setattr(timing, "stamp", lambda ctx, label: stamps.append(label))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(ndarray=_Arr))
    graph = SimpleNamespace(launch=lambda stream: launched.append(stream))
    ctx = SimpleNamespace(stream="s", cdwdt_skip=False, st=SimpleNamespace(fields=fields), bc={}, tables={})
    d = SimpleNamespace(ctx=ctx, _dyn_graphs={("k",): (graph, None, True, {"st/T": 100, "st/U": 200})},
                        _phys_graphs={("p",): "warm"},
                        _run_entries_eager=lambda *a: eager.append(a[-1]))
    d._graph_addrs = lambda: driver.Driver._graph_addrs(d)
    d._graphs_still_valid = lambda rec: driver.Driver._graphs_still_valid(d, rec)
    return d, ctx, stamps, launched, eager


def test_replay_restores_the_cdwdt_flag(monkeypatch):
    """The cached record holds the flag the captured run left; a replay puts it back and stamps the group once."""
    d, ctx, stamps, launched, eager = _graphed_driver(monkeypatch, {"T": _Arr(100), "U": _Arr(200), "NEW": _Arr(7)})
    driver.Driver._run_group_graphed(d, "_dyn_graphs", ("k",), [], None, False, False, HALO, "dyn")
    assert ctx.cdwdt_skip is True and stamps == ["dyn/graph"] and launched == ["s"] and eager == []


@pytest.mark.parametrize("fields", [{"T": _Arr(100), "U": _Arr(201)}, {"T": _Arr(100)}])
def test_moved_state_drops_the_graphs(monkeypatch, fields):
    """An array the capture saw has moved or is gone (namgpu.ad puts a saved state back with fresh tables): no
    replay, every graph dropped, the step runs eagerly."""
    d, ctx, stamps, launched, eager = _graphed_driver(monkeypatch, fields)
    driver.Driver._run_group_graphed(d, "_dyn_graphs", ("k",), [], None, False, False, HALO, "dyn")
    assert launched == [] and eager == ["dyn"]
    assert d._dyn_graphs == {("k",): "warm"} and d._phys_graphs == {}


# ---- the steps on which a unit of the plan decides on the host what the physics key does not carry -------------------
def _bmj(ntsd, **kw):
    cfg = dict(convection="bmj", dt=30.0, nrads=90, nradl=90, nprecip=4, raw={"minutes_history": 60})
    cfg.update(kw)
    return SimpleNamespace(ctx=SimpleNamespace(cfg=SimpleNamespace(**cfg), ntimestep=ntsd))


def test_bmj_output_window_steps_run_eagerly():
    """Fail-first (a 0.3.2 candidate, before the fix): phys-bmj-driver sets its post kernel's out_reset on the host on the
    first NCNVC steps after each history step; the physics graph replayed the captured value there (the 12 km BMJ nest
    on the full memory path wrote other CNVTOP, CNVBOT and REFL_10CM words). With dt 30 s a history interval is 120
    steps; NCNVC 4; radiation every 90 steps."""
    want = {n for n in range(2, 400) if n % 120 <= 4 or n % 90 == 0}
    got = {n for n in range(2, 400) if driver.Driver._bmj_special_step(_bmj(n))}
    assert got == want, (sorted(want - got)[:10], sorted(got - want)[:10])
    for n in (121, 122, 123, 124, 241, 244, 361):
        assert driver.Driver._bmj_special_step(_bmj(n)), n
    for n in (125, 126, 245, 119):
        assert not driver.Driver._bmj_special_step(_bmj(n)), n


def test_bmj_special_steps_follow_the_post_kernels_own_flag():
    """The eager steps are the steps phys_bmj_driver itself flags, for the NAM cadences of the 12 km parent and of a
    15-minute history."""
    from namgpu.physics.driver import phys_bmj_driver as bmjd
    for dt, minutes, ncnvc in ((26.666666, 60, 4), (30.0, 15, 2), (20.0, 60, 6)):
        d = _bmj(0, dt=dt, nprecip=ncnvc, nrads=10**6, nradl=10**6, raw={"minutes_history": minutes})
        n_out = bmjd.n_out_steps(d.ctx.cfg)
        assert n_out == round(minutes * 60 / dt)
        for n in range(2, 3 * n_out + 10):
            d.ctx.ntimestep = n
            flagged = n % n_out == 0 or bmjd.out_reset(n, n_out, ncnvc) == 1
            assert driver.Driver._bmj_special_step(d) == flagged, (dt, minutes, n)


def test_no_bmj_no_special_steps():
    for conv in ("none", "gf", "ntiedtke"):
        assert not driver.Driver._bmj_special_step(_bmj(121, convection=conv)), conv


def test_boundary_read_steps_run_the_dynamics_eagerly():
    """READBC (the first step and every NBOCO steps) reads the boundary files on the host: never a replay."""
    def ctx(n, bc=None, **kw):
        return SimpleNamespace(ctx=SimpleNamespace(ntimestep=n, dt=30.0, tables={"consts": {"tboco": 10800.0}},
                                                   bc={} if bc is None else bc, **kw))
    assert driver.Driver._readbc_due(ctx(360)) and driver.Driver._readbc_due(ctx(720))
    assert not driver.Driver._readbc_due(ctx(361)) and not driver.Driver._readbc_due(ctx(359))
    assert driver.Driver._readbc_due(ctx(5, bc=SimpleNamespace(pending=object())))
    assert not driver.Driver._readbc_due(ctx(5, bc=SimpleNamespace(pending=None)))
    assert not driver.Driver._readbc_due(ctx(360, concurrent_parent=True))


def test_bucket_reset_steps_run_the_physics_eagerly(monkeypatch):
    from namgpu.steps import drv_bucket_reset as br
    monkeypatch.setattr(br, "intervals", lambda cfg: {"nclod": 360, "nrdlw": 120, "nrdsw": 120, "nsrfc": 360,
                                                     "nprec": 360})
    d = SimpleNamespace(ctx=SimpleNamespace(cfg=None, ntimestep=0))
    for n, due in ((120, True), (240, True), (360, True), (121, False), (359, False)):
        d.ctx.ntimestep = n
        assert driver.Driver._bucket_reset_due(d) is due, n


# ---- the step-number word and the restart set ------------------------------------------------------------------------
@pytest.mark.parametrize("why", ["default", "proof mode", "recorded", "no word"])
def test_step_word_is_set_only_where_the_fast_text_reads_it(clean, why):
    """Fail-first (a 0.3.2 candidate, before the fix): a full-path restart set written with the graphs on held the word;
    stepped with NAMGPU_FAST_KERNELS=0 (or recorded by namgpu.ad) the eager physics group called the setter kernel,
    which only the fast text has (CUDA_ERROR_NOT_FOUND)."""
    d = SimpleNamespace(ctx=SimpleNamespace(tables={"step_ntsd_dev": object()}))
    if why == "proof mode":
        clean.setenv("NAMGPU_FAST_KERNELS", "0")
    elif why == "recorded":
        clean.setattr(kernels, "LAUNCH_HOOK", lambda *a: a[2])
    elif why == "no word":
        d.ctx.tables = {}
    assert driver.Driver._ntsd_word_read(d) is (why == "default"), why


def test_rdtemp_reads_the_word_under_the_same_test(clean):
    """drv-rdtemp takes the step number from the word exactly when the driver sets it (the two tests agree)."""
    import inspect
    from namgpu.steps import drv_rdtemp
    src = inspect.getsource(drv_rdtemp.run)
    assert "ntsd_dev is not None and kernels.fast_kernels() and kernels.LAUNCH_HOOK is None" in src


def test_a_set_leaves_the_step_words_out():
    """restart.transient: the step-number word, the capture flag and the fused wind update's flag are step-local; a set
    leaves them out, so a set holds the same names with the graphs on or off and any mode can step it."""
    from namgpu import restart
    ctx = SimpleNamespace(tables={"step_ntsd_dev": object(), "consts": {}}, capturing=False,
                          _pgforce_fused_updateuv=False)
    lo = restart.transient(ctx)
    assert "step_ntsd_dev" in lo["tables"] and "consts" not in lo["tables"]
    assert {"capturing", "_pgforce_fused_updateuv", "history_fields"} <= set(lo["attrs"])


def test_the_fused_wind_update_flag_lasts_one_call():
    """dyn-pgforce-uvupdate's fused kernel did dyn-updateuv's work and leaves a flag; dyn-updateuv skips once and
    clears it, so the next step's dyn-updateuv runs unless the fused kernel ran again."""
    from namgpu.dynamics import dyn_updateuv
    ctx = SimpleNamespace(_pgforce_fused_updateuv=True)
    dyn_updateuv.run(ctx)
    assert ctx._pgforce_fused_updateuv is False
