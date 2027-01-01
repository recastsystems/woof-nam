"""CPU-only checks of compact forecast storage, startup and last-reader release."""
from __future__ import annotations

import os
import weakref
from types import SimpleNamespace as NS

import numpy as np
import pytest

from namgpu import compact, config, devmem, domains, driver, mapped, run_forecast, state
from namgpu.init.init_derive_state import bind_tracer_views
from namgpu.nest import domain
from namgpu.physics import suites
from namgpu.steps.drv_tracer_index import host_index

GRID = NS(im=7, jm=5, lm=60)
SHAPE = (GRID.lm, GRID.jm, GRID.im)
WATER = ("QC", "QR", "QS", "QG")
COLUMN_FIELDS = {"NR", "RE_CLOUD", "RE_ICE", "RE_SNOW"}
LATE = {"TCU", "TCV", "TCT", "PSGDT", "TCUCN", "W_TOT", "Told", "Tadj", "CLDFRA",
        "DFI_TTEN", "TRAIN", "XLEN_MIX", "EXCH_H", "RLWTT", "RSWTT", "NI"}
HALO = NS(HALO_ALL=False, UNIT_HASH=False)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    # Track even initially absent keys, since configure() writes them directly.
    for key in ("COMPACT", "COMPACT_POOL", "MEMORY_PATH", "MEMORY_PATH_WHY", "SCRATCH_ARENA",
                "PREFLIGHT", "PREFLIGHT_DONE", "HISTORY_WRITERS", "PHYS_BAND_ROWS", "SUITE_TILE",
                "RRTM_ROWS", "RRTM_POOL_GIB"):
        monkeypatch.setenv("NAMGPU_" + key, "")
        monkeypatch.delenv("NAMGPU_" + key)
    monkeypatch.setenv(suites.ENV, "nam")
    monkeypatch.setenv("NAMGPU_SCRATCH_EMPTY", "0")


def forecast(**updates):
    return NS(**(dict(im=954, jm=835, lm=60, microphysics="fer_hires", raw={}) | updates))


def startup(**updates):
    return NS(**(dict(cards=1, source="gfs", start="cold", restart_every="0", restart_at="",
                      keep_init=False, resume=None, init_from=None, move_from=None,
                      follow_control=None, managed_init=False) | updates))


@pytest.mark.parametrize("spec_adv,slots", [(False, 3), (True, 7)])
def test_water_views_hold_one_owner_and_history_has_all_advected_slots(monkeypatch, spec_adv, slots):
    monkeypatch.setenv("NAMGPU_COMPACT", "1")
    cfg = forecast(raw={"spec_adv": spec_adv})
    st = state.State(GRID, xp=np, ntracers=7, forecast=cfg)
    assert st.TRACERS.shape == (7, *SHAPE)
    assert st.TRACERS_PREV.shape == (slots, *SHAPE)
    assert st.nbytes() == sum(v.nbytes for k, v in st.fields.items() if k not in WATER)
    index = host_index(cfg.microphysics, 0)
    for name in WATER:
        i = index["INDX_" + name] - 1
        assert np.shares_memory(st[name], st.TRACERS[i])
        st[name].fill(i)
        assert np.all(st.TRACERS[i] == i)
        st.TRACERS[i, 0] = -i
        assert np.all(st[name][0] == -i)
    assert not st.TRACERS[:3].any()
    primary = ("Q", "CW", "Q2")
    old = [weakref.ref(st[n]) for n in primary]
    before = st.nbytes()
    bind_tracer_views(st, 0, 1, 2)
    assert all(ref() is None for ref in old)
    assert st.nbytes() == before - 3 * st.Q.nbytes
    owner = weakref.ref(st.fields.pop("TRACERS"))
    for name in primary + WATER:
        assert owner() is not None
        del st.fields[name]
    assert owner() is None


@pytest.mark.parametrize("enabled,with_cfg", [(False, True), (True, False)])
def test_nonforecast_or_ordinary_state_keeps_full_storage(monkeypatch, enabled, with_cfg):
    monkeypatch.setenv("NAMGPU_COMPACT", str(int(enabled)))
    st = state.State(GRID, xp=np, ntracers=7, forecast=forecast() if with_cfg else None)
    assert not st._late
    assert LATE | COLUMN_FIELDS <= st.fields.keys()
    assert st.TRACERS_PREV.shape == st.MPRATES.shape == (7, *SHAPE)
    assert all(not np.shares_memory(st[n], st.TRACERS) for n in WATER)


@pytest.mark.parametrize("names", [{"QC", "TCU"}, {"TRACERS", "QR", "TRACERS_PREV"}])
def test_partial_state_allocates_only_the_requested_fields(monkeypatch, names):
    monkeypatch.setenv("NAMGPU_COMPACT", "1")
    st = state.State(GRID, xp=np, ntracers=7, names=names, forecast=forecast())
    assert st.fields.keys() == names and not st._late
    if "TRACERS" in names:
        assert not np.shares_memory(st.QR, st.TRACERS)
        assert st.TRACERS_PREV.shape == st.TRACERS.shape


@pytest.mark.parametrize("column", [False, True])
def test_deferred_fields_preserve_early_writes_and_allocate_once(monkeypatch, column):
    monkeypatch.setenv("NAMGPU_COMPACT", "1")
    cfg = forecast(microphysics="thompson", raw={"num_tracers_chem": 5}) if column else forecast()
    st = state.State(GRID, xp=np, ntracers=15 if column else 7, forecast=cfg)
    lazy = LATE | (COLUMN_FIELDS if column else {"MPRATES"})
    unused = {"MPRATES"} if column else COLUMN_FIELDS
    assert st._late.keys() == lazy
    assert st.fields.keys().isdisjoint(lazy | unused)
    early = st.add("TRAIN", SHAPE)
    early.fill(7)
    st.allocate_deferred()
    assert not st._late and st.fields.keys().isdisjoint(unused)
    for name in lazy:
        expected = SHAPE
        if name in ("PSGDT", "W_TOT", "EXCH_H"):
            expected = (GRID.lm + 1, GRID.jm, GRID.im)
        elif name == "MPRATES":
            expected = (1, *SHAPE)
        assert st[name].shape == expected and st[name].dtype == np.float32, name
        assert np.all(st[name] == (7 if name == "TRAIN" else 0)), name
    assert st.TRAIN is early
    original = st.fields.copy()
    st.allocate_deferred()
    assert all(st[k] is a for k, a in original.items())


def test_column_state_maps_only_previous_tracers(monkeypatch):
    monkeypatch.setenv("NAMGPU_COMPACT", "1")
    monkeypatch.setattr(devmem, "setup", lambda: None)
    xp = NS(__name__="cupy", zeros=np.zeros, ndarray=np.ndarray)
    allocations = []

    def mapped_zeros(shape, dtype):
        allocations.append(np.zeros(shape, dtype))
        return allocations[-1]

    monkeypatch.setattr(mapped, "zeros", mapped_zeros)
    cfg = forecast(microphysics="thompson", raw={"num_tracers_chem": 5})
    st = state.State(GRID, xp=xp, ntracers=15, forecast=cfg)
    st.allocate_deferred()
    assert len(allocations) == 1 and allocations[0] is st.TRACERS_PREV
    assert st.TRACERS_PREV.shape == st.TRACERS.shape == (15, *SHAPE)
    assert all(not np.shares_memory(st[n], st.TRACERS) for n in WATER)


def test_only_single_card_cold_feed_layouts(monkeypatch):
    cfg = forecast()
    monkeypatch.setattr(suites, "row", lambda *a: {})
    assert compact.eligible(startup(), cfg)
    for key, value in dict(cards=2, source="native", start="spinup", restart_every="3h", restart_at="6",
                           keep_init=True, resume="set", init_from="init", follow_control="ctl",
                           move_from="old", managed_init=True).items():
        assert not compact.eligible(startup(**{key: value}), cfg), key
    for key, value in dict(im=953, jm=836, lm=61, microphysics="thompson").items():
        assert not compact.eligible(startup(), forecast(**{key: value})), key
    monkeypatch.setattr(suites, "row", lambda *a: {"pool": {"tile": 32768}})
    assert compact.eligible(startup(), forecast(microphysics="thompson"))


def test_forcing_compact_cannot_change_restart_layout(monkeypatch, tmp_path):
    monkeypatch.setenv("NAMGPU_COMPACT", "1")
    monkeypatch.setenv("NAMGPU_COMPACT_POOL", "123")
    monkeypatch.setenv(run_forecast.HANDOFF_ENV, "0")
    for key in ("NAMGPU_RANK", "NAMGPU_CONFIGFILE", "NAMGPU_CONFIG_SET", "NAMGPU_MP"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(devmem, "blocking_sync", lambda: None)
    monkeypatch.setattr(run_forecast, "memory_check", lambda args: 3)  # stop before probing any card
    assert run_forecast.main(["--case", "2026-01-23_12z", "--case-dir", str(tmp_path), "--out", str(tmp_path / "r"),
                              "--source", "gfs", "--hours", "6", "--restart-at", "6"]) == 3
    assert not state.compact_on()
    assert "NAMGPU_COMPACT_POOL" not in os.environ


def door(monkeypatch, free, total, sms):
    for key in ("NAMGPU_COMPACT", "NAMGPU_COMPACT_POOL", "NAMGPU_COMPACT_PRODUCTS", "NAMGPU_MEMORY_PATH", "NAMGPU_SCRATCH_ARENA",
                "NAMGPU_RRTM_ROWS", "NAMGPU_PREFLIGHT", "NAMGPU_PREFLIGHT_DONE", "NAMGPU_HISTORY_WRITERS", "NAMGPU_RRTM_POOL_GIB"):
        monkeypatch.setenv(key, "")                     # so that what the door sets is taken back
        monkeypatch.delenv(key)
    monkeypatch.setattr(config, "load", forecast)
    monkeypatch.setattr(domains, "current", lambda: {})
    monkeypatch.setattr(domain, "_visible_index", lambda: "0")
    monkeypatch.setattr(domain, "column_suite", lambda: False)
    monkeypatch.setattr(domain, "free_gib", lambda card: free)
    monkeypatch.setattr(domain, "card_total_gib", lambda card: total)
    monkeypatch.setattr(domain, "card_name", lambda card: "a card")
    monkeypatch.setattr(domain, "sm_threads", lambda card: sms * 1536)
    return run_forecast.memory_check(startup())


@pytest.mark.parametrize("free, total, sms", [(23.4, 24.0, 128), (23.4, 24.0, 82), (31.3, 32.0, 170)])
def test_a_card_that_holds_the_ordinary_form_keeps_it(monkeypatch, free, total, sms):
    """24 and 32 GB cards: the run of 0.3.5, its GRIB2 files hour by hour."""
    assert door(monkeypatch, free, total, sms) == 0
    assert not state.compact_on()
    assert not any(k in os.environ for k in ("NAMGPU_COMPACT_POOL", "NAMGPU_HISTORY_WRITERS", "NAMGPU_COMPACT_PRODUCTS"))


@pytest.mark.parametrize("free, products", [(15.6, "beside"), (15.0, "after")])
def test_a_16_gb_card_makes_the_files_beside_the_forecast_when_one_piece_fits(monkeypatch, free, products):
    assert door(monkeypatch, free, 15.9, 70) == 0
    assert state.compact_on() and os.environ["NAMGPU_COMPACT_PRODUCTS"] == products
    turns = []
    monkeypatch.setattr(devmem, "_GATE", [type("Gate", (), {"turns": lambda self, on: turns.append(on)})()])
    devmem.card_turns({"path": "fit", "card_gib": 15.9}, 954 * 835)
    assert turns == [True]                              # one piece of the follower's work at a time


def test_a_card_too_small_for_the_small_form_is_refused(monkeypatch, capsys):
    assert door(monkeypatch, 13.0, 15.9, 70) == 3
    assert "small form needs about 13.75 GiB" in capsys.readouterr().err


def test_startup_selects_compact_where_the_ordinary_form_does_not_fit(monkeypatch):
    assert door(monkeypatch, compact.peak_gib(False) + 0.25, 24.0, 170) == 0
    assert state.compact_on()
    assert os.environ["NAMGPU_PHYS_BAND_ROWS"] == "32"
    assert os.environ["NAMGPU_SUITE_TILE"] == "32768"


@pytest.mark.parametrize("column", [False, True])
def test_auto_selection_and_overrides(monkeypatch, column):
    assert compact.pick(False)
    assert not compact.pick(True)
    monkeypatch.setenv("NAMGPU_SCRATCH_ARENA", "0")
    assert not compact.pick(False)
    monkeypatch.setenv("NAMGPU_MEMORY_PATH", "fit")
    assert compact.pick(False)
    monkeypatch.setenv("NAMGPU_MEMORY_PATH", "full")
    assert not compact.pick(False)
    monkeypatch.delenv("NAMGPU_MEMORY_PATH")
    monkeypatch.delenv("NAMGPU_SCRATCH_ARENA")
    monkeypatch.setenv("NAMGPU_COMPACT", "0")
    assert not compact.pick(False)
    monkeypatch.setenv("NAMGPU_COMPACT", "1")
    assert compact.pick(True)


@pytest.mark.parametrize("column", [False, True])
def test_configure_checks_fit_before_changing_environment(monkeypatch, column):
    peak = compact.peak_gib(column)
    monkeypatch.setenv("NAMGPU_PHYS_BAND_ROWS", "16")
    monkeypatch.setenv("NAMGPU_SUITE_TILE", "16384")
    with pytest.raises(ValueError, match="GiB"):
        compact.configure(peak - 0.25, column)
    assert not state.compact_on()
    assert "NAMGPU_MEMORY_PATH" not in os.environ and "NAMGPU_COMPACT_POOL" not in os.environ
    compact.configure(peak, column)
    assert state.compact_on() and os.environ["NAMGPU_MEMORY_PATH"] == "fit"
    assert os.environ["NAMGPU_HISTORY_WRITERS"] == "0"
    assert 0 < int(os.environ["NAMGPU_COMPACT_POOL"]) < peak * 2**30
    assert os.environ["NAMGPU_SUITE_TILE"] == "16384" and os.environ["NAMGPU_PHYS_BAND_ROWS"] == "16"


def test_first_step_scratch_dies_just_after_last_reader(monkeypatch):
    monkeypatch.setenv("NAMGPU_COMPACT", "1")
    monkeypatch.setattr(driver.timing, "stamp", lambda *a: None)
    st = state.State(GRID, xp=np, ntracers=7, forecast=forecast())
    drv = driver.Driver(driver.Ctx(forecast(), GRID, st))
    # Exercise the real source-based last-reader lookup for just these buffers.
    names = {"APEL_3D", "PGX_3D", "PCX", "TDIV"}
    monkeypatch.setattr(state, "STEP_SCRATCH", names)
    refs = {n: weakref.ref(st.add(n, SHAPE)) for n in names}
    live = {}

    def record(uid, ctx, kw):
        live[uid] = {n for n, ref in refs.items() if ref() is not None}

    monkeypatch.setattr(drv, "_run_unit", record)
    drv._run_entries_eager(driver.FIRST_STEP, None, True, False, HALO, "first")
    assert live["dyn-pgforce-pgf"] == names
    assert live["dyn-pgforce-divcor"] == live["dyn-pgforce-uvupdate"] == names - {"APEL_3D"}
    assert live["dyn-dht"] == {"PCX", "TDIV"}
    assert {n for n, ref in refs.items() if ref() is not None} == {"TDIV"}


@pytest.mark.parametrize("enabled", [True, False])
def test_diffusion_drops_only_work_arrays_on_compact_path(monkeypatch, enabled):
    monkeypatch.setenv("NAMGPU_COMPACT", str(int(enabled)))
    monkeypatch.setattr(driver.timing, "stamp", lambda *a: None)
    ctx = driver.Ctx(forecast(), GRID, NS(fields={}), first_step=False)
    drv = driver.Driver(ctx)
    drv._last_use = {}
    ctx.tables["hdiff_coef_t"] = 1.0
    refs = {}

    def diffusion(uid, ctx, kw):
        for key in ("tdif", "qdif", "cdif", "q2dif", "udif", "vdif"):
            name = "hdiff_" + key
            ctx.tables[name] = np.zeros(SHAPE, np.float32)
            refs[name] = weakref.ref(ctx.tables[name])

    monkeypatch.setattr(drv, "_run_unit", diffusion)
    drv._run_entries_eager([("dyn-hdiff-apply", "not_first_hdiff")], None, True, False, HALO, "dyn")
    assert len(refs) == 6 and all((ref() is None) == enabled for ref in refs.values())
    assert ctx.tables["hdiff_coef_t"] == 1.0


def test_cold_feed_lazy_inputs_and_radiation_workspace(monkeypatch):
    from namgpu.physics.rrtm.rrtm_chunk import ChunkState

    monkeypatch.setenv("NAMGPU_COMPACT", "1")
    monkeypatch.setattr(devmem, "setup", lambda: None)
    xp = NS(__name__="cupy", zeros=np.zeros, ndarray=np.ndarray)
    host = []
    def allocate(shape, dtype):
        host.append(np.zeros(shape, dtype))
        return host[-1]

    monkeypatch.setattr(mapped, "zeros", allocate)
    st = state.State(GRID, xp=xp, ntracers=7, forecast=forecast())
    st.allocate_deferred()
    assert {id(a) for a in host} == {id(st[k]) for k in ("DFI_TTEN", "O3", "NI")}
    chunk = ChunkState(st, GRID.jm, GRID.im, 2, np)
    chunk.begin(1, 3, GRID)
    for name in ("CSMID", "CCMID"):
        chunk.add(name, (GRID.lm, 2, GRID.im))
        assert name in chunk.local and name not in st.fields
    chunk.add("COSZDG", (2, GRID.im))
    assert st["COSZDG"].shape == (GRID.jm, GRID.im)


def test_column_plan_owns_its_rates_and_uses_transport_slots(monkeypatch):
    monkeypatch.setenv("NAMGPU_COMPACT", "1")
    name = next(n for n in suites.names() if suites.row(n).get("pool"))
    cfg = forecast(microphysics="tempo", raw={"physics_suite": name, "spec_adv": True})
    st = state.State(GRID, xp=np, ntracers=15, forecast=cfg)
    st.allocate_deferred()
    for k in ("QC", "QR", "QI", "QS", "QG", "NI", "NR"):
        assert np.shares_memory(st[k], st.TRACERS[host_index("tempo", 0)["INDX_" + k] - 1])
    assert st.fields.keys().isdisjoint({"MPRATES", "RE_ICE", "XLEN_MIX", "TCUCN", "RLWTT", "RSWTT"})
    # The common cold-start initializer still calls MYJPBL_INIT before the
    # column suite takes over the physics steps.
    assert st["EXCH_H"].shape == (GRID.lm + 1, GRID.jm, GRID.im)
