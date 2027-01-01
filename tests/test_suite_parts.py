"""CPU check: the switches of the hrrr_next suite's parts are read by type, and what cannot run is refused by name before anything
is read.

THE BREAKAGES THIS PREVENTS. `wet_hail: off` (or no, F, .F.) is text, which Python takes for true: the run asked to leave the
scheme off ran it. Such a word is refused. A misspelled key, a suite without the scheme a part follows, a gpuwm without the
part, a library that is not there or several cards under the radiation shading stopped at the first physics call, after the
download and the start, or were passed over in silence."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from namgpu import config, restart, run_forecast
from namgpu.config import PARM
from namgpu.io import history_select

HAS = {part: importlib.util.find_spec(f"gpuwm.core.{need[3]}") is not None for part, need in config._PART_NEEDS.items()}
SWITCHES = [p for p in config.SUITE_PARTS if p != "ruc_version"]
OFF = {**dict.fromkeys(SWITCHES, "false"), "ruc_version": "wrf_461"}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("NAMGPU_CONFIG_SET", "NAMGPU_PHYSICS_SUITE"):
        monkeypatch.setenv(k, "")            # put back afterwards, whatever a door wrote


def _load(tmp_path, **keys):
    f = tmp_path / "nam_configfile_x"
    f.write_text((PARM / "nam_configfile").read_text().rstrip() + "\n" + "".join(f"{k}: {v}\n" for k, v in keys.items()))
    return config.load(f)


@pytest.mark.parametrize("text,on", [("true", True), ("True", True), (".TRUE.", True), ("1", True), ("false", False),
                                     ("FALSE", False), (".false.", False), ("0", False)])
@pytest.mark.parametrize("key", SWITCHES)
def test_every_way_to_write_it(tmp_path, monkeypatch, key, text, on):
    assert config.suite_parts(_load(tmp_path, **{key: text}).raw)[key] is on
    monkeypatch.setenv("NAMGPU_CONFIG_SET", f"{key}={text}")
    assert config.suite_parts(_load(tmp_path).raw)[key] is on


@pytest.mark.parametrize("text", ["on", "off", "yes", "no", "T", "F", ".F.", "2", "1.0", "maybe"])
def test_every_other_word_is_refused(tmp_path, text):
    for key in [k for _, known in config.SUITE_PARTS.values() for k, v in known.items() if isinstance(v, bool)]:
        why = config.suite_parts_refusal(_load(tmp_path, physics_suite="hrrrv5", **{key: text}))
        assert why.startswith(f"{key}: ") and "neither true nor false" in why, why


def test_nothing_asked_nothing_read(tmp_path):
    cfg = _load(tmp_path)
    assert config.suite_parts(cfg.raw) == {} and config.suite_parts_refusal(cfg, cards=4) == ""


@pytest.mark.parametrize("part,keys,says", [
    ("wet_hail", {"wet_hail": "maybe"}, "neither true nor false"), ("wet_hail", {"wet_hail_refl_blend": 7}, "outside 0 to 1"),
    ("wet_hail", {"wet_hail_refl_blend": "nan"}, "outside 0 to 1"), ("wet_hail", {"wet_hail_phys_frac": -0.1}, "outside 0 to 1"),
    ("wet_hail", {"wet_hail_refl_mode": "xx"}, "xx is not nexrad_realistic or legacy"),
    ("wet_hail", {"wet_hail_blend": 0.5}, "no such setting. The wet hail settings are wet_hail, wet_hail_refl_mode"),
    ("wet_hail", {"physics_suite": "nam"}, "needs a suite with the TEMPO microphysics (hrrr_next, hrrrv5"),
    ("wet_hail", {"physics_suite": "rapv5"}, "needs a suite with the TEMPO"),
    ("winter_pbl", {"physics_suite": "nam"}, "winter_pbl: true needs a suite with the MYNN boundary layer (hrrr_next, hrrrv5"),
    ("winter_pbl", {"winter_pbl_depth": 1}, "no such setting. The winter boundary layer settings are winter_pbl"),
    ("land_flux", {"physics_suite": "nam"}, "land_flux: true needs a suite with the RUC land model ("),
    ("land_flux", {"land_flux_depth": 1}, "no such setting. The land flux settings are land_flux, land_flux_use"),
    ("land_flux", {"land_flux_use_urban_frac": "true"}, "a map of the urban share"),
    ("rad_shade", {"physics_suite": "nam"}, "rad_shade: true needs a suite with the RRTMG radiation ("),
    ("rad_shade", {"rad_shade_anvil_hops": 17}, "17 is not a whole number from 0 to 16"),
    ("rad_shade", {"rad_shade_anvil_hops": "1.0"}, "1.0 is not a whole number"), ("rad_shade", {"rad_shade_anvil_hops": 16}, ""),
    ("rad_shade", {"rad_shade_mode": "native"}, "rad_shade_mode: native is not hybrid"),
    ("rad_shade", {"rad_shade_hops": 1}, "no such setting. The radiation shading settings are rad_shade, rad_shade_mode"),
    *[(p, {}, "") for p in SWITCHES]])
def test_what_is_refused(tmp_path, part, keys, says):
    why = config.suite_parts_refusal(_load(tmp_path, **{"physics_suite": "hrrrv5", part: "true", **keys}))
    # A setting that no gpuwm takes is named first, whichever gpuwm is installed.
    if HAS[part] or "neither" in says or "outside" in says or "no such" in says or " not " in says and "a map" not in says or "needs a" in says:
        assert (says in why) if says else (why == ""), why
    else:
        assert "the installed one does not" in why


@pytest.mark.parametrize("suite,form,says", [
    ("hrrrv5", "wrf_461", ""), ("hrrrv5", "ruc_9", "ruc_version: ruc_9 is not wrf_461 or ruc_8c9f1a8"),
    ("nam", "wrf_461", ""), ("nam", "ruc_8c9f1a8", "ruc_version: ruc_8c9f1a8 needs a suite with the RUC land model ("),
    ("hrrrv5", "ruc_8c9f1a8", "" if HAS["ruc_version"] else "ruc_version: ruc_8c9f1a8 needs a gpuwm that carries it")])
def test_the_form_of_the_ruc_land_model(tmp_path, suite, form, says):
    why = config.suite_parts_refusal(_load(tmp_path, physics_suite=suite, ruc_version=form))
    assert (says in why) if says else (why == "")


def test_the_suite_turns_them_on(tmp_path):
    """hrrr_next has them all in its row: a gpuwm without them is named before the fetch, and a run may leave one off."""
    cfg = _load(tmp_path, physics_suite="hrrr_next")
    assert (config.suite_parts_refusal(cfg) == "") == all(HAS.values())
    off = _load(tmp_path, physics_suite="hrrr_next", **OFF)
    assert config.suite_parts_refusal(off) == "" and config.suite_parts(off.raw) == {**dict.fromkeys(SWITCHES, False), "ruc_version": "wrf_461"}
    meta = {"physics": restart.physics_record(cfg)}
    assert restart.physics_refusal(meta, _load(tmp_path, physics_suite="hrrr_next")) == ""
    why = restart.physics_refusal(meta, off)
    assert "winter_pbl: not set in the set, False in this run" in why and "ruc_version: not set in the set, wrf_461 in this run" in why


def test_an_older_gpuwm_is_named_with_the_command(tmp_path, monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name.startswith("gpuwm.core.") else real(name, *a))
    why = config.suite_parts_refusal(_load(tmp_path, physics_suite="hrrr_next"))
    assert why.startswith("the physics suite hrrr_next needs a gpuwm that carries it (gpuwm.core.wet_hail)") and why.endswith("pip install -U gpuwm"), why
    assert config.suite_parts_refusal(_load(tmp_path, physics_suite="hrrrv5")) == ""


@pytest.mark.skipif(not all(HAS.values()), reason="a gpuwm with the suite's parts")
def test_several_cards_are_refused_by_name(tmp_path):
    cfg = _load(tmp_path, physics_suite="hrrr_next")
    assert "rad_shade: true runs on one card" in config.suite_parts_refusal(cfg, cards=2) and config.suite_parts_refusal(cfg, cards=1) == ""
    assert config.suite_parts_refusal(_load(tmp_path, physics_suite="hrrrv5"), cards=2) == ""


def test_run_refuses_before_it_reads_the_case(tmp_path, monkeypatch):
    monkeypatch.setattr(run_forecast, "missing_case_folder",
                        lambda *a: pytest.fail("the case folder was asked for before the switches were read"))
    monkeypatch.setenv("NAMGPU_CONFIG_SET", "wet_hail=true")
    with pytest.raises(SystemExit, match="refused: wet_hail: true needs a suite"):
        run_forecast.main(["--case", "2026-12-27_06z", "--source", "gfs", "--hours", "1", "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()


def test_nest_refuses_before_the_fetch(tmp_path, capsys, monkeypatch):
    from namgpu.nest import cli
    monkeypatch.setenv("NAMGPU_CONFIG_SET", "wet_hail=true")
    assert cli.main(["nest", "--center", "41.5,-93.9", "--out", str(tmp_path / "o")]) == 2
    assert "refused: wet_hail: true needs a suite" in capsys.readouterr().err


def test_hail_is_a_name_the_history_knows():
    assert "MAX_HAIL_DIAM" in history_select.KNOWN and "MAX_HAIL_DIAM" in history_select.PRESETS["products"]


def test_every_card_has_the_spacing_of_the_whole_domain():
    """THE BREAKAGE THIS PREVENTS: each card took the median of its own rows as the one spacing of the domain, so that the
    schemes that read it (the cell of wet_hail, the plumes of MYNN) gave another forecast on two cards than on one."""
    import dataclasses

    import numpy as np
    from namgpu import slab
    names = ("tlm_h", "tph_h", "glat_h", "glon_h", "glat_v", "glon_v")
    grid = dataclasses.make_dataclass("Grid", ["im", "jm", *names, "dxh", "dxv"])
    dxh = (3000.0 * np.cos(np.linspace(-0.3, 0.1, 120))).astype(np.float32)
    g = grid(90, 120, *(np.zeros((120, 90)) for _ in names), dxh, dxh)
    parts = [slab.local_grid(g, slab.Slab.for_rank(r, 3, 120)) for r in range(3)]
    assert all(p.dxh.shape[0] == p.jm < 120 and np.array_equal(p.dxh_domain, dxh) for p in parts)
    assert len({float(np.median(p.dxh)) for p in parts}) == 3 and slab.local_grid(g, None) is g


def test_gpuwms_fast_parts_are_on_inside_the_suites_call_alone(tmp_path, monkeypatch):
    """hrrr_next ran the ordinary radiation and land kernels (found 30 Dec 2026): gpuwm turns its fast parts on in its own
    commands only. The three suites on gpuwm's schemes take them; the switch must not reach another suite of the process, and a
    run that repeats 0.3.5 keeps the ordinary kernels."""
    import os
    import types

    from namgpu.physics import suite_column
    seen = []
    monkeypatch.setattr(suite_column, "_call", lambda ctx: seen.append(os.environ.get("GPUWM_FAST_DEFAULTS")))
    monkeypatch.delenv("NAMGPU_AS_RELEASE", raising=False)
    for suite, before in (("hrrr_next", None), ("hrrrv5", None), ("rapv5", None), ("nam", None), ("hrrr_next", "0"), ("hrrrv5", "0")):
        monkeypatch.delenv("GPUWM_FAST_DEFAULTS", raising=False)
        if before is not None:
            monkeypatch.setenv("GPUWM_FAST_DEFAULTS", before)
        suite_column.run(types.SimpleNamespace(cfg=_load(tmp_path, physics_suite=suite), tables={}))
        assert os.environ.get("GPUWM_FAST_DEFAULTS") == before
    assert seen == ["1", "1", "1", None, "0", "0"]
    monkeypatch.setenv("NAMGPU_AS_RELEASE", "0.3.5"); monkeypatch.delenv("GPUWM_FAST_DEFAULTS", raising=False)
    suite_column.run(types.SimpleNamespace(cfg=_load(tmp_path, physics_suite="hrrrv5"), tables={}))
    assert seen[-1] is None


def test_one_switch_turns_every_32_bit_form_of_a_suite_off(monkeypatch):
    """gpuwm has its 32-bit forms behind two switches: the fast parts, and the fused ones a suite's row names under "arwen_plus".
    hrrrv5 with the first alone still spent two fifths of its time in 64-bit microphysics (counted 31 Dec 2026)."""
    from namgpu.physics import suite_column, suites
    for name in ("GPUWM_FAST_DEFAULTS", "NAMGPU_AS_RELEASE"):
        monkeypatch.delenv(name, raising=False)
    rows = {s: suites.row(s) for s in ("nam", "hrrrv5", "rapv5", "hrrr_next")}
    assert [s for s, r in rows.items() if suite_column._fast_forms(r)] == ["hrrrv5", "rapv5", "hrrr_next"]
    assert all(r.get("gpuwm_fast") for r in rows.values() if r.get("arwen_plus"))
    assert "ARWEN_PLUS_TEMPO" in rows["hrrrv5"]["arwen_plus"] and "work_most_gib" in rows["hrrrv5"]["pool"]
    assert all("batch_columns" in r["pool"] for r in rows.values() if "ARWEN_PLUS_MYNN" in r.get("arwen_plus", ()))
    monkeypatch.setenv("NAMGPU_AS_RELEASE", "0.3.5")
    assert not suite_column._fast_forms(rows["hrrrv5"])
    monkeypatch.delenv("NAMGPU_AS_RELEASE")
    for word, on in (("0", False), ("off", False), ("1", True)):
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", word)
        assert suite_column._fast_forms(rows["hrrrv5"]) is on


def test_an_older_gpuwm_runs_a_suite_without_the_fused_kernels(monkeypatch, capsys):
    """hrrrv5 and rapv5 run with every gpuwm this package takes; 3.1.4 cannot turn the fused kernels on for one suite."""
    import contextlib
    import sys
    import types

    from namgpu.physics import suite_column
    old = types.ModuleType("gpuwm.core.arwen_plus")
    monkeypatch.setitem(sys.modules, "gpuwm.core.arwen_plus", old)
    assert not suite_column._fused_kernels()
    monkeypatch.setattr("importlib.metadata.version", lambda name: "3.1.4")
    assert suite_column._arwen_plus(["ARWEN_PLUS_TEMPO"]) is contextlib.nullcontext
    assert "gpuwm 3.1.4 runs this suite without its fused kernels" in capsys.readouterr().out
    assert suite_column._arwen_plus(None) is contextlib.nullcontext and not capsys.readouterr().out


def test_a_run_can_repeat_0_3_5(tmp_path, monkeypatch):
    """NAMGPU_AS_RELEASE=0.3.5 takes the start's water, its nine soil levels and the 32-bit forms back together; a key the run names
    itself stands. An unknown version, and a suite that version has not, are refused."""
    monkeypatch.delenv("NAMGPU_AS_RELEASE", raising=False)
    for suite in ("hrrrv5", "rapv5"):
        raw = _load(tmp_path, physics_suite=suite).raw
        assert config.start_water(raw) and config.start_soil_levels(raw) == 9
        monkeypatch.setenv("NAMGPU_AS_RELEASE", "0.3.5")
        assert not config.start_water(raw) and config.start_soil_levels(raw) == 4
        assert config.start_soil_levels({**raw, "start_soil_levels": "9"}) == 9 and config.start_water({**raw, "start_water": "true"})
        assert config.suite_parts_refusal(_load(tmp_path, physics_suite=suite)) == ""
        monkeypatch.delenv("NAMGPU_AS_RELEASE")
    monkeypatch.setenv("NAMGPU_AS_RELEASE", "0.3.5")
    assert "no physics suite hrrr_next" in config.suite_parts_refusal(_load(tmp_path, physics_suite="hrrr_next"))
    assert config.suite_parts_refusal(_load(tmp_path)) == ""
    monkeypatch.setenv("NAMGPU_AS_RELEASE", "0.2")
    assert "0.2 is not a version a run can repeat" in config.suite_parts_refusal(_load(tmp_path, physics_suite="hrrrv5"))


def test_the_soil_level_switch(tmp_path, monkeypatch):
    monkeypatch.delenv("NAMGPU_AS_RELEASE", raising=False)
    for suite in ("hrrrv5", "rapv5", "hrrr_next"):
        assert config.start_soil_levels(_load(tmp_path, physics_suite=suite).raw) == 9
        assert config.start_soil_levels(_load(tmp_path, physics_suite=suite, start_soil_levels="4").raw) == 4
    assert config.start_soil_levels(_load(tmp_path).raw) == 4
    assert "start_soil_levels: 5 is neither 9 nor 4" in config.suite_parts_refusal(_load(tmp_path, physics_suite="hrrrv5", start_soil_levels="5"))
    assert "start_soil_levels is a setting of the suites" in config.suite_parts_refusal(_load(tmp_path, start_soil_levels="9"))


@pytest.mark.parametrize("suite", ["hrrr_next", "hrrrv5", "rapv5"])
def test_the_filters_floor_in_the_species_is_no_water(suite):
    from namgpu.physics import suites
    from namgpu.physics.suite_column import start_is_dry
    keeps = config.start_water({"physics_suite": suite})
    assert keeps and start_is_dry(0.0, keeps) and start_is_dry(1.0000459e-20, keeps) and not start_is_dry(1.0e-9, keeps)
    assert start_is_dry(0.0, False) and not start_is_dry(1.0000459e-20, False)          # switched off: the start of 0.3.5


def test_the_start_water_switch(tmp_path, monkeypatch):
    """start_water: false in the configfile or in NAMGPU_CONFIG_SET turns it off; a word that is neither is refused, and so is the
    key with a suite that does not read it."""
    for suite in ("hrrrv5", "rapv5", "hrrr_next"):
        assert config.start_water(_load(tmp_path, physics_suite=suite).raw) is True
        assert config.start_water(_load(tmp_path, physics_suite=suite, start_water="false").raw) is False
        monkeypatch.setenv("NAMGPU_CONFIG_SET", "start_water=false")
        assert config.start_water(_load(tmp_path, physics_suite=suite).raw) is False
        monkeypatch.setenv("NAMGPU_CONFIG_SET", "")
    assert "start_water: off is neither true nor false" in config.suite_parts_refusal(_load(tmp_path, physics_suite="hrrrv5", start_water="off"))
    assert "start_water is a setting of the suites" in config.suite_parts_refusal(_load(tmp_path, start_water="false"))


def test_ruc_soil_is_laid_by_the_sources_share():
    """Land inside the source takes its nine levels (moisture up to the class's porosity), land outside keeps the four remapped
    layers, water keeps its own; the skin stays the top temperature."""
    pytest.importorskip("gpuwm")
    from types import SimpleNamespace
    from namgpu.physics import suite_column as sc
    n = 4                                                          # inside, half way, outside, water
    surf = {"isltyp": np.array([6, 6, 6, 14], np.int32), "soil_temperature": np.full((9, n), 290.0, np.float32),
            "soil_moisture": np.full((9, n), 0.30, np.float32), "liquid_moisture": np.full((9, n), 0.30, np.float32)}
    levels = {"source": "hrrr", "temperature": np.full((9, 2, 2), 300.0, np.float32), "moisture": np.full((9, 2, 2), 0.10, np.float32),
              "share": np.array([[1.0, 0.5], [0.0, 1.0]], np.float32)}
    levels["moisture"][3] = 0.9
    me = SimpleNamespace(receipt={}); tsk = np.array([305.0, 306.0, 307.0, 299.0], np.float32)
    sc.SuiteColumn._source_soil(me, surf, levels, np.array([False, False, False, True]), tsk)
    np.testing.assert_allclose(surf["soil_moisture"][0], [0.10, 0.20, 0.30, 0.30], atol=1e-6)
    np.testing.assert_allclose(surf["soil_temperature"][1], [300.0, 295.0, 290.0, 290.0], atol=1e-4)
    np.testing.assert_array_equal(surf["soil_temperature"][0], tsk)
    assert 0.3 < surf["soil_moisture"][3, 0] < 0.6                 # capped at the porosity
    np.testing.assert_array_equal(surf["soil_moisture"], surf["liquid_moisture"])
    assert "2 land points" in me.receipt["ruc_soil_start"]
