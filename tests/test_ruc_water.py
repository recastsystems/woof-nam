"""The soil water of a start on RUC's soils (namgpu/init/ruc_water.py)."""
from types import SimpleNamespace

import numpy as np
import pytest

from namgpu import config
from namgpu.init import ruc_water, sources

RUC_SUITES = ("hrrrv5", "rapv5", "hrrr_next")


@pytest.fixture(autouse=True)
def _plain(monkeypatch):
    for k in ("NAMGPU_AS_RELEASE", "NAMGPU_PHYSICS_SUITE", "NAMGPU_CONFIG_SET"):
        monkeypatch.delenv(k, raising=False)


def test_on_for_the_suites_with_ruc_and_off_as_in_0_3_5(monkeypatch):
    for suite in RUC_SUITES:
        assert config.start_soil_rescaled({"physics_suite": suite})
        assert not config.start_soil_rescaled({"physics_suite": suite, "start_soil_rescaled": "false"})
    assert not config.start_soil_rescaled({"physics_suite": "nam"}) and not config.start_soil_rescaled({"physics_suite": "woof-nam-next-12km"})
    with pytest.raises(ValueError, match="neither true nor false"):
        config.start_soil_rescaled({"physics_suite": "hrrrv5", "start_soil_rescaled": "maybe"})
    monkeypatch.setenv("NAMGPU_AS_RELEASE", "0.3.5")
    assert not config.start_soil_rescaled({"physics_suite": "hrrrv5"})
    assert config.start_soil_rescaled({"physics_suite": "hrrrv5", "start_soil_rescaled": "true"})


def test_every_source_with_soil_names_its_land_model():
    for name, row in sources.SOURCES.items():
        if "start_from" in row or row["kind"] == "nam_history":
            assert "soil_model" not in row, name       # its soil is another row's, or a parent run's of no known land model
        else:
            assert row["soil_model"] in ("noah", "htessel", "ruc"), name


def test_the_water_is_what_gpuwms_function_gives():
    """ECMWF's water falls by about a third on loam; Noah's rises on dry loam and falls on wet; RUC's own is not touched."""
    remap = pytest.importorskip("gpuwm.ingest.land_state").soil_moisture_index_remap
    soil, land = np.array([[6, 6], [3, 14]]), np.array([[True, True], [True, False]])
    water = np.broadcast_to(np.array([[0.15, 0.30], [0.25, 1.0]]), (4, 2, 2)).copy()
    lat, lon = np.full((2, 2), 41.6), np.full((2, 2), -95.0)
    for model, given in (("noah", {}), ("htessel", dict(latitude=lat, longitude=lon, source_spacing_deg=(0.25, 0.25)))):
        got, record = ruc_water.on_rucs_soils(water, soil, land, model, lat, lon, (0.25, 0.25))
        np.testing.assert_array_equal(got, np.asarray(remap(water, soil, source_model=model, target_model="ruc", land=land, **given)[0], np.float32))
        assert record["cells_converted"] == 3 and (got[:, 1, 1] == 1.0).all()
        if model == "noah":
            assert got[0, 0, 0] > 0.18 and got[0, 0, 1] < 0.30
        else:
            assert (got[0][land] < water[0][land]).all()


def test_the_suite_lays_it_on_land_and_keeps_the_frozen_share():
    water4, liquid4 = np.full((4, 3), 0.4, np.float32), np.full((4, 3), 0.4, np.float32)
    liquid4[:, 1] = 0.1
    total, liquid = ruc_water.lay(water4, liquid4, np.array([False, False, True]), np.full((4, 3), 0.2, np.float32))
    np.testing.assert_allclose(total[0], [0.2, 0.2, 0.4]); np.testing.assert_allclose(liquid[0], [0.2, 0.05, 0.4])


def test_nothing_is_added_where_the_suite_does_not_ask():
    raw = {"SOILW": np.zeros((4, 1, 1), np.float32)}
    ruc_water.add(SimpleNamespace(cfg=SimpleNamespace(raw={"physics_suite": "nam"}), tables={}), raw, "gfs", sources.SOURCES["gfs"])
    assert list(raw) == ["SOILW"]
    ruc_water.add(SimpleNamespace(cfg=SimpleNamespace(raw={"physics_suite": "hrrr_next"}), tables={}), raw, "hrrr", sources.SOURCES["hrrr"])
    assert raw[ruc_water.RAW] is raw["SOILW"]
