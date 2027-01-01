"""The soil a run with RUC writes into its history, and what a nest inside that run is told about it."""
from types import SimpleNamespace

import numpy as np
import pytest

from namgpu.init import ruc_water
from namgpu.io import io_history_fields
from namgpu.physics.suite_column import SuiteColumn


@pytest.fixture(autouse=True)
def _plain(monkeypatch):
    for k in ("NAMGPU_AS_RELEASE", "NAMGPU_PHYSICS_SUITE", "NAMGPU_LSM"):
        monkeypatch.delenv(k, raising=False)


def _column():
    st = {"SM": np.array([[0.0, 0.0, 1.0]], np.float32), "CMC": np.zeros((1, 3), np.float32),
          **{k: np.full((4, 1, 3), 9.0, np.float32) for k in ("SMC", "STC", "SH2O")}}
    return SimpleNamespace(cp=np, ctx=SimpleNamespace(st=st)), st


def test_the_history_follows_rucs_soil(monkeypatch):
    """A profile that is a straight line in depth gives each layer its value at the layer's centre; water keeps the start's."""
    depth = np.array([0.0, 0.01, 0.04, 0.10, 0.30, 0.60, 1.00, 1.60, 3.00], np.float32)
    line = (280.0 + 2.0 * depth)[:, None, None] * np.ones((1, 1, 4), np.float32)           # a tile filled up by one column
    f = {"tslb": line, "smois": np.full((9, 1, 4), 0.3, np.float32), "sh2o": np.full((9, 1, 4), 0.2, np.float32),
         "canwat": np.full((1, 4), 0.5, np.float32)}
    sc, st = _column()
    SuiteColumn._soil(sc, f, 0, 3)
    np.testing.assert_allclose(st["STC"][:, 0, 0], 280.0 + 2.0 * np.array([0.05, 0.25, 0.70, 1.50]), atol=2e-3)
    np.testing.assert_allclose(st["SMC"][:, 0, 1], 0.3, atol=1e-6)
    np.testing.assert_allclose(st["SH2O"][:, 0, 1], 0.2, atol=1e-6)
    np.testing.assert_allclose(st["CMC"][0], [5e-4, 5e-4, 0.0])
    assert all((st[k][:, 0, 2] == 9.0).all() for k in ("SMC", "STC", "SH2O"))
    monkeypatch.setenv("NAMGPU_AS_RELEASE", "0.3.5")
    sc, st = _column()
    SuiteColumn._soil(sc, f, 0, 3)
    assert (st["STC"] == 9.0).all() and not st["CMC"].any()


def test_the_first_frame_holds_the_suites_water():
    """The frame of the start is written before the first physics call; a nest beside a live parent begins from it."""
    fields = {"SM": np.array([[0.0, 0.0, 1.0]], np.float32), "SICE": np.zeros((1, 3), np.float32),
              "SMC": np.full((4, 1, 3), 0.4, np.float32), "SH2O": np.full((4, 1, 3), 0.1, np.float32)}
    ctx = SimpleNamespace(st=SimpleNamespace(fields=fields), tables={})
    ruc_water.show(ctx, np)
    assert (fields["SMC"] == np.float32(0.4)).all()
    ctx.tables[ruc_water.TABLE] = np.full((4, 1, 3), 0.2, np.float32)
    ruc_water.show(ctx, np)
    np.testing.assert_allclose(fields["SMC"][0, 0], [0.2, 0.2, 0.4]); np.testing.assert_allclose(fields["SH2O"][0, 0], [0.05, 0.05, 0.1])


def test_a_history_names_the_land_model_of_its_soil(monkeypatch):
    """A nest with RUC inside a run with the NAM's Noah places that water on RUC's soils; inside a run with RUC it takes it as it is."""
    said = lambda suite: io_history_fields._soil_model(SimpleNamespace(cfg=SimpleNamespace(raw={"physics_suite": suite})))
    assert [said(s) for s in ("nam", "hrrrv5", "hrrr_next")] == [{"SOIL_MODEL": m} for m in ("noah", "ruc", "ruc")]
    monkeypatch.setenv("NAMGPU_LSM", "ruc")
    assert said("nam") == {"SOIL_MODEL": "ruc"}
    monkeypatch.setenv("NAMGPU_AS_RELEASE", "0.3.5")
    assert said("nam") == {}
