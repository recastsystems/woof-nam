"""The adjoint's step-schedule refusal (namgpu.ad.suite.step_problems), CPU only.

A plain 3 km nest's configfile runs nprecip=2 (and nphs=2, nrads=nradl=192). Before this check,
``woof-nam adjoint-test --suite nam-default`` on such a nest with NAMGPU_CONFIG_SET=convection=none recorded until
the step launched ``cltend`` and stopped with a MissingAdjoint traceback. Now the door refuses before recording,
naming each setting and the NAMGPU_CONFIG_SET that runs."""
from types import SimpleNamespace

import pytest

from namgpu import config
from namgpu.ad import suite

PLAIN = dict(nphs=2, nprecip=2, nrads=192, nradl=192, idtad=2, idtadt=1)


def _cfg(**kw):
    base = dict(shortwave="rrtm", longwave="rrtm", turbulence="myj", sfc_layer="myj", land_surface="noah",
                microphysics="fer_hires", convection="none", gwdflg=True,
                nphs=1, nprecip=1, nrads=1, nradl=1, idtad=1, idtadt=1)
    base.update(kw)
    return SimpleNamespace(**base)


def test_gate_schedule_passes():
    assert suite.step_problems(_cfg()) == []


def test_plain_nest_schedule_is_named():
    bad = suite.step_problems(_cfg(**PLAIN))
    text = "\n".join(bad)
    assert any(b.startswith("nprecip=2") and "cltend" in b and "no adjoint" in b for b in bad)
    for key in ("nphs", "nrads", "nradl", "idtad"):
        assert f"{key}=" in text
    assert "idtadt=" not in text          # 1 there: not named


def test_check_refuses_before_recording(monkeypatch):
    from namgpu import parallel, state
    monkeypatch.setattr(parallel, "get", lambda ctx: None)
    monkeypatch.setattr(state, "fit_on", lambda: False)
    ctx = SimpleNamespace(cfg=_cfg(**PLAIN))
    for name in ("nam-default", "covered"):
        with pytest.raises(suite.UnsupportedSuite) as e:
            suite.check(ctx, name)
        assert "cltend" in str(e.value)
    with pytest.raises(suite.UnsupportedSuite) as e:
        suite.check(ctx, "nam-default")
    assert f"NAMGPU_CONFIG_SET={suite.CONFIG_SET_NAM_DEFAULT}" in str(e.value)
    suite.check(SimpleNamespace(cfg=_cfg()), "nam-default")


@pytest.mark.parametrize("name, value", [("nam-default", suite.CONFIG_SET_NAM_DEFAULT),
                                         ("covered", suite.CONFIG_SET)])
def test_printed_config_set_satisfies_the_check(name, value):
    """The NAMGPU_CONFIG_SET each refusal prints, applied over a plain nest's settings, passes the check."""
    over = dict(kv.split("=", 1) for kv in value.split(","))
    cfg = _cfg(**PLAIN)
    if name == "covered":
        cfg = _cfg(**PLAIN, shortwave="rrtmgp", longwave="rrtmgp", turbulence="ysu", sfc_layer="sfclayrev")
    for k, v in over.items():
        setattr(cfg, k, int(v) if v.isdigit() else v)
    assert suite.step_problems(cfg) == []
    assert suite.problems(cfg, name) == []
    assert config.CONFIG_SET_ENV == "NAMGPU_CONFIG_SET"


def test_gwdflg_on_over_a_state_without_drag_fields_is_named():
    from namgpu.physics.gwd.phys_gwd_driver import _TERRAIN2
    plain = SimpleNamespace(fields={"T": 0, "HSTDV": 0})
    bad = suite.gwd_problems(_cfg(gwdflg=True), plain)
    assert len(bad) == 1 and "HCNVX" in bad[0] and "gwdflg=false" in bad[0]
    assert suite.gwd_problems(_cfg(gwdflg=False), plain) == []
    assert suite.gwd_problems(_cfg(gwdflg=".true."), SimpleNamespace(fields={n: 0 for n in _TERRAIN2})) == []
    assert suite.gwd_problems(_cfg(gwdflg=True), None) == []


def test_check_names_gwdflg_before_recording(monkeypatch):
    from namgpu import parallel, state
    monkeypatch.setattr(parallel, "get", lambda ctx: None)
    monkeypatch.setattr(state, "fit_on", lambda: False)
    ctx = SimpleNamespace(cfg=_cfg(gwdflg=True), st=SimpleNamespace(fields={"T": 0}))
    with pytest.raises(suite.UnsupportedSuite) as e:
        suite.check(ctx, "nam-default")
    assert "gravity-wave drag" in str(e.value)
