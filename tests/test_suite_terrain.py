"""CPU check: an ArWen column suite builds its terrain statistics in a nest too.

THE BREAKAGE THIS PREVENTS. hrrrv5 in a 3 km nest stopped with KeyError 'HSTDV' at the first physics call: a nest's
configfile has gwdflg false, and init-gwd-orog then builds nothing."""
from __future__ import annotations

import os

import pytest

from namgpu import config
from namgpu.config import PARM
from namgpu.nest import domain
from namgpu.physics import suites
from namgpu.physics.suite_column import LS_STATS


@pytest.mark.parametrize("name", [n for n in suites.names() if suites.row(n).get("arwen_selection")])
def test_an_arwen_suite_builds_its_terrain_in_a_nest(tmp_path, monkeypatch, name):
    from namgpu.init.init_gwd_orog import OUTPUTS
    monkeypatch.delenv("NAMGPU_GWD", raising=False)
    f = tmp_path / "nest"
    f.write_text((PARM / "nam_configfile").read_text().replace("gwdflg:", "gwdflg: false #", 1))
    monkeypatch.setenv(suites.ENV, "nam")
    assert not config.load(f).gwdflg                              # the nest's own physics: unchanged
    monkeypatch.setenv(suites.ENV, name)
    assert config.load(f).gwdflg and set(LS_STATS.values()) <= set(OUTPUTS)
    assert "phys-gwd-driver" not in str(suites.row(name)["plan"])  # the NAM's own drag stays out of the suite


@pytest.mark.parametrize("res", sorted(domain.RES_TABLE))
@pytest.mark.parametrize("name", suites.names())
def test_every_suite_in_the_configfile_the_nest_command_writes(tmp_path, monkeypatch, name, res):
    """Through the nest command's own writer at each of its resolutions: a suite whose drag reads the terrain statistics
    (an ArWen column suite, or a preset with NAMGPU_GWD=ugwp) has them built; the NAM suite keeps the nest row\x27s own switch."""
    for k in [k for k in os.environ if k.startswith("NAMGPU_")]:
        monkeypatch.delenv(k)
    for k in suites.row(name).get("env") or {}:             # a row sets these when they are unset: take them back after
        monkeypatch.setenv(k, ""); monkeypatch.delenv(k)
    g = domain.nest_grid(41.6, -95.0, 1200.0 if res >= 7 else 330.0, res)
    f = tmp_path / "nam_configfile_nest"
    domain.write_configfile(f, g, "nest", tmp_path / "static.npz")
    own = config.load(f).gwdflg
    monkeypatch.setenv(suites.ENV, name)
    row = suites.row(name)
    needs = bool(row.get("arwen_selection")) or (row.get("env") or {}).get("NAMGPU_GWD") == "ugwp"
    assert config.load(f).gwdflg == (needs or own)
    if name == "nam":
        assert own == (domain.RES_TABLE[res]["physics"] == "parent")


def test_the_nest_command_takes_a_suite(monkeypatch, capsys):
    """`woof-nam nest --physics-suite NAME` reaches the forecast it starts; an unknown name stops before anything is read."""
    from namgpu import hexdep
    from namgpu.nest import cli
    seen = {}
    monkeypatch.setenv(suites.ENV, "nam")
    monkeypatch.setattr(hexdep, "require", lambda *a, **k: None)
    monkeypatch.setattr(cli, "lead_start", lambda a, f: seen.update(suite=os.environ[suites.ENV]) or (_ for _ in ()).throw(ValueError("stop here")))
    argv = ["nest", "--center", "41.6,-95.0", "--start", "2024052118", "--out", "x"]
    assert cli.main([*argv, "--physics-suite", "hrrrv5"]) == 2 and seen == {"suite": "hrrrv5"}
    seen.clear()
    with pytest.raises(SystemExit, match="'hrrrv6' has no row"):
        cli.main([*argv, "--physics-suite", "hrrrv6"])
    assert not seen
