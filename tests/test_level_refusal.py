"""CPU check: a number of levels the NAM's 60-level schemes cannot hold is refused by name before anything is read.

THE BREAKAGE THIS PREVENTS. lm 40 with the BMJ convection or the NAM's mountain drag on used to stop at the first physics
call, after the download, the whole start and the boundary files."""
from __future__ import annotations

import pytest

from namgpu import config, run_forecast
from namgpu.config import PARM


def _file(tmp_path, **keys):
    lines = []
    for ln in (PARM / "nam_configfile").read_text().splitlines():
        k = ln.split(":")[0].strip()
        lines.append(f"{k}: {keys.pop(k)}" if k in keys else ln)
    f = tmp_path / "nam_configfile_x"
    f.write_text("\n".join(lines + [f"{k}: {v}" for k, v in keys.items()]) + "\n")
    return f


@pytest.mark.parametrize("keys,names", [
    ({"lm": 60}, ()), ({"lm": 40}, ("BMJ", "mountain drag")), ({"lm": 50, "gwdflg": "false"}, ("BMJ",)),
    ({"lm": 50, "convection": "none"}, ("mountain drag",)), ({"lm": 40, "convection": "none", "gwdflg": "false"}, ())])
def test_what_is_refused(tmp_path, monkeypatch, keys, names):
    for k in ("NAMGPU_GWD", "NAMGPU_PHYSICS_SUITE", "NAMGPU_CONVECTION"):
        monkeypatch.delenv(k, raising=False)
    why = config.level_refusal(config.load(_file(tmp_path, **keys)))
    assert bool(why) == bool(names)
    for n in ("BMJ", "mountain drag"):
        assert (n in why) == (n in names)


def test_run_refuses_before_it_reads_the_case(tmp_path, monkeypatch):
    import types
    real = config.load
    monkeypatch.setattr(config, "load", lambda *a, **k: real(_file(tmp_path, lm=40)))
    monkeypatch.setattr(run_forecast, "missing_case_folder",
                        lambda *a: pytest.fail("the case folder was asked for before the levels were refused"))
    with pytest.raises(SystemExit, match="refused: 40 levels with the BMJ"):
        run_forecast.main(["--case", "2026-12-27_06z", "--source", "gfs", "--hours", "1", "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()
