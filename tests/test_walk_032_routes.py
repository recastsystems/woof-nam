# SPDX-License-Identifier: Apache-2.0
"""The routes the fresh-install walk of 0.3.2 found broken, CPU only (no card).

- A nest inside the README's own 12 km run (`woof-nam nest --source parent --parent-run <a woof-nam run folder>`):
  `woof-nam run` wrote no hand-off set, the nest door refused with a false reason ("written before ...
  DATA_LICENCES"), and with --parent-credit it stopped in init-parent-start with a traceback asking for a configfile
  key the run door could not set. Now the run door writes the set on one card (--no-handoff leaves it out), the
  nest door checks the parent before any folder or stage, and takes its edges at the hours the parent wrote.
- `woof-nam run --resume` on a set `woof-nam nest` wrote named the 954 x 835 grid; it now says to resume it with the
  nest door, with the command.
- `woof-nam fetch --at` with an offset window rewrote the plain cycle's case folder (its plan and receipt).
- A refused `woof-nam run` left a run folder and OUTPUTS.json.
- `woof-nam sources` printed "edges every None h" for the parent row.
- `woof-nam adjoint-test` passed with a last line under "G3 fails: [...]".
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from namgpu import run_forecast

GRID = {"PARENT_TPH0D": 50.0, "PARENT_TLM0D": -111.0, "PARENT_WBD": -60.0, "PARENT_SBD": -40.0,
        "PARENT_DLMD": 0.126, "PARENT_DPHD": 0.108, "PARENT_IM": np.int32(954), "PARENT_JM": np.int32(835),
        "PARENT_LM": np.int32(60), "PARENT_LNSH": np.int32(5), "PARENT_LNSV": np.int32(5), "PARENT_PT": 200.0,
        "PARENT_PDTOP": 30000.0, "PARENT_DT": 25.0}


def _history(run: Path, hours, handoff=True, licences=True, start=datetime(2025, 3, 14, 12)):
    import netCDF4
    from datetime import timedelta
    run.mkdir(parents=True, exist_ok=True)
    for h in hours:
        t = start + timedelta(hours=h)
        with netCDF4.Dataset(run / f"wrfout_d01_{t:%Y-%m-%d_%H:%M:%S}", "w") as nc:
            nc.createDimension("x", 1)
            nc.createVariable("T2", "f4", ("x",))[:] = 280.0
            if handoff:
                nc.setncattr("HANDOFF", np.int32(1))
                for k, v in GRID.items():
                    nc.setncattr(k, v)
            if handoff and licences:
                nc.setncattr("START_SOURCE", "native")
                nc.setncattr("DATA_CREDIT", "NOAA/NCEP NAM analysis (public domain)")
                nc.setncattr("DATA_LICENCES", json.dumps(["start: NOAA/NCEP NAM analysis (public domain)"]))


# ---------------------------------------------------------------- the run door writes the hand-off set
def _args(**k):
    return SimpleNamespace(**{"no_handoff": False, "cards": 1, **k})


def test_the_run_door_writes_the_handoff_set_on_one_card(monkeypatch, capsys):
    monkeypatch.setenv(run_forecast.HANDOFF_ENV, run_forecast.HANDOFF_DOOR)
    line = run_forecast.handoff_choice(_args())
    assert os.environ[run_forecast.HANDOFF_ENV] == "1"
    assert "woof-nam nest --source parent --parent-run" in line and "--no-handoff" in line
    from namgpu.io import io_history_fields as ihf
    assert ihf.HANDOFF_ENV == run_forecast.HANDOFF_ENV
    assert ihf.handoff_on(SimpleNamespace(raw={})) is True          # the stock configfile has no history_handoff key


def test_no_handoff_and_several_cards_leave_it_out(monkeypatch):
    from namgpu.io import io_history_fields as ihf
    monkeypatch.setenv(run_forecast.HANDOFF_ENV, run_forecast.HANDOFF_DOOR)
    run_forecast.handoff_choice(_args(no_handoff=True))
    assert ihf.handoff_on(SimpleNamespace(raw={"history_handoff": True})) is False
    monkeypatch.setenv(run_forecast.HANDOFF_ENV, run_forecast.HANDOFF_DOOR)
    line = run_forecast.handoff_choice(_args(cards=2))
    assert os.environ[run_forecast.HANDOFF_ENV] == "0" and "--cards N writes none" in line


def test_another_door_keeps_its_configfile_choice(monkeypatch):
    """A run the nest door starts (python -m namgpu.run_forecast) is not the run door: a 3 km nest's history keeps
    its field list (the identity runs against published 0.3.1 compare it word for word)."""
    from namgpu.io import io_history_fields as ihf
    monkeypatch.delenv(run_forecast.HANDOFF_ENV, raising=False)
    assert run_forecast.handoff_choice(_args()) is None
    assert run_forecast.HANDOFF_ENV not in os.environ
    assert ihf.handoff_on(SimpleNamespace(raw={})) is False
    assert ihf.handoff_on(SimpleNamespace(raw={"history_handoff": "true"})) is True


def test_woof_nam_run_marks_itself_the_door(monkeypatch):
    from namgpu import cli
    monkeypatch.delenv(run_forecast.HANDOFF_ENV, raising=False)
    seen = {}

    def fake_main(argv):
        seen["env"] = os.environ.get(run_forecast.HANDOFF_ENV)
        return 0
    monkeypatch.setattr(run_forecast, "main", fake_main)
    assert cli.main(["run", "--help-not-parsed"]) == 0
    assert seen["env"] == run_forecast.HANDOFF_DOOR


def test_run_help_names_no_handoff(capsys):
    with pytest.raises(SystemExit):
        run_forecast.main(["--help"])
    assert "--no-handoff" in capsys.readouterr().out


# ---------------------------------------------------------------- the nest door's parent checks
def test_a_parent_without_the_set_is_refused_truly_before_any_folder(tmp_path):
    from namgpu.nest import cli
    run = tmp_path / "runs" / "2025-03-14_12z"
    _history(run, range(0, 13), handoff=False)
    with pytest.raises(SystemExit) as e:
        cli.parent_edge_hours(run, datetime(2025, 3, 14, 12), 12)
    msg = str(e.value)
    assert "carries no nest hand-off set" in msg and "`woof-nam run` on one card writes it by default" in msg, msg
    assert "written before" not in msg and "history_handoff" not in msg and "\n" not in msg
    out = tmp_path / "runs" / "n3p"
    with pytest.raises(SystemExit) as e:
        cli.main(["nest", "--source", "parent", "--parent-run", str(run), "--center", "38.5N,91W", "--size-km", "1000",
                  "--res-km", "3", "--start", "2025031412", "--hours", "12", "--out", str(out)])
    assert "carries no nest hand-off set" in str(e.value)
    assert not out.exists()


def test_the_credit_refusal_says_what_is_missing(tmp_path):
    from namgpu.nest import cli
    run = tmp_path / "p"
    _history(run, [0], handoff=True, licences=False)
    with pytest.raises(SystemExit) as e:
        cli.parent_credit(run)
    msg = str(e.value)
    assert "carries the hand-off set but no start-source attribution" in msg and "--parent-credit" in msg
    assert "written before" not in msg
    _history(run, [0], handoff=True, licences=True)
    assert cli.parent_credit(run)["source"] == "native"


def test_the_edges_come_every_hour_the_parent_wrote(tmp_path):
    from namgpu.nest import cli
    hourly, three = tmp_path / "h", tmp_path / "t"
    _history(hourly, range(0, 13))
    _history(three, range(0, 13, 3))
    e1 = cli.parent_edge_hours(hourly, datetime(2025, 3, 14, 12), 12)
    assert e1["step_h"] == 1 and e1["times"] == 13 and "edges every 1 h" in e1["line"]
    e3 = cli.parent_edge_hours(three, datetime(2025, 3, 14, 12), 12)
    assert e3["step_h"] == 3 and e3["times"] == 5
    with pytest.raises(SystemExit) as e:
        cli.parent_edge_hours(three, datetime(2025, 3, 14, 12), 12, hourly=True)
    assert "every hour" in str(e.value)
    with pytest.raises(SystemExit) as e:
        cli.parent_edge_hours(hourly, datetime(2025, 3, 14, 12), 24)
    assert "has no 2025-03-15_01" in str(e.value)


def test_fetch_parent_reads_the_doors_spacing(tmp_path):
    from namgpu.nest import cli
    run = tmp_path / "h"
    _history(run, range(0, 7))
    cfg = SimpleNamespace(raw={"boco_interval_h": 1})
    r = cli.fetch_parent(datetime(2025, 3, 14, 12), tmp_path / "case", 6, cfg, SimpleNamespace(parent_run=run))
    assert r["failed"] == []
    (run / "wrfout_d01_2025-03-14_13:00:00").unlink()
    r = cli.fetch_parent(datetime(2025, 3, 14, 12), tmp_path / "case", 6, cfg, SimpleNamespace(parent_run=run))
    assert r["failed"] and "13:00:00" in r["failed"][0]


# ---------------------------------------------------------------- run --resume on a nest's set
def test_run_resume_on_a_nest_set_names_the_nest_door(tmp_path):
    door = tmp_path / "runs" / "r12y"
    (door / "run" / "restart").mkdir(parents=True)
    (door / "nam_configfile_box12").write_text("im: 358\n")
    argv = ["nest", "--center", "38N,95W", "--size-km", "5000", "--res-km", "12", "--source", "gfs", "--start",
            "2025031412", "--hours", "12", "--restart-every", "3h", "--out", str(door)]
    (door / "nest-receipt.json").write_text(json.dumps({"argv": argv}))
    meta = {"configfile": str(door / "nam_configfile_box12"), "out": str(door / "run")}
    why = run_forecast.nest_set_refusal(door / "run" / "restart", meta)
    assert why.startswith("woof-nam run: refused: --resume ") and "written by woof-nam nest" in why
    assert "woof-nam nest --center 38N,95W" in why and why.endswith(f"--resume {door / 'run' / 'restart'}")
    assert "954 x 835" not in why
    stock = {"configfile": "/x/namgpu/parm/nam_configfile", "out": str(tmp_path / "runs" / "qs")}
    assert run_forecast.nest_set_refusal(tmp_path / "runs" / "qs" / "restart", stock) is None


# ---------------------------------------------------------------- fetch --at with an offset window
def test_an_offset_window_gets_its_own_case_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMGPU_ROOT", str(tmp_path))
    from namgpu.init import init_fetch_case as f
    start = datetime(2025, 3, 14, 12)
    plan = {"offset_h": 2.0, "wanted": datetime(2025, 3, 14, 14)}
    d = f.case_folder(None, start, 0, "--at", plan)
    assert d.name == "2025-03-14_12z-at-2025031414" and d.name[:14] == "2025-03-14_12z"
    assert f.case_folder(None, start, 0, "--cycle", None).name == "2025-03-14_12z"
    assert f.case_folder(None, start, 0, "--at", {"offset_h": 0.0, "wanted": start}).name == "2025-03-14_12z"
    from namgpu import domains
    assert domains.start_of(d) == start


# ---------------------------------------------------------------- a refused run leaves nothing behind
def test_a_refused_run_writes_no_folder_and_no_outputs_list(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMGPU_ROOT", str(tmp_path))
    monkeypatch.delenv("NAMGPU_RANK", raising=False)
    (tmp_path / "cases" / "2026-01-23_12z").mkdir(parents=True)
    monkeypatch.setattr(run_forecast, "memory_check", lambda a: 3)
    rc = run_forecast.main(["--case", "2026-01-23_12z", "--source", "gfs", "--hours", "1", "--out",
                            str(tmp_path / "r")])
    assert rc == 3
    assert not (tmp_path / "r").exists()


# ---------------------------------------------------------------- the small lines
def test_sources_says_the_parent_edges_in_words(capsys):
    from namgpu import sources_cmd
    sources_cmd.main([])
    out = capsys.readouterr().out
    assert "None h" not in out
    assert "edges every hour the parent wrote" in [l for l in out.splitlines() if l.startswith("parent")][0]


def test_adjoint_test_last_line_names_the_known_limit():
    from namgpu.ad import _door_test as d
    v = {"G3_fail": ["1-step smooth T"], "G3_gross": []}
    line = d.final_line(v, True, False)
    assert line.startswith("  exit 0: pass") and "documented limit" in line and "1-step smooth T" in line
    assert "fails" not in line.split("--strict")[0]
    assert d.final_line({"G3_fail": [], "G3_gross": []}, True, False).startswith("  exit 0: pass")
    assert d.final_line({"G3_fail": ["x"], "G3_gross": ["x"]}, False, False).startswith("  exit 1: FAIL")


# ---------------------------------------------------------------- the parent column of a parent nest's sheets
def test_parent_panels_take_a_western_frame():
    """A nest from a parent run rendered its parent panels with maps.render(["--bounds", "-95.6,-84.2,33.9,43.1", ...]):
    argparse read the negative west edge as an option and the sheets stage ended with rc 2 (the door with rc 5), on
    every parent nest west of Greenwich. The frame goes as one argument now."""
    import inspect
    from namgpu.io import io_referee_sheets, maps
    src = inspect.getsource(io_referee_sheets)
    assert '"--bounds", maps.bounds_arg(fr_)' not in src and '"--bounds", maps.bounds_arg(frame)' not in src
    assert src.count('"--bounds=" + maps.bounds_arg(') == 2
    a = maps._parse(["x.nc", "--out", "o", "--bounds=" + maps.bounds_arg((-95.6, -84.2, 33.9, 43.1))])
    assert a.bounds == "-95.6,-84.2,33.9,43.1"
    with pytest.raises(SystemExit):
        maps._parse(["x.nc", "--out", "o", "--bounds", maps.bounds_arg((-95.6, -84.2, 33.9, 43.1))])
