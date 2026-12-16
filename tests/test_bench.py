"""woof-nam bench: the recipes parse and match docs/benchmarks.md, and the report reads recorded receipts. CPU only.

What it prevents: a recipe that does not load (a key missing, a door or command that does not exist), a recipe the
docs do not list (or a docs row with no recipe), and a report figure that is not what the receipt says (a warm step
taken over the wrong hour lines, a forecast time without the filter or the last history frames, a run with an error
printed as a result)."""
from __future__ import annotations

import json
import pathlib
import re
import shlex

import pytest

from namgpu import bench, cli

PKG = pathlib.Path(bench.__file__).resolve().parents[1]
DOCS = PKG.parent / "docs" / "benchmarks.md"
DATA = pathlib.Path(__file__).resolve().parent / "data" / "bench"


def test_every_recipe_loads_and_its_commands_are_doors():
    names = [f.stem for f in bench.recipe_files()]
    assert names == ["conus12-24h", "conus12-84h", "nest3km-24h"]
    for n in names:
        r = bench.load(n)
        assert r["door"] in bench.DOORS and len(r["grid"]) == 3
        cmds = bench.commands(r, "runs/x", hours=2)
        assert cmds["run"][:2] == ["woof-nam", r["door"]]
        assert "2" in cmds["run"] and "runs/x" in cmds["run"]          # {hours} and {out} filled
        for k in ("fetch", "run"):
            if cmds[k]:
                assert cmds[k][0] == "woof-nam" and cmds[k][1] in cli.COMMANDS, (n, k)
        assert cmds["prepare"][1:] == ["-m", "namgpu.kernels", "warm"]


def test_recipes_and_docs_table_match_both_ways():
    text = DOCS.read_text(encoding="utf-8")
    rows = set(re.findall(r"^\| `([a-z0-9-]+)` \|", text, re.M))
    assert rows == {f.stem for f in bench.recipe_files()}
    for f in bench.recipe_files():
        r = bench.load(f)
        row = next(ln for ln in text.splitlines() if ln.startswith(f"| `{r['name']}` |"))
        assert " x ".join(str(x) for x in r["grid"]) in row and f"| {r['hours']} |" in row, row


def test_a_recipe_file_with_a_key_missing_is_refused(tmp_path):
    p = tmp_path / "x.toml"
    p.write_text('name = "x"\ntitle = "t"\n')
    with pytest.raises(ValueError, match="keys missing"):
        bench.load(p)


def test_bench_is_a_command():
    assert cli.COMMANDS["bench"][0] == "namgpu.bench"


def test_report_of_a_recorded_24h_receipt():
    """A 24 h run of the 12 km parent with the 0.3.2 defaults on a 96 GB card, before the receipt had a bench
    block: the figures come from its fields."""
    fr = json.loads((DATA / "conus12-24h-forecast-receipt.json").read_text())
    f = bench.figures({"forecast": fr})
    assert f["steps"] == 3456 and f["mean_dt_s"] == 25.0 and f["dt_s"] == 25.0
    assert f["warm_step_ms"] == round((531.7 - 24.9) / (3456 - 144) * 1e3, 1)       # hour 1 to hour 24
    assert f["forecast_s"] == 535.04 and f["history_drain_s"] is None
    assert f["forecast_and_output_min"] == round(535.04 / 60, 3)
    assert f["times_real_time"] == round(86400 / 535.04, 1)
    assert f["memory_path"] == "full" and f["grid"] == [954, 835, 60] and f["layout"] == "1 card"
    assert f["pool_reserved_high_gib"] == 56.129
    lines = bench.report_lines(f)
    assert any(ln.startswith("steps ") and "3,456" in ln for ln in lines)
    assert not any(ln.startswith("NOT A RESULT") for ln in lines)


def test_report_counts_the_filter_and_the_last_frames_and_flags_an_error():
    fr = json.loads((DATA / "conus12-24h-forecast-receipt.json").read_text())
    fr.update(tdfi_s=70.0, history_drain_s=5.0)
    f = bench.figures({"forecast": fr})
    assert f["forecast_and_output_min"] == round((70.0 + 535.04 + 5.0) / 60, 3)
    fr["error"] = "RuntimeError: x"
    assert bench.report_lines(bench.figures({"forecast": fr}))[-1].startswith("NOT A RESULT")


@pytest.mark.parametrize("name", sorted(p.name for p in DATA.glob("*-bench-receipts.json")))
def test_report_of_a_recorded_bench_run(name):
    """A run of a recipe through `woof-nam bench run` at home: the receipt's bench block is read."""
    rc = json.loads((DATA / name).read_text())
    f = bench.figures(rc)
    b = rc["forecast"]["bench"]
    assert f["package"]["version"] == b["package"]["version"]
    assert f["card"]["compute_capability"] == b["card"]["compute_capability"]
    assert f["history_files"] == b["history_files"] and f["history_bytes"] == b["history_bytes"]
    assert f["switches"] == b["switches"]["env"]
    assert f["bench_stages"] == rc["bench"]["stages"]
    assert f["steps"] == rc["forecast"]["steps_done"] - int(round(float(rc["forecast"].get("resumed_at_fhr") or 0)
                                                                  * 3600 / rc["forecast"]["dt"]))
    assert f["warm_step_ms"] is not None and f["times_real_time"] > 0
    text = "\n".join(bench.report_lines(f))
    assert b["card"]["name"] in text and not text.splitlines()[-1].startswith("NOT A RESULT")


def test_show_prints_the_commands(capsys):
    assert bench.main(["show", "conus12-84h", "--out", "runs/b"]) == 0
    out = capsys.readouterr().out
    assert "woof-nam fetch --cycle 2024052100 --hours 84" in out
    assert "woof-nam run --case 2024-05-21_00z --source native --hours 84 --out runs/b --no-maps" in out
    assert "woof-nam bench report runs/b" in out
    assert shlex.split(out.splitlines()[-1])[:3] == ["report", "woof-nam", "bench"]
