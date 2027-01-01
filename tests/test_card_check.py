"""The forecast estimate needs only the packaged configuration tables."""
import os
import re

import pytest

from namgpu import compact, run_forecast
from namgpu.nest import domain
from namgpu.physics import suites


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for key in ("NAMGPU_COMPACT", "NAMGPU_MEMORY_PATH", "NAMGPU_SCRATCH_ARENA", "NAMGPU_CONFIGFILE",
                "NAMGPU_CONFIG_SET", "NAMGPU_ROW_WINDOW", "NAMGPU_RRTM_ROWS", "NAMGPU_FAST_MATH",
                "NAMGPU_MP", "NAM_CARDS", domain.TILE_ENV, suites.ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(domain, "sm_threads", lambda *a: pytest.fail("offline check queried a card"))
    monkeypatch.setattr(domain, "free_gib", lambda *a: pytest.fail("offline check queried a card"))
    monkeypatch.setattr(run_forecast, "memory_check", lambda *a: pytest.fail("started a forecast"))


def _visible(monkeypatch, free):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setattr(domain, "free_gib", lambda i: {"3": free}[i])
    monkeypatch.setattr(domain, "card_total_gib", lambda i: 32.0)
    monkeypatch.setattr(domain, "sm_threads", lambda i: 170 * 1536)


def _run(*args):
    return run_forecast.main(["--check", "--source", "gfs", *args])


def test_offline_without_case_or_exporter(tmp_path, capsys):
    assert _run("--hours", "84", "--out", str(tmp_path / "absent"), "--products") == 0
    text = capsys.readouterr().out
    assert "954 x 835 x 60" in text and "84 h" in text
    assert "unavailable" in text and "fit" in text and "compact" in text
    assert "compute time" in text and "GiB/card" in text
    assert all(word in text for word in ("start", "step", "radiation", "GRIB2", "nest"))
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("column", [False, True])
def test_compact_when_free_memory_is_tight(monkeypatch, capsys, column):
    peak = compact.peak_gib(column)
    _visible(monkeypatch, peak + 0.5)
    args = []
    if column:
        name = next(n for n in suites.names() if suites.row(n).get("pool"))
        args = ["--physics-suite", name]
    assert _run("--hours", "6", *args) == 0
    out = capsys.readouterr().out
    assert "compact" in out and f"peak {peak:.2f} GiB/card" in out
    assert ("Column physics" in out) == column
    assert suites.ENV not in os.environ and "NAMGPU_COMPACT" not in os.environ
    _visible(monkeypatch, peak - 0.25)
    assert _run(*args) == 3
    assert "shortfall 0.25 GiB" in capsys.readouterr().err


def test_large_card_time_scales_with_steps(monkeypatch, capsys):
    _visible(monkeypatch, 31.5)

    def time(hours):
        assert _run("--hours", str(hours), "--filter", "off") == 0
        out = capsys.readouterr().out
        assert "fit" in out and "compact" not in out and "0 filter steps" in out
        return int(re.search(r"compute time (\d+) s", out).group(1))

    t = time(6)
    assert t > 0 and time(84) == pytest.approx(14 * t, abs=7)


def test_other_domain_uses_existing_model_offline(capsys):
    assert _run("--domain", "conus7p6", "--hours", "1") == 0
    out = capsys.readouterr().out
    assert "723 x 581" in out and "NAMGPU_RRTM_ROWS 32" in out and "compact" not in out
    assert "NAMGPU_CONFIGFILE" not in os.environ


def test_missing_probe_and_invalid_duration(monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    def unavailable(index):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(domain, "free_gib", unavailable)
    assert _run() == 0
    assert "unavailable" in capsys.readouterr().out
    assert _run("--hours", "nan") == 2
    assert "--hours" in capsys.readouterr().err


def test_compact_output_estimate_tracks_schedule(monkeypatch, capsys):
    _visible(monkeypatch, 15.5)
    assert _run("--hours", "84", "--products") == 0
    out = capsys.readouterr().out
    assert "history files 85   GRIB2 files 85" in out
    assert "Nest handoff included" in out and "after forecast" in out
    assert "pinned host" in out
    assert _run("--hours", "84", "--no-handoff", "--write", "0,6") == 0
    sparse = capsys.readouterr().out
    assert "GRIB2 files 0" in sparse and "Nest handoff included" not in sparse
    def total(text):
        return int(re.search(r"including scheduled history and GRIB2 (\d+) s", text).group(1))
    assert total(sparse) < total(out)
