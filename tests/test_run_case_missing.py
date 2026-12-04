"""`woof-nam run --case X` with no case folder X stops in one line that names the fetch, before any card or init
work (it stopped in the init with a 35-line traceback). CPU only, no card."""
import pytest

from namgpu import run_forecast


def test_missing_case_folder_stops_in_one_line(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMGPU_ROOT", str(tmp_path))
    monkeypatch.delenv("NAMGPU_RANK", raising=False)
    monkeypatch.setattr(run_forecast, "memory_check", lambda a: pytest.fail("reached the memory check"))
    with pytest.raises(SystemExit) as e:
        run_forecast.main(["--case", "2026-01-23_12z", "--source", "gfs", "--hours", "1", "--out", str(tmp_path / "r")])
    msg = str(e.value)
    assert msg.startswith(f"woof-nam run: no case folder {tmp_path / 'cases' / '2026-01-23_12z'}; fetch it first:"), msg
    assert "woof-nam fetch --cycle 2026012312 --hours 1 --case-dir " in msg and msg.endswith(" --source gfs"), msg
    assert "\n" not in msg
    assert not (tmp_path / "r").exists()


def test_an_existing_case_folder_goes_on(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMGPU_ROOT", str(tmp_path))
    monkeypatch.delenv("NAMGPU_RANK", raising=False)
    (tmp_path / "cases" / "2026-01-23_12z").mkdir(parents=True)

    class Reached(Exception):
        pass

    def stop(a):
        raise Reached
    monkeypatch.setattr(run_forecast, "memory_check", stop)
    with pytest.raises(Reached):
        run_forecast.main(["--case", "2026-01-23_12z", "--source", "gfs", "--hours", "1", "--out", str(tmp_path / "r")])

def test_part_hours_ask_for_whole_fetch_hours(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMGPU_ROOT", str(tmp_path))
    monkeypatch.delenv("NAMGPU_RANK", raising=False)
    monkeypatch.setattr(run_forecast, "memory_check", lambda a: pytest.fail("reached the memory check"))
    with pytest.raises(SystemExit) as e:
        run_forecast.main(["--case", "2026-01-23_12z", "--hours", "2.5", "--out", str(tmp_path / "r")])
    assert " --hours 3 --case-dir " in str(e.value) and not str(e.value).endswith("--source native"), str(e.value)


def _no_terrain(tmp_path, monkeypatch):
    """A fresh account with no geography anywhere: what the public CI runner and a new README install have."""
    for k in ("NAMGPU_GEOG", "WPS_GEOG", "GPUWM_WPS_GEOG", "NAMGPU_GWD_DEM", "NAMGPU_PREFLIGHT_DONE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GPUWM_CASE_DATA_ROOT", str(tmp_path / "home" / ".local" / "share" / "gpuwm"))
    from namgpu.init import init_gwd_orog as gwd
    with pytest.raises(FileNotFoundError):
        gwd.terrain_source()


def test_refusal_order_no_case_folder_and_no_terrain_names_the_case_fetch(tmp_path, monkeypatch):
    """Breakage it prevents (0.3.1 c7, public CI red): the terrain refusal ran before the case-folder check, so a
    user with neither was told to fetch the geography and not the case."""
    monkeypatch.setenv("NAMGPU_ROOT", str(tmp_path))
    monkeypatch.delenv("NAMGPU_RANK", raising=False)
    _no_terrain(tmp_path, monkeypatch)
    monkeypatch.setattr(run_forecast, "memory_check", lambda a: pytest.fail("reached the memory check"))
    with pytest.raises(SystemExit) as e:
        run_forecast.main(["--case", "2026-01-23_12z", "--source", "gfs", "--hours", "1", "--out", str(tmp_path / "r")])
    msg = str(e.value)
    assert msg.startswith("woof-nam run: no case folder "), msg
    assert "fetch-geog" not in msg and "\n" not in msg, msg


def test_refusal_order_case_folder_and_no_terrain_names_fetch_geog(tmp_path, monkeypatch):
    """With the case folder there and the card check passed, no terrain stops in one line naming woof-nam fetch-geog,
    before the static build (and so before the GRIB2 follower and the start)."""
    monkeypatch.setenv("NAMGPU_ROOT", str(tmp_path))
    monkeypatch.delenv("NAMGPU_RANK", raising=False)
    _no_terrain(tmp_path, monkeypatch)
    (tmp_path / "cases" / "2026-01-23_12z").mkdir(parents=True)
    monkeypatch.setattr(run_forecast, "memory_check", lambda a: 0)
    from namgpu import domains
    monkeypatch.setattr(domains, "ensure_static", lambda *a, **k: pytest.fail("reached the static build"))
    with pytest.raises(SystemExit) as e:
        run_forecast.main(["--case", "2026-01-23_12z", "--source", "gfs", "--hours", "1", "--out", str(tmp_path / "r")])
    msg = str(e.value)
    assert msg.startswith("woof-nam run: refused: ") and "topo_gmted2010_30s" in msg, msg
    assert "woof-nam fetch-geog" in msg and "\n" not in msg, msg
