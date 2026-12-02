"""woof-nam doctor: the terrain every run reads is "ok" once it is staged, and the land data a nest reads is "missing",
required for `woof-nam nest`, with every missing dataset named and the command that fetches them. (It used to print
"optional" and name one dataset, and a new user's first nest then stopped on the next one.)"""
import io
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

KEYS = ("NAMGPU_GEOG", "WPS_GEOG", "HOME", "GPUWM_WPS_GEOG", "GPUWM_CASE_DATA_ROOT", "NAMGPU_GEOG_SOIL")


def _geog(root: Path, names):
    for n in names:
        d = root / n
        d.mkdir(parents=True)
        (d / "index").write_text("type = continuous\n")


def _with_env(root: Path):
    keep = {k: os.environ.get(k) for k in KEYS}
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ["NAMGPU_GEOG"] = str(root)
    os.environ["HOME"] = str(root.parent / "home")
    os.environ["GPUWM_CASE_DATA_ROOT"] = str(root.parent / "case-data")
    return keep


def _restore(keep):
    for k, v in keep.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def test_terrain_only_is_ok_and_nest_land_is_required_by_name():
    from namgpu import doctor
    from namgpu.init import static_build as sb
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / "WPS_GEOG"
        _geog(root, ["topo_gmted2010_30s"])
        keep = _with_env(root)
        try:
            ok, msg = doctor.terrain()
            assert ok, msg
            assert "topo_gmted2010_30s" in msg
            ok2, msg2 = doctor.nest_land()
            assert not ok2
            assert msg2.startswith("required for `woof-nam nest`"), msg2
            for row in sb.DATASETS.values():            # every missing dataset is named, not the first one
                if row["dataset"] != "topo_gmted2010_30s":
                    assert row["dataset"] in msg2, (row["dataset"], msg2)
            assert "`woof-nam fetch-geog`" in msg2 and "gpuwm fetch-geog --datasets" in msg2, msg2
            assert "optional" not in msg2
            _geog(root, [r["dataset"] for r in sb.DATASETS.values() if r["dataset"] != "topo_gmted2010_30s"])
            ok3, msg3 = doctor.nest_land()
            assert ok3 and msg3.startswith("all 7 datasets"), msg3
        finally:
            _restore(keep)


def test_no_terrain_is_missing():
    from namgpu import doctor
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / "WPS_GEOG"
        root.mkdir()
        keep = _with_env(root)
        try:
            ok, msg = doctor.terrain()
            assert not ok
            assert "--datasets topo_gmted2010_30s" in msg and "woof-nam fetch-geog" in msg
        finally:
            _restore(keep)


def test_doctor_calls_the_land_data_missing_not_optional():
    from namgpu import doctor
    src = Path(doctor.__file__).read_text()
    assert '("nest land data", nest_land, "missing")' in src
    buf = io.StringIO()
    with redirect_stdout(buf):
        doctor._line("missing", "nest land data", "x")
    assert buf.getvalue().split()[:4] == ["missing", "nest", "land", "data"]


if __name__ == "__main__":
    test_terrain_only_is_ok_and_nest_land_is_required_by_name()
    test_no_terrain_is_missing()
    test_doctor_calls_the_land_data_missing_not_optional()
    print("test_doctor_terrain: 3 passed")
