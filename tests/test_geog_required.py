"""The geography a nest reads: one table (static_build.DATASETS) behind the fetch door, the nest door's check, the
static build's refusal and the README's install line. A README install used to stage the terrain only, and a new
user's first `woof-nam nest` stopped with a traceback naming one land set, then the next."""
import io
import os
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KEYS = ("NAMGPU_GEOG", "WPS_GEOG", "HOME", "GPUWM_WPS_GEOG", "GPUWM_CASE_DATA_ROOT", "NAMGPU_GEOG_SOIL", "NAMGPU_GWD_DEM")
SEVEN = ["topo_gmted2010_30s", "modis_landuse_20class_30s_with_lakes", "soilgrids/texture_top",
         "greenfrac_fpar_modis", "albedo_modis", "maxsnowalb_modis", "soiltemp_era5_1deg"]


def _geog(root: Path, names):
    for n in names:
        d = root / n
        d.mkdir(parents=True, exist_ok=True)
        (d / "index").write_text("type = continuous\n")


class _Env:
    """A fresh account: HOME, and no geography variable but the ones the test sets."""

    def __init__(self, home: Path, **env):
        self.home, self.env = home, env

    def __enter__(self):
        self.keep = {k: os.environ.get(k) for k in KEYS}
        for k in KEYS:
            os.environ.pop(k, None)
        self.home.mkdir(parents=True, exist_ok=True)
        os.environ["HOME"] = str(self.home)
        os.environ["GPUWM_CASE_DATA_ROOT"] = str(self.home / ".local" / "share" / "gpuwm")
        os.environ.update({k: str(v) for k, v in self.env.items()})
        return self

    def __exit__(self, *exc):
        for k, v in self.keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_the_table_is_the_seven_and_names_what_gpuwm_fetches():
    from namgpu.init import static_build as sb
    assert [r["dataset"] for r in sb.DATASETS.values()] == SEVEN
    assert sb.needed("permissive") == SEVEN
    names = sb.fetch_names()
    assert names == ["topo_gmted2010_30s", "modis_landuse_20class_30s_with_lakes", "soilgrids", "greenfrac_fpar_modis",
                     "albedo_modis", "maxsnowalb_modis", "soiltemp_era5_1deg"], names
    assert sb.fetch_names(["soilgrids/texture_top"]) == ["soilgrids"]


def test_a_terrain_only_install_is_refused_once_naming_all_six_and_the_command():
    from namgpu.init import static_build as sb
    with tempfile.TemporaryDirectory() as t:
        with _Env(Path(t) / "home"):
            geog = Path(t) / "home" / "WPS_GEOG"
            _geog(geog, ["topo_gmted2010_30s"])
            roots = sb.geog_roots()
            assert roots == [geog], roots
            assert sb.missing() == SEVEN[1:]
            assert sb.missing(datasets=[sb.TERRAIN]) == []
            try:
                sb.resolve_datasets(roots, soil=sb.soil_set())
            except sb.GeogMissing as e:
                assert isinstance(e, FileNotFoundError)
                assert e.missing == SEVEN[1:], e.missing
                msg = str(e)
            else:
                raise AssertionError("a terrain-only geography resolved")
            for name in SEVEN[1:]:
                assert name in msg, (name, msg)
            assert "`woof-nam fetch-geog`" in msg, msg
            assert ("gpuwm fetch-geog --datasets modis_landuse_20class_30s_with_lakes,soilgrids,greenfrac_fpar_modis,"
                    "albedo_modis,maxsnowalb_modis,soiltemp_era5_1deg --root ~/WPS_GEOG") in msg, msg
            assert "Traceback" not in msg and "\n" not in msg
            _geog(geog, SEVEN[1:])
            assert sb.missing() == []
            assert len(sb.resolve_datasets(roots, soil=sb.soil_set())) == 7


def test_gpuwm_s_own_staged_geography_is_read_when_it_is_there():
    from namgpu.init import static_build as sb
    with tempfile.TemporaryDirectory() as t:
        home = Path(t) / "home"
        with _Env(home):
            staged = home / ".local" / "share" / "gpuwm" / "WPS_GEOG"       # where a plain `gpuwm fetch-geog` stages
            _geog(staged, SEVEN)
            _geog(home / "WPS_GEOG", ["topo_gmted2010_30s"])               # the old README install
            roots = sb.geog_roots()
            assert roots == [home / "WPS_GEOG", staged], roots
            assert sb.missing() == []
            rows = sb.resolve_datasets(roots, soil=sb.soil_set())
            assert rows["terrain"]["path"] == str(home / "WPS_GEOG" / "topo_gmted2010_30s")
            assert rows["landuse"]["path"] == str(staged / "modis_landuse_20class_30s_with_lakes")
        with _Env(home, GPUWM_WPS_GEOG=Path(t) / "shared"):
            _geog(Path(t) / "shared", SEVEN)
            assert sb.geog_roots()[-1] == Path(t) / "shared"


def test_no_geography_at_all_names_the_terrain_and_the_command():
    from namgpu.init import static_build as sb
    with tempfile.TemporaryDirectory() as t:
        with _Env(Path(t) / "home"):
            assert sb.geog_roots() == []
            try:
                sb.geog_root()
            except sb.GeogMissing as e:
                assert e.missing == ["topo_gmted2010_30s"] and "woof-nam fetch-geog" in str(e), str(e)
            else:
                raise AssertionError("no geography folder, and geog_root returned one")


def test_the_dispatcher_prints_the_refusal_and_exits_2():
    import types

    from namgpu import cli
    from namgpu.init import static_build as sb

    def main(argv):
        raise sb.GeogMissing("init_static_build: 1 of the WPS_GEOG datasets every run reads is not on disk: x", ["x"])

    sys.modules["namgpu._test_geog_door"] = types.SimpleNamespace(main=main)
    cli.COMMANDS["_geog-test"] = ("namgpu._test_geog_door", "test")
    err = io.StringIO()
    argv0 = sys.argv[0]
    try:
        with redirect_stderr(err):
            rc = cli.main(["_geog-test"])
    finally:
        sys.argv[0] = argv0
        del cli.COMMANDS["_geog-test"], sys.modules["namgpu._test_geog_door"]
    assert rc == 2
    assert err.getvalue().startswith("woof-nam _geog-test: refused: init_static_build: 1 of the WPS_GEOG"), err.getvalue()
    assert "Traceback" not in err.getvalue()


def test_the_fetch_door_asks_gpuwm_for_what_is_missing_and_no_more():
    import subprocess
    import types

    from namgpu import cli, geog_fetch
    from namgpu.init import static_build as sb
    assert cli.COMMANDS["fetch-geog"][0] == "namgpu.geog_fetch"
    seen = []
    real = subprocess.run
    with tempfile.TemporaryDirectory() as t:
        home = Path(t) / "home"
        with _Env(home):
            geog = home / "WPS_GEOG"

            def fake(cmd, **kw):
                seen.append(list(cmd))
                names = cmd[cmd.index("--datasets") + 1].split(",")
                _geog(Path(cmd[cmd.index("--root") + 1]),
                      ["soilgrids/texture_top" if n == "soilgrids" else n for n in names])
                return types.SimpleNamespace(returncode=0)

            subprocess.run = fake
            try:
                out = io.StringIO()
                with redirect_stdout(out):
                    assert geog_fetch.main(["--list"]) == 0
                assert not seen and "to fetch  soilgrids/texture_top" in out.getvalue()
                assert f"gpuwm fetch-geog --datasets {','.join(sb.fetch_names())} --root {geog}" in out.getvalue()
                with redirect_stdout(io.StringIO()):
                    assert geog_fetch.main(["--terrain-only"]) == 0
                assert seen[-1][1:] == ["-m", "gpuwm", "fetch-geog", "--datasets", "topo_gmted2010_30s", "--root", str(geog)]
                with redirect_stdout(io.StringIO()):
                    assert geog_fetch.main([]) == 0
                assert seen[-1][5] == ",".join(sb.fetch_names(SEVEN[1:])), seen[-1]      # the terrain is not fetched twice
                assert sb.missing() == []
                n = len(seen)
                out = io.StringIO()
                with redirect_stdout(out):
                    assert geog_fetch.main([]) == 0
                assert len(seen) == n and "nothing to fetch" in out.getvalue()
            finally:
                subprocess.run = real


def test_the_nest_door_checks_before_the_card_and_the_readme_stages_all_seven():
    nest = (ROOT / "namgpu" / "nest" / "cli.py").read_text()
    check, preflight = nest.index("_sb.missing(datasets="), nest.index('stage("preflight")')
    assert check < preflight < nest.index('"namgpu.init.static_build"')
    assert 'return 2' in nest[check:preflight]
    readme = ROOT / "README.md"
    if readme.is_file():                       # the installed wheel carries no README beside the package
        text = readme.read_text()
        install = text[text.index("## Install"):]
        install = install[:install.index("```", install.index("```") + 3)]
        assert "\nwoof-nam fetch-geog " in install, install
        assert "--datasets topo_gmted2010_30s" not in install



def test_the_run_s_terrain_is_looked_for_where_every_door_looks_and_named_when_missing():
    """The 12 km `woof-nam run` reads the terrain only (init-gwd-orog). It looked under NAMGPU_GEOG and ~/WPS_GEOG
    only, and with none it stopped with a traceback after the start, naming no command."""
    from namgpu.init import init_gwd_orog as gwd
    from namgpu.init import static_build as sb
    with tempfile.TemporaryDirectory() as t:
        home = Path(t) / "home"
        with _Env(home):
            try:
                gwd.terrain_source()
            except sb.GeogMissing as e:
                msg = str(e)
                assert e.missing == [sb.TERRAIN] and "woof-nam fetch-geog" in msg and "\n" not in msg, msg
            else:
                raise AssertionError("no terrain anywhere, and terrain_source found one")
            staged = home / ".local" / "share" / "gpuwm" / "WPS_GEOG"       # a plain `gpuwm fetch-geog`
            _geog(staged, [sb.TERRAIN])
            assert gwd.terrain_source() == ("tiles", staged / sb.TERRAIN)
            _geog(home / "WPS_GEOG", [sb.TERRAIN])
            assert gwd.terrain_source() == ("tiles", home / "WPS_GEOG" / sb.TERRAIN)
        with _Env(home, NAMGPU_GWD_DEM=Path(t) / "dem.raw"):
            assert gwd.terrain_source() == ("raw", str(Path(t) / "dem.raw"))


def test_the_run_door_refuses_with_no_terrain_before_the_start():
    """The case folder is there and the card check passes (the checks that come first: test_run_case_missing.py
    pins the order); no terrain stops in one line before the static build, the follower and the start."""
    from namgpu import domains, run_forecast
    here = os.getcwd()
    keep = (run_forecast.memory_check, domains.ensure_static, os.environ.get("NAMGPU_ROOT"),
            os.environ.pop("NAMGPU_RANK", None))
    reached = []
    run_forecast.memory_check = lambda a: 0
    domains.ensure_static = lambda *a, **k: reached.append("static")
    try:
        with tempfile.TemporaryDirectory() as t:
            home = Path(t) / "home"
            os.environ["NAMGPU_ROOT"] = t
            (Path(t) / "cases" / "2025-03-14_12z").mkdir(parents=True)
            with _Env(home):
                os.chdir(t)
                out, err = io.StringIO(), io.StringIO()
                try:
                    with redirect_stdout(out), redirect_stderr(err):
                        run_forecast.main(["--case", "2025-03-14_12z", "--source", "native", "--hours", "1",
                                           "--out", str(Path(t) / "runs" / "x")])
                except SystemExit as e:
                    msg = str(e.code)
                else:
                    raise AssertionError("woof-nam run started with no terrain")
                finally:
                    os.chdir(here)
                assert msg.startswith("woof-nam run: refused: ") and "woof-nam fetch-geog" in msg, msg
                assert "topo_gmted2010_30s" in msg and "\n" not in msg, msg
                assert not reached, "the door built the static fields before refusing"
                hist = [q.name for q in (Path(t) / "runs" / "x").glob("*") if q.name != "OUTPUTS.json"]
                assert not hist, f"the door wrote more than its output schedule before refusing: {hist}"
    finally:
        run_forecast.memory_check, domains.ensure_static = keep[:2]
        if keep[2] is None:
            os.environ.pop("NAMGPU_ROOT", None)
        else:
            os.environ["NAMGPU_ROOT"] = keep[2]
        if keep[3] is not None:
            os.environ["NAMGPU_RANK"] = keep[3]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
    print(f"test_geog_required: {len(tests)} passed")
