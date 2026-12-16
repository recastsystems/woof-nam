"""The column store's WRF view (namgpu/io/columns.py): the chunk-copying route holds every value of the route that
reads and writes every field through netCDF4, and the store gpuwm's rw_soundings writes from either is the same file.

THE BREAKAGE IT PREVENTS. A view that is quicker to write and differs in one value gives soundings that are not the
run's. (The netCDF4 route decompressed and rewrote all 116 fields of a frame on one core: on the 12 km parent the
store took 96 s after a 6 h run, 60 % of the forecast's own time.)"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from namgpu.io import columns, history  # noqa: E402

NZ = 60


def _payload(ny: int, nx: int, zlib: bool = True) -> dict:
    """A warm, moist, sheared atmosphere on a small grid, in the history's own fields and order."""
    rng = np.random.default_rng(ny * 1000 + nx)
    k = np.arange(NZ, dtype=np.float64)[:, None, None]
    bump = 1.0 + 0.002 * rng.standard_normal((NZ, ny, nx))
    ps = 99_000.0 + 300.0 * rng.standard_normal((ny, nx))
    pres = (ps[None] * (0.985 - 0.955 * (k / (NZ - 1)) ** 1.3)) * 1.0
    tk = np.maximum(301.0 * (pres / 1e5) ** 0.19, 208.0) * bump
    q = np.maximum(0.016 * (pres / 1e5) ** 3, 2e-6) * bump
    dz = np.concatenate([np.zeros((1, ny, nx)), np.cumsum(np.full((NZ, ny, nx), 300.0) * bump, axis=0)])
    hgt = 250.0 + 40.0 * rng.standard_normal((ny, nx))
    stag = ("bottom_top_stag", "south_north", "west_east")
    three, two = ("bottom_top", "south_north", "west_east"), ("south_north", "west_east")
    fields = [
        ("T", tk * (1e5 / pres) ** 0.2857142857 - 300.0, three), ("QVAPOR", q, three), ("PRES", pres, three),
        ("PH", 9.81 * (hgt[None] + dz), stag), ("U", 5.0 + 0.5 * k + rng.standard_normal((NZ, ny, nx)), three),
        ("V", 3.0 + rng.standard_normal((NZ, ny, nx)), three), ("W", 0.1 * rng.standard_normal((NZ, ny, nx)), three),
        ("QCLOUD", np.maximum(0.0, 1e-4 * rng.standard_normal((NZ, ny, nx))), three),
        ("PSFC", ps, two), ("HGT", hgt, two), ("T2", tk[0] + 1.0, two), ("Q2", q[0], two),
        ("U10", 4.0 + rng.standard_normal((ny, nx)), two), ("V10", 2.0 + rng.standard_normal((ny, nx)), two),
        ("RAINNC", np.abs(rng.standard_normal((ny, nx))), two), ("RAINC", np.zeros((ny, nx)), two),
        ("MSLP", ps + 2_900.0, two),
    ]
    lon, lat = np.meshgrid(-95.0 + 0.11 * np.arange(nx), 38.0 + 0.11 * np.arange(ny))
    t0 = datetime(2024, 5, 21)
    return {"valid": datetime(2024, 5, 21, 3), "start": t0, "xtime_min": 180.0, "zlib": zlib,
            "dims": {"south_north": ny, "west_east": nx, "bottom_top": NZ}, "xlat": lat, "xlon": lon,
            "cen_lat": 40.0, "cen_lon": -93.0, "pole_lat": 50.0, "pole_lon": 180.0, "dx": 12_000.0, "dy": 12_000.0,
            "fields": [(n, np.ascontiguousarray(a, dtype=np.float32), d) for n, a, d in fields]}


def _frame(tmp_path, ny=37, nx=53, **kw):
    path = tmp_path / "wrfout_d01_2024-05-21_03:00:00"
    history._write_payload(path, _payload(ny, nx, **kw))
    return path


def _values(path):
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        return ({k: (v.dimensions, v[:].tobytes(), {a: str(v.getncattr(a)) for a in v.ncattrs() if a != "_FillValue"})
                 for k, v in nc.variables.items()},
                {k: str(nc.getncattr(k)) for k in nc.ncattrs()}, {k: len(d) for k, d in nc.dimensions.items()})


@pytest.mark.parametrize("threads", [1, 4])
def test_the_chunk_route_holds_every_value_of_the_netcdf4_route(tmp_path, threads):
    src = _frame(tmp_path)
    assert columns._chunk_view(src, tmp_path / "fast", threads) is True
    columns._netcdf4_view(src, tmp_path / "ref")
    fast, ref = _values(tmp_path / "fast"), _values(tmp_path / "ref")
    assert list(fast[0]) == list(ref[0])
    assert [k for k in ref[0] if fast[0][k] != ref[0][k]] == []
    assert fast[1:] == ref[1:]


def test_a_frame_written_raw_takes_the_netcdf4_route(tmp_path, monkeypatch):
    """A catalog frame (no zlib) is not laid out in the writer's chunks: wrf_view still writes the whole view."""
    src = _frame(tmp_path, zlib=False)
    out = columns.wrf_view(src, tmp_path / "view", 2)
    columns._netcdf4_view(src, tmp_path / "ref")
    assert _values(out)[0] == _values(tmp_path / "ref")[0]


def test_a_failed_chunk_copy_is_said_and_the_view_is_whole(tmp_path, monkeypatch, capsys):
    src = _frame(tmp_path)

    def broken(*_a, **_k):
        raise OSError("H5Dwrite_chunk")
    monkeypatch.setattr(columns, "_chunks", broken)
    columns.wrf_view(src, tmp_path / "view")
    assert "its view is written through netCDF4" in capsys.readouterr().out
    columns._netcdf4_view(src, tmp_path / "ref")
    assert _values(tmp_path / "view")[0] == _values(tmp_path / "ref")[0]


def test_the_store_is_the_same_file_from_either_view(tmp_path):
    soundings = pytest.importorskip("gpuwm.soundings")
    try:
        exe = str(soundings.binary())
    except Exception as e:  # noqa: BLE001 - an install with no renderer
        pytest.skip(f"no rw_soundings here: {e}")
    if Path(exe).name != "rw_soundings":
        pytest.skip(f"{exe} stands in for gpuwm's rw_soundings here (another test's stub)")
    src = _frame(tmp_path)
    stores = {}
    for kind, write in (("fast", lambda d: columns._chunk_view(src, d, 2)), ("ref", lambda d: columns._netcdf4_view(src, d))):
        folder = tmp_path / kind
        folder.mkdir()
        write(folder / src.name)
        req = folder / "request.json"
        req.write_text(json.dumps({"sources": [{"path": str(folder / src.name), "domain": "d01", "member": "det"}],
                                   "out": str(folder / "out"), "tile": 16, "threads": 2}))
        r = subprocess.run([exe, "--columns", str(req)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        files = sorted((folder / "out").rglob("*.wcol"))
        assert len(files) == 1
        stores[kind] = files[0].read_bytes()
    assert len(stores["ref"]) > 10_000 and stores["fast"] == stores["ref"]


def _rechunk(src, dst):
    """The frame rewritten by netCDF4 with chunks that do not divide the grid (7 levels, 10 rows, 16 columns)."""
    with netCDF4.Dataset(src) as a, netCDF4.Dataset(dst, "w", format="NETCDF4") as b:
        for k, d in a.dimensions.items():
            b.createDimension(k, None if d.isunlimited() else len(d))
        b.setncatts({k: a.getncattr(k) for k in a.ncattrs()})
        for name, v in a.variables.items():
            kw = {}
            if v.dtype == "f4":
                kw = {"zlib": True, "complevel": 1, "shuffle": True,
                      "chunksizes": (1, 7, 10, 16)[-v.ndim:] if v.ndim == 4 else (1, 10, 16)[-v.ndim:]}
            w = b.createVariable(name, v.dtype, v.dimensions, **kw)
            w.setncatts({k: v.getncattr(k) for k in v.ncattrs() if k != "_FillValue"})
            w[:] = v[:]
    return dst


def test_chunks_that_overhang_the_grid_are_read_whole(tmp_path):
    """A frame chunked unlike the history writer's whole levels (written by netCDF4, a merged several-card frame):
    chunks that overhang the grid's edges are decompressed into their place."""
    src = _rechunk(_frame(tmp_path), tmp_path / "wrfout_d01_2024-05-21_04:00:00")
    with netCDF4.Dataset(src) as nc:
        assert nc.variables["U"].chunking() == [1, 7, 10, 16]
    assert columns._chunk_view(src, tmp_path / "fast", 3) is True
    columns._netcdf4_view(src, tmp_path / "ref")
    assert _values(tmp_path / "fast")[0] == _values(tmp_path / "ref")[0]
