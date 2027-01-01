# SPDX-License-Identifier: Apache-2.0
"""The parallel history writer (namgpu.io.history, on by default; NAMGPU_HISTORY_PAR_ZLIB=0 writes through netCDF4
alone) against the netCDF4 path, on one frame. CPU only.

The two files must hold the same dimensions, the same variables with the same dimensions and type, the same global
attributes in the same order, and every value as the same float32 word (NaN payloads, -0.0, infinities and subnormals
included), each variable compressed with zlib level 1 and the byte shuffle. Read back by netCDF4 and, where it is
installed, by h5py (another reader of the same HDF5 files). A frame the parallel writer cannot write (no HDF5 library
found, or any error inside it) is written by the netCDF4 path.

What it prevents: a frame whose decoded values differ from the netCDF4 path's, a file one of the readers cannot open,
and a run that loses a history frame because the parallel writer failed.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(ROOT))

netCDF4 = pytest.importorskip("netCDF4")

from namgpu.io import history  # noqa: E402

D3 = ("bottom_top", "south_north", "west_east")


def _payload(ny=40, nx=50, nz=11, seed=3):
    """A frame with a 2-D field, an odd level count (1-level chunks), a staggered one (nz + 1 = 12: 4-level
    chunks) and soil layers; the special words sit in T."""
    rng = np.random.default_rng(seed)
    f = lambda *s: rng.standard_normal(s).astype(np.float32) * 100.0  # noqa: E731
    t = f(nz, ny, nx)
    t.reshape(-1)[:6] = np.array([np.nan, -0.0, np.inf, -np.inf, 1e-45, -3.4e38], np.float32)
    t.view(np.uint32).reshape(-1)[6] = 0x7FC12345                        # a NaN with a payload
    fields = [("HGT", f(ny, nx), ("south_north", "west_east")),
              ("T", t, D3),
              ("PH", f(nz + 1, ny, nx), ("bottom_top_stag", "south_north", "west_east")),
              ("SMOIS", f(4, ny, nx), ("soil_layers_stag", "south_north", "west_east"))]
    return {"valid": datetime(2025, 3, 14, 18), "start": datetime(2025, 3, 14, 12), "xtime_min": 360.0,
            "dims": {"south_north": ny, "west_east": nx, "bottom_top": nz},
            "xlat": f(ny, nx), "xlon": f(ny, nx), "cen_lat": 38.5, "cen_lon": -91.0, "pole_lat": 51.5,
            "pole_lon": 89.0, "dx": 3000.0, "dy": 3000.0, "lnsh": 7, "lnsv": 7,
            "handoff": {"PARENT_ID": 1}, "follow": {"FOLLOW_LAT": 38.5}, "fields": fields}


def _big_payload():
    """A plane of 255,000 points (2-level chunks) with an even level count."""
    p = _payload(ny=510, nx=500, nz=8)
    p["fields"] = [fl for fl in p["fields"] if fl[0] in ("HGT", "T")]
    return p


def _write(tmp_path, payload, name, par, monkeypatch):
    monkeypatch.setenv(history.PAR_ZLIB_ENV, "1" if par else "0")
    out = tmp_path / name
    history._write_payload(out, payload)
    return out


def _same_file(a, b):
    with netCDF4.Dataset(a) as x, netCDF4.Dataset(b) as y:
        assert {k: len(v) for k, v in x.dimensions.items()} == {k: len(v) for k, v in y.dimensions.items()}
        assert x.ncattrs() == y.ncattrs()
        for k in x.ncattrs():
            assert np.array_equal(np.asarray(x.getncattr(k)), np.asarray(y.getncattr(k))), k
        assert list(x.variables) == list(y.variables)
        for n in x.variables:
            vx, vy = x.variables[n], y.variables[n]
            assert vx.dimensions == vy.dimensions and vx.dtype == vy.dtype, n
            vx.set_auto_maskandscale(False)
            vy.set_auto_maskandscale(False)
            ax, ay = np.asarray(vx[:]), np.asarray(vy[:])
            if ax.dtype == np.float32:
                assert np.array_equal(ax.view(np.uint32), ay.view(np.uint32)), n
            else:
                assert np.array_equal(ax, ay), n


@pytest.mark.parametrize("make", [_payload, _big_payload])
def test_same_words_as_the_netcdf4_path(tmp_path, monkeypatch, make):
    if sys.platform.startswith("linux"):
        assert history._h5_lib() is not None, "the parallel writer found no HDF5 library on Linux"
    p = make()
    a = _write(tmp_path, p, "par.nc", True, monkeypatch)
    b = _write(tmp_path, p, "one.nc", False, monkeypatch)
    _same_file(a, b)
    with netCDF4.Dataset(a) as x:
        for name, arr, _dims in p["fields"]:
            v = x.variables[name]
            assert tuple(v.chunking()) == history.chunk_shape(arr.shape), name
            flt = v.filters()
            assert flt["zlib"] and flt["shuffle"] and flt["complevel"] == 1, (name, flt)


#: the global attributes of _payload(), as the 0.3.1 writer wrote them (written out here: both writers share the
#: function that writes them, so comparing the two files cannot see a wrong value)
ATTRS = {"MAP_PROJ": 203, "CEN_LAT": 38.5, "CEN_LON": -91.0, "POLE_LAT": 51.5, "POLE_LON": 89.0, "DX": 3000.0,
         "DY": 3000.0, "WEST_EAST_GRID_DIMENSION": 51, "SOUTH_NORTH_GRID_DIMENSION": 41,
         "BOTTOM_TOP_GRID_DIMENSION": 12, "START_DATE": "2025-03-14_12:00:00",
         "SIMULATION_START_DATE": "2025-03-14_12:00:00", "TITLE": "WOOF-NAM 3 km parent history", "LNSH": 7,
         "LNSV": 7, "PARENT_ID": 1, "FOLLOW_LAT": 38.5}


@pytest.mark.parametrize("par", [True, False])
def test_global_attributes_are_the_released_values(tmp_path, monkeypatch, par):
    a = _write(tmp_path, _payload(), "attrs.nc", par, monkeypatch)
    with netCDF4.Dataset(a) as x:
        assert x.ncattrs() == list(ATTRS)
        for k, v in ATTRS.items():
            got = x.getncattr(k)
            assert (got == v if isinstance(v, str) else float(got) == float(v)), (k, got, v)
        assert np.asarray(x.variables["XTIME"][:]).tolist() == [360.0]
        row = np.ravel(np.asarray(x.variables["Times"][:]))
        assert "".join(c.decode() if isinstance(c, bytes) else str(c) for c in row) == "2025-03-14_18:00:00"


def test_chunk_shapes():
    assert history.chunk_shape((835, 954)) == (1, 835, 954)
    assert history.chunk_shape((60, 835, 954)) == (1, 2, 835, 954)
    assert history.chunk_shape((61, 835, 954)) == (1, 1, 835, 954)
    assert history.chunk_shape((60, 100, 100)) == (1, 4, 100, 100)
    assert history.chunk_shape((62, 100, 100)) == (1, 2, 100, 100)
    assert history.chunk_shape((4, 100, 100)) == (1, 4, 100, 100)


def test_h5py_reads_the_parallel_file(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    p = _payload()
    a = _write(tmp_path, p, "par.nc", True, monkeypatch)
    with h5py.File(a, "r") as h:
        for name, arr, _dims in p["fields"]:
            got = np.asarray(h[name][0], dtype=np.float32)
            assert np.array_equal(got.view(np.uint32), np.ascontiguousarray(arr, np.float32).view(np.uint32)), name


def test_no_hdf5_library_writes_through_netcdf4(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_h5_lib", lambda: None)
    p = _payload()
    a = _write(tmp_path, p, "nolib.nc", True, monkeypatch)
    b = _write(tmp_path, p, "one.nc", False, monkeypatch)
    _same_file(a, b)


def test_a_failure_inside_writes_through_netcdf4(tmp_path, monkeypatch, capsys):
    def boom(path, payload):
        Path(path).write_bytes(b"half a file")
        raise OSError("disk said no")
    monkeypatch.setattr(history, "_write_payload_h5par", boom)
    p = _payload()
    a = _write(tmp_path, p, "fail.nc", True, monkeypatch)
    b = _write(tmp_path, p, "one.nc", False, monkeypatch)
    _same_file(a, b)
    assert "parallel writer failed (OSError: disk said no)" in capsys.readouterr().out


def test_catalog_frame_stays_uncompressed(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(history, "_write_payload_h5par", lambda path, payload: called.append(1) or True)
    p = dict(_payload(), zlib=False)
    a = _write(tmp_path, p, "raw.nc", True, monkeypatch)
    assert called == []
    with netCDF4.Dataset(a) as x:
        assert not x.variables["T"].filters()["zlib"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


@pytest.mark.parametrize("parallel", [True, False])
def test_compact_writes_same_words_from_one_shared_device_buffer(tmp_path, monkeypatch, parallel):
    """Model levels arrive top down. Soil is already in order. Every fill overwrites the last array."""
    from types import SimpleNamespace

    src = _payload()
    dst = _write(tmp_path, src, "normal.nc", parallel, monkeypatch)
    used, copies, fills = [], [], []

    class Device(np.ndarray):
        def get(self, *, stream=None, out=None, blocking=True):
            assert blocking
            copies.append(self.size)
            if out is None:
                return np.array(self)
            assert stream is queue
            out[...] = self
            return out

    def pinned(key, shape):
        used.append((key, shape))
        return np.empty(shape, np.float32)

    def contiguous(a, dtype):
        return np.ascontiguousarray(a, dtype=dtype).view(Device)

    def compute(field):
        if not hasattr(field, "values"):
            return field
        fills.append(field.name)
        view = buf[:field.values.size].reshape(field.shape)
        view[...] = field.values
        return view

    buf = np.empty(max(a.size for _, a, _ in src["fields"]), np.float32).view(Device)
    queue = object()
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(ndarray=Device, float32=np.float32,
                                                           ascontiguousarray=contiguous))
    monkeypatch.setitem(sys.modules, "namgpu.io.io_history_fields", SimpleNamespace(device_array=compute))
    monkeypatch.setattr(history, "_zlib_threads", lambda: 1)
    monkeypatch.setattr(history, "_pinned", pinned)
    fields = []
    for name, a, dims in src["fields"]:
        values = a[::-1] if dims[0] in history.LEVEL_DIMS else a
        fields.append((name, SimpleNamespace(name=name, shape=a.shape, ndim=a.ndim, values=values), dims))
    compact = dict(src, fields=fields, device_stream=queue)
    out = _write(tmp_path, compact, "compact.nc", parallel, monkeypatch)
    _same_file(dst, out)
    assert fills == [name for name, _, _ in fields]
    if parallel and history._h5_lib() is not None:
        assert used == [("compact:chunks", (2, 4 * 40 * 50))]
        assert max(copies) == 4 * 40 * 50
        h5py = pytest.importorskip("h5py")
        with h5py.File(dst, "r") as x, h5py.File(out, "r") as y:
            for name, arr, _ in src["fields"]:
                ix, iy = x[name].id, y[name].id
                chunks = history.chunk_shape(arr.shape)
                for z in range(0, arr.shape[0] if arr.ndim == 3 else 1, chunks[1]):
                    off = (0, z, 0, 0) if arr.ndim == 3 else (0, 0, 0)
                    assert ix.read_direct_chunk(off) == iy.read_direct_chunk(off)
    else:
        assert not used
