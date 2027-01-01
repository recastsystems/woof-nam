"""History output: one NetCDF file per output hour, shaped like a WRF wrfout so the Rust
renderer (rw_wrfbatch via gpuwm.rustwx) can draw it.

Route: gpuwm's Rust NetCDF writer (``~/.gpuwm/bridges/libnetcdf_writer.so``) once unit
io-history-rust binds it; until then netCDF4 (host write).

The usual step path queues copies with ``stage_history`` on ctx.stream. A background worker
runs ``write_payload`` on the host copies. The compact path calls it on the forecast thread
and fills pinned buffers a chunk at a time. ``write_history`` is the synchronous form for tools.

Fields written (names as WRF where WRF has them, values from NMMB state):
  XLAT, XLONG (H points, degrees), HGT (FIS/g), PSFC (PINT bottom), T2 (2 m temperature from the TSHLTR
  theta), Q2 (QSHLTR), MSLP (Pa, NMMB QUASIPOST membrane MSLP),
  U10, V10 (earth-relative, rotated from grid-relative by io-wind-rotate), RAINNC/RAINC (ACPREC
  minus CUPREC, CUPREC, mm), SNOWNC (grid-scale snowfall since the start, mm water), SR (frozen fraction of
  the surface precipitation), T (theta - 300), QVAPOR, QCLOUD, QRAIN, QICE, QSNOW (mixing ratios),
  PH (g*Z on the interfaces), XTIME (minutes), and the 3-D winds U, V (earth-relative at mass
  points, not WRF's staggered U/V) and W for soundings.
  PRES is the full mid-layer pressure (Pa). It is not WRF's perturbation P, and the file has no PB
  or PHB, so a reader must take PRES as the pressure itself.
  REFL_10CM and COMPOSITE are written when the Ferrier microphysics has produced REFL_10CM (phys-fer-calmict):
  the microphysics field plus the convective-rain reflectivity, COMPOSITE its column maximum
  (io_history_fields._refl_conv); otherwise they are absent.

WRF dims: Time, south_north, west_east, bottom_top (bottom-up: NMMB l is flipped on write).
Global attrs: MAP_PROJ=203 (rotated lat-lon, as WRF-NMM); CEN_LAT/CEN_LON = geographic lat/lon at
the domain centre; POLE_LAT/POLE_LON = rotated-pole coordinates (tph0d, tlm0d); DX/DY in metres
(nominal, DX taken at the centre row because the E-W spacing varies with latitude on the rotated
grid); WEST-EAST/SOUTH-NORTH/BOTTOM-TOP_GRID_DIMENSION = dimension + 1 (WRF staggered convention);
START_DATE, SIMULATION_START_DATE.  If rw_wrfbatch refuses MAP_PROJ 203, unit io-map-regrid writes
a companion file on a Lambert grid (NAM 218 frame) for the maps.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

DIMS2 = ("south_north", "west_east")
# Only model-level fields are flipped (NMMB l=1 top -> WRF bottom-up). Soil layers (soil_layers_stag, the parent
# hand-off set) stay top-down, as WRF writes TSLB/SMOIS.
LEVEL_DIMS = ("bottom_top", "bottom_top_stag")


def history_title(res_km: float | None, parent: bool) -> str:
    """Global TITLE of a history: WOOF-NAM, the grid length (maps.resolution_km rule: DY / 1000.8 m, halves) and the
    role. Every history used to say "nam-gpu NMMB 12 km parent history", 3 km nests included (review round 3, #5)."""
    res = f"{res_km:g} km " if res_km else ""
    role = "parent " if parent else ("nest " if res_km and res_km < 12 else "")
    return f"WOOF-NAM {res}{role}history"


def _res_from_dy(dy_m: float) -> float:
    return round(float(dy_m) / 1000.8 * 2.0) / 2.0


def _handoff(ctx):
    """Parent grid attributes when the configfile turns history_handoff on, else None (file unchanged)."""
    from namgpu.io import io_history_fields as ihf  # noqa: PLC0415
    return ihf.handoff_attrs(ctx) if ihf.handoff_on(ctx.cfg) else None


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


_FOLLOW: dict = {}


def _follow(ctx):
    """FOLLOW_* attributes of a storm-following window (configfile key follow_meta, namgpu/nest/window.py), else
    None (a static run's file is unchanged). Read once per process (one generation per segment process)."""
    p = getattr(ctx.cfg, "raw", {}).get("follow_meta")
    if not p:
        return None
    if p not in _FOLLOW:
        from namgpu.nest import window  # noqa: PLC0415
        _FOLLOW[p] = window.history_attrs(ctx.cfg)
    return _FOLLOW[p]


def prepare_history(ctx, fields: dict, start: datetime) -> dict:
    """Device->host copy of every field plus the attributes.  Returns a host-only payload."""
    g, cfg = ctx.grid, ctx.cfg
    jm, im = int(g.jm), int(g.im)
    valid = start + timedelta(seconds=ctx.ntimestep * cfg.dt)
    arrays = []
    from .io_history_fields import device_array  # noqa: PLC0415
    for name, (arr, dims) in fields.items():
        h = _host(device_array(arr))
        if h.ndim == 3 and dims[0] in LEVEL_DIMS:
            h = h[::-1]          # NMMB l=1 top -> WRF bottom-up
        arrays.append((name, np.ascontiguousarray(h, dtype=np.float32), tuple(dims)))
    centre = (jm // 2, im // 2)
    return {
        "valid": valid,
        "start": start,
        "xlat": np.degrees(_host(g.glat_h)).astype(np.float32),
        "xlon": np.degrees(_host(g.glon_h)).astype(np.float32),
        "xtime_min": float(ctx.ntimestep * cfg.dt) / 60.0,
        "dims": {"west_east": im, "south_north": jm, "bottom_top": int(g.lm)},
        "cen_lat": float(np.degrees(g.glat_h[centre])),
        "cen_lon": float(np.degrees(g.glon_h[centre])),
        "pole_lat": float(cfg.tph0d),
        "pole_lon": float(cfg.tlm0d),
        "dx": float(np.asarray(g.dxh)[jm // 2]),
        "dy": float(g.dyh),
        "lnsh": int(cfg.lnsh), "lnsv": int(cfg.lnsv),
        "fields": arrays,
        **({"handoff": ho} if (ho := _handoff(ctx)) is not None else {}),
        **({"follow": fo} if (fo := _follow(ctx)) is not None else {}),
    }


# ---- step-path form: async device -> pinned host, finished on the writer thread -------------------
# prepare_history() above does a synchronous pageable .get() per field on the step path. Measured on the
# box (dynbnd 1150Z, stamps io-history/d2h): 1.9, 2.8, 7.1 s per output hour with the GPU idle, and 27-65 s
# per hour in the 48 h run r1008 (the "gap after drv-tqadjust", 24-32 % of device time). stage_history()
# instead queues every copy on ctx.stream into pinned host buffers (reused hour to hour, so drain() of the
# previous write must run first, as io-history does) and records an event; finish_payload() waits on that
# event on the writer thread and builds the same payload prepare_history() builds.
_PINNED: dict = {}


def _pinned(key: str, shape: tuple) -> np.ndarray:
    import cupy as cp  # noqa: PLC0415
    a = _PINNED.get(key)
    if a is None or a.shape != tuple(shape):
        n = int(np.prod(shape))
        mem = cp.cuda.alloc_pinned_memory(max(n, 1) * 4)
        a = np.frombuffer(mem, np.float32, n).reshape(shape)
        _PINNED[key] = a
    return a


def stage_history(ctx, fields: dict, start: datetime) -> dict:
    """Queue the device->host copies on ctx.stream (no host sync). Returns the staged payload."""
    import cupy as cp  # noqa: PLC0415
    stream = ctx.stream if ctx.stream is not None else cp.cuda.get_current_stream()
    keep, staged = [], []
    from .io_history_fields import device_array  # noqa: PLC0415
    with stream:
        for name, (arr, dims) in fields.items():
            arr = device_array(arr)           # StreamField: computed into H_STREAM now, copied out before the next
            if isinstance(arr, cp.ndarray):
                src = arr if (arr.dtype == cp.float32 and arr.flags.c_contiguous) else                     cp.ascontiguousarray(arr, dtype=cp.float32)
                # per domain (ctx.hist_pin_key, set when one process steps several domains): a buffer shared by name
                # between a parent and its nest was reallocated every hour (shapes differ) or, at equal shapes,
                # refilled while the other domain's writer could still be reading it
                dst = _pinned(f"{getattr(ctx, 'hist_pin_key', '')}:{name}", src.shape)
                src.get(stream=stream, out=dst, blocking=False)
                keep.append(src)
            else:
                dst = np.asarray(arr, dtype=np.float32)
            staged.append((name, dst, tuple(dims)))
        meta = _metadata(ctx, start)
        ev = cp.cuda.Event(block=True, disable_timing=True)
        ev.record(stream)
    return {"event": ev, "keep": keep, "staged": staged, **meta}


def _metadata(ctx, start):
    g, cfg = ctx.grid, ctx.cfg
    jm, im = int(g.jm), int(g.im)
    geo = ctx.tables.get("history_geo")
    if geo is None:
        xlat = np.degrees(_host(g.glat_h)).astype(np.float32)
        xlon = np.degrees(_host(g.glon_h)).astype(np.float32)
        cen = (jm // 2, im // 2)       # static: host values computed once per run (first history)
        geo = ctx.tables["history_geo"] = (xlat, xlon, float(np.degrees(g.glat_h[cen])),
                                           float(np.degrees(g.glon_h[cen])))
    xlat, xlon, cen_lat, cen_lon = geo
    return {
        "valid": start + timedelta(seconds=ctx.ntimestep * cfg.dt),
        "start": start, "xlat": xlat, "xlon": xlon,
        "xtime_min": float(ctx.ntimestep * cfg.dt) / 60.0,
        "dims": {"west_east": im, "south_north": jm, "bottom_top": int(g.lm)},
        "cen_lat": cen_lat, "cen_lon": cen_lon,
        "pole_lat": float(cfg.tph0d), "pole_lon": float(cfg.tlm0d),
        "dx": float(np.asarray(g.dxh)[jm // 2]), "dy": float(g.dyh),
        "lnsh": int(cfg.lnsh), "lnsv": int(cfg.lnsv),
        **({"handoff": ho} if (ho := _handoff(ctx)) is not None else {}),
        **({"follow": fo} if (fo := _follow(ctx)) is not None else {}),
    }


def write_compact(path, ctx, fields, start, zlib=True):
    """Consume each history field before returning to the step loop. Keep the ordinary file
    layout and encoder but neither a pinned copy of every field nor a second frame in shared RAM."""
    import cupy as cp  # noqa: PLC0415
    stream = ctx.stream if ctx.stream is not None else cp.cuda.get_current_stream()
    with stream:
        payload = _metadata(ctx, start)
        payload.update(fields=[(k, a, tuple(dims)) for k, (a, dims) in fields.items()],
                       device_stream=stream, zlib=zlib)
        return write_payload(path, payload)


def finish_payload(staged: dict) -> dict:
    """Writer thread: wait for the staged copies, then the host payload prepare_history() builds."""
    staged["event"].synchronize()
    staged["keep"] = None
    arrays = []
    for name, h, dims in staged.pop("staged"):
        if h.ndim == 3 and dims[0] in LEVEL_DIMS:
            h = h[::-1]          # NMMB l=1 top -> WRF bottom-up
        arrays.append((name, np.ascontiguousarray(h, dtype=np.float32), dims))
    out = {k: v for k, v in staged.items() if k not in ("event", "keep")}
    out["fields"] = arrays
    return out


def stage_and_write(path: Path, staged: dict) -> Path:
    return write_payload(path, finish_payload(staged))


def _shm_sizes(items) -> list:
    return [-(-int(np.prod(h.shape)) * 4 // 64) * 64 for _, h, _ in items]


def shm_bytes(staged: dict) -> int:
    """Bytes of the shared-memory block finish_payload_shm makes for this staged hour."""
    return max(64, sum(_shm_sizes(staged["staged"])))


def finish_payload_shm(staged: dict, name: str | None = None):
    """Writer thread: wait for the staged copies and copy them (flipped as finish_payload flips them) into one
    shared-memory block, so a writer PROCESS can encode the file while the pinned buffers serve the next hour.
    name: the block's name in /dev/shm (io_history names it woof-nam-hist-<pid>-<n>, so a later run can tell the
    block of a run that died; default a random psm_* name).
    Returns (SharedMemory, payload without arrays; 'fields_shm' = [(name, offset, shape, dims)])."""
    from multiprocessing import shared_memory  # noqa: PLC0415
    staged["event"].synchronize()
    staged["keep"] = None
    items = staged.pop("staged")
    sizes = _shm_sizes(items)
    shm = shared_memory.SharedMemory(create=True, size=max(64, sum(sizes)), name=name)
    desc, off = [], 0
    try:
        for (name, h, dims), sz in zip(items, sizes):
            src = h[::-1] if (h.ndim == 3 and dims[0] in LEVEL_DIMS) else h   # NMMB l=1 top -> WRF bottom-up
            dst = np.ndarray(h.shape, dtype=np.float32, buffer=shm.buf, offset=off)
            np.copyto(dst, src, casting="same_kind")
            del dst
            desc.append((name, off, tuple(h.shape), dims))
            off += sz
    except BaseException:
        shm.close()
        shm.unlink()
        raise
    out = {k: v for k, v in staged.items() if k not in ("event", "keep")}
    out["fields_shm"] = desc
    return shm, out


def write_from_shm(path: str, shm_name: str, meta: dict) -> str:
    """Writer process: the same write_payload over views of the shared block (the file bytes do not depend on
    which process writes them)."""
    from multiprocessing import shared_memory  # noqa: PLC0415
    try:
        shm = shared_memory.SharedMemory(name=shm_name, track=False)   # the parent owns and unlinks it
    except TypeError:                                                # Python < 3.13: no track argument
        shm = shared_memory.SharedMemory(name=shm_name)
    try:
        payload = {k: v for k, v in meta.items() if k != "fields_shm"}
        payload["fields"] = [(name, np.ndarray(shape, dtype=np.float32, buffer=shm.buf, offset=off), dims)
                             for name, off, shape, dims in meta["fields_shm"]]
        out = str(write_payload(Path(path), payload))
        del payload
        return out
    finally:
        shm.close()


def write_payload(path: Path, payload: dict) -> Path:
    """NetCDF encode and write. Staged payloads are host-only. Compact payloads run on the forecast thread.

    The file is written under a dot name beside `path` (.<name>.part) and renamed into place whole, so a reader that
    sees `path` sees a finished file. Breakage it prevents: a products or maps follower could not tell a history
    hour still being written from a finished one, so it took each hour only once the next hour's file appeared,
    one model hour late (65 s an hour on the 3 km CONUS nest)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    try:
        _write_payload(tmp, payload)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


# The parallel history writer (on by default; NAMGPU_HISTORY_PAR_ZLIB=0 writes through netCDF4 alone). The same
# NetCDF-4 file as _write_payload's netCDF4 path (dimensions, variables, global attributes, zlib level 1 with byte
# shuffle), made in two steps: netCDF4 creates the file with every variable declared, then each variable's chunks are
# shuffled and deflated on the host's cores in parallel and stored with HDF5's H5Dwrite_chunk, which writes a chunk
# already filtered. Each chunk is one or more whole levels, so no chunk is padded. Every value decodes to the same
# float32 word; the chunk shape and the compressed bytes are this writer's (tests/test_history_par_zlib.py). A 12 km
# frame (954 x 835 x 60, 116 fields) is compressed by one core in the netCDF4 path. Any failure here leaves nothing
# behind and the netCDF4 path writes the frame.
PAR_ZLIB_ENV = "NAMGPU_HISTORY_PAR_ZLIB"
_H5_LIB = None


def _loaded_hdf5() -> str | None:
    """The HDF5 shared library this process loaded for netCDF4 (Linux /proc/self/maps), or None."""
    import netCDF4  # noqa: F401,PLC0415  (loads its HDF5)
    try:
        maps = Path("/proc/self/maps").read_text()
    except OSError:
        return None
    libs = sorted({ln.split()[-1] for ln in maps.splitlines()
                   if "/libhdf5" in ln and "hdf5_hl" not in ln and ln.split()[-1].startswith("/")})
    if not libs:
        return None
    nc_libs = str(Path(netCDF4.__file__).resolve().parent.parent)
    own = [p for p in libs if p.startswith(nc_libs) and "netcdf4" in p.lower()]
    if own:
        return own[0]
    return libs[0] if len(libs) == 1 else None


def _h5_lib():
    """ctypes handle on netCDF4's own HDF5 with the five calls the writer makes, or None (the netCDF4 path)."""
    global _H5_LIB
    if _H5_LIB is None:
        _H5_LIB = False
        try:
            import ctypes  # noqa: PLC0415
            path = _loaded_hdf5()
            if path:
                # PyDLL: the GIL is held through each HDF5 call. With the history writer as a thread of the
                # forecast (NAMGPU_HISTORY_WRITERS=0) another thread cannot enter the library (not built
                # thread-safe) from Python while one of these calls runs inside it. The chunks are still
                # compressed in parallel (zlib releases the GIL); the stores were serial already.
                h5 = ctypes.PyDLL(path)
                hid_t, herr_t, hsize_p = ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)
                h5.H5Fopen.argtypes, h5.H5Fopen.restype = [ctypes.c_char_p, ctypes.c_uint, hid_t], hid_t
                h5.H5Fclose.argtypes, h5.H5Fclose.restype = [hid_t], herr_t
                h5.H5Dopen2.argtypes, h5.H5Dopen2.restype = [hid_t, ctypes.c_char_p, hid_t], hid_t
                h5.H5Dclose.argtypes, h5.H5Dclose.restype = [hid_t], herr_t
                h5.H5Dset_extent.argtypes, h5.H5Dset_extent.restype = [hid_t, hsize_p], herr_t
                h5.H5Dwrite_chunk.argtypes = [hid_t, hid_t, ctypes.c_uint32, hsize_p, ctypes.c_size_t, ctypes.c_void_p]
                h5.H5Dwrite_chunk.restype = herr_t
                _H5_LIB = h5
        except (OSError, AttributeError, ImportError):
            _H5_LIB = False
    return _H5_LIB or None


def _shuffle4_zlib(chunk: np.ndarray, level: int = 1) -> bytes:
    """HDF5's byte shuffle of float32 words (byte k of every word together), then zlib at ``level``: the bytes
    HDF5's shuffle and deflate filters store for the same chunk."""
    import zlib  # noqa: PLC0415
    u8 = np.ascontiguousarray(chunk, dtype=np.float32).view(np.uint8).reshape(-1, 4)
    return zlib.compress(np.ascontiguousarray(u8.T).tobytes(), level)


def chunk_shape(shape: tuple) -> tuple:
    """The Time-first chunk of a variable of ``shape`` (without Time): a 2-D field whole; a 3-D field in slabs of
    whole levels (2 levels of a large plane, 4 of a small one, 1 when the count is odd)."""
    if len(shape) != 3:
        return (1,) + tuple(int(s) for s in shape)
    nz, ny, nx = (int(s) for s in shape)
    if ny * nx >= 250_000:
        cz = 2 if nz % 2 == 0 else 1
    else:
        cz = 4 if nz % 4 == 0 else (2 if nz % 2 == 0 else 1)
    return (1, cz, ny, nx)


def _zlib_threads() -> int:
    from namgpu import cores  # noqa: PLC0415
    from namgpu.io import io_history  # noqa: PLC0415
    return max(1, min(24, cores.usable() // max(1, io_history.writers())))


def _compressed_chunks(ex, variables, stream, slots):
    """Compress in parallel, write in the original chunk order. Compact output holds a ring of
    pinned chunks. Each slot is reused only after the corresponding encoder has returned. A
    StreamField lives in the single H_STREAM buffer and is read in full before computing the next."""
    from collections import deque  # noqa: PLC0415
    if stream is not None:
        import cupy as cp  # noqa: PLC0415
        from .io_history_fields import device_array  # noqa: PLC0415
        words = max(int(np.prod(chunk_shape(a.shape))) for _, a, _ in variables)
        ring = _pinned("compact:chunks", (slots, words))

    def ready():
        key, off, job = pending.popleft()
        return key, off, job.result()

    pending = deque()
    seq = 0
    for name, field, dims in variables:
        arr = field if stream is None else device_array(field)
        reverse = stream is not None and arr.ndim == 3 and dims[0] in LEVEL_DIMS
        n = int(arr.shape[0]) if arr.ndim == 3 else 1
        step = chunk_shape(arr.shape)[1] if arr.ndim == 3 else 1
        for z in range(0, n, step):
            # The ordinary writer can still queue the whole staged frame for parallel compression.
            if stream is not None and len(pending) == slots:
                yield ready()
            off = (0, z, 0, 0) if arr.ndim == 3 else (0,) * (1 + arr.ndim)
            k = n - z - step if reverse else z
            chunk = arr[k:k + step] if arr.ndim == 3 else arr
            if stream is not None and isinstance(chunk, cp.ndarray):
                dst = ring[seq % slots, :chunk.size].reshape(chunk.shape)
                cp.ascontiguousarray(chunk, dtype=cp.float32).get(stream=stream, out=dst, blocking=True)
                chunk = dst
            if reverse:
                chunk = chunk[::-1]
            pending.append((name, off, ex.submit(_shuffle4_zlib, chunk, 1)))
            seq += 1
    while pending:
        yield ready()


def _write_payload_h5par(path: Path, payload: dict) -> bool:
    """Write the frame as _write_payload's netCDF4 path does, with the chunks compressed in parallel. True when
    written; False (nothing written that the netCDF4 path will not replace) when it cannot."""
    import ctypes  # noqa: PLC0415
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    import netCDF4  # noqa: PLC0415

    h5 = _h5_lib()
    if h5 is None:
        return False
    valid = payload["valid"]
    d = payload["dims"]
    variables = [("XLAT", np.ascontiguousarray(payload["xlat"], dtype=np.float32), DIMS2),
                 ("XLONG", np.ascontiguousarray(payload["xlon"], dtype=np.float32), DIMS2)]
    variables += [(name, arr, dims) for name, arr, dims in payload["fields"]]
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("Time", None)
        nc.createDimension("DateStrLen", 19)
        nc.createDimension("south_north", d["south_north"])
        nc.createDimension("west_east", d["west_east"])
        nc.createDimension("bottom_top", d["bottom_top"])
        nc.createDimension("bottom_top_stag", d["bottom_top"] + 1)
        soil = {f[1].shape[0] for f in payload["fields"] if f[2][0] == "soil_layers_stag"}
        if soil:
            nc.createDimension("soil_layers_stag", soil.pop())
        t = nc.createVariable("Times", "S1", ("Time", "DateStrLen"))
        t[0, :] = netCDF4.stringtochar(np.array([valid.strftime("%Y-%m-%d_%H:%M:%S")], "S19"))
        xt = nc.createVariable("XTIME", "f4", ("Time",))
        xt[0] = payload["xtime_min"]
        for name, arr, dims in variables:
            nc.createVariable(name, "f4", ("Time",) + tuple(dims), zlib=True, complevel=1, shuffle=True,
                              chunksizes=chunk_shape(arr.shape))
        _global_attrs(nc, payload)

    u64 = ctypes.c_uint64
    fid = h5.H5Fopen(str(path).encode(), 1, 0)          # H5F_ACC_RDWR, H5P_DEFAULT
    if fid < 0:
        return False
    dsets = {}
    try:
        for name, arr, _dims in variables:
            did = h5.H5Dopen2(fid, name.encode(), 0)
            if did < 0:
                return False
            dsets[name] = did
            if h5.H5Dset_extent(did, (u64 * (1 + arr.ndim))(1, *(int(s) for s in arr.shape))) < 0:
                return False
        stream = payload.get("device_stream")
        threads = _zlib_threads()
        with ThreadPoolExecutor(max_workers=threads) as ex:
            for name, off, buf in _compressed_chunks(ex, variables, stream, 2 * threads):
                if h5.H5Dwrite_chunk(dsets[name], 0, 0, (u64 * len(off))(*off), len(buf), buf) < 0:
                    return False
    finally:
        for did in dsets.values():
            h5.H5Dclose(did)
        h5.H5Fclose(fid)
    return True


def _global_attrs(nc, payload: dict) -> None:
    """The global attributes of a history frame, in their order (both writers)."""
    d = payload["dims"]
    start = payload["start"]
    nc.MAP_PROJ = 203
    nc.CEN_LAT = payload["cen_lat"]
    nc.CEN_LON = payload["cen_lon"]
    nc.POLE_LAT = payload["pole_lat"]
    nc.POLE_LON = payload["pole_lon"]
    nc.DX = payload["dx"]
    nc.DY = payload["dy"]
    nc.WEST_EAST_GRID_DIMENSION = d["west_east"] + 1
    nc.SOUTH_NORTH_GRID_DIMENSION = d["south_north"] + 1
    nc.BOTTOM_TOP_GRID_DIMENSION = d["bottom_top"] + 1
    nc.START_DATE = start.strftime("%Y-%m-%d_%H:%M:%S")
    nc.SIMULATION_START_DATE = nc.START_DATE
    nc.TITLE = history_title(_res_from_dy(payload["dy"]), bool(payload.get("handoff")))
    if "lnsh" in payload:                      # the boundary rows on each side (maps.edge_rows leaves them off)
        nc.LNSH = payload["lnsh"]
        nc.LNSV = payload["lnsv"]
    for k, v in (payload.get("handoff") or {}).items():
        setattr(nc, k, v)                      # parent grid keys (io_history_fields.handoff_attrs)
    for k, v in (payload.get("follow") or {}).items():
        setattr(nc, k, v)                      # storm-following window (window.history_attrs)


def _write_payload(path: Path, payload: dict) -> Path:
    import netCDF4  # noqa: PLC0415

    valid = payload["valid"]
    d = payload["dims"]
    # zlib level 1 with byte shuffle, except a catalog frame (namgpu/outputs.py: payload "zlib" False), written raw:
    # the same values, so whatever is read or drawn from it is the same; 22 s of one core less a 12 km frame
    z = bool(payload.get("zlib", True))
    if z and os.environ.get(PAR_ZLIB_ENV, "").strip() != "0":
        try:
            if _write_payload_h5par(path, payload):
                return path
        except Exception as e:  # noqa: BLE001  (the netCDF4 path below writes the frame from scratch)
            print(f"woof-nam: history {Path(path).name}: parallel writer failed ({type(e).__name__}: {e}); "
                  "written by netCDF4 alone", flush=True)
    pack ={"zlib": True, "complevel": 1, "shuffle": True} if z else {"zlib": False}
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("Time", None)
        nc.createDimension("DateStrLen", 19)
        nc.createDimension("south_north", d["south_north"])
        nc.createDimension("west_east", d["west_east"])
        nc.createDimension("bottom_top", d["bottom_top"])
        nc.createDimension("bottom_top_stag", d["bottom_top"] + 1)
        soil = {f[1].shape[0] for f in payload["fields"] if f[2][0] == "soil_layers_stag"}
        if soil:                                   # parent hand-off set only (history_handoff)
            nc.createDimension("soil_layers_stag", soil.pop())
        t = nc.createVariable("Times", "S1", ("Time", "DateStrLen"))
        t[0, :] = netCDF4.stringtochar(np.array([valid.strftime("%Y-%m-%d_%H:%M:%S")], "S19"))
        xt = nc.createVariable("XTIME", "f4", ("Time",))
        xt[0] = payload["xtime_min"]
        for name, arr in (("XLAT", payload["xlat"]), ("XLONG", payload["xlon"])):
            v = nc.createVariable(name, "f4", ("Time", "south_north", "west_east"), **pack)
            v[0] = arr
        for name, arr, dims in payload["fields"]:
            # lossless: zlib level 1 with byte shuffle (2.6x on a full 12 km hour; levels 4-9 and zstd/blosc
            # measured no better than 3 % smaller, README "Output size")
            v = nc.createVariable(name, "f4", ("Time",) + dims, **pack)
            if payload.get("device_stream") is not None:
                # Raw catalog output and the serial encoder use one field at a time.
                from .io_history_fields import device_array  # noqa: PLC0415
                arr = _host(device_array(arr))
                if arr.ndim == 3 and dims[0] in LEVEL_DIMS:
                    arr = arr[::-1]
                arr = np.ascontiguousarray(arr, dtype=np.float32)
            v[0] = arr
        _global_attrs(nc, payload)
    return path


def write_history(path: Path, ctx, fields: dict, start: datetime) -> Path:
    """Synchronous form: copy, then write.  fields: name -> (device array, wrf dims tuple)."""
    return write_payload(path, prepare_history(ctx, fields, start))
