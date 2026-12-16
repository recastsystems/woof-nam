"""woof-nam columns: the any-point column store (gpuwm's rw_soundings --columns, `.wcol` per history hour).

    woof-nam columns runs/2026-11-04_18z                       (every wrfout_d01_* of a run -> <run>/columns/d01/)
    woof-nam columns runs/x/wrfout_d01_2026-11-04_19:00:00 --out runs/x/columns     (one hour, as it lands)

The store reader takes WRF's conventions, which the WOOF-NAM history does not use (io_history_fields.py): WRF's
C-grid U, V and W (one more point along x, y and z), pressure and geopotential as perturbation plus base (P + PB,
PH + PHB) and the grid-to-earth rotation (COSALPHA, SINALPHA). So each history file is first written as a WRF view
in a scratch folder (NAMGPU_SHM, default /dev/shm; <out>/.scratch on disk when that has no room), the store is
written from the view, and the view is deleted:
  - U, V, W: the history's earth-relative winds and W at mass points, averaged to the cell faces (the end faces
    take the end values); the reader averages them back to mass points, so a sounding's wind is a 1-2-1 average
    of three neighbouring columns along that component's axis (U along x, V along y, W in the vertical);
  - P = PRES (full pressure), PB = 0; PHB = 0 (PH is already the full geopotential);
  - COSALPHA = 1, SINALPHA = 0 (the winds are earth-relative already);
  - every other field as written: its compressed chunks are copied as they lie in the history file, so only U, V and W
    are decompressed here and the store's reader (Rust, every thread it is given) decompresses the fields it reads.
A run with maps (one card) starts a follower beside its forecast (`woof-nam columns <run> --follow`): it writes
the store of each history hour as the hour lands, two threads a frame, while the card runs the next hours, and the
run's tail stops it and writes the hours it had not stored on every core (NAMGPU_COLUMNS_FOLLOW=0: no follower, the tail
writes every hour). The store of an hour is the same bytes whoever writes it.
The output is `<out>/d01/<YYYYMMDDTHHMMSSZ>.wcol`, the layout WOOF's worker reads (it takes a store the engine
wrote beside the history as it is). Frames run in parallel processes, one per frame as far as cores, host
memory and the scratch folder allow, with the cores shared out.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

FRAME = re.compile(r"^wrfout_(d\d\d)_(\d{4})-(\d\d)-(\d\d)_(\d\d):(\d\d):(\d\d)$")


def _faces(x, axis):
    """Mass-point values -> face values along `axis` (n -> n + 1): interior faces are the average of the two
    neighbours, the end faces take the end values."""
    import numpy as np
    axis %= x.ndim
    n = x.shape[axis]
    shape = list(x.shape)
    shape[axis] = n + 1
    y = np.empty(shape, x.dtype)

    def at(s):
        return tuple(s if i == axis else slice(None) for i in range(x.ndim))
    y[at(slice(1, n))] = 0.5 * (x[at(slice(0, n - 1))] + x[at(slice(1, n))])
    y[at(slice(0, 1))] = x[at(slice(0, 1))]
    y[at(slice(n, n + 1))] = x[at(slice(n - 1, n))]
    return y


STAGGER = {"U": ("west_east_stag", -1), "V": ("south_north_stag", -2), "W": ("bottom_top_stag", -3)}


def _h5():
    """netCDF4's own HDF5 (history._h5_lib) with the two calls that say where a chunk lies, or None."""
    import ctypes
    from namgpu.io import history
    h5 = history._h5_lib()
    if h5 is None or not (hasattr(h5, "H5Dget_num_chunks") and hasattr(h5, "H5Dget_chunk_info")):
        return None
    hid_t, u64, u32 = ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint32
    h5.H5Dget_num_chunks.argtypes = [hid_t, hid_t, ctypes.POINTER(u64)]
    h5.H5Dget_chunk_info.argtypes = [hid_t, hid_t, u64, ctypes.POINTER(u64), ctypes.POINTER(u32),
                                     ctypes.POINTER(u64), ctypes.POINTER(u64)]
    h5.H5Dget_num_chunks.restype = h5.H5Dget_chunk_info.restype = ctypes.c_int
    return h5


def _filters(v):
    """(zlib, shuffle) of a chunked float32 variable whose chunks can be copied as they lie, else None."""
    f = v.filters() or {}
    if v.dtype != "f4" or v.chunking() == "contiguous" or any(
            on for k, on in f.items() if on and k not in ("zlib", "shuffle", "complevel")):
        return None
    return bool(f.get("zlib")), bool(f.get("zlib") and f.get("shuffle"))


def _chunks(h5, did: int, rank: int) -> list:
    """[(offset, filter mask, file address, bytes)] of a dataset's chunks."""
    import ctypes
    u64 = ctypes.c_uint64
    n = u64()
    if h5.H5Dget_num_chunks(did, 0, ctypes.byref(n)) < 0:
        raise OSError("H5Dget_num_chunks")
    out = []
    for i in range(n.value):
        off, mask, addr, size = (u64 * rank)(), ctypes.c_uint32(), u64(), u64()
        if h5.H5Dget_chunk_info(did, 0, i, off, ctypes.byref(mask), ctypes.byref(addr), ctypes.byref(size)) < 0:
            raise OSError("H5Dget_chunk_info")
        out.append((tuple(off), mask.value, addr.value, size.value))
    return out


def _chunk_view(src: Path, dst: Path, threads: int = 1) -> bool:
    """The view with every unchanged field's chunks copied as they are (no decompression); U, V and W decompressed on
    `threads` threads, averaged to the faces and stored uncompressed. False when a field is not laid out as the
    history writer lays it out, or HDF5 has no chunk calls (the netCDF4 route then writes the view)."""
    import ctypes
    import zlib
    from concurrent.futures import ThreadPoolExecutor

    import netCDF4
    import numpy as np
    h5 = _h5()
    if h5 is None:
        return False
    u64 = ctypes.c_uint64
    copies, winds, constants = [], [], []        # (name, source name), (name, source, chunk), (name, shape, chunk)
    with netCDF4.Dataset(src) as a, netCDF4.Dataset(dst, "w", format="NETCDF4") as b:
        _frame_header(a, b)

        def declare(name, like, dims, chunk, pack, attrs=True):
            v = b.createVariable(name, "f4", dims, chunksizes=chunk,
                                 **({"zlib": True, "complevel": 1, "shuffle": pack[1]} if pack[0] else {"zlib": False}))
            if attrs:
                v.setncatts({k: like.getncattr(k) for k in like.ncattrs() if k != "_FillValue"})

        for name, v in a.variables.items():
            pack = _filters(v)
            if name in STAGGER and v.ndim == 4:
                if pack is None or v.shape[0] != 1:
                    return False
                dim, axis = STAGGER[name]
                dims = list(v.dimensions)
                dims[axis] = dim
                face = [int(n) for n in v.shape]
                face[axis] += 1
                winds.append((name, tuple(v.shape), tuple(v.chunking()), pack, tuple(face)))
                declare(name, v, tuple(dims), (1, 1, face[2], face[3]), (False, False))
            elif pack is None:
                data = v[:]
                w = b.createVariable(name, data.dtype, v.dimensions)
                w.setncatts({k: v.getncattr(k) for k in v.ncattrs() if k != "_FillValue"})
                w[:] = data
            else:
                copies.append((name, name, tuple(v.shape)))
                declare(name, v, v.dimensions, v.chunking(), pack)
        pres, ph, hgt = (a.variables[k] for k in ("PRES", "PH", "HGT"))
        if any(_filters(v) != (True, True) for v in (pres, ph)):
            return False
        copies.append(("P", "PRES", tuple(pres.shape)))
        declare("P", pres, pres.dimensions, pres.chunking(), (True, True))
        for name, like in (("PB", pres), ("PHB", ph)):
            constants.append((name, tuple(like.shape), tuple(like.chunking())))
            declare(name, like, like.dimensions, like.chunking(), (True, True), attrs=False)
        for name, value in (("COSALPHA", np.ones), ("SINALPHA", np.zeros)):
            b.createVariable(name, "f4", hgt.dimensions)[:] = value(hgt.shape, np.float32)

    fa = h5.H5Fopen(str(src).encode(), 0, 0)             # read only
    fb = h5.H5Fopen(str(dst).encode(), 1, 0)             # read and write
    opened = []
    raw = os.open(src, os.O_RDONLY)

    def dataset(fid, name):
        did = h5.H5Dopen2(fid, name.encode(), 0)
        if did < 0:
            raise OSError(f"H5Dopen2 {name}")
        opened.append(did)
        return did

    def target(name, shape):
        did = dataset(fb, name)
        if h5.H5Dset_extent(did, (u64 * len(shape))(*shape)) < 0:
            raise OSError(f"H5Dset_extent {name}")
        return did

    def store(did, off, mask, data):
        if h5.H5Dwrite_chunk(did, 0, mask, (u64 * len(off))(*off), len(data), data) < 0:
            raise OSError("H5Dwrite_chunk")
    try:
        if fa < 0 or fb < 0:
            raise OSError("H5Fopen")
        for name, source, shape in copies:
            did = target(name, shape)
            for off, mask, addr, size in _chunks(h5, dataset(fa, source), len(shape)):
                store(did, off, mask, os.pread(raw, size, addr))
        for name, shape, chunk in constants:
            did = target(name, shape)
            zero = zlib.compress(bytes(4 * int(np.prod(chunk))), 1)
            for off in np.ndindex(*(-(-n // c) for n, c in zip(shape, chunk))):
                store(did, [o * c for o, c in zip(off, chunk)], 0, zero)
        with ThreadPoolExecutor(max(1, threads)) as ex:
            for name, shape, chunk, (packed, shuffled), face in winds:
                x = np.empty(shape, np.float32)

                def inflate(row, x=x, chunk=chunk, packed=packed, shuffled=shuffled, shape=shape):
                    off, mask, addr, size = row
                    if mask:
                        raise OSError("a chunk stored without its filters")
                    buf = os.pread(raw, size, addr)
                    buf = np.frombuffer(zlib.decompress(buf) if packed else buf, np.uint8)
                    if shuffled:
                        buf = np.ascontiguousarray(buf.reshape(4, -1).T)
                    part = buf.reshape(-1).view(np.float32).reshape(chunk)
                    inside = tuple(slice(o, min(o + c, n)) for o, c, n in zip(off, chunk, shape))
                    x[inside] = part[tuple(slice(0, s.stop - s.start) for s in inside)]
                list(ex.map(inflate, _chunks(h5, dataset(fa, name), len(shape))))
                axis = STAGGER[name][1]
                did = target(name, face)
                if axis == -3:
                    levels = iter(_faces(x, axis)[0])
                else:                                       # each level's faces are its own
                    levels = ex.map(lambda k, x=x, axis=axis: _faces(x[0, k], axis), range(shape[1]))
                for k, level in enumerate(levels):
                    store(did, (0, k, 0, 0), 0, np.ascontiguousarray(level).tobytes())
    finally:
        os.close(raw)
        for did in opened:
            h5.H5Dclose(did)
        for fid in (fa, fb):
            if fid >= 0:
                h5.H5Fclose(fid)
    return True


def _frame_header(a, b) -> None:
    """The view's dimensions (the staggered ones added) and global attributes."""
    for k, d in a.dimensions.items():
        b.createDimension(k, None if d.isunlimited() else len(d))
    b.createDimension("west_east_stag", len(a.dimensions["west_east"]) + 1)
    b.createDimension("south_north_stag", len(a.dimensions["south_north"]) + 1)
    if "bottom_top_stag" not in b.dimensions:
        b.createDimension("bottom_top_stag", len(a.dimensions["bottom_top"]) + 1)
    b.setncatts({k: a.getncattr(k) for k in a.ncattrs()})


def wrf_view(src: Path, dst: Path, threads: int = 1) -> Path:
    """Write the WRF-convention view of one WOOF-NAM history file (see the module docstring)."""
    try:
        if _chunk_view(Path(src), Path(dst), threads):
            return dst
    except Exception as e:  # noqa: BLE001 - the netCDF4 route below writes the view from scratch
        print(f"columns: {Path(src).name}: {type(e).__name__}: {e}; its view is written through netCDF4", flush=True)
    return _netcdf4_view(Path(src), Path(dst))


def _netcdf4_view(src: Path, dst: Path) -> Path:
    """The view through netCDF4 alone, every field read and written: the reference of _chunk_view, and its stand-in
    where the history file is not laid out as the history writer lays it out."""
    import netCDF4
    import numpy as np
    with netCDF4.Dataset(src) as a, netCDF4.Dataset(dst, "w", format="NETCDF4") as b:
        _frame_header(a, b)

        def put(name, dims, data, like=None):
            v = b.createVariable(name, data.dtype if hasattr(data, "dtype") else "f4", dims)
            if like is not None:
                v.setncatts({k: like.getncattr(k) for k in like.ncattrs() if k != "_FillValue"})
            v[:] = data
        for name, v in a.variables.items():
            dims = list(v.dimensions)
            data = v[:]
            if name in STAGGER and v.ndim == 4:
                dim, axis = STAGGER[name]
                dims[axis] = dim
                data = _faces(np.asarray(data), axis)
            put(name, tuple(dims), data, v)
        pres = a.variables["PRES"]
        put("P", pres.dimensions, np.asarray(pres[:]), pres)
        put("PB", pres.dimensions, np.zeros(pres.shape, np.float32))
        ph = a.variables["PH"]
        put("PHB", ph.dimensions, np.zeros(ph.shape, np.float32))
        hgt = a.variables["HGT"]
        put("COSALPHA", hgt.dimensions, np.ones(hgt.shape, np.float32))
        put("SINALPHA", hgt.dimensions, np.zeros(hgt.shape, np.float32))
    return dst


PREFIX = "woof-nam-columns-"


def _one(frame: str, out: str, scratch: str, threads: int, exe: str, owner: int | None = None,
         alt: str | None = None, need: int = 0) -> dict:
    """View + store for one history file, in its own process. The view folder is named after the parent
    (woof-nam-columns-<owner>-*), so the parent removes it whatever ends this worker. Before the view is written the
    scratch folder's room is read again: with less than `need` bytes free (the view's size) the view goes to `alt`
    (the disk scratch beside the store) instead, and the record says so."""
    from namgpu.io import scratch as scr
    t0 = time.perf_counter()
    name = Path(frame).name
    note = None
    if alt and need and scratch and scratch != alt and scr.free_bytes(scratch) < need:
        note = (f"{scratch} had {scr.free_bytes(scratch) / 1e9:.1f} GB free for a {need / 1e9:.1f} GB view: "
                f"view written in {alt}")
        scratch = alt
    if scratch:
        Path(scratch).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{PREFIX}{owner if owner is not None else os.getppid()}-",
                                     dir=scratch) as tmp:
        view = wrf_view(Path(frame), Path(tmp) / name, threads)
        t1 = time.perf_counter()
        req = Path(tmp) / "request.json"
        req.write_text(json.dumps({"sources": [{"path": str(view), "domain": FRAME.match(name)[1], "member": "det"}],
                                   "out": str(out), "tile": 16, "threads": threads}))
        r = subprocess.run([exe, "--columns", str(req)], capture_output=True, text=True)
    rec = {"frame": name, "rc": r.returncode, "view_s": round(t1 - t0, 2), "store_s": round(time.perf_counter() - t1, 2)}
    if note:
        rec["note"] = note
    for line in r.stdout.splitlines():
        if line.startswith("COLUMNS "):
            path, *fields = line[len("COLUMNS "):].rsplit(" ", 2)
            rec.update(path=path, **dict(f.split("=", 1) for f in fields))
    if r.returncode:
        rows = [x for x in r.stderr.splitlines() if x.strip()]
        rec["error"] = (rows[-1] if rows else f"exit {r.returncode}")[:300]
    return rec


def frames_of(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        if p.is_dir():
            # a run's carrier frames (namgpu/outputs.py: rain only) and its light frames (only what the maps read)
            # hold no column to store
            from namgpu import outputs  # noqa: PLC0415
            keep = outputs.files(p, "columns")
            out += sorted(f for f in p.glob("wrfout_d*") if FRAME.match(f.name) and (keep is None or f.name in keep))
        elif FRAME.match(p.name):
            out.append(p)
    return out


def _meminfo_available() -> int | None:
    """MemAvailable from /proc/meminfo in bytes (None where there is no /proc)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _cgroup_headroom(proc_cgroup: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> int | None:
    """Bytes this process's cgroup (v2) and each cgroup above it can still take before its memory.max: the smallest
    of max - (current - reclaimable file cache). Shared memory (/dev/shm, where the views are written) is charged
    and is not reclaimable, so it counts as used. None with no limit anywhere, or no cgroup v2."""
    try:
        rel = next((ln.split("::", 1)[1] for ln in Path(proc_cgroup).read_text().splitlines() if ln.startswith("0::")),
                   None)
    except OSError:
        return None
    if rel is None:
        return None
    best = None
    d = Path(root + rel.rstrip("/")) if rel.strip("/") else Path(root)
    while True:
        try:
            mx = (d / "memory.max").read_text().strip()
            if mx != "max":
                cur = int((d / "memory.current").read_text())
                stat = dict(ln.split() for ln in (d / "memory.stat").read_text().splitlines() if ln.count(" ") == 1)
                cache = max(0, int(stat.get("file", 0)) - int(stat.get("shmem", 0)))
                room = max(0, int(mx) - (cur - cache))
                best = room if best is None else min(best, room)
        except (OSError, ValueError):
            pass
        if d == Path(root) or Path(root) not in d.parents:
            break
        d = d.parent
    return best


def _mem_available() -> int | None:
    """Memory the workers can use: MemAvailable, or the room left under the cgroup's memory.max when that is
    smaller. Breakage it prevents: in a login session capped at 80 GiB on a 123 GB host the count followed the host's
    MemAvailable, and beside the run's GRIB2 follower the kernel killed two workers at the cap (BrokenProcessPool,
    no store; arctic-front 0.2.1 candidate run)."""
    vals = [v for v in (_meminfo_available(), _cgroup_headroom()) if v is not None]
    return min(vals) if vals else None


# The WRF view is the history uncompressed with U, V, W one point longer and P, PB, PHB, COSALPHA, SINALPHA added:
# 4.27 GB (view_bytes) for the 1.24 GB 12 km hour 0 of the arctic-front run (3.60 GB uncompressed; fix/shm-leftovers
# proof run, 2026-11-11). The 2.5-3.0 GB views left by the candidate's broken pool were cut short by the kill. Used
# only when the header cannot be read.
VIEW_RATIO = 3.4


def view_bytes(frames: list[Path]) -> int:
    """Bytes of the largest frame's WRF view, from its header (every variable uncompressed, the staggered winds one
    point longer, the five added fields), 2 % over for the file's own structure."""
    import numpy as np
    if not frames:
        return 0
    big = max(frames, key=lambda f: f.stat().st_size)
    try:
        import netCDF4
        with netCDF4.Dataset(big) as a:
            n = 0
            for name, v in a.variables.items():
                shape = list(v.shape)
                if name in STAGGER and v.ndim == 4:
                    shape[STAGGER[name][1]] += 1
                try:
                    item = np.dtype(v.dtype).itemsize
                except TypeError:
                    item = 1
                n += int(np.prod(shape)) * item
            for src, k in (("PRES", 2), ("PH", 1), ("HGT", 2)):    # P + PB, PHB, COSALPHA + SINALPHA
                if src in a.variables:
                    n += k * int(np.prod(a.variables[src].shape)) * 4
        return int(n * 1.02) + (1 << 20)
    except Exception:  # noqa: BLE001 - no netCDF4, or not a netCDF file
        return int(VIEW_RATIO * big.stat().st_size)


def auto_workers(frames: list[Path], cores: int, scratch: str | None, mem_available: int | None = None,
                 scratch_free: int | None = None, view: int | None = None) -> int:
    """Frames written at once: one per frame, bounded by the cores, by memory and by the room on the scratch folder.
    A worker holds its WRF view on scratch and about as much again in its own memory while it builds the view (a
    worker the kernel killed at the session's memory.max had 2.84 GB anon beside a view still being written,
    arctic-front 0.2.1 candidate, 2026-11-11 08:47Z). So a worker counts one view of memory, two when the scratch is tmpfs (its
    pages are memory, charged to the same cgroup), and one view of the scratch folder's FREE room (free space, less
    what NAMGPU_SHM_CAP_MIB leaves the package). Breakage it prevents: the bound counted three compressed history
    files of memory and one compressed file of scratch, so 16 workers wrote 16 views (45 GB of /dev/shm) beside the
    GRIB2 follower, the kernel killed two at the session's 80 GiB cap, and the store ended in BrokenProcessPool.
    Before any bound the count was fixed at 4, and the 13-frame store of a 7.6 km run took 281 s on 1 to 4 cores of
    a 96-core host (release check 2026-11-09)."""
    from namgpu.io import scratch as scr
    if not frames:
        return 1
    view = max(1, view if view is not None else view_bytes(frames))
    n = min(len(frames), max(1, cores))
    ram = bool(scratch) and scr.in_ram(scratch)
    avail = _mem_available() if mem_available is None else mem_available
    if avail:
        n = min(n, max(1, int(avail * 0.6) // ((2 if ram else 1) * view)))
    if scratch_free is None and scratch:
        scratch_free = scr.free_bytes(scratch)
    if scratch_free is not None and scratch:
        n = min(n, max(1, int(scratch_free * 0.9) // view))
    return max(1, n)


def _pool_context():
    """The workers' start method: forkserver (spawn where there is none), on every Python. A forked worker inherits
    this process's SIGTERM handler, which turns the pool's own terminate() into an exception the worker catches and
    outlives, so a pool broken by a killed worker never finished shutting down; it also inherits both ends of the
    pool's pipes and the state of every thread's locks. The forkserver's socket goes in a short folder when TMPDIR is
    long (namgpu.cores.pool_context)."""
    from namgpu import cores as _cores  # noqa: PLC0415
    return _cores.pool_context()


def _kill_pool(ex) -> None:
    """Stop a pool's worker processes now (a signal or an error in this process): shutdown() would wait for them."""
    for p in list((getattr(ex, "_processes", None) or {}).values()):
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass
    ex.shutdown(wait=False, cancel_futures=True)


def _children(pid: int) -> list[int]:
    """Every process under `pid` (from /proc), deepest last."""
    kids = []
    try:
        names = [d for d in os.listdir("/proc") if d.isdigit()]
    except OSError:
        return kids
    parent = {}
    for d in names:
        try:
            with open(f"/proc/{d}/stat") as fh:
                parent[int(d)] = int(fh.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            pass
    todo = [pid]
    while todo:
        p = todo.pop()
        for c, pp in parent.items():
            if pp == p:
                kids.append(c)
                todo.append(c)
    return kids


def _kill_tree(ex) -> None:
    """End a pool's workers and every process under them (a worker's rw_soundings): _kill_pool alone leaves the store
    process of an hour running, writing the .wcol the tail writes too."""
    for p in list((getattr(ex, "_processes", None) or {}).values()):
        for c in reversed(_children(p.pid)):
            try:
                os.kill(c, signal.SIGKILL)
            except OSError:
                pass
    _kill_pool(ex)


def write(frames: list[Path], out: Path, workers: int | None = None, scratch: str | None = None,
          exe: str | None = None, log=None) -> dict:
    """The store for `frames` under `out` (<out>/<domain>/<stamp>.wcol). Returns {"files", "seconds", "failed"}.

    Scratch: the views go to `scratch` (default NAMGPU_SHM, else /dev/shm) while it has room for them, else to the
    disk folder <out>/.scratch (one line says so). Whatever ends a worker or this process (the OOM killer, a broken
    pool, an error, SIGTERM), every view folder of this run is removed before write returns or raises: the folders
    are named after this process (woof-nam-columns-<pid>-*), and a later run removes those of a process that has
    ended (scratch.sweep). A pool that breaks is run again for the frames it had not finished, with half the workers,
    down to one."""
    from concurrent.futures import as_completed
    from concurrent.futures.process import BrokenProcessPool

    from namgpu.io import scratch as scr
    log = log or (lambda m: print(m, flush=True))
    if exe is None:
        from gpuwm.soundings import binary
        exe = str(binary())
    t0 = time.perf_counter()
    # the cores this process may use (affinity set and cgroup quota), not the host's: under `taskset -c 0-11` on a
    # 24-core host the store planned its workers and their threads for 24 cores (2026-11-11)
    from namgpu import cores as coremod
    cores = coremod.usable()
    out.mkdir(parents=True, exist_ok=True)
    alt = str(out / ".scratch")
    if scratch is None:
        r = scr.root()
        scratch = str(r) if r is not None else None
    for d in dict.fromkeys(x for x in (scratch, alt) if x and Path(x).is_dir()):
        scr.sweep(d, log=log)
    view = view_bytes(frames)
    if scratch and frames and scr.free_bytes(scratch) < view * 1.05:
        log(f"columns: {scratch} has {scr.free_bytes(scratch) / 1e9:.1f} GB free, under one "
            f"{view / 1e9:.1f} GB view: the views go to {alt} (disk, slower)")
        scratch = alt
    workers = max(1, min(workers or auto_workers(frames, cores, scratch, view=view), len(frames) or 1))
    threads = max(1, cores // workers)
    owner = os.getpid()
    owned_scratch = scratch
    if owned_scratch:
        scr.own(owned_scratch)         # the views carry this id: alive for a sweep in any PID namespace
    recs: dict = {}
    todo = list(frames)

    def clean():
        for d in dict.fromkeys(x for x in (scratch, alt) if x):
            scr.remove_own(d, PREFIX, owner)
        try:
            Path(alt).rmdir()                 # only when empty
        except OSError:
            pass

    import signal
    import threading
    old_term = None
    if threading.current_thread() is threading.main_thread():
        def _term(signum, _frame):
            raise SystemExit(128 + signum)
        old_term = signal.signal(signal.SIGTERM, _term)
    try:
        while todo:
            broken = False
            ex = ProcessPoolExecutor(workers, mp_context=_pool_context())
            try:
                futs = {ex.submit(_one, str(f), str(out), scratch, threads, exe, owner, alt, view): f for f in todo}
                for fut in as_completed(futs):
                    try:
                        recs[futs[fut]] = fut.result()
                    except BrokenProcessPool:
                        broken = True
            except BaseException:
                _kill_pool(ex)
                raise
            ex.shutdown(wait=True)
            clean()                           # a broken pool's other workers were terminated inside their views
            todo = [f for f in todo if f not in recs]
            if not broken or not todo:
                break
            if workers == 1:
                for f in todo:
                    recs[f] = {"frame": f.name, "rc": -9, "view_s": 0.0, "store_s": 0.0,
                               "error": "its worker process ended abruptly with one worker left (killed: memory?)"}
                break
            workers = max(1, workers // 2)
            threads = max(1, cores // workers)
            log(f"columns: a worker process ended abruptly (the kernel's OOM killer or a signal); the pool's views "
                f"are removed and {len(todo)} frames are written again with {workers} workers")
    finally:
        clean()
        if owned_scratch:
            scr.disown(owned_scratch)         # the views are gone: nothing of this store stays in the scratch folder
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
    for r in recs.values():
        if r.get("note"):
            log(f"columns: {r['frame']}: {r['note']}")
    recs_l = [recs[f] for f in frames if f in recs]
    failed = [r for r in recs_l if r["rc"]]
    return {"files": recs_l, "seconds": round(time.perf_counter() - t0, 2), "failed": len(failed),
            "parallelism": f"{workers} processes x {threads} threads"}


#: The column follower. Breakage it prevents: the tail of a 12 km 6 h run waited 36 s on 24 cores (48 s with 0.3.2's
#: view, 96 s on a busy host) for the store of seven hours the card had finished long before, every core idle while
#: the forecast ran.
FOLLOW_ENV = "NAMGPU_COLUMNS_FOLLOW"          # "0": no follower; the tail writes every hour
FOLLOWER_FILE = "columns.follower.json"        # <run>/: the follower's PID and the run's
FOLLOWER_LOG = "columns.follower.log"          # <run>/: its lines
FOLLOW_STOP = ".columns-follow.stop"           # <run>/: the tail asks it to take no more hours
FOLLOW_RECORD = ".follow.json"                 # <store>/: the hours it began and the hours it stored
FOLLOW_THREADS = 2                             # per frame: the store scales poorly with threads, so frames run apart


def follow_on() -> bool:
    """A run starts the follower unless NAMGPU_COLUMNS_FOLLOW=0."""
    return os.environ.get(FOLLOW_ENV, "").strip() != "0"


def _stamp(f: Path) -> list:
    st = Path(f).stat()
    return [int(st.st_size), int(st.st_mtime_ns)]


def _read_record(out: Path) -> dict:
    try:
        r = json.loads((Path(out) / FOLLOW_RECORD).read_text())
        return {"begun": [str(n) for n in r.get("begun", [])], "done": dict(r.get("done", {}))}
    except (OSError, ValueError, AttributeError):
        return {"begun": [], "done": {}}


def _write_record(out: Path, rec: dict) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{FOLLOW_RECORD}.{os.getpid()}.part"
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, out / FOLLOW_RECORD)


def followed(frames: list[Path], out: Path) -> tuple[dict, set]:
    """({frame: its record} for the hours the follower stored that still hold: the frame unchanged since and the store
    file there with its bytes; the names of the hours it began)."""
    rec = _read_record(out)
    done = {}
    for f in frames:
        d = rec["done"].get(f.name)
        try:
            if d and d.get("stamp") == _stamp(f) and Path(d["path"]).stat().st_size == int(d["bytes"]):
                done[f] = d
        except (OSError, KeyError, TypeError, ValueError):
            pass
    return done, set(rec["begun"])


def _alive(pid: int | None) -> bool:
    """`pid` runs (not ended, not a zombie). None: no parent to watch."""
    if not pid:
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except OSError:                  # alive, someone else's
        return True
    try:
        with open(f"/proc/{int(pid)}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def follow(run: Path, out: Path | None = None, parent: int | None = None, workers: int | None = None,
           threads: int = FOLLOW_THREADS, poll_s: float = 2.0, log=None, executor=None, one=None,
           exe: str | None = None) -> dict:
    """Write the store of each hour of `run` as it lands (a history file appears under its name only when it is whole:
    history.write_payload), until <run>/.columns-follow.stop appears (the tail: the hours begun are finished, then it
    returns) or `parent` ends (the run: the hours in hand are stopped and their views removed). An hour is begun only
    while the scratch folder keeps room for three views (the view, and the history writer's blocks beside it) and the
    host for two. Returns {"stored", "failed", "seconds"}."""
    from namgpu import cores as coremod
    from namgpu.io import scratch as scr
    log = log or (lambda m: print(m, flush=True))
    t0 = time.perf_counter()
    t_start = time.time_ns() - 5_000_000_000            # an hour written from here on is this run's
    run = Path(run).resolve()
    out = (Path(out) if out else run / "columns").resolve()
    if exe is None:
        from gpuwm.soundings import binary
        exe = str(binary())
    cores = coremod.usable()
    threads = max(1, min(int(threads), cores))
    workers = max(1, int(workers) if workers else min(4, max(1, cores // 8)))
    r = scr.root()
    scratch = str(r) if r is not None else None
    alt = str(out / ".scratch")
    owner = os.getpid()
    rec = _read_record(out)
    rec["begun"] = [n for n in rec["begun"] if n in rec["done"]]    # a follower before this one: its unfinished hours
    _write_record(out, rec)
    stop = run / FOLLOW_STOP
    if scratch:
        scr.own(scratch)
    old_term = None
    if threading.current_thread() is threading.main_thread():
        def _term(signum, _frame):
            raise SystemExit(128 + signum)
        old_term = signal.signal(signal.SIGTERM, _term)
    ex = executor if executor is not None else ProcessPoolExecutor(workers, mp_context=_pool_context())
    one = one or _one
    inflight: dict = {}
    stored = failed = 0
    left: set = set()                                   # hours that failed here: the tail writes them, once
    stopping = gone = False
    need = None
    try:
        while True:
            if not _alive(parent):
                gone = True
                log(f"columns follower: the run (PID {parent}) ended: {len(inflight)} hours in hand stopped")
                break
            if not stopping and stop.exists():
                # the tail asked: the hours in hand end now, with the store processes under them, and the tail
                # writes them on every core (finishing them here at two threads each kept a 6 h run's tail
                # waiting 35 s for its last hours, as long as writing all seven at the tail)
                if inflight:
                    names = [f.name for f, _ in inflight.values()]
                    if executor is None:
                        _kill_tree(ex)
                    else:
                        for fut in inflight:
                            fut.cancel()
                    inflight.clear()
                    for n in names:
                        if n in rec["begun"]:
                            rec["begun"].remove(n)
                    _write_record(out, rec)
                    log(f"columns follower: stopped by the run's tail; {len(names)} hours in hand left to it")
                    gone = True                                 # the pool is ended: no shutdown wait
                break
            if not stopping:
                for f in frames_of([run]):
                    if len(inflight) >= workers:
                        break
                    try:
                        stamp = _stamp(f)
                    except OSError:
                        continue
                    if stamp[1] < t_start:
                        continue                # on disk before this run started (an earlier run's): the tail's
                    d = rec["done"].get(f.name)
                    if ((d and d.get("stamp") == stamp) or f.name in left
                            or f.name in {g.name for g, _ in inflight.values()}):
                        continue
                    need = need or view_bytes([f])
                    room = scr.free_bytes(scratch) if scratch else None
                    avail = _mem_available()
                    if (room is not None and room < 3 * need) or (avail is not None and avail * 0.6 < 2 * need):
                        break                                   # no room now: the next poll looks again
                    rec["done"].pop(f.name, None)
                    if f.name not in rec["begun"]:
                        rec["begun"].append(f.name)
                    _write_record(out, rec)
                    try:
                        fut = ex.submit(one, str(f), str(out), scratch, threads, exe, owner, alt, need)
                    except Exception as e:  # noqa: BLE001  (a broken pool: the tail writes the rest)
                        rec["begun"].remove(f.name)
                        _write_record(out, rec)
                        log(f"columns follower: {type(e).__name__}: {e}; the run's tail writes the hours left")
                        stopping = True
                        break
                    inflight[fut] = (f, stamp)
            for fut in [x for x in inflight if x.done()]:
                f, stamp = inflight.pop(fut)
                try:
                    res = fut.result()
                except BaseException as e:  # noqa: BLE001
                    res = {"rc": -1, "error": f"{type(e).__name__}: {e}"}
                if not res.get("rc") and res.get("path"):
                    rec["done"][f.name] = {"stamp": stamp, "path": str(Path(res["path"]).resolve()),
                                           "bytes": int(res.get("bytes", 0)), "view_s": res.get("view_s"),
                                           "store_s": res.get("store_s")}
                    stored += 1
                else:
                    if f.name in rec["begun"]:
                        rec["begun"].remove(f.name)             # the tail writes it
                    failed += 1
                    left.add(f.name)
                    log(f"columns follower: {f.name}: {res.get('error') or 'rc ' + str(res.get('rc'))}; the run's "
                        "tail writes it")
                    if "Broken" in str(res.get("error", "")):
                        stopping = True
                _write_record(out, rec)
            if stopping and not inflight:
                break
            time.sleep(poll_s)
    except BaseException:
        gone = True
        raise
    finally:
        if executor is None:
            if gone or inflight:
                _kill_tree(ex)
            else:
                ex.shutdown(wait=True)
        for d in dict.fromkeys(x for x in (scratch, alt) if x):
            scr.remove_own(d, PREFIX, owner)
        if scratch:
            scr.disown(scratch)
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
    return {"stored": stored, "failed": failed, "seconds": round(time.perf_counter() - t0, 2)}


def start_follower(run: Path, log_file: Path | None = None):
    """Start the follower for `run` (a child of this process, which it watches; no card). Returns its Popen, or None
    when NAMGPU_COLUMNS_FOLLOW=0."""
    if not follow_on():
        return None
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    try:
        (run / FOLLOW_STOP).unlink()
    except FileNotFoundError:
        pass
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    fh = open(log_file or run / FOLLOWER_LOG, "ab")
    try:
        p = subprocess.Popen([sys.executable, "-m", "namgpu.io.columns", str(run), "--follow", "--parent",
                              str(os.getpid())], stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env=env)
    finally:
        fh.close()
    (run / FOLLOWER_FILE).write_text(json.dumps({"pid": p.pid, "run_pid": os.getpid()}))
    return p


def _gone_or_reaped(pid: int) -> bool:
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)          # this process's child (the run after its re-exec)
        if done == pid:
            return True
    except ChildProcessError:
        pass
    return not _alive(pid)


def stop_follower(run: Path, wait_s: float = 0.0) -> int | None:
    """Ask the follower of `run` to take no more hours; with wait_s, wait that long for it to end (then end it).
    Returns its PID while it still runs, else None."""
    run = Path(run)
    try:
        pid = int(json.loads((run / FOLLOWER_FILE).read_text())["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    try:
        (run / FOLLOW_STOP).touch()
    except OSError:
        pass
    end = time.monotonic() + wait_s
    while not _gone_or_reaped(pid):
        if time.monotonic() >= end:
            if wait_s > 0:
                for sig, grace in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 5.0)):
                    try:
                        os.kill(pid, sig)
                    except OSError:
                        break
                    t = time.monotonic() + grace
                    while time.monotonic() < t and not _gone_or_reaped(pid):
                        time.sleep(0.2)
                    if _gone_or_reaped(pid):
                        return None
            return pid
        time.sleep(0.2)
    return None


def finish(run: Path, out: Path | None = None, log=None, write_fn=None, wait_s: float = 120.0) -> dict:
    """The run's tail: the follower stops (the hours in hand end with it), then every hour it had not stored is written
    on every core. As write() returns, with "followed" (the hours the follower stored)."""
    run = Path(run)
    out = Path(out) if out else run / "columns"
    write_fn = write_fn or write
    t0 = time.perf_counter()
    frames = frames_of([run])
    stop_follower(run, wait_s=wait_s)
    done, _ = followed(frames, out)
    rest = [f for f in frames if f not in done]
    recs, par = {}, "the follower beside the forecast"
    if rest:
        res = write_fn(rest, out, log=log)
        recs.update({f: r for f, r in zip(rest, res["files"])})
        par = res["parallelism"]
    for f, d in done.items():
        recs.setdefault(f, {"frame": f.name, "rc": 0, "path": d["path"], "bytes": str(d["bytes"]),
                            "view_s": d.get("view_s") or 0.0, "store_s": d.get("store_s") or 0.0, "followed": True})
    files = [recs[f] for f in frames if f in recs]
    return {"files": files, "seconds": round(time.perf_counter() - t0, 2),
            "failed": sum(1 for r in files if r.get("rc")), "followed": sum(1 for r in files if r.get("followed")),
            "parallelism": par}


def main(argv=None) -> int:
    from namgpu.cli import HelpFormatter
    ap = argparse.ArgumentParser(
        description="Write the any-point column store (gpuwm rw_soundings, one .wcol file per history hour) for a "
                    "run folder or for single history files. A sounding at any point and hour is then read from the "
                    "store (gpuwm soundings). Runs on all cores; no GPU.",
        epilog="examples:\n  woof-nam columns runs/2025-03-14_12z\n"
               "  woof-nam columns runs/x/wrfout_d01_2025-03-14_13:00:00 --out runs/x/columns",
        formatter_class=HelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="a run folder (every wrfout_d01_*) or history files")
    ap.add_argument("--out", type=Path, default=None, help="store folder (default <run>/columns)")
    ap.add_argument("--workers", type=int, default=None,
                    help="frames written at once (default: one per frame, bounded by cores, host memory and the "
                         "scratch folder)")
    ap.add_argument("--follow", action="store_true",
                    help="with one run folder: write each hour as it lands, until <run>/.columns-follow.stop appears "
                         "or --parent ends (a run with maps starts one; NAMGPU_COLUMNS_FOLLOW=0 starts none)")
    ap.add_argument("--parent", type=int, default=None, help="with --follow: stop when this process ends")
    a = ap.parse_args(argv)
    if a.follow:
        if len(a.paths) != 1 or not a.paths[0].is_dir():
            ap.error("--follow takes one run folder")
        try:
            os.nice(10)                  # the forecast's own host work first
        except OSError:
            pass
        res = follow(a.paths[0], a.out, a.parent, a.workers)
        print(f"columns follower: {res['stored']} hours stored, {res['failed']} left to the tail, {res['seconds']} s",
              flush=True)
        return 0
    frames = frames_of(a.paths)
    if not frames:
        ap.error("no wrfout_dNN_YYYY-MM-DD_HH:MM:SS history files in " + ", ".join(map(str, a.paths)))
    out = a.out or ((a.paths[0] if a.paths[0].is_dir() else a.paths[0].parent) / "columns")
    res = write(frames, out, a.workers)
    for r in res["files"]:
        print(f"{r['frame']}: " + (f"{r.get('path')} {r.get('bytes')} bytes" if not r["rc"] else f"FAILED {r['error']}")
              + f" (view {r['view_s']} s, store {r['store_s']} s)", flush=True)
    print(f"columns: {len(frames) - res['failed']} of {len(frames)} in {res['seconds']} s ({res['parallelism']}) "
          f"-> {out}", flush=True)
    return 1 if res["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
