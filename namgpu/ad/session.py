"""Recording a woof-nam forecast step and running its adjoint backwards.

How it works:

- ``namgpu.kernels.LAUNCH_HOOK`` and ``namgpu.driver.UNIT_RUNNER`` are two empty slots in the forward
  code (``None`` in every forecast). While an :class:`Adjoint` records, they are filled: each kernel the
  step launches is launched unchanged, after a copy of every device array it is handed; the copy and a
  reverse callback go on a launch tape (``gpuwm.ad.tape.StepTape`` holds the copies, under a byte budget).
  The radiation unit is recorded as one piece and reversed by the radiation adjoint, which replays the
  unit's intermediates with the released kernels and checks they equal what the forward wrote.
- ``backward`` walks the tape last-in first-out: it puts each launch's arrays back as they were before the
  launch, then runs that kernel's adjoint, which adds into float64 adjoint arrays kept one per device
  allocation. The forward state arrays end the sweep holding their start-of-window values.
- A window of several steps is reversed one step at a time from checkpoints (``gpuwm.ad.revolve``):
  the state is saved at some steps, each step is recorded again from the nearest saved state when it is
  reversed, and the adjoint arrays of the state carry the gradient from one step to the one before.

Nothing here changes a forward kernel, a forward launch or the order of launches; the slots are emptied
when the session closes. A forecast that never imports ``namgpu.ad`` never touches any of it.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from namgpu.ad import modified, suite

#: the state the adjoint gives gradients for, and the fields a response may be read from
PROGNOSTIC = ("T", "U", "V", "W", "PD", "Q", "CW", "F_ICE", "F_RAIN", "F_RIMEF", "STC", "SMC", "SH2O", "THS",
              "TSKIN")
RESPONSE_FIELDS = PROGNOSTIC + ("QC", "QR", "QS", "QI", "QG", "Q2")

#: fields the radiation unit reads or writes; copied before it runs so its adjoint starts from them
RAD_FIELDS = (
    "T", "Q", "PD", "QC", "QR", "QS", "QI", "QG", "CW",
    "TSKIN", "ALBEDO", "EPSR", "SM", "SICE", "GLAT", "GLON", "CUPPT",
    "RSWTT", "RLWTT", "RSWIN", "RSWOUT", "RSWINC", "RSWTOA",
    "RLWIN", "RLWTOA", "SIGT4", "CLDFRA", "CFRACL", "CFRACM", "CFRACH",
    "ACFRST", "ACFRCV", "CZMEAN", "CZEN", "NCFRST", "NCFRCV", "TSFC",
)
#: outputs of the radiation unit the replay must reproduce word for word
RAD_REPLAY_CHECK = ("CLDFRA", "RLWIN", "RSWIN", "RLWTOA", "RSWTOA")

#: diagnostics and counters with no effect on the prognostic state: their reverse does nothing
NO_EFFECT = ("io_uphlcy", "io_max_fields", "bucket_reset", "aer_trop_fill")

#: how the radiation adjoint treats cloud fraction (see docs/adjoint.md): "held" (the default) omits the
#: sensitivity of radiation to cloud fraction; "live" differentiates it
CLOUD_FRACTION_MODES = ("held", "live")


def copy_tables(tables, keep_bases):
    """A copy of ``ctx.tables`` deep enough to put the run's caches and counters back: device and host arrays
    are copied, dicts, lists and tuples are rebuilt, anything else is kept by reference. An array that lives
    in a state array's allocation (``keep_bases``) is kept by reference, so it still aliases that array."""
    import cupy as cp  # noqa: PLC0415

    def walk(v):
        if isinstance(v, cp.ndarray):
            return v if int(v.data.mem.ptr) in keep_bases else v.copy()
        if isinstance(v, np.ndarray):
            return v.copy()
        if type(v) is dict:
            return {k: walk(x) for k, x in v.items()}
        if type(v) is list:
            return [walk(x) for x in v]
        if type(v) is tuple:
            return tuple(walk(x) for x in v)
        return v
    return walk(tables)


class MissingAdjoint(KeyError):
    """The step launched a kernel that has no adjoint."""


class WindowCrossesBoundaryRead(ValueError):
    """The window reaches the step at which the forecast reads its next lateral-boundary file."""


def steps_to_boundary_read(ctx) -> tuple[int | None, int]:
    """``(k, nboco)``: the window step (0-based) at which a forecast from ``ctx`` next reads a lateral-boundary
    file, or None when it reads none, and the read cadence in steps. The rule is the forecast's own
    (namgpu.boundary.bnd_read_bc.readbc_due): a run fed from boundary files reads at step 1 and at every
    multiple of tboco / dt."""
    if getattr(ctx, "concurrent_parent", False) or not isinstance(getattr(ctx, "bc", None), dict):
        return None, 0
    tboco = float(ctx.tables.get("consts", {}).get("tboco", 10800.0))
    nboco = int(round(tboco / abs(float(ctx.dt))))
    if nboco < 1:
        return None, 0
    n0 = int(ctx.ntimestep)
    if n0 == 1 or n0 % nboco == 0:
        return 0, nboco
    return (nboco - n0 % nboco), nboco


def check_window(ctx, steps: int) -> None:
    """Check that every lateral-boundary file (``boco.NNNN``) a window will read exists on disk before
    recording begins. ``bnd_read_bc_scatter`` is differentiated by zeroing the overwritten strip adjoints,
    so a window may cross any boundary read whose file is present; a missing file is refused up front."""
    k, nboco = steps_to_boundary_read(ctx)
    if k is None or int(steps) <= k:
        return
    boco_dir = getattr(ctx, "boco_dir", None)
    if boco_dir is None:
        return
    from pathlib import Path  # noqa: PLC0415
    from namgpu.boundary.bnd_read_bc import boco_file_name  # noqa: PLC0415  (the forecast's own naming)
    bdir = Path(boco_dir)
    n0 = int(ctx.ntimestep)
    dt = abs(float(ctx.dt))
    n_end = n0 + int(steps)
    # Check every step n in [n0, n_end) where readbc_due triggers (n == 1 or n % nboco == 0)
    first = n0 + k
    n_read = first
    while n_read < n_end:
        fname = boco_file_name(n_read, dt)
        if not (bdir / fname).is_file():
            fit = n_read - n0
            every = f"every {nboco} steps ({nboco * dt / 3600.0:g} h)"
            if fit == 0:
                raise WindowCrossesBoundaryRead(
                    f"namgpu.ad: this state (step {n0}) is at a lateral-boundary read ({every}) whose file "
                    f"{fname} is missing from {bdir}")
            raise WindowCrossesBoundaryRead(
                f"namgpu.ad: a window of {int(steps)} steps from step {n0} reaches a lateral-boundary read at "
                f"step {n_read} ({every}) whose file {fname} is missing from {bdir}. The longest window from "
                f"this state is {fit} steps ({fit * dt / 60.0:g} min)")
        if n_read == 1 and nboco > 1:
            n_read = nboco
        else:
            n_read += nboco


class ReplayMismatch(RuntimeError):
    """The radiation adjoint's replay of the forward did not reproduce the forward's outputs."""


def require_gpuwm_ad() -> None:
    """namgpu.ad stands on gpuwm.ad (gpuwm 3.0.7 and later): say so in one line when it is missing."""
    try:
        import gpuwm.ad.revolve  # noqa: F401,PLC0415
        import gpuwm.ad.tape  # noqa: F401,PLC0415
    except ImportError:
        raise RuntimeError("namgpu.ad needs gpuwm 3.0.7 or later (its gpuwm.ad library): "
                           "pip install -U 'gpuwm>=3.0.7,<3.1'") from None


def _registries():
    from namgpu.ad.kernels import load  # noqa: PLC0415
    return load()


class _MemoryMap:
    """One float64 adjoint array per device allocation; views and slices map onto the same storage.

    Every allocation a recorded launch touches is held here until the session closes, so the memory pool
    cannot hand its address to another array while the tape still refers to it.
    """

    def __init__(self):
        self._pinned: dict[int, object] = {}
        self._adj: dict[int, tuple] = {}
        self._views: dict[tuple, object] = {}

    def pin(self, arr) -> None:
        mem = arr.data.mem
        self._pinned[int(mem.ptr)] = mem

    def ensure(self, arr):
        import cupy as cp  # noqa: PLC0415
        mem = arr.data.mem
        base = int(mem.ptr)
        hit = self._adj.get(base)
        if hit is None:
            self._pinned[base] = mem
            n = max(1, int(mem.size) // int(arr.dtype.itemsize))
            hit = (cp.zeros(n, dtype=cp.float64), int(arr.dtype.itemsize))
            self._adj[base] = hit
        return hit

    def view(self, arr):
        """The float64 adjoint of ``arr``, the same shape and element layout."""
        import cupy as cp  # noqa: PLC0415
        base = int(arr.data.mem.ptr)
        key = (base, int(arr.data.ptr), arr.shape, arr.strides, int(arr.dtype.itemsize))
        v = self._views.get(key)
        if v is not None:
            return v
        adj, _ = self.ensure(arr)
        size = int(arr.dtype.itemsize)
        off = int(arr.data.ptr) - base
        if off % size:
            raise RuntimeError(f"namgpu.ad: unaligned view at byte {off} of a {size}-byte array")
        scale = 8 // size if size <= 8 else 1
        v = cp.ndarray(arr.shape, dtype=cp.float64, memptr=adj.data + (off // size) * 8,
                       strides=tuple(int(s) * scale for s in arr.strides))
        self._views[key] = v
        return v

    def adj_pointer_table(self, tbl, n: int):
        """Translate ``n`` forward float device addresses in uint64 table ``tbl`` to float64 adjoint addresses."""
        import cupy as cp  # noqa: PLC0415
        fwd = np.asarray(tbl[:n].get(), dtype=np.uint64)
        out = np.zeros(n, dtype=np.uint64)
        for idx, p in enumerate(fwd):
            fp = int(p)
            for base, (adj, size) in self._adj.items():
                mem = self._pinned.get(base)
                if mem is not None and base <= fp < base + int(mem.size):
                    off = fp - base
                    if off % size:
                        raise RuntimeError(f"namgpu.ad: unaligned pointer offset {off} for {size}-byte array")
                    out[idx] = np.uint64(int(adj.data.ptr) + (off // size) * 8)
                    break
        return cp.asarray(out, dtype=cp.uint64)

    def known(self, arr) -> bool:
        return int(arr.data.mem.ptr) in self._adj

    def bases(self) -> set[int]:
        return set(self._adj)

    def forget_except(self, keep: set[int]) -> None:
        """Drop every allocation not in ``keep`` (a step's work arrays after that step is reversed)."""
        for b in [b for b in self._adj if b not in keep]:
            del self._adj[b]
        for b in [b for b in self._pinned if b not in keep]:
            del self._pinned[b]
        self._views = {k: v for k, v in self._views.items() if k[0] in keep}

    def zero(self) -> None:
        for adj, _ in self._adj.values():
            adj.fill(0.0)

    def clear(self) -> None:
        self._pinned.clear()
        self._adj.clear()
        self._views.clear()


def _region(arr):
    """A uint8 view of the bytes ``arr`` occupies (the whole allocation when ``arr`` is not contiguous)."""
    import cupy as cp  # noqa: PLC0415
    if arr.flags.c_contiguous:
        return int(arr.data.ptr), arr.reshape(-1).view(cp.uint8)
    mem = arr.data.mem
    return int(mem.ptr), cp.ndarray((int(mem.size),), dtype=cp.uint8,
                                     memptr=cp.cuda.MemoryPointer(mem, 0))


@dataclass
class _Op:
    name: str
    callback: object
    regions: list = field(default_factory=list)   # (snapshot id, uint8 view)


class _LaunchTape:
    """The launches of one recorded step: a copy of each launch's arrays, and its reverse callback."""

    def __init__(self, max_bytes: int | None):
        from gpuwm.ad.tape import StepTape  # noqa: PLC0415
        self.store = StepTape(max_bytes=max_bytes)
        self.ops: list[_Op] = []
        self.counts: dict[str, int] = {}

    def copy(self, arrays, seen: set) -> list:
        regions = []
        for a in arrays:
            if int(a.nbytes) == 0:
                continue
            ptr, view = _region(a)
            key = (ptr, int(view.nbytes))
            if key in seen:
                continue
            seen.add(key)
            sid = self.store.push(len(self.ops), {"r": view})
            regions.append((sid, view))
        return regions

    def record(self, name: str, callback, regions) -> None:
        self.ops.append(_Op(name, callback, regions))
        self.counts[name] = self.counts.get(name, 0) + 1

    def reverse(self) -> dict:
        """Undo the launches last-in first-out; returns the memory pool's high water after each kind of op."""
        import cupy as cp  # noqa: PLC0415
        pool = cp.get_default_memory_pool()
        high: dict[str, int] = {}
        for op in reversed(self.ops):
            for sid, view in op.regions:
                self.store.restore(sid, {"r": view})
            op.callback()
            high[op.name] = max(high.get(op.name, 0), int(pool.total_bytes()))
        self.ops.clear()
        self.store.clear()
        return high


class _GlueTape:
    """The launch tape as namgpu.ad.rrtm_glue writes to it: a copy of some bytes before Python overwrites them,
    and a reverse callback that runs after those bytes are put back."""

    def __init__(self, session):
        self.s = session
        self.views: dict = {}

    def snapshot_before_write(self, ptr: int, nbytes: int) -> int:
        import cupy as cp  # noqa: PLC0415
        mem = cp.cuda.UnownedMemory(int(ptr), int(nbytes), self)
        view = cp.ndarray((int(nbytes),), dtype=cp.uint8, memptr=cp.cuda.MemoryPointer(mem, 0))
        tape = self.s.tape
        sid = tape.store.push(len(tape.ops), {"r": view})
        self.views[(id(tape), sid)] = view
        return sid

    def record_op(self, name, callback, snapshot_ids=None, auto_restore=True) -> None:
        tape = self.s.tape
        regions = [(sid, self.views.pop((id(tape), sid))) for sid in (snapshot_ids or [])] if auto_restore else []
        tape.record(name, callback, regions)


class _GlueMem:
    """The adjoint memory map as namgpu.ad.rrtm_glue reads it."""

    def __init__(self, session):
        self.s = session

    @property
    def _pinned_mems(self):
        return self.s.mem._pinned

    def ensure_base(self, arr, name: str = "") -> None:
        self.s.mem.ensure(arr)

    def get_adj_view(self, arr, name: str = "", skip_static: bool = False):
        return self.s.mem.view(arr)


class Adjoint:
    """Record woof-nam steps and run their adjoint.

    ``Adjoint(ctx, driver)`` checks the run is inside the covered physics suite (otherwise
    :class:`namgpu.ad.suite.UnsupportedSuite`, naming each scheme). Then:

    - ``gradient(steps, response)`` returns ``{field: d(response)/d(field at the window start)}`` for
      every field in :data:`PROGNOSTIC`, as float64 host arrays. ``response`` maps output field names
      to cotangent arrays (the weights of a linear response ``sum(w * field)`` at the window end). The
      forward state is left at the window start.
    - ``cloud_fraction="held"`` (default) or ``"live"``: "held" omits the sensitivity of radiation to cloud
      fraction; "live" differentiates it (the exact derivative of the held-mask radiation); see docs/adjoint.md.
    - ``microphysics_table_width`` (default 0.0, off): experimental derivative-only interpolation of
      Ferrier-Aligo's rain tables (namgpu.ad.regularised).
    - ``pbl_top="exact"`` (default) or ``"held"``: "held" is an approximation (experimental, off by default)
      that holds the YSU boundary-layer top height at the forecast's value in the derivative.
      None of these options changes the forecast that is recorded.
    - ``suite="covered"`` (default) or ``"nam-default"`` (experimental: RRTM, MYJ and its surface layer, Noah,
      Ferrier-Aligo, convection off). nam-default holds RRTM's clouds (and, with ``NAMGPU_AD_SHORTWAVE=held``, its
      short-wave path: short-wave fluxes then pass no gradient back; namgpu.ad.suite),
      refuses BMJ, ``cloud_fraction="live"`` and both derivative-only options by name, and refuses a run
      that launches a kernel no checked start launched (namgpu.ad.suite).
    - A grid whose window is estimated past the card's memory is refused before anything is recorded
      (namgpu.ad.sizes; ``NAMGPU_AD_ALLOW_LARGE=1`` runs it anyway).
    - ``checkpoints``: how many saved states a multi-step window may keep (``None``: one per step).
    - ``scatter="deterministic"`` gives the same bytes run to run; it is what ``woof-nam adjoint-test``
      uses. The hand-written kernels here gather and never scatter with atomics, so both values give
      the same result; the option is kept for the shared gate definitions.
    """

    def __init__(self, ctx, driver, *, cloud_fraction: str = "held", checkpoints: int | None = None,
                 max_tape_bytes: int | None = None, scatter: str = "deterministic",
                 microphysics_table_width: float = 0.0, pbl_top: str = "exact", suite: str = "covered",
                 tracer_sqrt_floor: float = 0.0):
        require_gpuwm_ad()
        from namgpu.ad import suite as suite_mod  # noqa: PLC0415
        suite_mod.check(ctx, suite)
        #: "covered" (default) or "nam-default" (experimental: RRTM, MYJ, JSFC, Noah, fer_hires, no convection)
        self.suite = suite
        self.in_rrtm = False
        from namgpu.ad.regularised import Regularisation, adjoints  # noqa: PLC0415
        self.regularisation = Regularisation(cloud_fraction=cloud_fraction,
                                             microphysics_table_width=microphysics_table_width, pbl_top=pbl_top,
                                             tracer_sqrt_floor=tracer_sqrt_floor)
        suite_mod.check_options(suite, cloud_fraction, self.regularisation)
        if suite == "nam-default":
            import cupy as cp  # noqa: PLC0415
            suite_mod.check_card(suite, cp.cuda.Device().compute_capability)
        if checkpoints is not None and checkpoints < 1:
            raise ValueError("checkpoints must be at least 1")
        self.ctx, self.driver = ctx, driver
        self.cloud_fraction = cloud_fraction
        self.checkpoints = checkpoints
        self.max_tape_bytes = max_tape_bytes
        self.scatter = scatter
        self.registry, self.rad_vjp = _registries()
        switched = adjoints(self.regularisation)
        if switched:          # an option is on: those kernels' adjoints become the regularised ones
            self.registry = {**self.registry, **switched}
        self.mem = _MemoryMap()
        self.tape: _LaunchTape | None = None
        self.recording = False
        self.in_radiation = False
        self.stats: dict = {}

    # ------------------------------------------------------------------ the two forward slots
    def _launch_hook(self, unit: str, kernel: str, fn, kind: str = "raw"):
        if not self.recording or self.in_radiation:
            return fn
        if kind == "elementwise":
            return lambda *a, **kw: self._record_elementwise(kernel, fn, a, kw)
        return lambda grid, block, args, **kw: self._record_raw(kernel, fn, grid, block, args, kw)

    def _arrays(self, args):
        import cupy as cp  # noqa: PLC0415
        out = []
        for a in args:
            if isinstance(a, cp.ndarray):
                if a.dtype.kind == "f":
                    self.mem.ensure(a)
                else:
                    self.mem.pin(a)
                out.append(a)
        return out

    def _adjoint_of(self, kernel: str):
        fn = self.registry.get(kernel)
        if fn is None:
            raise MissingAdjoint(f"namgpu.ad: the step launched kernel {kernel!r}, which has no adjoint; "
                                 "this run is outside what the adjoint covers")
        if self.suite == "nam-default":
            from namgpu.ad import suite as suite_mod  # noqa: PLC0415
            what = suite_mod.NOT_LAUNCHED.get(kernel)
            if what:
                raise suite_mod.UnsupportedSuite(
                    f"namgpu.ad suite nam-default: this run launched {kernel} ({what}), which no checked start "
                    "launched; its adjoint was never run, so this configuration is refused")
        return fn

    def _record_raw(self, kernel, fn, grid, block, args, kwargs):
        adj_fn = self._adjoint_of(kernel)
        saved = list(args)
        seen: set = set()
        regions = []
        if kernel in modified.POINTER_TABLE_KERNELS and isinstance(getattr(self.ctx, "bc", None), dict):
            import cupy as cp  # noqa: PLC0415
            bc = [v for v in self.ctx.bc.values() if isinstance(v, cp.ndarray)]
            regions += self.tape.copy(self._arrays(bc), seen)
        arrays = self._arrays(saved)
        if self.in_rrtm:
            # inside the default suite's radiation unit every Python write between kernels is recorded by
            # namgpu.ad.rrtm_glue, so a launch copies only what it may write (thousands of launches a step)
            from namgpu.ad.kernels import nam_default  # noqa: PLC0415
            wr = nam_default.written_args(kernel, saved)
            if wr is not None:
                import cupy as cp  # noqa: PLC0415
                arrays = [a for i, a in enumerate(saved) if i in wr and isinstance(a, cp.ndarray)]
        regions += self.tape.copy(arrays, seen)
        grid_t = tuple(int(x) for x in (grid if isinstance(grid, (tuple, list)) else (grid,)))
        block_t = tuple(int(x) for x in (block if isinstance(block, (tuple, list)) else (block,)))
        adj_ptrs = None
        if kernel == "bnd_read_bc_scatter" and len(grid_t) >= 3 and grid_t[2] > 0:
            nent = int(grid_t[2])
            adj_ptrs = tuple(self.mem.adj_pointer_table(saved[i], nent) for i in (1, 2, 3, 4))
        result = fn(grid, block, args, **kwargs)
        mem = self.mem

        def reverse():
            import cupy as cp  # noqa: PLC0415
            adj = [mem.view(a) if isinstance(a, cp.ndarray) and a.dtype.kind == "f" else None for a in saved]
            if adj_ptrs is not None:
                adj[1], adj[2], adj[3], adj[4] = adj_ptrs
            adj_fn(grid_t, block_t, saved, adj)

        self.tape.record(kernel, reverse, regions)
        return result

    def _record_elementwise(self, kernel, fn, args, kwargs):
        adj_fn = self._adjoint_of(kernel)
        saved = list(args)
        regions = self.tape.copy(self._arrays(saved), set())
        result = fn(*args, **kwargs)
        mem = self.mem

        def reverse():
            import cupy as cp  # noqa: PLC0415
            adj = [mem.view(a) if isinstance(a, cp.ndarray) and a.dtype.kind == "f" else None for a in saved]
            adj_fn((), (), saved, adj)

        self.tape.record(kernel, reverse, regions)
        return result

    def _unit_runner(self, uid: str, mod, ctx, kw):
        if uid != "phys-rad-driver" or not self.recording:
            return mod.run(ctx, **kw)
        if self.suite == "nam-default":
            # RRTM: every kernel of the unit is recorded and reversed on its own, with its Python glue
            self.in_rrtm = True
            try:
                return mod.run(ctx, **kw)
            finally:
                self.in_rrtm = False
        import cupy as cp  # noqa: PLC0415
        fields = {f: ctx.st.fields[f] for f in RAD_FIELDS if isinstance(ctx.st.fields.get(f), cp.ndarray)}
        regions = self.tape.copy(self._arrays(list(fields.values())), set())
        nts, nts_rad = int(ctx.ntimestep), int(ctx.ntimestep_rad)
        self.in_radiation = True
        try:
            result = mod.run(ctx, **kw)
        finally:
            self.in_radiation = False
        expect = {f: fields[f].copy() for f in RAD_REPLAY_CHECK if f in fields}
        mem, vjp, mode = self.mem, self.rad_vjp, self.cloud_fraction

        def reverse():
            old = ctx.ntimestep, ctx.ntimestep_rad
            ctx.ntimestep, ctx.ntimestep_rad = nts, nts_rad
            adj_st = {f: mem.view(a) for f, a in fields.items() if a.dtype.kind == "f"}
            try:
                vjp(ctx, adj_st, consistent_mcica_cldfra=(mode == "held"), expect=expect)
            finally:
                ctx.ntimestep, ctx.ntimestep_rad = old

        self.tape.record("phys_rad_driver", reverse, regions)
        return result

    def _gpuwm_guard(self, phase, kernel, args, kwargs):
        if phase == "before" and self.recording and not self.in_radiation:
            raise MissingAdjoint(f"namgpu.ad: gpuwm kernel {kernel.module_key}:{kernel.name} launched outside the "
                                 "radiation unit; it has no adjoint here")

    def _attach(self):
        from gpuwm.ad import observer  # noqa: PLC0415
        from namgpu import driver as drv_mod  # noqa: PLC0415
        from namgpu import kernels  # noqa: PLC0415
        if kernels.LAUNCH_HOOK is not None or drv_mod.UNIT_RUNNER is not None:
            raise RuntimeError("namgpu.ad: another adjoint session is attached in this process")
        kernels.LAUNCH_HOOK = self._launch_hook
        drv_mod.UNIT_RUNNER = self._unit_runner
        observer.attach(self._gpuwm_guard)
        if self.suite == "nam-default":
            from namgpu.ad import rrtm_glue  # noqa: PLC0415
            from namgpu.ad.kernels import nam_default  # noqa: PLC0415
            nam_default.CLOUD_FRACTION = self.cloud_fraction
            rrtm_glue.STATE.update({"recording": False, "tape": _GlueTape(self), "mem_map": _GlueMem(self),
                                    "kernel_counts": {}})
            rrtm_glue.install()

    def _detach(self):
        from gpuwm.ad import observer  # noqa: PLC0415
        from namgpu import driver as drv_mod  # noqa: PLC0415
        from namgpu import kernels  # noqa: PLC0415
        kernels.LAUNCH_HOOK = None
        drv_mod.UNIT_RUNNER = None
        observer.detach()
        if self.suite == "nam-default":
            from namgpu.ad import rrtm_glue  # noqa: PLC0415
            rrtm_glue.uninstall()
            self.stats["glue_ops"] = dict(rrtm_glue.STATE.get("kernel_counts") or {})
            rrtm_glue.STATE.update({"recording": False, "tape": None, "mem_map": None, "kernel_counts": {}})

    def _set_recording(self, on: bool) -> None:
        self.recording = on
        if self.suite == "nam-default":
            from namgpu.ad import rrtm_glue  # noqa: PLC0415
            rrtm_glue.STATE["recording"] = on

    # ------------------------------------------------------------------ state checkpoints
    def save_state(self) -> dict:
        """A copy of the run's state (every state array once, views remembered, boundary arrays, clocks)."""
        import cupy as cp  # noqa: PLC0415
        ctx = self.ctx
        own, alias, owner = {}, {}, {}
        names = ["TRACERS"] + [k for k in ctx.st.fields if k != "TRACERS"]
        for n in names:
            a = ctx.st.fields.get(n)
            if not isinstance(a, cp.ndarray):
                continue
            mp = int(a.data.mem.ptr)
            if mp in owner:
                alias[n] = (owner[mp], int(a.data.ptr) - mp, a.shape, a.dtype, a.strides)
            else:
                owner[mp] = n
                own[n] = a.copy()
        bc = {k: v.copy() for k, v in ctx.bc.items()} if isinstance(getattr(ctx, "bc", None), dict) else {}
        attrs = {k: getattr(ctx, k) for k in ("ntimestep", "first_step", "ntimestep_rad", "cdwdt_skip")
                 if hasattr(ctx, k)}
        keep = {int(a.data.mem.ptr) for a in ctx.st.fields.values() if isinstance(a, cp.ndarray)}
        if isinstance(getattr(ctx, "bc", None), dict):
            keep |= {int(a.data.mem.ptr) for a in ctx.bc.values() if isinstance(a, cp.ndarray)}
        # the first step of a run fills ctx.tables with caches and counters (radiation flags and gases, the
        # Ferrier and aerosol tables, monotonic-limiter sums): without them a rerun of that step differs from
        # the first run (T, Q, U, V on the built-in state's step 0)
        tables = copy_tables(dict(ctx.tables), keep)
        return {"own": own, "alias": alias, "bc": bc, "scalars": dict(ctx.st.scalars), "attrs": attrs,
                "tables": tables, "keep": keep}

    def load_state(self, s: dict) -> None:
        """Put a :meth:`save_state` copy back into the run's own arrays (their addresses do not move)."""
        import cupy as cp  # noqa: PLC0415
        ctx = self.ctx
        for n, a in s["own"].items():
            cur = ctx.st.fields.get(n)
            if isinstance(cur, cp.ndarray) and cur.shape == a.shape and cur.dtype == a.dtype:
                cur[...] = a
            else:
                ctx.st.fields[n] = a.copy()
        for n, (o, off, shape, dt, strides) in s["alias"].items():
            ctx.st.fields[n] = cp.ndarray(shape, dtype=dt, memptr=ctx.st.fields[o].data + off, strides=strides)
        keep = set(s["own"]) | set(s["alias"])
        for k in [k for k in ctx.st.fields if k not in keep]:
            ctx.st.fields.pop(k, None)
        for k, a in s["bc"].items():
            ctx.bc[k][...] = a
        ctx.st.scalars.clear()
        ctx.st.scalars.update(s["scalars"])
        for k, v in s["attrs"].items():
            setattr(ctx, k, v)
        if "tables" in s:
            ctx.tables.clear()
            ctx.tables.update(copy_tables(s["tables"], s["keep"]))

    def _reachable_bases(self) -> set[int]:
        """Allocations the run still holds (state, boundary arrays, tables, grid): their adjoints are kept
        from one reversed step to the one before. Everything else a step allocated was its own work array."""
        import cupy as cp  # noqa: PLC0415
        out: set[int] = set()
        seen: set[int] = set()

        def walk(obj, depth):
            if obj is None or depth > 5 or id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, cp.ndarray):
                out.add(int(obj.data.mem.ptr))
            elif isinstance(obj, dict):
                for v in obj.values():
                    walk(v, depth + 1)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    walk(v, depth + 1)
            elif hasattr(obj, "__dict__") and not isinstance(obj, type) and type(obj).__module__.startswith("namgpu"):
                for v in vars(obj).values():
                    walk(v, depth + 1)

        ctx = self.ctx
        walk(ctx.st.fields, 0)
        for name in ("bc", "tables", "grid"):
            walk(getattr(ctx, name, None), 0)
        return out

    # ------------------------------------------------------------------ one step forward, one step back
    def _step(self, record: bool):
        ctx = self.ctx
        if record:
            self.tape = _LaunchTape(self.max_tape_bytes)
            self._set_recording(True)
        try:
            with ctx.stream:
                self.driver.step()
            ctx.stream.synchronize()
        finally:
            self._set_recording(False)
        if record:
            for k, n in self.tape.counts.items():
                self.stats.setdefault("launches", {})
                self.stats["launches"][k] = self.stats["launches"].get(k, 0) + n
            self.stats["tape_peak_bytes"] = max(self.stats.get("tape_peak_bytes", 0), self.tape.store.peak_bytes)

    def _reverse_step(self):
        import cupy as cp  # noqa: PLC0415
        ctx = self.ctx
        self.stats["pool_after_record_bytes"] = max(self.stats.get("pool_after_record_bytes", 0),
                                                    int(cp.get_default_memory_pool().total_bytes()))
        with ctx.stream:
            high = self.tape.reverse()
        ctx.stream.synchronize()
        by_op = self.stats.setdefault("pool_by_op_bytes", {})
        for k, v in high.items():
            by_op[k] = max(by_op.get(k, 0), v)
        self.tape = None

    def gradient(self, steps: int, response: dict) -> dict:
        """``{field: gradient}`` of ``sum(response[f] * field_f at the window end)`` w.r.t. the window start."""
        import cupy as cp  # noqa: PLC0415
        from gpuwm.ad import revolve  # noqa: PLC0415
        steps = int(steps)
        if steps < 1:
            raise ValueError("steps must be at least 1")
        bad = sorted(set(response) - set(RESPONSE_FIELDS))
        if bad:
            raise ValueError(f"no response can be read from {bad}; fields: {', '.join(RESPONSE_FIELDS)}")
        ctx = self.ctx
        slots = steps if self.checkpoints is None else min(self.checkpoints, steps)
        from namgpu.ad import sizes  # noqa: PLC0415
        sizes.check_session(self, slots)        # a grid past the card is refused before anything is recorded
        check_window(ctx, steps)                # and a window that reaches the next boundary read
        actions = revolve.schedule(steps, slots)
        t0 = time.perf_counter()
        self._attach()
        saved: dict[int, dict] = {}
        peak = {"pool": 0}
        seeded = [False]
        try:
            self.mem.clear()
            for f in set(PROGNOSTIC) | set(response):
                self.mem.ensure(ctx.st.fields[f])

            def save(slot, step):
                saved[slot] = self.save_state()

            def load(slot, step):
                self.load_state(saved[slot])

            def advance(step):
                self._step(record=False)

            def reverse(step):
                self._step(record=True)
                if not seeded[0]:            # the last step is reversed first: the response enters here
                    for f, w in response.items():
                        self.mem.view(ctx.st.fields[f])[...] += cp.asarray(w, dtype=cp.float64)
                    seeded[0] = True
                self._reverse_step()
                peak["pool"] = max(peak["pool"], cp.get_default_memory_pool().total_bytes())
                self.mem.forget_except(self._reachable_bases())

            revolve.run_schedule(actions, save=save, load=load, advance=advance, reverse=reverse)
            out = {f: cp.asnumpy(self.mem.view(ctx.st.fields[f])).copy() for f in PROGNOSTIC}
            self.load_state(saved[0])        # arrays and clocks at the window start
        finally:
            self._detach()
            self.mem.clear()
            saved.clear()
        peak_pool = peak["pool"]
        self.stats.update({"steps": steps, "slots": slots, "forward_steps": revolve.count_advances(actions),
                           "seconds": round(time.perf_counter() - t0, 3), "pool_peak_bytes": int(peak_pool)})
        return out

    def record_only(self, steps: int, read):
        """Run ``steps`` steps with every launch recorded on one tape, return ``read(ctx)`` at the end, and
        drop the tape (the state is left at the window end). Gate 1 compares that with the plain forecast."""
        from namgpu.ad import sizes  # noqa: PLC0415
        sizes.check_session(self, 1, int(steps))      # every step's launch copies stay on this one tape
        tape = _LaunchTape(self.max_tape_bytes)
        self._attach()
        try:
            self.mem.clear()
            for _ in range(int(steps)):
                self.tape = tape
                self._set_recording(True)
                try:
                    with self.ctx.stream:
                        self.driver.step()
                    self.ctx.stream.synchronize()
                finally:
                    self._set_recording(False)
            self.stats["record_only_launches"] = sum(tape.counts.values())
            self.stats["record_only_tape_bytes"] = tape.store.peak_bytes
            return read(self.ctx)
        finally:
            self._detach()
            tape.ops.clear()
            tape.store.clear()
            self.tape = None
            self.mem.clear()

    def close(self) -> None:
        from namgpu.ad import _buffers  # noqa: PLC0415
        self.mem.clear()
        self.tape = None
        _buffers.release()
        # the column adjoints' frames and work space live in the pool since 0.3.0 (they were on each thread's
        # stack, which the driver reserves for every thread the card can hold); give them back with the tapes,
        # so the next session or another process on the card finds the room
        from namgpu.ad.kernels import microphysics  # noqa: PLC0415
        microphysics.release_frame_scratch()
        if self.suite == "nam-default":
            from namgpu.ad.kernels import nam_default  # noqa: PLC0415
            nam_default.WORK.release()
        import cupy as cp  # noqa: PLC0415
        cp.get_default_memory_pool().free_all_blocks()
