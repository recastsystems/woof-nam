"""rrtm-call on a coarse column grid: the radiation of NAMGPU_FAST_MATH=2 (experimental, off by default).

The unchanged RRTM chain (rrtm_call) runs on every second row and column of the grid (stride 2: 477 x 418 columns on
the 954 x 835 parent, a quarter of them). Its inputs are those rows and columns of the state (no averaging); its
outputs go back to the full grid:

  CONTINUOUS_OUTS (heating rates, fluxes, cloud fractions, the cosine of the zenith angle): at the even rows and
  columns the coarse value itself; between them the mean of the two (columns) and then of the two rows; the last
  row or column of an even-sized grid repeats the one before it;
  ACCUM_FLOAT_OUTS: the increment of this call, interpolated the same way, added to the full-grid accumulator;
  ACCUM_INT_OUTS (counters): the increment of this call from the nearest coarse point, added.

So a full-grid field read back at the even rows and columns is the coarse value exactly, and a restart set (which
holds the full-grid fields only) resumes the same coarse inputs. The coarse context is rebuilt by each process and
is left out of restart sets (restart.TRANSIENT_TABLE_PREFIXES). On the 32 GB fit path its copies are dropped after
each call, as the chunk context's are.

Which calls take it: namgpu.fast_profile.rad_coarse() (NAMGPU_FAST_MATH=2 on the 12 km parent, never while namgpu.ad
records). It moves the forecast."""
from __future__ import annotations

import contextlib
import copy
import weakref

from namgpu.physics.rrtm.rrtm_chunk import PERSIST, SHARED_TABLES

CONTINUOUS_OUTS = (
    "RLWTT", "RSWTT", "CLDFRA", "CSMID", "CCMID",
    "RLWIN", "RSWIN", "RSWINC", "RSWOUT", "RLWTOA", "RSWTOA",
    "CZMEAN", "SIGT4", "COSZDG", "CFRACL", "CFRACM", "CFRACH",
)
ACCUM_FLOAT_OUTS = ("ACFRST", "ACFRCV")
ACCUM_INT_OUTS = ("NCFRST", "NCFRCV")
KEY = "rrtm_call:coarse_ctx"


def upsample2_linear(src, dst) -> None:
    """(..., jm_c, im_c) -> (..., jm, im), stride 2, in place in dst (NumPy or CuPy arrays): even rows and columns
    copied, odd columns the mean of their two neighbours, then odd rows the mean of theirs; an even-sized grid's
    last row or column repeats the one before it."""
    jm, im = dst.shape[-2], dst.shape[-1]
    dst[..., 0:jm:2, 0:im:2] = src
    n_odd_i = (im - 1) // 2
    if n_odd_i > 0:
        dst[..., 0:jm:2, 1:2 * n_odd_i:2] = 0.5 * (src[..., :, :n_odd_i] + src[..., :, 1:n_odd_i + 1])
    if im % 2 == 0:
        dst[..., 0:jm:2, im - 1] = dst[..., 0:jm:2, im - 2]
    n_odd_j = (jm - 1) // 2
    if n_odd_j > 0:
        dst[..., 1:2 * n_odd_j:2, :] = 0.5 * (dst[..., 0:2 * n_odd_j:2, :] + dst[..., 2:2 * n_odd_j + 2:2, :])
    if jm % 2 == 0:
        dst[..., jm - 1, :] = dst[..., jm - 2, :]


def upsample2_nearest(src, dst) -> None:
    """(..., jm_c, im_c) -> (..., jm, im), stride 2, in place: each full point takes the coarse point at or before it."""
    jm, im = dst.shape[-2], dst.shape[-1]
    dst[..., 0:jm:2, 0:im:2] = src
    n_odd_i = im // 2
    if n_odd_i > 0:
        dst[..., 0:jm:2, 1:im:2] = src[..., :, :n_odd_i]
    n_odd_j = jm // 2
    if n_odd_j > 0:
        dst[..., 1:jm:2, :] = dst[..., 0:2 * n_odd_j:2, :]


class _CoarseFields(dict):
    """ctx.st.fields of the coarse context: every full-grid field read at every second row and column."""

    def __init__(self, cst):
        super().__init__()
        self._c = weakref.proxy(cst)

    def __contains__(self, name):
        return self._c.has(name)

    def __getitem__(self, name):
        return self._c.get(name)

    def get(self, name, default=None):
        return self._c.get(name) if self._c.has(name) else default

    def __setitem__(self, name, value):
        self._c.local[name] = value

    def keys(self):
        return list(dict.fromkeys(list(self._c.parent.fields) + list(self._c.local)))

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def values(self):
        return [self[k] for k in self.keys()]


class CoarseState:
    """The coarse context's state: copies of the parent's full-grid fields at every second row and column, made on
    first access in a call; arrays of other shapes are the parent's own."""

    def __init__(self, parent, jm_full: int, im_full: int, jm_c: int, im_c: int, stride: int = 2):
        import cupy as cp
        self.parent = parent
        self._is_coarse_rad = True
        self.jm_full, self.im_full = jm_full, im_full
        self.jm_c, self.im_c = jm_c, im_c
        self.stride = stride
        self.xp = cp
        self.specs = parent.specs
        self.scalars = parent.scalars
        self.local = {}
        self.bufs = {}
        self.live = set()
        self.grid = None
        self.fields = _CoarseFields(self)

    def _is_full_field(self, a) -> bool:
        return getattr(a, "ndim", 0) >= 2 and tuple(a.shape[-2:]) == (self.jm_full, self.im_full)

    def begin(self, grid):
        self.grid = grid
        self.live = set()

    def has(self, name):
        return name in self.local or name in self.parent.fields

    def get(self, name):
        if name in self.local:
            return self.local[name]
        a = self.parent.fields[name]
        if not self._is_full_field(a):
            return a
        buf = self.bufs.get(name)
        if buf is None:
            buf = self.xp.empty(a.shape[:-2] + (self.jm_c, self.im_c), dtype=a.dtype)
            self.bufs[name] = buf
        if name not in self.live:
            buf[...] = a[..., ::self.stride, ::self.stride]
            self.live.add(name)
        return buf

    def __getitem__(self, name):
        return self.get(name)

    def __contains__(self, name):
        return self.has(name)

    def __getattr__(self, name):
        if name.startswith("_") or name in ("parent", "local", "bufs", "live", "fields"):
            raise AttributeError(name)
        if self.has(name):
            return self.get(name)
        raise AttributeError(name)

    def add(self, name, shape, dtype="float32"):
        if self.has(name):
            return self.get(name)
        shape = tuple(int(s) for s in shape)
        if name in PERSIST and len(shape) >= 2 and shape[-2:] == (self.jm_c, self.im_c):
            self.parent.add(name, shape[:-2] + (self.jm_full, self.im_full), dtype)
            return self.get(name)
        self.local[name] = self.xp.zeros(shape, dtype=dtype)
        return self.local[name]

    def release(self):
        """The call is over: drop the coarse copies and coarse-local arrays (the next call makes them again)."""
        self.local.clear()
        self.bufs.clear()
        self.live = set()


class CoarseTables(dict):
    """ctx.tables of the coarse context: writes local (constant lookup tables, SHARED_TABLES, go to the parent);
    reads fall back to the parent, full-grid device arrays read at every second row and column."""

    def __init__(self, parent: dict, jm_full: int, im_full: int, stride: int = 2):
        super().__init__()
        self._p = parent
        self._jm, self._im, self._s = jm_full, im_full, stride
        self._slices = {}

    def begin(self):
        self._slices = {}

    def _is_full(self, v):
        import cupy as cp
        return isinstance(v, cp.ndarray) and v.ndim >= 2 and tuple(v.shape[-2:]) == (self._jm, self._im)

    def _parent(self, key):
        import cupy as cp
        if key in self._slices:
            return self._slices[key]
        v = self._p[key]
        if isinstance(v, dict) and any(self._is_full(x) for x in v.values()):
            v = {k: (cp.ascontiguousarray(x[..., ::self._s, ::self._s]) if self._is_full(x) else x)
                 for k, x in v.items()}
        elif self._is_full(v):
            v = cp.ascontiguousarray(v[..., ::self._s, ::self._s])
        self._slices[key] = v
        return v

    def __getitem__(self, key):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        return self._parent(key)

    def __setitem__(self, key, value):
        if isinstance(key, str) and SHARED_TABLES.match(key):
            self._p[key] = value
            self._slices.pop(key, None)
            return
        dict.__setitem__(self, key, value)

    def __contains__(self, key):
        return dict.__contains__(self, key) or key in self._p

    def __bool__(self):
        return dict.__len__(self) > 0 or bool(self._p)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]


class CoarseRadCtx:
    """The context rrtm_call runs in: the parent's, with the coarse grid, state and tables."""

    def __init__(self, parent, stride: int = 2):
        self.parent = parent
        self.stride = stride
        self.cfg = parent.cfg
        self.stream = parent.stream
        self.start = getattr(parent, "start", None)
        self.dt = getattr(parent, "dt", 0.0)
        self.ntimestep = getattr(parent, "ntimestep", 0)
        self.ntimestep_rad = getattr(parent, "ntimestep_rad", 0)
        self.im_full = int(parent.grid.im)
        self.jm_full = int(parent.grid.jm)
        self.im_c = (self.im_full + stride - 1) // stride
        self.jm_c = (self.jm_full + stride - 1) // stride
        self.grid = copy.copy(parent.grid)
        self.grid.im = self.im_c
        self.grid.jm = self.jm_c
        self.st = CoarseState(parent.st, self.jm_full, self.im_full, self.jm_c, self.im_c, stride)
        self.tables = CoarseTables(parent.tables, self.jm_full, self.im_full, stride)
        self._delta_scratch = {}

    def __getattr__(self, name):
        return getattr(self.parent, name)

    def begin(self):
        self.ntimestep = getattr(self.parent, "ntimestep", 0)
        self.ntimestep_rad = getattr(self.parent, "ntimestep_rad", 0)
        self.dt = getattr(self.parent, "dt", 0.0)
        self.stream = self.parent.stream
        self.st.begin(self.grid)
        self.tables.begin()

    def _scratch(self, name, like):
        tmp = self._delta_scratch.get(name)
        if tmp is None or tmp.shape != like.shape or tmp.dtype != like.dtype:
            tmp = self.st.xp.empty_like(like)
            self._delta_scratch[name] = tmp
        return tmp

    def writeback_outputs(self, old_accums: dict):
        pst = self.parent.st
        for name in CONTINUOUS_OUTS:
            if name in self.st.live and name in pst.fields:
                upsample2_linear(self.st.bufs[name], pst.fields[name])
        for names, up in ((ACCUM_FLOAT_OUTS, upsample2_linear), (ACCUM_INT_OUTS, upsample2_nearest)):
            for name in names:
                if name in self.st.live and name in pst.fields and name in old_accums:
                    tmp = self._scratch(name, pst.fields[name])
                    up(self.st.bufs[name] - old_accums[name], tmp)
                    pst.fields[name] += tmp

    def release(self):
        self.st.release()
        self._delta_scratch.clear()


def run_coarse(ctx, args: dict, inner_run, *, stride: int = 2, stamp=None, rows: int | None = None, sw: bool = True):
    """One radiation call on the coarse grid: inner_run (rrtm_call's chain) in the coarse context, then the outputs
    back to the full grid."""
    from namgpu.state import fit_on  # noqa: PLC0415
    key = f"{KEY}:{stride}"
    cctx = ctx.tables.get(key)
    if cctx is None:
        cctx = CoarseRadCtx(ctx, stride=stride)
        ctx.tables[key] = cctx
        print(f"rrtm-coarse: radiation on every {stride}nd row and column: {cctx.im_c} x {cctx.jm_c} columns "
              f"of {cctx.im_full} x {cctx.jm_full}", flush=True)
    cctx.begin()
    scope = ctx.stream if ctx.stream is not None else contextlib.nullcontext()
    with scope:
        old_accums = {name: cctx.st.get(name).copy()
                      for name in ACCUM_FLOAT_OUTS + ACCUM_INT_OUTS if name in ctx.st.fields}
        args_c = dict(args)
        args_c["IME"] = cctx.im_c
        args_c["I_E"] = cctx.im_c
        args_c["JME"] = cctx.jm_c
        args_c["J_E"] = cctx.jm_c - 1
        inner_run(cctx, args_c, stamp=stamp, rows=rows, sw=sw)
        cctx.writeback_outputs(old_accums)
        if "rrtm_call_flags" in cctx.tables:
            ctx.tables["rrtm_call_flags"] = dict(cctx.tables["rrtm_call_flags"], coarse_stride=stride)
        if fit_on():
            cctx.release()
