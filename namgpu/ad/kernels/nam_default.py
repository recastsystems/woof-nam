"""Adjoints of the NAM default suite's kernels: RRTM radiation, BMJ convection, MYJ boundary layer and its
surface layer (JSFC). Experimental, used only by ``Adjoint(..., suite="nam-default")``.

The kernel files in ``nam_default/`` are reverse-mode (``*_ad.cu``) and tangent-linear (``*_tl.cu``) kernels made
by an operator-overloading generator from the released forward files (``Dual<T>`` and ``RevVar<T>`` of
``cuda/ad_dual_rev.cuh``); each file's header names its forward file and that file's sha256, and
``tests/test_ad_cpu.py`` fails when an installed forward file no longer matches. ``*_ad_meta.json`` gives each
kernel's arguments and their roles (in, out, in-out, passive).

Each entry of :data:`ADJOINT_REGISTRY` is ``adjoint(grid, block, forward_args, adjoint_args)`` like every other
family: the forward arguments as launched (restored to their values before the launch) and a float64 adjoint
array (or None) for each floating-point argument.

A launch's per-thread tapes may need more memory than the card has. The launch is then run in windows of
consecutive threads (``cuda/ad_tid_window.cuh``), each window with its own tapes, the windows one after another.
A tape that runs out is never cut: the window's adjoints are put back and it runs again with tapes twice the
size, up to :data:`MAX_TAPE_BYTES`, past which the launch stops with the kernel's name.

Forward lineage: NOAA/NCEP NMMB (RRTM driver, BMJ, MYJ, JSFC: US Government work) and AER RRTM (BSD-3-Clause,
as carried in the forward files). These derivatives carry the same notices (see NOTICE).
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from namgpu.ad import _compile

FAMILY = "nam_default"
KDIR = _compile.KERNEL_DIR / FAMILY

#: the most tape (bytes, nodes plus write logs) one window may hold; NAMGPU_AD_TAPE_BYTES overrides it
MAX_TAPE_BYTES = int(os.environ.get("NAMGPU_AD_TAPE_BYTES", str(24 * 1024 ** 3)))
#: bytes of one tape node (two uint32 parents, two weights) and of one write-log entry
NODE_BYTES = {"double": 24, "float": 16}
WLOG_BYTES = 16

#: per-window-thread global frame scratch for column adjoints whose local arrays were moved off the
#: CUDA thread stack (each kernel static_asserts sizeof(Frame) <= FRAME_BYTES[kernel]).
FRAME_BYTES = {
    "phys_myj_myjpbl_column": 57344,
    "phys_rrtm_lw_rtrnmr_sf": 49152,
    "phys_bmj_bmjdrv_column": 73728,
    "phys_rrtm_sw_spcvrtc": 28672,
}

#: starting per-thread tape sizes (nodes) of the kernels whose tapes are long; others start at 1,024 nodes
TAPE_NODES = {
    "phys_bmj_bmjdrv_column": 48000, "phys_myj_myjpbl_column": 24576, "phys_jsfc_sfcdif_column": 8192,
    "phys_rrtm_lw_rtrnmr_sf": 458752, "phys_rrtm_sw_spcvrtc": 24576, "phys_rrtm_driver_call": 8192,
    "phys_rrtm_aer_property_column": 163840, "lwrad_prep": 32768, "swrad_prep": 32768, "swrad_post": 32768,
    "rrtm_lw_setcoef": 32768, "rrtm_sw_setcoef_chunk": 32768, "phys_rrtm_lw_taugb03": 81920,
    "phys_rrtm_lw_taugb05": 81920, "phys_rrtm_lw_taugb06": 32768, "phys_rrtm_lw_taugb07": 65536,
    "phys_rrtm_lw_taugb09": 65536, "phys_rrtm_lw_taugb08": 65536, "rrtm_lw_taugb10": 16384,
    "phys_rrtm_lw_taugb11": 32768, "rrtm_lw_taugb12": 32768, "rrtm_lw_taugb13": 32768,
    "phys_rrtm_lw_taugb15": 16384, "rrtm_lw_taugb16": 16384, "rrtm_lw_taugb02": 32768, "taugb01_cols": 32768,
    "phys_rrtm_sw_taumol17": 65536, "phys_rrtm_sw_taumol18": 32768, "rrtm_sw_taumol16": 32768,
    "rrtm_sw_taumol19": 32768, "rrtm_sw_taumol20": 32768, "rrtm_sw_taumol21": 32768, "rrtm_sw_taumol23": 32768,
    "phys_rrtm_sw_taumol24": 32768, "rrtm_sw_taumol28": 16384, "rrtm_sw_taumol29": 32768,
    "phys_rrtm_sw_cldprop": 16384,
}
#: starting write-log sizes (entries a thread) where the default is too small
WLOG_ENTRIES = {"swrad_prep": 8192, "lwrad_prep": 4096, "rrtm_lw_setcoef": 4096, "phys_rrtm_sw_spcvrtc": 4096,
                "phys_rrtm_sw_cldprop": 4096, "rrtm_grrad_setup": 4096, "phys_rrtm_driver_call": 4096}

#: kernels whose threads each read and write only their own column: they add into the input adjoints
#: directly, with no atomics and no scatter pass (when no table adjoint is asked for, see CONST_TABLE_TOKENS)
COLUMN_LOCAL = frozenset({
    "phys_bmj_bmjdrv_column", "phys_bmj_driver_post", "phys_myj_myjpbl_column", "phys_jsfc_sfcdif_column",
    "phys_jsfc_jsfc_pre", "phys_jsfc_jsfc_post", "phys_rrtm_dayparts_cosz", "grrad_sw_daymask",
    "rrtm_prep_columns", "phys_rrtm_driver_call", "rrtm_grrad_setup", "phys_rrtm_getozn", "phys_rrtm_coszmn",
    "phys_rrtm_getgases", "phys_rrtm_grrad_gases", "phys_rrtm_setaer_prep", "phys_rrtm_aer_property_column",
    "grrad_clouds_clw", "phys_rrtm_progcld2_column", "phys_rrtm_setalb", "phys_rrtm_setemis", "grrad_sw_sfalb",
    "grrad_sw_scatter", "swrad_zero_cld", "phys_rrtm_sw_cldprop", "phys_rrtm_lw_cldprop", "phys_rrtm_lw_rtrnmr_sf",
    "phys_rrtm_sw_spcvrtc", "phys_rrtm_lw_taugb03", "phys_rrtm_lw_taugb05", "phys_rrtm_lw_taugb06",
    "phys_rrtm_lw_taugb07", "phys_rrtm_lw_taugb08", "phys_rrtm_lw_taugb09", "phys_rrtm_lw_taugb11",
    "phys_rrtm_lw_taugb14", "phys_rrtm_lw_taugb15", "rrtm_lw_taugb02", "rrtm_lw_taugb04", "rrtm_lw_taugb10",
    "rrtm_lw_taugb12", "rrtm_lw_taugb13", "rrtm_lw_taugb16", "taugb01_cols", "phys_rrtm_sw_taumol",
    "phys_rrtm_sw_taumol17", "phys_rrtm_sw_taumol18", "phys_rrtm_sw_taumol24", "rrtm_sw_taumol16",
    "rrtm_sw_taumol19", "rrtm_sw_taumol20", "rrtm_sw_taumol21", "rrtm_sw_taumol22", "rrtm_sw_taumol23",
    "rrtm_sw_taumol25", "rrtm_sw_taumol26", "rrtm_sw_taumol27", "rrtm_sw_taumol28", "rrtm_sw_taumol29",
    "rrtm_lw_setcoef", "rrtm_sw_setcoef_chunk", "lwrad_prep", "lwrad_post", "grrad_lw_post_heat",
    "grrad_lw_post_flux", "swrad_prep", "swrad_post", "grrad_sw_htr", "grrad_sw_fluxes", "rrtm_post_outputs",
})

#: argument names of the schemes' constant tables (absorption coefficients, BMJ and MYJ lookup tables): they
#: are not forecast state, so their adjoints are not asked for in a forecast's adjoint (``skip_tables``)
CONST_TABLE_TOKENS = ("absa", "absb", "absliq", "absice", "selfref", "forref", "fracref", "sfluxref", "prsref",
                      "sigref", "preflog", "tref", "rayl", "plnk", "tbl", "chi_", "rhlev", "cmixg", "denng",
                      "sthe", "the0", "qs0", "sqs", "o3r", "pkstr", "exta", "ssaa", "asyma",
                      "psim", "psih")

#: band kernels that write disjoint g-point slices of the chunk workspace after band 1 (long wave) or band 16
#: (short wave) has copied it for that chunk: nothing more to copy before them
DISJOINT_BAND_KERNELS = frozenset({
    "rrtm_lw_taugb02", "phys_rrtm_lw_taugb03", "rrtm_lw_taugb04", "phys_rrtm_lw_taugb05", "phys_rrtm_lw_taugb06",
    "phys_rrtm_lw_taugb07", "phys_rrtm_lw_taugb08", "phys_rrtm_lw_taugb09", "rrtm_lw_taugb10",
    "phys_rrtm_lw_taugb11", "rrtm_lw_taugb12", "rrtm_lw_taugb13", "phys_rrtm_lw_taugb14", "phys_rrtm_lw_taugb15",
    "rrtm_lw_taugb16", "phys_rrtm_sw_taumol17", "phys_rrtm_sw_taumol18", "rrtm_sw_taumol19", "rrtm_sw_taumol20",
    "rrtm_sw_taumol21", "rrtm_sw_taumol22", "rrtm_sw_taumol23", "phys_rrtm_sw_taumol24", "rrtm_sw_taumol25",
    "rrtm_sw_taumol26", "rrtm_sw_taumol27", "rrtm_sw_taumol28", "rrtm_sw_taumol29",
})

#: kernels whose threads share column words (several threads a column, as in the band kernels that run one thread
#: per g-point and column): their input adjoints are gathered by the deterministic scatter pass, which gives the
#: same bytes every run (atomic adds would sum in a different order each run)
DETERMINISTIC = frozenset({"phys_rrtm_lw_taugb03", "rrtm_sw_taumol20"})

#: how the adjoint treats RRTM's clouds (session ``cloud_fraction``, which must be "held" in this suite): the cloud
#: properties radiation sees are held at the forecast's values, so radiation's adjoint is that of the clouds the
#: forecast had: progcld2 (cloud fraction, water and ice paths, effective radii, cloud covers) and the long- and
#: short-wave cloud optics (lw_cldprop, sw_cldprop) pass no gradient back. Their own derivatives fail the Taylor test
#: on a real cloudy start along both directions (progcld2's clamps in saturated layers; lw_cldprop's optical depth
#: at slope 1), so they are not offered differentiated ("live" is refused by name).
CLOUD_FRACTION = "held"
HELD_CLOUD_KERNELS = ("phys_rrtm_progcld2_column", "phys_rrtm_lw_cldprop", "phys_rrtm_sw_cldprop")

#: scheme of each kernel family (for refusals and the docs' table)
SCHEME = {"phys_bmj": "convection=bmj", "phys_myj": "turbulence=myj", "phys_jsfc": "sfc_layer=myj"}


def scheme_of(kernel: str) -> str:
    for pre, s in SCHEME.items():
        if kernel.startswith(pre):
            return s
    return "shortwave/longwave=rrtm"


@lru_cache(maxsize=1)
def meta_index() -> dict:
    """``{kernel: (stem, meta)}`` from the ``*_ad_meta.json`` files."""
    out = {}
    for mp in sorted(KDIR.glob("*_ad_meta.json")):
        stem = mp.name[: -len("_ad_meta.json")]
        for k in json.loads(mp.read_text(encoding="utf-8")).get("kernels", []):
            out[k["name"]] = (stem, k)
    return out


_TAPE_RE = re.compile(r"(\n[ \t]*)ad::RevTape<ad_scalar_t> _ad_tape\(\s*_ad_tape_nodes, _ad_tape_adj, ad::ad_flat_tid\(\),")
_WLOG_RE = re.compile(r"ad::ad_flat_tid\(\) \* \(size_t\)_ad_wlog_cap")


def windowed_source(text: str, name: str) -> str:
    """The reverse kernel file's text with the thread window put in (see ``cuda/ad_tid_window.cuh``)."""
    n_k = len(re.findall(r'extern\s+"C"\s+__global__', text))
    text, n_t = _TAPE_RE.subn(lambda m: f"{m.group(1)}if (!ad::ad_in_tid_window(_ad_tape_max_threads)) return;"
                                        f"{m.group(1)}ad::RevTape<ad_scalar_t> _ad_tape(_ad_tape_nodes, "
                                        f"_ad_tape_adj, ad::ad_window_tid(),", text)
    text, n_w = _WLOG_RE.subn("ad::ad_window_tid() * (size_t)_ad_wlog_cap", text)
    rest = text.count("ad::ad_flat_tid()")
    if not (n_t == n_w and n_t >= max(1, n_k - 1) and rest == 0):
        raise RuntimeError(f"namgpu.ad: {name}: the thread window goes in at {n_t} tapes and {n_w} write logs of "
                           f"{n_k} kernels ({rest} other thread ids); this file is not the shape it was checked in")
    return text.replace('#include "ad_dual_rev_ext.cuh"', '#include "ad_dual_rev_ext.cuh"\n#include "ad_tid_window.cuh"', 1)


@lru_cache(maxsize=None)
def module(stem: str, mode: str = "ad", real: str = "double"):
    """The compiled ``nam_default/<stem>_<mode>.cu`` (NVRTC, the forward kernels' options, ``AD_REAL=real``)."""
    import cupy as cp  # noqa: PLC0415
    name = f"{stem}_{mode}.cu"
    text = _compile.source(FAMILY, name)
    if mode == "ad":
        text = windowed_source(text, name)
    return cp.RawModule(code=text, options=_compile.options(FAMILY, (f"-DAD_REAL={real}",)))


def _threads(grid, block) -> int:
    g = [int(x) for x in (grid if isinstance(grid, (tuple, list)) else (grid,))]
    b = [int(x) for x in (block if isinstance(block, (tuple, list)) else (block,))]
    return max(1, int(np.prod(g)) * int(np.prod(b)))


def _span(arr) -> int:
    """Elements from ``arr.data.ptr`` to its last element (a strided view's whole reach)."""
    if arr.size == 0:
        return 1
    if arr.flags.c_contiguous:
        return int(arr.size)
    isz = int(arr.itemsize)
    off = sum((int(s) - 1) * (int(st) // isz) for s, st in zip(arr.shape, arr.strides) if s > 1 and st > 0)
    return max(int(arr.size), off + 1)


def as_real(arr, real: str = "double"):
    """``arr`` in the kernel's real type, keeping its element strides (a strided view stays strided)."""
    import cupy as cp  # noqa: PLC0415
    dt = cp.float64 if real == "double" else cp.float32
    if arr.dtype == dt and (arr.flags.c_contiguous or all(s >= 0 for s in arr.strides)):
        return arr
    if arr.flags.c_contiguous:
        return cp.ascontiguousarray(arr, dtype=dt)
    buf = cp.zeros(_span(arr), dtype=dt)
    isz = int(arr.itemsize)
    view = cp.ndarray(arr.shape, dtype=dt, memptr=buf.data,
                      strides=tuple((int(s) // isz) * np.dtype(dt).itemsize for s in arr.strides))
    view[...] = arr.astype(dt)
    return view


def _pool():
    """The memory pool the forward allocates from (namgpu.devmem's when it set one), else CuPy's default."""
    import cupy as cp  # noqa: PLC0415
    try:
        from namgpu import devmem  # noqa: PLC0415
        pool = devmem._STATE.get("pool")
        if pool is not None:
            return pool
    except Exception:  # noqa: BLE001
        pass
    return cp.get_default_memory_pool()


def idle_release(real: str) -> int:
    """Hand back the tape caches no launch is using now: the covered suite's shared tapes (namgpu.ad._buffers) and
    this module's tapes, frames and node tracks of the other precision. They are grown again when next asked for.
    Returns the bytes released. The breakage it prevents: the 87 x 101 nam-default one-step adjoint stopped out of
    memory on a 32 GB card at its smallest tape window while idle caches held card memory."""
    import cupy as cp  # noqa: PLC0415
    from namgpu.ad import _buffers  # noqa: PLC0415
    n = 0
    for v in _buffers._POOL.values():
        n += sum(int(getattr(x, "nbytes", 0)) for x in v.values())
    _buffers.release()
    for key in [k for k in WORK.b if isinstance(k, tuple) and k[0] in ("tape", "track") and k[1] != real]:
        d = WORK.b.pop(key)
        n += sum(int(getattr(x, "nbytes", 0)) for x in (d.values() if isinstance(d, dict) else d))
    cp.get_default_memory_pool().free_all_blocks()
    _pool().free_all_blocks()
    return n


def tape_budget() -> int:
    """Bytes one tape window may take: MAX_TAPE_BYTES, and at most half of what the card (and the memory pool's
    limit, when one is set) has free now, counting the pool's cached free blocks and the work buffers held here."""
    import cupy as cp  # noqa: PLC0415
    pool = _pool()
    free, _total = cp.cuda.runtime.memGetInfo()
    held = sum(int(v.nbytes) for d in WORK.b.values() if isinstance(d, dict) for v in d.values())
    avail = int(free) + int(pool.free_bytes()) + held
    lim = int(pool.get_limit() or 0)
    if lim > 0:
        avail = min(avail, lim - int(pool.used_bytes()) + held)
    return int(max(1 << 26, min(MAX_TAPE_BYTES, avail // 2)))


def _scalar(val, ctype: str, real: str):
    t = ctype.lower()
    if "float" in t or "double" in t or "real" in t:
        return np.float64(val) if real == "double" else np.float32(val)
    if "long long" in t or "int64" in t or "size_t" in t:
        return np.uint64(val) if ("unsigned" in t or "size_t" in t) else np.int64(val)
    if "unsigned" in t:
        return np.uint32(val)
    return np.int32(val)


class _Work:
    """Per-process work buffers of the reverse kernels, grown when a launch needs more."""

    def __init__(self):
        self.b: dict = {}
        #: the write-log generation of each tracking buffer: a launch's stamps are its own generation, so a
        #: buffer's counter must only ever grow while that buffer lives (one counter per buffer)
        self.gens: dict = {}

    def track(self, n: int, real: str):
        import cupy as cp  # noqa: PLC0415
        n = max(1, int(n))
        key = ("track", real)
        cur = self.b.get(key)
        if cur is None or cur[0].size < n:
            sz = max(n, 1 << 20)
            cur = (cp.zeros(sz, dtype=cp.uint32), cp.empty(sz, dtype=cp.uint32),
                   cp.empty(sz, dtype=cp.float64 if real == "double" else cp.float32))
            self.b[key] = cur
            self.gens[key] = 1
        g = self.gens.get(key, 1) + 1
        if g >= 0xFFFFFFF0:
            cur[0].fill(0)
            g = 2
        self.gens[key] = g
        return cur[0], cur[1], cur[2], g

    def tape(self, n_threads: int, nodes: int, wlog: int, real: str):
        import cupy as cp  # noqa: PLC0415
        need_n = int(n_threads) * int(nodes) * NODE_BYTES[real]
        need_a = int(n_threads) * int(nodes)
        need_w = int(n_threads) * int(wlog) * WLOG_BYTES
        key = ("tape", real)
        cur = self.b.get(key)
        if cur is None or cur["nodes"].nbytes < need_n or cur["adjs"].size < need_a or cur["wlog"].nbytes < need_w \
                or cur["tnn"].size < n_threads:
            self.b.pop(key, None)
            cp.get_default_memory_pool().free_all_blocks()
            _pool().free_all_blocks()
            cur = {"nodes": cp.empty(max(need_n, 1), dtype=cp.uint8),
                   "adjs": cp.empty(max(need_a, 1), dtype=cp.float64 if real == "double" else cp.float32),
                   "wlog": cp.empty(max(need_w, 1), dtype=cp.uint8),
                   "tnn": cp.zeros(max(int(n_threads), 4096), dtype=cp.uint32),
                   "ovf": cp.zeros(1, dtype=cp.int32), "wovf": cp.zeros(1, dtype=cp.int32),
                   "peak": cp.zeros(1, dtype=cp.uint32)}
            self.b[key] = cur
        for k in ("ovf", "wovf", "peak"):
            cur[k].fill(0)
        cur["tnn"][: int(n_threads)].fill(0)
        return cur

    def frame(self, n_threads: int, bytes_per_thread: int):
        import cupy as cp  # noqa: PLC0415
        need = max(1, int(n_threads) * int(bytes_per_thread))
        key = "frame"
        cur = self.b.get(key)
        if cur is None or cur["buf"].nbytes < need:
            self.b.pop(key, None)
            cp.get_default_memory_pool().free_all_blocks()
            _pool().free_all_blocks()
            cur = {"buf": cp.empty(need, dtype=cp.uint8)}
            self.b[key] = cur
        return cur["buf"]

    def release(self):
        self.b.clear()
        self.gens.clear()


WORK = _Work()
#: per kernel: the tape and write-log sizes learned (grown) in this process, and the largest tape seen
LEARNED: dict = {}
PEAK_NODES: dict = {}
PROVEN: dict = {}
#: each tape growth: kernel, window, sizes before and after
RETRIES: list = []
#: each launch run in more than one window: kernel, threads, window
WINDOWED: list = []


_SCATTER_SRC = r"""
#include "ad_dual_rev.cuh"
extern "C" __global__ void ad_det_scatter(const ad::RevNode<AD_REAL>* __restrict__ nodes,
    const AD_REAL* __restrict__ adj, const uint32_t* __restrict__ n_nodes, uint32_t max_nodes,
    size_t n_threads, AD_REAL* const* __restrict__ grads, int n_arrays)
{
    int arr = blockIdx.x * blockDim.x + threadIdx.x;
    if (arr >= n_arrays) return;
    AD_REAL* g = grads[arr];
    if (!g) return;
    using TapeT = ad::ad_tape_t<AD_REAL>;
    const TapeT* abase = reinterpret_cast<const TapeT*>(adj);
    for (size_t tid = 0; tid < n_threads; ++tid) {
        const uint32_t nn = n_nodes[tid];
        const size_t w = tid * (size_t)max_nodes;
        for (uint32_t i = 0; i < nn; ++i) {
            if (nodes[w + i].p0 == ad::AD_LEAF_TAG && nodes[w + i].p1 == (uint32_t)arr) {
                const TapeT a = abase[w + i];
                if (a != TapeT(0)) g[nodes[w + i].leaf.global_idx] += static_cast<AD_REAL>(a);
            }
        }
    }
}
"""


@lru_cache(maxsize=None)
def _scatter(real: str):
    import cupy as cp  # noqa: PLC0415
    m = cp.RawModule(code=_SCATTER_SRC, options=_compile.options(FAMILY, (f"-DAD_REAL={real}",)))
    return m.get_function("ad_det_scatter")


def make_adjoint(kname: str, stem: str, kmeta: dict, *, real: str = "double", skip_tables: bool = True) -> Callable:
    """The reverse of one kernel: ``adjoint(grid, block, forward_args, adjoint_args)``."""
    args_spec = kmeta["args"]
    ad_name = kmeta["ad_name"]
    n_slots = int(kmeta.get("n_track_slots", 0))
    tracked = [i for i, a in enumerate(args_spec) if a["role"] in ("out", "inout")]
    ins = sorted([(int(a["array_id"]), i) for i, a in enumerate(args_spec)
                  if a["role"] in ("in", "inout") and "array_id" in a])
    n_in = (ins[-1][0] + 1) if ins else 0
    if not tracked:
        def _none(grid, block, orig_args, adj_args):
            return None
        return _none

    def adjoint(grid, block, orig_args, adj_args):
        import cupy as cp  # noqa: PLC0415
        if all(adj_args[i] is None for i in tracked):
            return
        fn = module(stem, "ad", real).get_function(ad_name)
        n_threads = _threads(grid, block)
        adj_args = list(adj_args)
        if skip_tables and kname not in DETERMINISTIC:      # the gather pass takes every input as launched
            for _, i in ins:
                nm = args_spec[i]["name"].lower()
                if adj_args[i] is not None and any(t in nm for t in CONST_TABLE_TOKENS) and orig_args[i].size < 200000:
                    adj_args[i] = None
        vals = {i: as_real(orig_args[i], real) for i, a in enumerate(args_spec) if a["role"] in ("in", "inout")}
        bsz = _threads((1,), block)
        col_ok = kname in COLUMN_LOCAL and all(
            adj_args[i] is None or (int(orig_args[i].size) >= max(1, n_threads - bsz)
                                    and not any(t in args_spec[i]["name"].lower() for t in CONST_TABLE_TOKENS))
            for _, i in ins)
        det = n_in > 0 and (not col_ok or kname in DETERMINISTIC)
        # a column kernel adds into its input adjoints with atomics: a column's own words have one writer (the same
        # bytes every run), and an input the columns share (a lookup table whose name the table list misses) is a
        # correct sum instead of a race (direct adds raced there: JSFC's psim/psih, the long-wave band 3 tables)
        atomic_mode = 2 if det else 1
        sizes = [_span(orig_args[i]) for i in tracked]
        nodes, wlog = LEARNED.get(kname, (None, None))
        if nodes is None:
            nodes = TAPE_NODES.get(kname, 256 if n_threads > 16384 else 1024)
            base_w = max(64, max(int(orig_args[i].size) // max(1, n_threads // 2) + 32 for i in tracked))
            wlog = min(max(base_w, WLOG_ENTRIES.get(kname, 64)), 16384)
        grads_dev = None
        if det:
            gp = np.zeros(max(1, n_in), dtype=np.uint64)
            for aid, i in ins:
                gp[aid] = np.uint64(adj_args[i].data.ptr) if adj_args[i] is not None else np.uint64(0)
            grads_dev = cp.asarray(gp)
        backups = []
        seen = set()
        # the short-wave solver runs once per g-point (thousands of launches a step): once it has run at these tape
        # sizes without running out, its adjoints are not copied first; if it then runs out it stops (never cuts)
        no_backup = kname in PROVEN and PROVEN[kname] == (nodes, wlog)
        for i, a in ([] if no_backup else enumerate(args_spec)):
            if a["role"] in ("in", "out", "inout") and adj_args[i] is not None:
                key = (int(adj_args[i].data.ptr), int(adj_args[i].nbytes))
                if key not in seen:
                    seen.add(key)
                    backups.append((adj_args[i], adj_args[i].copy()))
        null = np.uint64(0)
        mod = module(stem, "ad", real)
        base_ptr = mod.get_global("ad_tid_base")
        base_view = cp.ndarray((1,), dtype=cp.uint64, memptr=base_ptr)
        fbytes = FRAME_BYTES.get(kname, 0)
        frame_view = cp.ndarray((1,), dtype=cp.uint64, memptr=mod.get_global("ad_frame_scratch")) if fbytes else None
        for attempt in range(10):
            per_thread = nodes * NODE_BYTES[real] + nodes * (8 if real == "double" else 4) + wlog * WLOG_BYTES + fbytes
            window = max(1, min(n_threads, tape_budget() // per_thread))
            if window < n_threads:
                window = max(bsz, (window // bsz) * bsz)
                WINDOWED.append({"kernel": kname, "threads": n_threads, "window": window})
            gen_b, node_b, val_b, gen = WORK.track(sum(sizes), real)
            released_idle = 0
            for _shrink in range(13):
                try:
                    t = WORK.tape(window, nodes, wlog, real)
                    if fbytes:
                        fbuf = WORK.frame(window, fbytes)
                        frame_view.fill(np.uint64(fbuf.data.ptr))
                    break
                except cp.cuda.memory.OutOfMemoryError as oom:
                    # the pool had less room than it reported: first hand back every idle tape cache (the other
                    # suites' shared tapes, the other precision's), then smaller windows; the same result
                    WORK.b.pop(("tape", real), None)
                    WORK.b.pop("frame", None)
                    if not released_idle:
                        released_idle = idle_release(real)
                        if released_idle:
                            WINDOWED.append({"kernel": kname, "threads": n_threads, "window": window,
                                             "after": f"out of memory; {released_idle >> 20} MiB of idle tapes released"})
                            continue
                    if window <= bsz:
                        raise cp.cuda.memory.OutOfMemoryError(int(window) * int(per_thread), int(_pool().used_bytes()),
                                                              int(_pool().get_limit() or 0)) from oom
                    window = max(bsz, (window // 2 // bsz) * bsz)
                    WINDOWED.append({"kernel": kname, "threads": n_threads, "window": window, "after": "out of memory"})
            slots = np.zeros((max(1, n_slots), 4), dtype=np.uint64)
            off = 0
            vb = 8 if real == "double" else 4
            for s, i in enumerate(tracked):
                slots[s, 0] = np.uint64(gen_b.data.ptr + off * 4)
                slots[s, 1] = np.uint64(node_b.data.ptr + off * 4)
                slots[s, 2] = np.uint64(val_b.data.ptr + off * vb)
                slots[s, 3] = np.uint64(adj_args[i].data.ptr) if adj_args[i] is not None else null
                off += sizes[s]
            slots_dev = cp.asarray(slots)
            kargs = []
            for i, a in enumerate(args_spec):
                role = a["role"]
                if role == "passive_scalar":
                    kargs.append(_scalar(orig_args[i], a["type"], real))
                elif role == "passive_ptr":
                    kargs.append(orig_args[i])
                elif role == "in":
                    kargs += [vals[i], adj_args[i] if adj_args[i] is not None else null]
                elif role == "out":
                    kargs += [null, null]
                elif role == "inout":
                    kargs += [vals[i], null, null, adj_args[i] if adj_args[i] is not None else null]
                else:
                    raise RuntimeError(f"namgpu.ad: {kname}: argument role {role!r}")
            overflow = None
            for w0 in range(0, n_threads, window):
                n_w = min(window, n_threads - w0)
                base_view.fill(np.uint64(w0))
                t["ovf"].fill(0)
                t["wovf"].fill(0)
                t["tnn"][:n_w].fill(0)
                fn(grid, block, tuple(kargs + [t["nodes"], t["adjs"], np.uint64(n_w), np.uint32(nodes), t["ovf"],
                                               np.int32(atomic_mode), t["tnn"] if det else null, t["peak"], slots_dev,
                                               t["wlog"], np.uint32(wlog), np.uint32(gen), t["wovf"]]))
                o_t, o_w = int(t["ovf"][0].item()), int(t["wovf"][0].item())
                if o_t or o_w:
                    overflow = (o_t, o_w, w0)
                    break
                if det:
                    _scatter(real)(((n_in + 31) // 32,), (32,),
                                   (t["nodes"], t["adjs"], t["tnn"], np.uint32(nodes), np.uint64(n_w), grads_dev,
                                    np.int32(n_in)))
            base_view.fill(np.uint64(0))
            if overflow is None:
                pk = int(t["peak"][0].item())
                PEAK_NODES[kname] = max(PEAK_NODES.get(kname, 0), pk)
                if kname == "phys_rrtm_sw_spcvrtc":
                    PROVEN[kname] = (nodes, wlog)
                if t["nodes"].nbytes > 2 * 1024 ** 3:
                    WORK.b.pop(("tape", real), None)
                return
            if no_backup:
                raise RuntimeError(f"namgpu.ad: the {kname} adjoint ran out of tape at sizes it had run at before "
                                   f"(tape {nodes} nodes, write log {wlog}); nothing was cut")
            for dst, bak in backups:
                dst[...] = bak
            o_t, o_w, w0 = overflow
            new = (nodes * 2 if o_t else nodes, wlog * 2 if o_w else wlog)
            RETRIES.append({"kernel": kname, "window_start": w0, "window": window, "nodes": [nodes, new[0]],
                            "wlog": [wlog, new[1]]})
            if attempt == 9 or bsz * (new[0] * NODE_BYTES[real] + new[1] * WLOG_BYTES) > MAX_TAPE_BYTES:
                raise RuntimeError(f"namgpu.ad: the {kname} adjoint needs more than {MAX_TAPE_BYTES:,} bytes of tape "
                                   f"for one block of threads (tape {nodes} nodes, write log {wlog}); nothing was "
                                   "cut. Set NAMGPU_AD_TAPE_BYTES higher on a larger card")
            nodes, wlog = new
            LEARNED[kname] = new
    return adjoint


def tangent(kname: str, grid, block, v_args: list, d_args: list, real: str = "double") -> None:
    """The kernel's tangent-linear, same source: writes the primal outputs into ``v_args`` and their tangents into
    ``d_args`` (arrays in the real type; in-out arrays are read and written in place)."""
    import cupy as cp  # noqa: PLC0415
    stem, kmeta = meta_index()[kname]
    fn = module(stem, "tl", real).get_function(kmeta["tl_name"])
    spec = kmeta["args"]
    tracked = [i for i, a in enumerate(spec) if a["role"] in ("out", "inout")]
    sizes = [_span(v_args[i]) for i in tracked]
    dt = cp.float64 if real == "double" else cp.float32
    n = max(1, sum(sizes))
    gen = cp.zeros(n, dtype=cp.uint32)
    val = cp.empty(n, dtype=dt)
    dval = cp.empty(n, dtype=dt)
    vb = np.dtype(dt).itemsize
    slots = np.zeros((max(1, len(tracked)), 3), dtype=np.uint64)
    off = 0
    for s, i in enumerate(tracked):
        slots[s] = (gen.data.ptr + off * 4, val.data.ptr + off * vb, dval.data.ptr + off * vb)
        off += sizes[s]
    slots_dev = cp.asarray(slots)
    null = np.uint64(0)
    kargs, keep = [], []
    for i, a in enumerate(spec):
        role = a["role"]
        if role == "passive_scalar":
            kargs.append(_scalar(v_args[i], a["type"], real))
        elif role == "passive_ptr":
            kargs.append(v_args[i])
        elif role in ("in", "out"):
            kargs += [v_args[i], d_args[i] if d_args[i] is not None else null]
        elif role == "inout":
            vin = v_args[i].copy()
            din = d_args[i].copy() if d_args[i] is not None else None
            keep += [vin, din]
            kargs += [vin, din if din is not None else null, v_args[i], d_args[i] if d_args[i] is not None else null]
    fn(grid, block, tuple(kargs + [slots_dev, np.uint32(1)]))
    cp.cuda.get_current_stream().synchronize()
    del keep


# ------------------------------------------------------------------ the one elementwise kernel (long wave)
_TAUTOT_SRC = r"""
extern "C" __global__ void lw_core_tautot_inplace_adj(const int* __restrict__ ngb, const long long lp,
    const int ngpt, const int nbands, const double* __restrict__ adj_taug, double* __restrict__ adj_tauaer)
{
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)nbands * lp) return;
    const int ib = (int)(tid / lp);
    const long long rem = tid - (long long)ib * lp;
    double acc = 0.0;
    for (int g = 0; g < ngpt; ++g)
        if (ngb[g] == ib) acc += adj_taug[(long long)g * lp + rem];
    adj_tauaer[tid] += acc;
}
"""


@lru_cache(maxsize=1)
def _tautot():
    import cupy as cp  # noqa: PLC0415
    return cp.RawModule(code=_TAUTOT_SRC).get_function("lw_core_tautot_inplace_adj")


def tautot_adjoint(tauaer, ngb, lp, adj_taug, adj_tauaer) -> None:
    """Reverse of ``taug[g, ...] += tauaer[ngb[g], ...]`` (long-wave ``tautot``): adj_tauaer gathers adj_taug."""
    lp_i, ngpt = int(lp), int(ngb.size)
    nb = int(tauaer.size // lp_i)
    tot = nb * lp_i
    _tautot()(((tot + 255) // 256,), (256,), (ngb, np.int64(lp_i), np.int32(ngpt), np.int32(nb), adj_taug, adj_tauaer))


# ------------------------------------------------------------------ tables the recorder reads
def written_args(kernel: str, args) -> frozenset | None:
    """Indices of the arguments ``kernel`` may write (out, in-out and integer pointers), which the recorder copies
    before the launch inside the radiation unit; an empty set for a band kernel writing a slice that band 1 or 16
    has copied, and for the intermediate g-points of the short-wave solver (they only add into its sums)."""
    if kernel in DISJOINT_BAND_KERNELS:
        return frozenset()
    if kernel == "phys_rrtm_sw_spcvrtc":
        amap = {a["name"]: i for i, a in enumerate(meta_index()[kernel][1]["args"])}
        if int(args[amap["first_g"]]) == 0 and int(args[amap["last_g"]]) == 0:
            return frozenset()
    return _WRITTEN.get(kernel)


def _written_table() -> dict:
    return {k: frozenset(i for i, a in enumerate(m["args"]) if a["role"] in ("out", "inout", "passive_ptr"))
            for k, (_s, m) in meta_index().items()}


_WRITTEN: dict = {}


def _held(fn, meta, clouds: bool = True):
    """The kernel's adjoint when its outputs are held: the cotangents of what it writes are consumed (set to zero,
    the words are overwritten by the forward) and nothing reaches its inputs; an in-out word passes unchanged.
    ``clouds``: one of RRTM's cloud kernels (held with ``cloud_fraction="held"``); otherwise a kernel of the
    short-wave path, held on request (namgpu.ad.suite.HELD_SHORTWAVE)."""
    outs = [i for i, a in enumerate(meta["args"]) if a["role"] == "out"]

    def adjoint(grid, block, orig_args, adj_args):
        if clouds and CLOUD_FRACTION != "held":
            raise RuntimeError("namgpu.ad: suite nam-default holds RRTM's clouds (cloud_fraction='held'); "
                               f"{meta['name']} is not offered differentiated")
        for i in outs:
            if adj_args[i] is not None:
                adj_args[i][...] = 0.0
    return adjoint


def build_registry() -> dict:
    reg = {k: make_adjoint(k, stem, m) for k, (stem, m) in meta_index().items()}
    for k in HELD_CLOUD_KERNELS:
        if k in reg:
            reg[k] = _held(reg[k], meta_index()[k][1])
    from namgpu.ad import suite as suite_mod  # noqa: PLC0415
    if not suite_mod.shortwave_live():        # held only with NAMGPU_AD_SHORTWAVE=held (namgpu.ad.suite)
        for k in suite_mod.HELD_SHORTWAVE:
            if k in reg:
                reg[k] = _held(reg[k], meta_index()[k][1], clouds=False)
    _WRITTEN.clear()
    _WRITTEN.update(_written_table())
    return reg


ADJOINT_REGISTRY: dict[str, Callable] = build_registry()
