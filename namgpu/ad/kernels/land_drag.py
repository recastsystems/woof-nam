"""Adjoints of the land drag kernels (namgpu.ad).

Hand-written reverse-mode kernels for the forward kernels in namgpu/kernels/: phys_gwd_driver.cu, phys_noah_driver.cu, phys_noah_sfcdiags.cu.
Forward lineage: NOAA/NCEP NAM (NMMB Noah land surface and gravity-wave drag drivers), a US Government work. These derivatives carry the same notices (see NOTICE).

Each entry of ADJOINT_REGISTRY below is adjoint(grid, block, forward_args, adjoint_args): the forward
arguments as launched (restored to their values before the launch) and a float64 adjoint array for each
floating-point argument; the adjoint adds into the adjoints of the inputs and consumes those of the outputs.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import cupy as cp
import numpy as np

from namgpu.ad import _compile
from namgpu.ad._buffers import TAPE_NODE_BYTES, get_tape_buffers, tape_chunks


_SCRATCH_CACHE: dict[str, cp.ndarray] = {}

LAST_TAPE_STATS: dict[str, dict[str, int]] = {}



def _load_mod(filename: str, extra_opts: tuple = ()):
    """The compiled adjoint module ``filename`` of this family (NVRTC, the forward kernels' options)."""
    return _compile.module('land_drag', filename, extra_opts)


def _get_scratch(key: str, shape: tuple[int, ...], dtype) -> cp.ndarray:
    buf = _SCRATCH_CACHE.get(key)
    need = int(math.prod(shape))
    if buf is None or buf.dtype != np.dtype(dtype) or buf.size < need:
        buf = cp.empty(shape, dtype=dtype)
        _SCRATCH_CACHE[key] = buf
    return buf[:shape[0]] if len(shape) == 1 else buf.reshape(-1)[:need].reshape(shape)


def _n_threads(grid: tuple[int, ...], block: tuple[int, ...]) -> int:
    g = int(math.prod(grid))
    b = int(math.prod(block))
    return g * b


def _adj_phys_noah_sfcdiags(grid, block, orig_args, adj_args):
    mod = _load_mod("phys_noah_sfcdiags_adj.cu")
    fn = mod.get_function("phys_noah_sfcdiags_adj")
    kargs = (
        # Forward const_in (0..6)
        orig_args[0], orig_args[1], orig_args[2], orig_args[3],
        orig_args[4], orig_args[5], orig_args[6],
        # Adjoints (0..9)
        adj_args[0], adj_args[1], adj_args[2], adj_args[3],
        adj_args[4], adj_args[5], adj_args[6],
        adj_args[7], adj_args[8], adj_args[9],
        # Forward scalars (10..18)
        np.float32(orig_args[10]), np.float32(orig_args[11]), np.float32(orig_args[12]),
        np.int32(orig_args[13]), np.int32(orig_args[14]),
        np.int32(orig_args[15]), np.int32(orig_args[16]),
        np.int32(orig_args[17]), np.int32(orig_args[18]),
    )
    fn(grid, block, kargs)


def _adj_phys_gwd_driver(grid, block, orig_args, adj_args):
    mod = _load_mod("phys_gwd_driver_adj.cu")
    fn_adj = mod.get_function("phys_gwd_driver_adj")
    fn_red = mod.get_function("phys_gwd_reduce_cleff")

    n_threads = _n_threads(grid, block)
    its, ite, jts, jte = int(orig_args[41]), int(orig_args[42]), int(orig_args[43]), int(orig_args[44])
    n_cols = max(0, (ite - its + 1) * (jte - jts + 1))
    if n_cols == 0:
        return

    cap_per_thread = 65536
    maxlen_buf = _get_scratch("gwd_maxlen", (1,), cp.int32)
    maxlen_buf.fill(0)
    cleff_grad_buf = _get_scratch("gwd_cleff_grad", (n_cols,), cp.float64)

    kargs = (
        # Forward inputs: U..SROT (2..27) + cleff_dev (32)
        orig_args[2], orig_args[3], orig_args[4], orig_args[5],
        orig_args[6], orig_args[7], orig_args[8], orig_args[9],
        orig_args[10], orig_args[11],
        orig_args[12], orig_args[13], orig_args[14], orig_args[15],
        orig_args[16], orig_args[17], orig_args[18], orig_args[19],
        orig_args[20], orig_args[21], orig_args[22], orig_args[23],
        orig_args[24], orig_args[25], orig_args[26], orig_args[27],
        orig_args[32],
        # Adjoints: DUDT, DVDT (0..1), U..Z (2..10), HSTDV..SROT (12..27), UGWDsfc..VGWDsfc (28..29)
        adj_args[0], adj_args[1],
        adj_args[2], adj_args[3], adj_args[4], adj_args[5],
        adj_args[6], adj_args[7], adj_args[8], adj_args[9],
        adj_args[10],
        adj_args[12], adj_args[13], adj_args[14], adj_args[15],
        adj_args[16], adj_args[17], adj_args[18], adj_args[19],
        adj_args[20], adj_args[21], adj_args[22], adj_args[23],
        adj_args[24], adj_args[25], adj_args[26], adj_args[27],
        adj_args[28], adj_args[29],
        cleff_grad_buf,
        # Forward scalars
        np.float32(orig_args[30]), np.float32(orig_args[31]),
        np.float32(orig_args[33]), np.float32(orig_args[34]),
        np.float32(orig_args[35]), np.float32(orig_args[36]),
        np.int32(orig_args[37]), np.int32(orig_args[38]),
        np.int32(orig_args[39]), np.int32(orig_args[40]),
        np.int32(its), np.int32(ite), np.int32(jts), np.int32(jte),
    )
    ov = 0
    for tid_base, tid_count in tape_chunks(n_threads, cap_per_thread * TAPE_NODE_BYTES):
        nodes_buf, adjs_buf, overflow_flag = get_tape_buffers(tid_count, cap_per_thread)
        fn_adj(grid, block, kargs + (nodes_buf, adjs_buf, np.int32(cap_per_thread), overflow_flag, maxlen_buf,
                                     np.int32(tid_base), np.int32(tid_count)))
        ov = ov or int(overflow_flag[0])
    if adj_args[32] is not None:
        fn_red((1,), (1,), (cleff_grad_buf, adj_args[32], np.int32(n_cols)))

    ml = int(maxlen_buf[0])
    LAST_TAPE_STATS["phys_gwd_driver"] = {"cap": cap_per_thread, "maxlen": ml, "overflow": ov}
    if ov != 0:
        raise RuntimeError(f"phys_gwd_driver_adj tape overflow (cap={cap_per_thread}, maxlen={ml})")


def _adj_phys_noah_driver(grid, block, orig_args, adj_args):
    mod = _load_mod("phys_noah_driver_adj.cu")
    fn_adj = mod.get_function("phys_noah_driver_adj")
    fn_red = mod.get_function("phys_noah_reduce_tables")

    n_threads = _n_threads(grid, block)
    nsoil = int(orig_args[49])
    its, ite, jts, jte = int(orig_args[55]), int(orig_args[56]), int(orig_args[57]), int(orig_args[58])
    n_cols = max(0, (ite - its + 1) * (jte - jts + 1))
    if n_cols == 0:
        return

    cap_per_thread = 32768
    maxlen_buf = _get_scratch("noah_maxlen", (1,), cp.int32)
    maxlen_buf.fill(0)
    shared_grads = _get_scratch("noah_shared_grads", (n_cols, 23), cp.float64)
    shared_idx = _get_scratch("noah_shared_idx", (n_cols, 3), cp.int32)

    kargs = (
        # Forward inputs (pre-launch)
        orig_args[0], orig_args[1], orig_args[2], orig_args[3],   # DZ, Q, PHINT, T
        orig_args[4],                                             # TSFC
        orig_args[9], orig_args[10], orig_args[11],               # QGH, RLW_DN_SFC, RSW_DN_SFC
        orig_args[16], orig_args[17],                             # IVGTYP, ISLTYP
        orig_args[18], orig_args[19], orig_args[20], orig_args[21], # VGFRCK, ALBEDO, ALBASE, Z0BASE
        orig_args[22], orig_args[23], orig_args[24], orig_args[25], # TG, XLAND, SICE, EPSR
        orig_args[26], orig_args[27], orig_args[28], orig_args[29], # SNOWC, QSH, RAINBL, DZSOIL
        orig_args[30], orig_args[31], orig_args[32], orig_args[33], # SMC, STC, SNOW, CMC
        orig_args[34], orig_args[36],                             # CHS, CQS2
        orig_args[37], orig_args[38],                             # SR, RIMEF
        orig_args[40], orig_args[41], orig_args[42], orig_args[47], # SH2O, SNOWH, MXSNAL, RIB
        # REDPRM tables (62..81)
        orig_args[62], orig_args[63], orig_args[64], orig_args[65],
        orig_args[66], orig_args[67], orig_args[68], orig_args[69],
        orig_args[70],
        orig_args[71], orig_args[72], orig_args[73], orig_args[74],
        orig_args[75], orig_args[76], orig_args[77], orig_args[78],
        orig_args[79], orig_args[80], orig_args[81],
        # Per-column adjoints
        adj_args[0], adj_args[1], adj_args[2], adj_args[3],       # DZ, Q, PHINT, T
        adj_args[4], adj_args[5], adj_args[6], adj_args[7], adj_args[8], # TSFC, TWBS, QWBS, ELFLX, GRNFLX
        adj_args[9], adj_args[10], adj_args[11],                  # QGH, RLW, RSW
        adj_args[12], adj_args[13], adj_args[14], adj_args[15],   # SMSTAV, SMSTOT, SSROFF, BGROFF
        adj_args[18], adj_args[19], adj_args[20], adj_args[21],   # VGFRCK, ALBEDO, ALBASE, Z0BASE
        adj_args[22], adj_args[25],                               # TG, EPSR
        adj_args[26], adj_args[27], adj_args[28],                 # SNOWC, QSH, RAINBL
        adj_args[30], adj_args[31], adj_args[32], adj_args[33],   # SMC, STC, SNOW, CMC
        adj_args[34], adj_args[35], adj_args[36],                 # CHS, CHS2, CQS2
        adj_args[37], adj_args[39],                               # SR, CHKLOWQ
        adj_args[40], adj_args[41], adj_args[42],                 # SH2O, SNOWH, MXSNAL
        adj_args[43], adj_args[44], adj_args[45], adj_args[46], adj_args[47], # ACSNOM, ACSNOW, SNOPCX, POTEVP, RIB
        # Shared-table buffers
        shared_grads, shared_idx,
        # Forward scalars
        np.float32(orig_args[48]), np.int32(nsoil), np.int32(orig_args[50]),
        np.int32(orig_args[51]), np.int32(orig_args[52]),
        np.int32(its), np.int32(ite), np.int32(jts), np.int32(jte),
        np.int32(orig_args[59]), np.int32(orig_args[60]), np.int32(orig_args[61]),
        np.float32(orig_args[82]), np.float32(orig_args[83]), np.float32(orig_args[84]),
        np.float32(orig_args[85]), np.float32(orig_args[86]), np.float32(orig_args[87]),
        np.float32(orig_args[88]), np.float32(orig_args[89]), np.float32(orig_args[90]),
        np.float32(orig_args[91]), np.float32(orig_args[92]), np.float32(orig_args[93]),
        np.float32(orig_args[94]), np.int32(orig_args[95]), np.int32(orig_args[96]),
    )
    ov = 0
    for tid_base, tid_count in tape_chunks(n_threads, cap_per_thread * TAPE_NODE_BYTES):
        nodes_buf, adjs_buf, overflow_flag = get_tape_buffers(tid_count, cap_per_thread)
        fn_adj(grid, block, kargs + (nodes_buf, adjs_buf, np.int32(cap_per_thread), overflow_flag, maxlen_buf,
                                     np.int32(tid_base), np.int32(tid_count)))
        ov = ov or int(overflow_flag[0])

    # Deterministic reduction of DZSOIL + 19 REDPRM float table adjoints
    red_args = (
        shared_grads, shared_idx, np.int32(n_cols), np.int32(nsoil),
        adj_args[29],
        adj_args[62], adj_args[63], adj_args[64], adj_args[65],
        adj_args[66], adj_args[67], adj_args[68], adj_args[69],
        adj_args[71], adj_args[72], adj_args[73], adj_args[74],
        adj_args[75], adj_args[76], adj_args[77], adj_args[78],
        adj_args[79], adj_args[80], adj_args[81],
    )
    fn_red((1,), (96,), red_args)

    ml = int(maxlen_buf[0])
    LAST_TAPE_STATS["phys_noah_driver"] = {"cap": cap_per_thread, "maxlen": ml, "overflow": ov}
    if ov != 0:
        raise RuntimeError(f"phys_noah_driver_adj tape overflow (cap={cap_per_thread}, maxlen={ml})")


ADJOINT_REGISTRY: dict[str, Callable] = {
    "phys_noah_driver": _adj_phys_noah_driver,
    "phys_noah_sfcdiags": _adj_phys_noah_sfcdiags,
    "phys_gwd_driver": _adj_phys_gwd_driver,
}
