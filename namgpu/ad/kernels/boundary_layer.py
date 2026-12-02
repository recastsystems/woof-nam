"""Adjoints of the boundary layer kernels (namgpu.ad).

Hand-written reverse-mode kernels for the forward kernels in namgpu/kernels/: phys_sfclayrev.cu, phys_turbl_driver.cu, phys_ysu_column.cu, phys_ysu_glue.cu.
Forward lineage: NOAA/NCEP NAM (NMMB turbulence driver), a US Government work; YSU and the revised MM5 surface layer of WRF v4.6.1, under the WRF public-domain statement. These derivatives carry the same notices (see NOTICE).

Each entry of ADJOINT_REGISTRY below is adjoint(grid, block, forward_args, adjoint_args): the forward
arguments as launched (restored to their values before the launch) and a float64 adjoint array for each
floating-point argument; the adjoint adds into the adjoints of the inputs and consumes those of the outputs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cupy as cp
import numpy as np

from namgpu.ad import _compile
from namgpu.ad._buffers import TAPE_NODE_BYTES, get_tape_buffers, tape_chunks


_YSU_AUX_POOL: dict[str, cp.ndarray] = {}



def _get_mod(filename: str, extra_opts: tuple = ()):
    """The compiled adjoint module ``filename`` of this family (NVRTC, the forward kernels' options)."""
    return _compile.module('boundary_layer', filename, extra_opts)


def _get_fn(filename: str, fn_name: str):
    return _get_mod(filename).get_function(fn_name)


def _get_ysu_aux_buffers(n_threads: int, wskp: int):
    # ws_rev: n_threads * 18 * wskp * sizeof(RevVar=16 bytes) = n_threads * 18 * wskp * 2 int64s
    # leaf_buf: n_threads * 18 * wskp int32s
    need_ws_rev = int(n_threads) * 18 * int(wskp) * 2
    need_leaf = int(n_threads) * 18 * int(wskp)
    ws_rev = _YSU_AUX_POOL.get("ws_rev")
    if ws_rev is None or ws_rev.size < need_ws_rev:
        ws_rev = cp.empty(need_ws_rev, dtype=cp.int64)
        _YSU_AUX_POOL["ws_rev"] = ws_rev
    leaf = _YSU_AUX_POOL.get("leaf")
    if leaf is None or leaf.size < need_leaf:
        leaf = cp.empty(need_leaf, dtype=cp.int32)
        _YSU_AUX_POOL["leaf"] = leaf
    return ws_rev, leaf


def _total_threads(grid, block) -> int:
    g = int(grid[0]) * (int(grid[1]) if len(grid) > 1 else 1) * (int(grid[2]) if len(grid) > 2 else 1)
    b = int(block[0]) * (int(block[1]) if len(block) > 1 else 1) * (int(block[2]) if len(block) > 2 else 1)
    return g * b


# =============================================================================================
# Group A: phys_turbl_driver.cu (15 kernels)
# =============================================================================================

def turbl_prep_column_adj(grid, block, orig_args, adj_args):
    ntsd0 = np.int32(orig_args[60])
    im = np.int32(orig_args[61])
    jm = np.int32(orig_args[62])
    lm = np.int32(orig_args[63])

    # Step 1: deterministic 1D reduction into SG2[53], PSG1[54], SGML2[55], PSGML1[56], EPSQ2[57]
    # Runs BEFORE col kernel zeroes pure outputs!
    k1d = _get_fn("turbl_driver_adj.cu", "turbl_prep_column_1d_adj")
    b1d = 128
    g1d = (int(lm) + 1 + b1d - 1) // b1d
    k1d((g1d,), (b1d,), (
        orig_args[0], orig_args[1], orig_args[2], orig_args[14], orig_args[15],
        orig_args[20], orig_args[21], orig_args[22],
        orig_args[53], orig_args[54], orig_args[55], orig_args[56], orig_args[57],
        adj_args[2], adj_args[3], adj_args[15], adj_args[17], adj_args[18],
        adj_args[39], adj_args[40], adj_args[43], adj_args[44], adj_args[45],
        adj_args[46], adj_args[47], adj_args[48],
        adj_args[53], adj_args[54], adj_args[55], adj_args[56], adj_args[57],
        ntsd0, im, jm, lm,
    ))

    # Step 2: per-column adjoint for all 2D/3D arrays
    kcol = _get_fn("turbl_driver_adj.cu", "turbl_prep_column_col_adj")
    kcol(grid, block, (
        orig_args[0], orig_args[1], orig_args[2], orig_args[3],
        orig_args[5], orig_args[6], orig_args[7], orig_args[12],
        orig_args[14], orig_args[15], orig_args[19], orig_args[20],
        orig_args[21], orig_args[22], orig_args[23], orig_args[24],
        orig_args[25], orig_args[26], orig_args[27], orig_args[28],
        orig_args[29], orig_args[30], orig_args[31],
        orig_args[53], orig_args[54], orig_args[55], orig_args[56], orig_args[57],
        adj_args[0], adj_args[1], adj_args[2], adj_args[3],
        adj_args[4], adj_args[5], adj_args[6], adj_args[7],
        adj_args[8], adj_args[9], adj_args[10], adj_args[11],
        adj_args[12], adj_args[13], adj_args[15], adj_args[16],
        adj_args[17], adj_args[18], adj_args[19], adj_args[20],
        adj_args[21], adj_args[22], adj_args[23], adj_args[24],
        adj_args[25], adj_args[26], adj_args[27], adj_args[28],
        adj_args[29], adj_args[30], adj_args[31],
        adj_args[32], adj_args[33], adj_args[34], adj_args[35],
        adj_args[36], adj_args[37], adj_args[38], adj_args[39],
        adj_args[40], adj_args[41], adj_args[42],
        adj_args[43], adj_args[44], adj_args[45], adj_args[46],
        adj_args[47], adj_args[48], adj_args[49], adj_args[50],
        adj_args[51], adj_args[52],
        np.float32(orig_args[58]), np.int32(orig_args[59]), ntsd0, im, jm, lm,
    ))


def turbl_uv_phy_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_uv_phy_adj_gather")
    k(grid, block, (
        adj_args[2], adj_args[3], adj_args[0], adj_args[1],
        np.int32(orig_args[6]), np.int32(orig_args[7]), np.int32(orig_args[8]),
    ))
    adj_args[2].fill(0.0)
    adj_args[3].fill(0.0)
    adj_args[4].fill(0.0)
    adj_args[5].fill(0.0)


def turbl_sfc_pre_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_sfc_pre_adj")
    k(grid, block, (
        np.int32(orig_args[2]),
        orig_args[13], orig_args[15], orig_args[16], orig_args[21], orig_args[22],
        adj_args[0], adj_args[1], adj_args[3], adj_args[4],
        adj_args[5], adj_args[6], adj_args[7], adj_args[8],
        adj_args[9], adj_args[10], adj_args[11], adj_args[12],
        adj_args[13], adj_args[14], adj_args[15], adj_args[16],
        adj_args[17], adj_args[18], adj_args[19], adj_args[20],
        adj_args[21], adj_args[22],
        np.int32(orig_args[23]), np.int32(orig_args[24]), np.int32(orig_args[25]),
    ))


def turbl_sfc_save_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_sfc_save_adj")
    k(grid, block, (
        adj_args[0], adj_args[1],
        np.int32(orig_args[2]), np.int32(orig_args[3]), np.int32(orig_args[4]),
    ))


def turbl_noah_post_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_noah_post_adj")
    k(grid, block, (
        adj_args[0], adj_args[1], adj_args[2],
        adj_args[3], adj_args[4], adj_args[5],
        np.float32(orig_args[6]), np.int32(orig_args[7]),
        np.int32(orig_args[8]), np.int32(orig_args[9]),
    ))


def turbl_rainbl_reset_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_rainbl_reset_adj")
    k(grid, block, (adj_args[0], np.int32(orig_args[1]), np.int32(orig_args[2])))


def turbl_akhs_out_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_akhs_out_adj")
    k(grid, block, (
        orig_args[0], orig_args[1], orig_args[2],
        adj_args[0], adj_args[1], adj_args[2], adj_args[3], adj_args[4],
        np.int32(orig_args[5]), np.int32(orig_args[6]), np.int32(orig_args[7]),
    ))


def turbl_edge_fill_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_edge_fill_adj")
    k(grid, block, (
        adj_args[0], adj_args[1], adj_args[2], adj_args[3], adj_args[4], adj_args[5],
        np.int32(orig_args[6]), np.int32(orig_args[7]), np.int32(orig_args[8]),
    ))


def turbl_lpbl_adj(grid, block, orig_args, adj_args):
    # Pure integer output LPBL; no differentiable float outputs.
    return


def turbl_sno_update_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_sno_update_adj")
    k(grid, block, (
        adj_args[0], adj_args[1], adj_args[2], adj_args[3],
        np.float32(orig_args[4]), np.int32(orig_args[5]), np.int32(orig_args[6]),
    ))


def turbl_rad_accum_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_rad_accum_adj")
    k(grid, block, (
        orig_args[0], orig_args[1], orig_args[2], orig_args[3],
        orig_args[4], orig_args[5], orig_args[7],
        adj_args[0], adj_args[1], adj_args[2], adj_args[3],
        adj_args[4], adj_args[5], adj_args[6], adj_args[7],
        adj_args[8], adj_args[9], adj_args[10], adj_args[11],
        adj_args[12], adj_args[13], adj_args[14], adj_args[15],
        adj_args[16], adj_args[17],
        np.int32(orig_args[18]), np.int32(orig_args[19]),
    ))


def turbl_dudt_add_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_dudt_add_adj")
    k(grid, block, (
        adj_args[0], adj_args[1], adj_args[2], adj_args[3],
        np.int32(orig_args[4]), np.int32(orig_args[5]), np.int32(orig_args[6]),
    ))


def turbl_tq_update_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_tq_update_adj")
    k(grid, block, (
        orig_args[2], orig_args[3], orig_args[4], orig_args[5], orig_args[6],
        orig_args[10], orig_args[11], orig_args[13], orig_args[14],
        adj_args[0], adj_args[1], adj_args[2], adj_args[3],
        adj_args[4], adj_args[5], adj_args[6], adj_args[7],
        adj_args[8], adj_args[9], adj_args[10], adj_args[11],
        adj_args[12], adj_args[13], adj_args[14],
        np.float32(orig_args[15]),
        np.int32(orig_args[16]), np.int32(orig_args[17]), np.int32(orig_args[18]),
        np.int32(orig_args[19]), np.int32(orig_args[20]),
        np.int32(orig_args[21]), np.int32(orig_args[22]), np.int32(orig_args[23]),
    ))


def turbl_flux_accum_adj(grid, block, orig_args, adj_args):
    k = _get_fn("turbl_driver_adj.cu", "turbl_flux_accum_adj")
    k(grid, block, (
        orig_args[1], orig_args[2], orig_args[3],
        adj_args[0], adj_args[1], adj_args[2], adj_args[3], adj_args[4],
        adj_args[5], adj_args[6], adj_args[7], adj_args[8], adj_args[9], adj_args[10],
        np.float32(orig_args[11]), np.int32(orig_args[12]), np.int32(orig_args[13]),
    ))


def turbl_counters_adj(grid, block, orig_args, adj_args):
    # Forward: X += 1.0f in-place -> Jacobian is exact Identity (no-op on cotangents).
    return


# =============================================================================================
# Group B: phys_ysu_glue.cu (5 kernels)
# =============================================================================================

def sfclayrev_in_adj(grid, block, orig_args, adj_args):
    k = _get_fn("ysu_glue_adj.cu", "sfclayrev_in_adj")
    k(grid, block, (
        orig_args[0], adj_args[0], adj_args[1], adj_args[2],
        np.int32(orig_args[3]), np.int32(orig_args[4]), np.int32(orig_args[5]),
    ))


def sfclayrev_znt_adj(grid, block, orig_args, adj_args):
    nlus = np.int32(orig_args[5])
    im = np.int32(orig_args[6])
    jm = np.int32(orig_args[7])
    ktbl = _get_fn("ysu_glue_adj.cu", "sfclayrev_znt_tbl_adj")
    bt = 64
    gt = (int(nlus) + bt - 1) // bt
    ktbl((gt,), (bt,), (orig_args[0], orig_args[1], adj_args[4], adj_args[2], nlus, im, jm))
    kcol = _get_fn("ysu_glue_adj.cu", "sfclayrev_znt_col_adj")
    kcol(grid, block, (orig_args[1], adj_args[3], adj_args[4], im, jm))


def sfclayrev_znt_back_adj(grid, block, orig_args, adj_args):
    k = _get_fn("ysu_glue_adj.cu", "sfclayrev_znt_back_adj")
    k(grid, block, (
        orig_args[0], adj_args[1], adj_args[2],
        np.int32(orig_args[3]), np.int32(orig_args[4]),
    ))


def sfclayrev_out_adj(grid, block, orig_args, adj_args):
    k = _get_fn("ysu_glue_adj.cu", "sfclayrev_out_adj")
    k(grid, block, (
        orig_args[3], orig_args[4],
        adj_args[0], adj_args[1], adj_args[2], adj_args[3], adj_args[4],
        adj_args[5], adj_args[6], adj_args[7], adj_args[8],
        np.int32(orig_args[9]), np.int32(orig_args[10]),
    ))


def sfclayrev_diag_adj(grid, block, orig_args, adj_args):
    k = _get_fn("ysu_glue_adj.cu", "sfclayrev_diag_adj")
    k(grid, block, (
        orig_args[0], orig_args[1], orig_args[3], orig_args[4], orig_args[5],
        adj_args[0], adj_args[1], adj_args[2], adj_args[3], adj_args[4],
        adj_args[5], adj_args[6], adj_args[7], adj_args[8], adj_args[9],
        adj_args[10], adj_args[11], adj_args[12], adj_args[13], adj_args[14],
        np.int32(orig_args[15]), np.int32(orig_args[16]), np.int32(orig_args[17]),
    ))


# =============================================================================================
# Group C: Column Physics via RevVar Wengert Tape (2 real kernels)
# =============================================================================================

def sfclay_column_adj(grid, block, orig_args, adj_args):
    n_threads = _total_threads(grid, block)
    cap = 16384
    k = _get_fn("sfclay_column_adj.cu", "sfclay_column_adj")
    for tid_base, tid_count in tape_chunks(n_threads, cap * TAPE_NODE_BYTES):
      nodes, adjs, overflow = get_tape_buffers(tid_count, cap_per_thread=cap)
      k(grid, block, (
        orig_args[0], orig_args[1], orig_args[2], orig_args[3],
        orig_args[4], orig_args[5], orig_args[6], orig_args[7],
        orig_args[8], orig_args[9], orig_args[10], orig_args[11],
        orig_args[12], orig_args[13], orig_args[14], orig_args[15],
        orig_args[16], orig_args[17], orig_args[18],
        adj_args[0], adj_args[1], adj_args[2], adj_args[3],
        adj_args[4], adj_args[5], adj_args[6], adj_args[7],
        adj_args[8], adj_args[9],
        adj_args[12], adj_args[13], adj_args[14], adj_args[15],
        adj_args[16], adj_args[17], adj_args[18], adj_args[19],
        adj_args[20], adj_args[21], adj_args[22], adj_args[23],
        adj_args[24], adj_args[25], adj_args[26], adj_args[27],
        adj_args[28], adj_args[29], adj_args[30], adj_args[31],
        adj_args[32], adj_args[33], adj_args[34], adj_args[35],
        adj_args[36], adj_args[37], adj_args[38], adj_args[39],
        adj_args[40], adj_args[41], adj_args[42], adj_args[43],
        adj_args[44],
        np.float32(orig_args[45]), np.int32(orig_args[46]),
        np.int32(orig_args[47]), np.int32(orig_args[48]),
        np.int32(orig_args[49]), np.int32(orig_args[50]),
        nodes, adjs, np.int32(cap), overflow, np.int32(tid_base), np.int32(tid_count),
      ))
      if int(overflow[0]) != 0:
          raise RuntimeError(f"sfclay_column_adj Wengert tape overflow (cap={cap})")


def ysu_column_adj(grid, block, orig_args, adj_args, hold_hpbl: int = 0):
    """``hold_hpbl=1`` is ``pbl_top="held"`` (namgpu.ad.regularised): a second build of the kernel file
    (-DYSU_HOLD_HPBL) that holds the boundary-layer top height at the forecast's value in the derivative. 0,
    the default, is the build without that line: the exact derivative of the branch taken."""
    n_threads = _total_threads(grid, block)
    wskp = int(orig_args[45])
    cap = 65536

    has_exch_m = isinstance(orig_args[33], cp.ndarray) and (adj_args[33] is not None)
    adj_exch_m = adj_args[33] if has_exch_m else np.uint64(0)

    has_ctopo = isinstance(orig_args[47], cp.ndarray)
    ctopo_ptr = orig_args[47] if has_ctopo else np.uint64(0)
    adj_ctopo = adj_args[47] if (has_ctopo and adj_args[47] is not None) else np.uint64(0)

    adj_ws = adj_args[44] if (adj_args[44] is not None) else np.uint64(0)

    k = _get_mod("ysu_column_adj.cu", ("-DYSU_HOLD_HPBL",) if hold_hpbl else ()).get_function("ysu_column_adj")
    per_thread = cap * TAPE_NODE_BYTES + 18 * wskp * (16 + 4)   # tape, ws_rev and leaf_buf
    for tid_base, tid_count in tape_chunks(n_threads, per_thread):
      nodes, adjs, overflow = get_tape_buffers(tid_count, cap_per_thread=cap)
      ws_rev, leaf_buf = _get_ysu_aux_buffers(tid_count, wskp)
      k(grid, block, (
        orig_args[0], orig_args[1], orig_args[2], orig_args[3],
        orig_args[4], orig_args[5], orig_args[6], orig_args[7],
        orig_args[8], orig_args[9], orig_args[10], orig_args[11],
        orig_args[12], orig_args[13], orig_args[14], orig_args[15],
        orig_args[16], orig_args[17], orig_args[18], orig_args[19],
        orig_args[20], orig_args[21], orig_args[22], orig_args[23],
        ctopo_ptr,
        adj_args[0], adj_args[1], adj_args[2], adj_args[3],
        adj_args[4], adj_args[5], adj_args[6], adj_args[7],
        adj_args[8], adj_args[9], adj_args[10], adj_args[11],
        adj_args[12], adj_args[13], adj_args[14], adj_args[15],
        adj_args[16], adj_args[17], adj_args[18], adj_args[19],
        adj_args[20], adj_args[22], adj_args[23],
        adj_ctopo,
        adj_args[24], adj_args[25], adj_args[26], adj_args[27],
        adj_args[28], adj_args[29], adj_args[30], adj_args[32],
        adj_exch_m, adj_args[34], adj_args[35],
        adj_args[37], adj_args[38],
        adj_ws,
        np.float32(orig_args[36]), np.int32(orig_args[40]),
        np.int32(orig_args[41]), np.int32(orig_args[42]), np.int32(orig_args[43]),
        np.int32(wskp), np.int32(orig_args[46]),
        nodes, adjs, np.int32(cap), overflow, ws_rev, leaf_buf, np.int32(tid_base), np.int32(tid_count),
      ))
      if int(overflow[0]) != 0:
          raise RuntimeError(f"ysu_column_adj Wengert tape overflow (cap={cap})")


ADJOINT_REGISTRY: dict[str, Callable] = {
    # phys_turbl_driver.cu (15)
    "turbl_prep_column": turbl_prep_column_adj,
    "turbl_uv_phy": turbl_uv_phy_adj,
    "turbl_sfc_pre": turbl_sfc_pre_adj,
    "turbl_sfc_save": turbl_sfc_save_adj,
    "turbl_noah_post": turbl_noah_post_adj,
    "turbl_rainbl_reset": turbl_rainbl_reset_adj,
    "turbl_akhs_out": turbl_akhs_out_adj,
    "turbl_edge_fill": turbl_edge_fill_adj,
    "turbl_lpbl": turbl_lpbl_adj,
    "turbl_sno_update": turbl_sno_update_adj,
    "turbl_rad_accum": turbl_rad_accum_adj,
    "turbl_dudt_add": turbl_dudt_add_adj,
    "turbl_tq_update": turbl_tq_update_adj,
    "turbl_flux_accum": turbl_flux_accum_adj,
    "turbl_counters": turbl_counters_adj,
    # phys_ysu_glue.cu (5)
    "sfclayrev_in": sfclayrev_in_adj,
    "sfclayrev_znt": sfclayrev_znt_adj,
    "sfclayrev_znt_back": sfclayrev_znt_back_adj,
    "sfclayrev_out": sfclayrev_out_adj,
    "sfclayrev_diag": sfclayrev_diag_adj,
    # Column physics (2)
    "sfclay_column": sfclay_column_adj,
    "ysu_column": ysu_column_adj,
}
