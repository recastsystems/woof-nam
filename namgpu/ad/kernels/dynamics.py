"""Adjoints of the dynamics kernels (namgpu.ad).

Hand-written reverse-mode kernels for the forward kernels in namgpu/kernels/: bnd_bocoh_blend.cu, bnd_read_bc.cu, bnd_bocoh_update.cu, bnd_bocov_blend.cu, bnd_bocov_update.cu, drv_h_to_v_tend.cu, drv_rdtemp.cu, drv_timing_receipt.cu, drv_tqadjust.cu, drv_update_water.cu, dyn_ddamp_extmode.cu, dyn_dht.cu, dyn_hdiff_apply.cu, dyn_hdiff_coef.cu, dyn_pdtsdt.cu, dyn_pgforce_divcor.cu, dyn_pgforce_geopot.cu, dyn_pgforce_pgf.cu, dyn_pgforce_uvupdate.cu, dyn_updates.cu, dyn_updatet.cu, dyn_updateuv.cu, dyn_vtoa.cu.
Forward lineage: NOAA/NCEP NAM (NMMB dynamics and boundary code), a US Government work. These derivatives carry the same notices (see NOTICE).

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





def _get_mod(filename: str, extra_opts: tuple = ()):
    """The compiled adjoint module ``filename`` of this family (NVRTC, the forward kernels' options)."""
    return _compile.module('dynamics', filename, extra_opts)


def _fn(cu_name: str, fn_name: str):
    return _get_mod(cu_name).get_function(fn_name)


def _grid2d(nx: int, ny: int, nz: int = 1, bx: int = 32, by: int = 8):
    return ((nx + bx - 1) // bx, (ny + by - 1) // by, nz), (bx, by, 1)


def _grid1d(n: int, b: int = 128):
    return ((n + b - 1) // b, 1, 1), (b, 1, 1)


def _snap(arr: cp.ndarray | None, shape: tuple[int, ...]) -> cp.ndarray:
    if arr is None:
        return cp.zeros(shape, dtype=cp.float64)
    return arr.copy()


def _or_dummy(arr: cp.ndarray | None, shape: tuple[int, ...]) -> cp.ndarray:
    if arr is None:
        return cp.zeros(shape, dtype=cp.float64)
    return arr


# =============================================================================
# 1. dyn_hdiff_coef
# =============================================================================
def _adj_dyn_hdiff_coef(grid, block, orig_args, adj_args):
    (u, v, w, q2, z, sm, sice, dxv, rare, rdxh, epsq2,
     def3d, fmlx, fmly, dyh, rdyh, im, jm, lm, lpt2, hydro, global_f, JOFF, JMG) = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)

    g_def3d = _snap(adj_args[11], (lm_i, jm_i, im_i))
    # Zero written pure outputs (def3d, fmlx, fmly) BEFORE accumulating inputs (handles aliasing!)
    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_hdiff.cu", "dyn_hdiff_coef_zero_out")(
        g3, b3,
        (_or_dummy(adj_args[11], (lm_i, jm_i, im_i)),
         _or_dummy(adj_args[12], (lm_i, jm_i, im_i)),
         _or_dummy(adj_args[13], (lm_i, jm_i, im_i)),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.int32(JOFF), np.int32(JMG)),
    )

    # Scratch buffers for deterministic gather / 1D reductions
    bufs = [cp.empty((lm_i, jm_i, im_i), dtype=cp.float64) for _ in range(10)]
    _fn("ad_hdiff.cu", "dyn_hdiff_coef_adj_p1")(
        g3, b3,
        (u, v, w, q2, dxv, rare, rdxh, epsq2, g_def3d,
         _or_dummy(adj_args[3], (lm_i, jm_i, im_i)),
         *bufs,
         np.float32(dyh), np.float32(rdyh),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         np.int32(lpt2), np.int32(hydro), np.int32(global_f),
         np.int32(JOFF), np.int32(JMG)),
    )
    _fn("ad_hdiff.cu", "dyn_hdiff_coef_adj_gather")(
        g3, b3,
        (dxv, rare, rdxh,
         bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
         _or_dummy(adj_args[0], (lm_i, jm_i, im_i)),
         _or_dummy(adj_args[1], (lm_i, jm_i, im_i)),
         _or_dummy(adj_args[2], (lm_i, jm_i, im_i)),
         np.float32(dyh), np.float32(rdyh),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.int32(hydro)),
    )
    g1, b1 = _grid1d(jm_i, 64)
    _fn("ad_hdiff.cu", "dyn_hdiff_coef_adj_1d")(
        g1, b1,
        (bufs[6], bufs[7], bufs[8], bufs[9],
         _or_dummy(adj_args[7], (jm_i,)),
         _or_dummy(adj_args[8], (jm_i,)),
         _or_dummy(adj_args[9], (jm_i,)),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i)),
    )


# =============================================================================
# 2. dyn_hdiff_apply_diff
# =============================================================================
def _adj_dyn_hdiff_apply_diff(grid, block, orig_args, adj_args):
    (lm, im, jm, fmlx, fmly, t, q, cw, q2, u, v, def3d,
     hdacx, hdacy, hdacvx, hdacvy, tdif, qdif, cdif, q2dif, udif, vdif) = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    s3 = (lm_i, jm_i, im_i)
    s2 = (jm_i, im_i)

    g_tdif  = _snap(adj_args[16], s3)
    g_qdif  = _snap(adj_args[17], s3)
    g_cdif  = _snap(adj_args[18], s3)
    g_q2dif = _snap(adj_args[19], s3)
    g_udif  = _snap(adj_args[20], s3)
    g_vdif  = _snap(adj_args[21], s3)

    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_hdiff.cu", "dyn_hdiff_apply_diff_zero_out")(
        g3, b3,
        (np.int32(lm_i), np.int32(im_i), np.int32(jm_i),
         _or_dummy(adj_args[16], s3), _or_dummy(adj_args[17], s3),
         _or_dummy(adj_args[18], s3), _or_dummy(adj_args[19], s3),
         _or_dummy(adj_args[20], s3), _or_dummy(adj_args[21], s3)),
    )
    _fn("ad_hdiff.cu", "dyn_hdiff_apply_diff_adj_3d")(
        g3, b3,
        (np.int32(lm_i), np.int32(im_i), np.int32(jm_i),
         fmlx, fmly, t, q, cw, q2, u, v, def3d,
         hdacx, hdacy, hdacvx, hdacvy,
         g_tdif, g_qdif, g_cdif, g_q2dif, g_udif, g_vdif,
         _or_dummy(adj_args[3], s3), _or_dummy(adj_args[4], s3),
         _or_dummy(adj_args[5], s3), _or_dummy(adj_args[6], s3),
         _or_dummy(adj_args[7], s3), _or_dummy(adj_args[8], s3),
         _or_dummy(adj_args[9], s3), _or_dummy(adj_args[10], s3),
         _or_dummy(adj_args[11], s3)),
    )
    g2, b2 = _grid2d(im_i, jm_i, 1)
    _fn("ad_hdiff.cu", "dyn_hdiff_apply_diff_adj_2d")(
        g2, b2,
        (np.int32(lm_i), np.int32(im_i), np.int32(jm_i),
         fmlx, fmly, t, q, cw, q2, u, v, def3d,
         g_tdif, g_qdif, g_cdif, g_q2dif, g_udif, g_vdif,
         _or_dummy(adj_args[12], s2), _or_dummy(adj_args[13], s2),
         _or_dummy(adj_args[14], s2), _or_dummy(adj_args[15], s2)),
    )


# =============================================================================
# 3. dyn_hdiff_apply_update
# =============================================================================
def _adj_dyn_hdiff_apply_update(grid, block, orig_args, adj_args):
    lm, im, jm, facdif = orig_args[0], orig_args[1], orig_args[2], orig_args[3]
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    s3 = (lm_i, jm_i, im_i)
    g_t  = _snap(adj_args[4], s3)
    g_q  = _snap(adj_args[5], s3)
    g_cw = _snap(adj_args[6], s3)
    g_q2 = _snap(adj_args[7], s3)
    g_u  = _snap(adj_args[8], s3)
    g_v  = _snap(adj_args[9], s3)
    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_hdiff.cu", "dyn_hdiff_apply_update_adj")(
        g3, b3,
        (np.int32(lm_i), np.int32(im_i), np.int32(jm_i), np.float32(facdif),
         g_t, g_q, g_cw, g_q2, g_u, g_v,
         _or_dummy(adj_args[10], s3), _or_dummy(adj_args[11], s3),
         _or_dummy(adj_args[12], s3), _or_dummy(adj_args[13], s3),
         _or_dummy(adj_args[14], s3), _or_dummy(adj_args[15], s3)),
    )


# =============================================================================
# 4 & 5. bocoh_strip_2d, bocoh_strip_3d
# =============================================================================


def _adj_bnd_read_bc_scatter(grid, block, orig_args, adj_args):
    (rec, dst_s, dst_n, dst_w, dst_e,
     im, jm, lnsh, nl, nt, payload, JOFF, JMG) = orig_args
    d_rec = adj_args[0]
    d_dst_s, d_dst_n, d_dst_w, d_dst_e = adj_args[1], adj_args[2], adj_args[3], adj_args[4]
    if d_dst_s is None or d_dst_n is None or d_dst_w is None or d_dst_e is None:
        return
    _fn("ad_bnd.cu", "bnd_read_bc_scatter_adj")(
        grid, block,
        (np.uint64(0) if d_rec is None else d_rec,
         d_dst_s, d_dst_n, d_dst_w, d_dst_e,
         np.int32(im), np.int32(jm), np.int32(lnsh), np.int32(nl), np.int32(nt),
         np.int64(payload), np.int32(JOFF), np.int32(JMG)),
    )


def _adj_bocoh_strip_2d(grid, block, orig_args, adj_args):
    nvar, ni, nj, tbl, dt = orig_args
    adj_tbl = adj_args[3]
    if adj_tbl is None:
        return
    g, b = _grid2d(int(ni), int(nj), int(nvar))
    _fn("ad_bnd.cu", "bocoh_strip_2d_adj")(
        g, b, (np.int32(nvar), np.int32(ni), np.int32(nj), adj_tbl, np.float32(dt))
    )


def _adj_bocoh_strip_3d(grid, block, orig_args, adj_args):
    nvar, ni, nj, lm, tbl, dt = orig_args
    adj_tbl = adj_args[4]
    if adj_tbl is None:
        return
    g, b = _grid2d(int(ni), int(nj), int(lm))
    _fn("ad_bnd.cu", "bocoh_strip_3d_adj")(
        g, b, (np.int32(nvar), np.int32(ni), np.int32(nj), np.int32(lm), adj_tbl, np.float32(dt))
    )


# =============================================================================
# 6. bnd_bocoh_blend_strip
# =============================================================================
def _adj_bnd_bocoh_blend_strip(grid, block, orig_args, adj_args):
    (side, im, jm, lm, lnsh, pt, dsg2, pdsg1,
     bc_pd, bc_t, bc_q, bc_cw, pd, t, q, cw, pint, JOFF, JMG) = orig_args
    side_i, im_i, jm_i, lm_i, lnsh_i = int(side), int(im), int(jm), int(lm), int(lnsh)
    sn = (side_i == 0 or side_i == 1)
    nb = im_i if sn else jm_i

    g_pd   = _snap(adj_args[12], (jm_i, im_i))
    g_t    = _snap(adj_args[13], (lm_i, jm_i, im_i))
    g_q    = _snap(adj_args[14], (lm_i, jm_i, im_i))
    g_cw   = _snap(adj_args[15], (lm_i, jm_i, im_i))
    g_pint = _snap(adj_args[16], (lm_i + 1, jm_i, im_i))

    buf_g_inner = cp.empty((lm_i, lnsh_i, nb), dtype=cp.float64)
    buf_pdc     = cp.empty((lnsh_i, nb), dtype=cp.float64)

    g_s, b_s = ((nb + 127) // 128, lnsh_i, 1), (128, 1, 1)
    _fn("ad_bnd.cu", "bnd_bocoh_blend_strip_adj_p1")(
        g_s, b_s,
        (np.int32(side_i), np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.int32(lnsh_i),
         dsg2, bc_pd, pd,
         g_pd, g_t, g_q, g_cw, g_pint,
         _or_dummy(adj_args[8],  bc_pd.shape),
         _or_dummy(adj_args[9],  bc_t.shape),
         _or_dummy(adj_args[10], bc_q.shape),
         _or_dummy(adj_args[11], bc_cw.shape),
         _or_dummy(adj_args[12], (jm_i, im_i)),
         _or_dummy(adj_args[13], (lm_i, jm_i, im_i)),
         _or_dummy(adj_args[14], (lm_i, jm_i, im_i)),
         _or_dummy(adj_args[15], (lm_i, jm_i, im_i)),
         _or_dummy(adj_args[16], (lm_i + 1, jm_i, im_i)),
         buf_g_inner, buf_pdc, np.int32(JOFF), np.int32(JMG)),
    )
    g1, b1 = _grid1d(lm_i, 64)
    _fn("ad_bnd.cu", "bnd_bocoh_blend_strip_adj_1d")(
        g1, b1,
        (np.int32(lm_i), np.int32(lnsh_i), np.int32(nb),
         buf_g_inner, buf_pdc,
         _or_dummy(adj_args[6], (lm_i,)),
         _or_dummy(adj_args[7], (lm_i,))),
    )


# =============================================================================
# 7. bnd_bocoh_blend_corners
# =============================================================================
def _adj_bnd_bocoh_blend_corners(grid, block, orig_args, adj_args):
    im, jm, lm, pd, t, q, cw, SN_MASK = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    g1, b1 = _grid1d(lm_i + 1, 64)
    _fn("ad_bnd.cu", "bnd_bocoh_blend_corners_adj")(
        g1, b1,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         _or_dummy(adj_args[3], (jm_i, im_i)),
         _or_dummy(adj_args[4], (lm_i, jm_i, im_i)),
         _or_dummy(adj_args[5], (lm_i, jm_i, im_i)),
         _or_dummy(adj_args[6], (lm_i, jm_i, im_i)),
         np.int32(SN_MASK)),
    )


# =============================================================================
# 8. bnd_bocoh_blend_pint_edges
# =============================================================================
def _adj_bnd_bocoh_blend_pint_edges(grid, block, orig_args, adj_args):
    im, jm, lm, pt, dsg2, pdsg1, pd, pint, JOFF, JMG = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    g_pint = _snap(adj_args[7], (lm_i + 1, jm_i, im_i))
    buf_gp = cp.empty((lm_i, jm_i, im_i), dtype=cp.float64)

    gc, bc = _grid1d(im_i * jm_i, 128)
    _fn("ad_bnd.cu", "bnd_bocoh_blend_pint_edges_adj_p1")(
        gc, bc,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         dsg2, g_pint,
         _or_dummy(adj_args[6], (jm_i, im_i)),
         _or_dummy(adj_args[7], (lm_i + 1, jm_i, im_i)),
         buf_gp, np.int32(JOFF), np.int32(JMG)),
    )
    g1, b1 = _grid1d(lm_i, 64)
    _fn("ad_bnd.cu", "bnd_bocoh_blend_pint_edges_adj_1d")(
        g1, b1,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         pd, buf_gp,
         _or_dummy(adj_args[4], (lm_i,)),
         _or_dummy(adj_args[5], (lm_i,))),
    )


# =============================================================================
# 9. dyn_pgforce_geopot
# =============================================================================
def _adj_dyn_pgforce_geopot(grid, block, orig_args, adj_args):
    (fis, pd, t, q, cw, pint, dsg2, pdsg1,
     rtop, apel_3d, fim_3d, dfi_3d, im, jm, lm) = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    s3 = (lm_i, jm_i, im_i)

    g_rtop = _snap(adj_args[8], s3)
    g_apel = _snap(adj_args[9], s3)
    g_fim  = _snap(adj_args[10], s3)
    g_dfi  = _snap(adj_args[11], s3)

    # Zero pure outputs (all elements written)
    for k in (8, 9, 10, 11):
        if adj_args[k] is not None:
            adj_args[k].fill(0.0)

    buf_gdp = cp.empty(s3, dtype=cp.float64)
    gc, bc = _grid1d(im_i * jm_i, 128)
    _fn("ad_pgforce.cu", "dyn_pgforce_geopot_adj_col")(
        gc, bc,
        (pd, t, q, cw, pint, dsg2, pdsg1,
         g_rtop, g_apel, g_fim, g_dfi,
         _or_dummy(adj_args[0], (jm_i, im_i)),
         _or_dummy(adj_args[1], (jm_i, im_i)),
         _or_dummy(adj_args[2], s3),
         _or_dummy(adj_args[3], s3),
         _or_dummy(adj_args[4], s3),
         _or_dummy(adj_args[5], (lm_i + 1, jm_i, im_i)),
         buf_gdp, np.int32(im_i), np.int32(jm_i), np.int32(lm_i)),
    )
    g1, b1 = _grid1d(lm_i, 64)
    _fn("ad_pgforce.cu", "dyn_pgforce_geopot_adj_1d")(
        g1, b1,
        (pd, buf_gdp,
         _or_dummy(adj_args[6], (lm_i,)),
         _or_dummy(adj_args[7], (lm_i,)),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i)),
    )


# =============================================================================
# 10. dyn_pgforce_pgf
# =============================================================================
def _adj_dyn_pgforce_pgf(grid, block, orig_args, adj_args):
    (PINT, FIM_3D, APEL_3D, DFI_3D,
     PCX, PCY, PCNE, PCNW, PGX, PGY, PGNE, PGNW, IM, JM, LM) = orig_args
    im_i, jm_i, lm_i = int(IM), int(JM), int(LM)
    s3 = (lm_i, jm_i, im_i)

    gs = [_snap(adj_args[k], s3) for k in range(4, 12)]
    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_pgforce.cu", "dyn_pgforce_pgf_zero_out")(
        g3, b3,
        (*(_or_dummy(adj_args[k], s3) for k in range(4, 12)),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i)),
    )
    _fn("ad_pgforce.cu", "dyn_pgforce_pgf_adj_3d")(
        g3, b3,
        (PINT, FIM_3D, APEL_3D, DFI_3D,
         *gs,
         _or_dummy(adj_args[1], s3),
         _or_dummy(adj_args[2], s3),
         _or_dummy(adj_args[3], s3),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i)),
    )
    gp, bp = _grid2d(im_i, jm_i, lm_i + 1)
    _fn("ad_pgforce.cu", "dyn_pgforce_pgf_adj_pint")(
        gp, bp,
        (FIM_3D, gs[4], gs[5], gs[6], gs[7],
         _or_dummy(adj_args[0], (lm_i + 1, jm_i, im_i)),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i)),
    )


# =============================================================================
# 11. dyn_pgforce_divcor
# =============================================================================
def _adj_dyn_pgforce_divcor(grid, block, orig_args, adj_args):
    LIM, PGX, PGY, PGNE, PGNW, WPDAR, DIV, IM, JM, LM, GLOBAL, JOFF, JMG = orig_args
    im_i, jm_i, lm_i = int(IM), int(JM), int(LM)
    s3 = (lm_i, jm_i, im_i)

    g_DIV = _snap(adj_args[6], s3)
    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_pgforce.cu", "dyn_pgforce_divcor_adj_3d")(
        g3, b3,
        (LIM, WPDAR, g_DIV,
         _or_dummy(adj_args[1], s3), _or_dummy(adj_args[2], s3),
         _or_dummy(adj_args[3], s3), _or_dummy(adj_args[4], s3),
         _or_dummy(adj_args[6], s3),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         np.int32(GLOBAL), np.int32(JOFF), np.int32(JMG)),
    )
    g1, b1 = _grid1d(jm_i, 64)
    _fn("ad_pgforce.cu", "dyn_pgforce_divcor_adj_wpdar")(
        g1, b1,
        (LIM, PGX, PGY, PGNE, PGNW, g_DIV,
         _or_dummy(adj_args[5], (jm_i,)),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         np.int32(GLOBAL), np.int32(JOFF), np.int32(JMG)),
    )


# =============================================================================
# 12. dyn_pgforce_uvupdate
# =============================================================================
def _adj_dyn_pgforce_uvupdate(grid, block, orig_args, adj_args):
    (PGX, PGY, PGNE, PGNW, PD, RDXV, DSG2, PDSG1,
     TCU, TCV, RDYV, DT, UPDATE, IM, JM, LM) = orig_args
    im_i, jm_i, lm_i = int(IM), int(JM), int(LM)
    s3 = (lm_i, jm_i, im_i)
    g3, b3 = _grid2d(im_i, jm_i, lm_i)

    if not int(UPDATE):
        _fn("ad_pgforce.cu", "dyn_pgforce_uvupdate_zero")(
            g3, b3,
            (_or_dummy(adj_args[8], s3), _or_dummy(adj_args[9], s3),
             np.int32(im_i), np.int32(jm_i), np.int32(lm_i)),
        )
        return

    g_TCU = _snap(adj_args[8], s3)
    g_TCV = _snap(adj_args[9], s3)
    _fn("ad_pgforce.cu", "dyn_pgforce_uvupdate_adj_3d")(
        g3, b3,
        (PD, RDXV, DSG2, PDSG1, g_TCU, g_TCV,
         _or_dummy(adj_args[0], s3), _or_dummy(adj_args[1], s3),
         _or_dummy(adj_args[2], s3), _or_dummy(adj_args[3], s3),
         np.float32(RDYV), np.float32(DT), np.int32(im_i), np.int32(jm_i), np.int32(lm_i)),
    )
    g2, b2 = _grid2d(im_i, jm_i, 1)
    _fn("ad_pgforce.cu", "dyn_pgforce_uvupdate_adj_pd")(
        g2, b2,
        (PGX, PGY, PGNE, PGNW, PD, RDXV, DSG2, PDSG1, g_TCU, g_TCV,
         _or_dummy(adj_args[4], (jm_i, im_i)),
         np.float32(RDYV), np.float32(DT), np.int32(im_i), np.int32(jm_i), np.int32(lm_i)),
    )
    g1, b1 = _grid1d(lm_i + jm_i, 64)
    _fn("ad_pgforce.cu", "dyn_pgforce_uvupdate_adj_1d")(
        g1, b1,
        (PGX, PGY, PGNE, PGNW, PD, RDXV, DSG2, PDSG1, g_TCU, g_TCV,
         _or_dummy(adj_args[5], (jm_i,)),
         _or_dummy(adj_args[6], (lm_i,)),
         _or_dummy(adj_args[7], (lm_i,)),
         np.float32(RDYV), np.float32(DT), np.int32(im_i), np.int32(jm_i), np.int32(lm_i)),
    )


# =============================================================================
# 13. dyn_updateuv
# =============================================================================
def _adj_dyn_updateuv(grid, block, orig_args, adj_args):
    lm, im, jm, u, v, tcu, tcv = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    s3 = (lm_i, jm_i, im_i)
    g_u = _snap(adj_args[3], s3)
    g_v = _snap(adj_args[4], s3)
    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_pgforce.cu", "dyn_updateuv_adj")(
        g3, b3,
        (np.int32(lm_i), np.int32(im_i), np.int32(jm_i),
         u, v, tcu, tcv, g_u, g_v,
         _or_dummy(adj_args[3], s3), _or_dummy(adj_args[4], s3),
         _or_dummy(adj_args[5], s3), _or_dummy(adj_args[6], s3)),
    )


# =============================================================================
# 14 & 15. bocov_sn_3d, bocov_we_3d
# =============================================================================
def _adj_bocov_sn_3d(grid, block, orig_args, adj_args):
    nvars, lm, nb, ext, n_along, dt, ptrs = orig_args
    adj_ptrs = adj_args[6]
    if adj_ptrs is None:
        return
    g, b = _grid2d(int(n_along), int(nb), int(nvars) * int(lm))
    _fn("ad_bnd.cu", "bocov_sn_3d_adj")(
        g, b,
        (np.int32(nvars), np.int32(lm), np.int32(nb), np.int32(ext), np.int32(n_along),
         np.float32(dt), adj_ptrs),
    )


def _adj_bocov_we_3d(grid, block, orig_args, adj_args):
    nvars, lm, nb, ext, n_along, dt, ptrs = orig_args
    adj_ptrs = adj_args[6]
    if adj_ptrs is None:
        return
    g, b = _grid2d(int(n_along), int(nb), int(nvars) * int(lm))
    _fn("ad_bnd.cu", "bocov_we_3d_adj")(
        g, b,
        (np.int32(nvars), np.int32(lm), np.int32(nb), np.int32(ext), np.int32(n_along),
         np.float32(dt), adj_ptrs),
    )


# =============================================================================
# 16. bocov_blend_side
# =============================================================================
def _adj_bocov_blend_side(grid, block, orig_args, adj_args):
    full, bdy, wv, side, im, jm, nl, lnsv, JOFF, JMG = orig_args
    side_i, im_i, jm_i, nl_i, lnsv_i = int(side), int(im), int(jm), int(nl), int(lnsv)
    g_full = _snap(adj_args[0], full.shape)

    # First reduce into wv deterministically (uses original g_full and full_old)
    g1, b1 = _grid1d(lnsv_i, 32)
    _fn("ad_bnd.cu", "bocov_blend_side_adj_wv")(
        g1, b1,
        (full, bdy, g_full, _or_dummy(adj_args[2], (lnsv_i,)),
         np.int32(side_i), np.int32(im_i), np.int32(jm_i), np.int32(nl_i), np.int32(lnsv_i),
         np.int32(JOFF), np.int32(JMG)),
    )
    P = im_i if side_i in (0, 1) else lnsv_i
    Q = lnsv_i if side_i in (0, 1) else jm_i
    g3, b3 = _grid2d(P, Q, nl_i)
    _fn("ad_bnd.cu", "bocov_blend_side_adj_main")(
        g3, b3,
        (wv, g_full,
         _or_dummy(adj_args[0], full.shape),
         _or_dummy(adj_args[1], bdy.shape),
         np.int32(side_i), np.int32(im_i), np.int32(jm_i), np.int32(nl_i), np.int32(lnsv_i),
         np.int32(JOFF), np.int32(JMG)),
    )


# =============================================================================
# 17. dht_flux
# =============================================================================
def _adj_dht_flux(grid, block, orig_args, adj_args):
    IM, JM, LM, dyv, dsg2, pdsg1, dxv, pd, pdo, u, v, pfx, pfy, pfne, pfnw = orig_args
    im_i, jm_i, lm_i = int(IM), int(JM), int(LM)
    s3 = (lm_i, jm_i, im_i)
    g_pfx  = _snap(adj_args[11], s3)
    g_pfy  = _snap(adj_args[12], s3)
    g_pfne = _snap(adj_args[13], s3)
    g_pfnw = _snap(adj_args[14], s3)

    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_dht_ddamp.cu", "dht_flux_zero_out")(
        g3, b3,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         _or_dummy(adj_args[11], s3), _or_dummy(adj_args[12], s3),
         _or_dummy(adj_args[13], s3), _or_dummy(adj_args[14], s3)),
    )
    _fn("ad_dht_ddamp.cu", "dht_flux_adj_uv")(
        g3, b3,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.float32(dyv),
         dsg2, pdsg1, dxv, pd, pdo,
         g_pfx, g_pfy, g_pfne, g_pfnw,
         _or_dummy(adj_args[9], s3), _or_dummy(adj_args[10], s3)),
    )
    g2, b2 = _grid2d(im_i, jm_i, 1)
    _fn("ad_dht_ddamp.cu", "dht_flux_adj_pd")(
        g2, b2,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.float32(dyv),
         dsg2, dxv, u, v, g_pfx, g_pfy, g_pfne, g_pfnw,
         _or_dummy(adj_args[7], (jm_i, im_i)), _or_dummy(adj_args[8], (jm_i, im_i))),
    )
    g1, b1 = _grid1d(lm_i + jm_i, 64)
    _fn("ad_dht_ddamp.cu", "dht_flux_adj_1d")(
        g1, b1,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.float32(dyv),
         dsg2, pdsg1, dxv, pd, pdo, u, v, g_pfx, g_pfy, g_pfne, g_pfnw,
         _or_dummy(adj_args[4], (lm_i,)), _or_dummy(adj_args[5], (lm_i,)),
         _or_dummy(adj_args[6], (jm_i,))),
    )


# =============================================================================
# 18. dht_div
# =============================================================================
def _adj_dht_div(grid, block, orig_args, adj_args):
    (IM, JM, LM, dyv, dsg2, pdsg1, dxv, fcp, fdiv, pd, u, v,
     pcx, pcy, pcne, pcnw, pfx, pfy, pfne, pfnw,
     div, tdiv, omgalf, JOFF, JMG) = orig_args
    im_i, jm_i, lm_i = int(IM), int(JM), int(LM)
    s3 = (lm_i, jm_i, im_i)
    g_div    = _snap(adj_args[20], s3)
    g_tdiv   = _snap(adj_args[21], s3)
    g_omgalf = _snap(adj_args[22], s3)

    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_dht_ddamp.cu", "dht_div_adj_3d")(
        g3, b3,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.float32(dyv),
         dsg2, pdsg1, dxv, fcp, fdiv, pd, u, v, pcx, pcy, pcne, pcnw,
         g_div, g_tdiv, g_omgalf,
         _or_dummy(adj_args[10], s3), _or_dummy(adj_args[11], s3),
         _or_dummy(adj_args[12], s3), _or_dummy(adj_args[13], s3),
         _or_dummy(adj_args[14], s3), _or_dummy(adj_args[15], s3),
         _or_dummy(adj_args[16], s3), _or_dummy(adj_args[17], s3),
         _or_dummy(adj_args[18], s3), _or_dummy(adj_args[19], s3),
         _or_dummy(adj_args[20], s3), _or_dummy(adj_args[21], s3),
         _or_dummy(adj_args[22], s3),
         np.int32(JOFF), np.int32(JMG)),
    )
    g2, b2 = _grid2d(im_i, jm_i, 1)
    _fn("ad_dht_ddamp.cu", "dht_div_adj_pd")(
        g2, b2,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.float32(dyv),
         dsg2, pdsg1, dxv, fcp, pd, u, v, pcx, pcy, pcne, pcnw, g_omgalf,
         _or_dummy(adj_args[9], (jm_i, im_i)), np.int32(JOFF), np.int32(JMG)),
    )
    g1, b1 = _grid1d(lm_i + jm_i, 64)
    _fn("ad_dht_ddamp.cu", "dht_div_adj_1d")(
        g1, b1,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.float32(dyv),
         dsg2, pdsg1, dxv, fcp, pd, u, v, pcx, pcy, pcne, pcnw, pfx, pfy, pfne, pfnw,
         g_div, g_tdiv, g_omgalf,
         _or_dummy(adj_args[4], (lm_i,)), _or_dummy(adj_args[5], (lm_i,)),
         _or_dummy(adj_args[6], (jm_i,)), _or_dummy(adj_args[7], (jm_i,)),
         _or_dummy(adj_args[8], (jm_i,)), np.int32(JOFF), np.int32(JMG)),
    )


# =============================================================================
# 19. dht_cum
# =============================================================================
def _adj_dht_cum(grid, block, orig_args, adj_args):
    IM, JM, LM, tdiv = orig_args
    if adj_args[3] is None:
        return
    im_i, jm_i, lm_i = int(IM), int(JM), int(LM)
    gc, bc = _grid1d(im_i * jm_i, 128)
    _fn("ad_dht_ddamp.cu", "dht_cum_adj")(
        gc, bc, (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), adj_args[3])
    )


# =============================================================================
# 20. ddamp_apd_dive
# =============================================================================
def _adj_ddamp_apd_dive(grid, block, orig_args, adj_args):
    IM, JM, LM, pd, pdo, div, apd, dive = orig_args
    im_i, jm_i, lm_i = int(IM), int(JM), int(LM)
    s2 = (jm_i, im_i)
    g_apd  = _snap(adj_args[6], s2)
    g_dive = _snap(adj_args[7], s2)

    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_dht_ddamp.cu", "ddamp_apd_dive_adj_div")(
        g3, b3,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         g_dive, _or_dummy(adj_args[5], (lm_i, jm_i, im_i))),
    )
    g2, b2 = _grid2d(im_i, jm_i, 1)
    _fn("ad_dht_ddamp.cu", "ddamp_apd_dive_adj_2d")(
        g2, b2,
        (np.int32(im_i), np.int32(jm_i), g_apd,
         _or_dummy(adj_args[3], s2), _or_dummy(adj_args[4], s2),
         _or_dummy(adj_args[6], s2), _or_dummy(adj_args[7], s2)),
    )


# =============================================================================
# 21. ddamp_rdd
# =============================================================================
def _adj_ddamp_rdd(grid, block, orig_args, adj_args):
    IM, JM, LM, fcxm, pdtop, dvd, sg1, sg2, ddmpu, apd, dive, rddu, rddv = orig_args
    im_i, jm_i, lm_i = int(IM), int(JM), int(LM)
    s2 = (jm_i, im_i)
    g_rddu = _snap(adj_args[11], s2)
    g_rddv = _snap(adj_args[12], s2)

    g2, b2 = _grid2d(im_i, jm_i, 1)
    _fn("ad_dht_ddamp.cu", "ddamp_rdd_adj_2d")(
        g2, b2,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         np.float32(fcxm), np.float32(pdtop), np.float32(dvd),
         sg1, sg2, ddmpu, apd, dive, g_rddu, g_rddv,
         _or_dummy(adj_args[9], s2), _or_dummy(adj_args[10], s2),
         _or_dummy(adj_args[11], s2), _or_dummy(adj_args[12], s2)),
    )
    g1, b1 = _grid1d(max(jm_i, 1), 64)
    _fn("ad_dht_ddamp.cu", "ddamp_rdd_adj_1d")(
        g1, b1,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         np.float32(fcxm), np.float32(pdtop), np.float32(dvd),
         sg1, sg2, ddmpu, apd, dive, g_rddu, g_rddv,
         _or_dummy(adj_args[6], (lm_i + 1,)), _or_dummy(adj_args[7], (lm_i + 1,)),
         _or_dummy(adj_args[8], (jm_i,))),
    )


# =============================================================================
# 22. ddamp_uv
# =============================================================================
def _adj_ddamp_uv(grid, block, orig_args, adj_args):
    (IM, JM, LM, freerun, pdtop, dvd,
     sg1, sg2, dsg2, pdsg1, ddmpu, apd, div, rddu, rddv, u, v) = orig_args
    im_i, jm_i, lm_i = int(IM), int(JM), int(LM)
    s3 = (lm_i, jm_i, im_i)
    s2 = (jm_i, im_i)
    g_u = _snap(adj_args[15], s3)
    g_v = _snap(adj_args[16], s3)

    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_dht_ddamp.cu", "ddamp_uv_adj_div")(
        g3, b3,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.int32(freerun),
         np.float32(pdtop), np.float32(dvd),
         sg1, sg2, dsg2, pdsg1, ddmpu, apd, g_u, g_v,
         _or_dummy(adj_args[12], s3)),
    )
    g2, b2 = _grid2d(im_i, jm_i, 1)
    _fn("ad_dht_ddamp.cu", "ddamp_uv_adj_2d")(
        g2, b2,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.int32(freerun),
         np.float32(pdtop), np.float32(dvd),
         sg1, sg2, dsg2, pdsg1, ddmpu, apd, div, g_u, g_v,
         _or_dummy(adj_args[11], s2), _or_dummy(adj_args[13], s2), _or_dummy(adj_args[14], s2)),
    )
    g1, b1 = _grid1d(lm_i + jm_i, 64)
    _fn("ad_dht_ddamp.cu", "ddamp_uv_adj_1d")(
        g1, b1,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.int32(freerun),
         np.float32(pdtop), np.float32(dvd),
         sg1, sg2, dsg2, pdsg1, ddmpu, apd, div, g_u, g_v,
         _or_dummy(adj_args[6], (lm_i + 1,)), _or_dummy(adj_args[7], (lm_i + 1,)),
         _or_dummy(adj_args[8], (lm_i,)), _or_dummy(adj_args[9], (lm_i,)),
         _or_dummy(adj_args[10], (jm_i,))),
    )


# =============================================================================
# 23. pdtsdt_col
# =============================================================================
def _adj_pdtsdt_col(grid, block, orig_args, adj_args):
    IM, JM, LM, dt, sg2, pd, pdo, psdt, psgdt, div, tdiv = orig_args
    im_i, jm_i, lm_i = int(IM), int(JM), int(LM)
    s2 = (jm_i, im_i)
    s3 = (lm_i, jm_i, im_i)

    g_pd    = _snap(adj_args[5], s2)
    g_pdo   = _snap(adj_args[6], s2)
    g_psdt  = _snap(adj_args[7], s2)
    g_psgdt = _snap(adj_args[8], psgdt.shape)
    g_div   = _snap(adj_args[9], s3)

    gc, bc = _grid1d(im_i * jm_i, 128)
    _fn("ad_col_drv.cu", "pdtsdt_col_adj_col")(
        gc, bc,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), np.float32(dt), sg2,
         g_pd, g_pdo, g_psdt, g_psgdt, g_div,
         _or_dummy(adj_args[5], s2), _or_dummy(adj_args[6], s2),
         _or_dummy(adj_args[7], s2), _or_dummy(adj_args[8], psgdt.shape),
         _or_dummy(adj_args[9], s3), _or_dummy(adj_args[10], s3)),
    )
    g1, b1 = _grid1d(max(lm_i - 1, 1), 64)
    _fn("ad_col_drv.cu", "pdtsdt_col_adj_sg2")(
        g1, b1,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         tdiv, g_psgdt, _or_dummy(adj_args[4], (lm_i + 1,))),
    )


# =============================================================================
# 24. dyn_updates
# =============================================================================
def _adj_dyn_updates(grid, block, orig_args, adj_args):
    lm, im, jm, ntr, kss, kse, s, tcs = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    g_s = _snap(adj_args[6], s.shape)
    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_col_drv.cu", "dyn_updates_adj")(
        g3, b3,
        (np.int32(lm_i), np.int32(im_i), np.int32(jm_i),
         np.int32(ntr), np.int32(kss), np.int32(kse),
         g_s, _or_dummy(adj_args[7], tcs.shape)),
    )


# =============================================================================
# 25. dyn_vtoa
# =============================================================================
def _adj_dyn_vtoa(grid, block, orig_args, adj_args):
    (lm, im, jm, dt, ef4t, pt, sg2, psdt, dwdt, rtop,
     omgalf, pint, tdiv, tct) = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    s3 = (lm_i, jm_i, im_i)

    g_omg  = _snap(adj_args[10], s3)
    g_pint = _snap(adj_args[11], (lm_i + 1, jm_i, im_i))
    g_tct  = _snap(adj_args[13], s3)
    buf_gsg = cp.empty(s3, dtype=cp.float64)

    gc, bc = _grid1d(im_i * jm_i, 128)
    _fn("ad_col_drv.cu", "dyn_vtoa_adj_col")(
        gc, bc,
        (np.int32(lm_i), np.int32(im_i), np.int32(jm_i),
         np.float32(dt), np.float32(ef4t),
         sg2, psdt, dwdt, rtop, tdiv,
         g_omg, g_pint, g_tct,
         _or_dummy(adj_args[7], (jm_i, im_i)),
         _or_dummy(adj_args[8], s3),
         _or_dummy(adj_args[9], s3),
         _or_dummy(adj_args[11], (lm_i + 1, jm_i, im_i)),
         _or_dummy(adj_args[12], s3),
         buf_gsg),
    )
    g1, b1 = _grid1d(lm_i + 1, 64)
    _fn("ad_col_drv.cu", "dyn_vtoa_adj_sg2")(
        g1, b1,
        (np.int32(lm_i), np.int32(im_i), np.int32(jm_i),
         buf_gsg, _or_dummy(adj_args[6], (lm_i + 1,))),
    )


# =============================================================================
# 26. dyn_updatet
# =============================================================================
def _adj_dyn_updatet(grid, block, orig_args, adj_args):
    lm, im, jm, t, tct = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    s3 = (lm_i, jm_i, im_i)
    g_t = _snap(adj_args[3], s3)
    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_col_drv.cu", "dyn_updatet_adj")(
        g3, b3,
        (np.int32(lm_i), np.int32(im_i), np.int32(jm_i),
         g_t, _or_dummy(adj_args[4], s3)),
    )


# =============================================================================
# 27. drv_update_water
# =============================================================================
def _adj_drv_update_water(grid, block, orig_args, adj_args):
    (im, jm, lm, mode, cld_init, spec_adv,
     cwm, f_ice, f_rain, f_rimef, t, qc, qr, qs, qi, qg,
     nbnd, joff, jmg) = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    s3 = (lm_i, jm_i, im_i)

    g_cwm  = _snap(adj_args[6],  s3)
    g_fi   = _snap(adj_args[7],  s3)
    g_fr   = _snap(adj_args[8],  s3)
    g_frim = _snap(adj_args[9],  s3)
    g_qc   = _snap(adj_args[11], s3)
    g_qr   = _snap(adj_args[12], s3)
    g_qs   = _snap(adj_args[13], s3)
    g_qi   = _snap(adj_args[14], s3)
    g_qg   = _snap(adj_args[15], s3)

    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_col_drv.cu", "drv_update_water_adj")(
        g3, b3,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         np.int32(mode), np.int32(cld_init), np.int32(spec_adv),
         cwm, f_ice, f_rain, f_rimef, t, qc, qr, qs, qi, qg,
         g_cwm, g_fi, g_fr, g_frim, g_qc, g_qr, g_qs, g_qi, g_qg,
         _or_dummy(adj_args[6],  s3), _or_dummy(adj_args[7],  s3),
         _or_dummy(adj_args[8],  s3), _or_dummy(adj_args[9],  s3),
         _or_dummy(adj_args[11], s3), _or_dummy(adj_args[12], s3),
         _or_dummy(adj_args[13], s3), _or_dummy(adj_args[14], s3),
         _or_dummy(adj_args[15], s3),
         np.int32(nbnd), np.int32(joff), np.int32(jmg)),
    )


# =============================================================================
# 28. rdtemp_apply
# =============================================================================
def _adj_rdtemp_apply(grid, block, orig_args, adj_args):
    (ntsd, dt, julday, julyr, ihrst, leap_seen,
     glat, glon, czen, czmean, t, rswtt, rlwtt,
     im, jm, lm, lim, JOFF) = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    s2 = (jm_i, im_i)
    s3 = (lm_i, jm_i, im_i)

    g_czen = _snap(adj_args[8], s2)
    g_t    = _snap(adj_args[10], s3)

    gc, bc = _grid1d(im_i * jm_i, 128)
    _fn("ad_col_drv.cu", "rdtemp_apply_adj")(
        gc, bc,
        (np.int32(ntsd), np.float32(dt),
         np.int32(julday), np.int32(julyr), np.int32(ihrst), np.int32(leap_seen),
         glat, glon, czmean, rswtt, g_czen, g_t,
         _or_dummy(adj_args[6], s2), _or_dummy(adj_args[7], s2),
         _or_dummy(adj_args[8], s2), _or_dummy(adj_args[9], s2),
         _or_dummy(adj_args[11], s3), _or_dummy(adj_args[12], s3),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i), lim, np.int32(JOFF)),
    )


# =============================================================================
# 29. h_to_v_tend_3d
# =============================================================================
def _adj_h_to_v_tend_3d(grid, block, orig_args, adj_args):
    im, jm, lm, delta_t, tend, array_v = orig_args
    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    s3 = (lm_i, jm_i, im_i)
    g_av = _snap(adj_args[5], s3)
    g3, b3 = _grid2d(im_i, jm_i, lm_i)
    _fn("ad_col_drv.cu", "h_to_v_tend_3d_adj")(
        g3, b3,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
         np.float32(delta_t), g_av, _or_dummy(adj_args[4], s3)),
    )


# =============================================================================
# 30. drv_tqadjust
# =============================================================================
def _adj_drv_tqadjust(grid, block, orig_args, adj_args):
    (T, Q, QC, CW, F_ICE, F_RAIN, PD, DSG2, PDSG1, PSGML1, SGML2,
     SPEC_ADV, RHgrd, IM, JM, LM) = orig_args
    im_i, jm_i, lm_i = int(IM), int(JM), int(LM)
    s3 = (lm_i, jm_i, im_i)
    s2 = (jm_i, im_i)

    g_T  = _snap(adj_args[0], s3)
    g_Q  = _snap(adj_args[1], s3)
    g_QC = _snap(adj_args[2], s3)
    g_CW = _snap(adj_args[3], s3)
    g_FI = _snap(adj_args[4], s3)
    g_FR = _snap(adj_args[5], s3)

    gc, bc = _grid1d(im_i * jm_i, 128)
    n_threads = gc[0] * bc[0]
    cap = 32768
    buf_1d = cp.empty((4, lm_i, jm_i, im_i), dtype=cp.float64)

    _TQ_FRAME_BYTES = 32768
    for tid_base, tid_count in tape_chunks(n_threads, cap * TAPE_NODE_BYTES + _TQ_FRAME_BYTES):
      nodes, adjs, overflow = get_tape_buffers(tid_count, cap_per_thread=cap)
      tq_frame = cp.empty(tid_count * _TQ_FRAME_BYTES, dtype=cp.uint8)
      _fn("ad_col_drv.cu", "drv_tqadjust_adj_col")(
        gc, bc,
        (T, Q, QC, CW, F_ICE, F_RAIN, PD, DSG2, PDSG1, PSGML1, SGML2,
         g_T, g_Q, g_QC, g_CW, g_FI, g_FR,
         _or_dummy(adj_args[0], s3), _or_dummy(adj_args[1], s3),
         _or_dummy(adj_args[2], s3), _or_dummy(adj_args[3], s3),
         _or_dummy(adj_args[4], s3), _or_dummy(adj_args[5], s3),
         _or_dummy(adj_args[6], s2),
         buf_1d, nodes, adjs, overflow, np.int32(cap),
         np.int32(SPEC_ADV), np.float32(RHgrd),
         np.int32(im_i), np.int32(jm_i), np.int32(lm_i), tq_frame, np.int32(tid_base), np.int32(tid_count)),
      )
      if int(overflow[0]) != 0:
          raise RuntimeError(f"drv_tqadjust_adj_col Wengert tape overflow (cap={cap})")

    g1, b1 = _grid1d(lm_i, 64)
    _fn("ad_col_drv.cu", "drv_tqadjust_adj_1d")(
        g1, b1,
        (np.int32(im_i), np.int32(jm_i), np.int32(lm_i), buf_1d,
         _or_dummy(adj_args[7],  (lm_i,)),
         _or_dummy(adj_args[8],  (lm_i,)),
         _or_dummy(adj_args[9],  (lm_i,)),
         _or_dummy(adj_args[10], (lm_i,))),
    )


# =============================================================================
# 31. timing_stamp (pure telemetry no-grad no-op)
# =============================================================================
def _adj_timing_stamp(grid, block, orig_args, adj_args):
    return


ADJOINT_REGISTRY: dict[str, Callable] = {
    "dyn_hdiff_coef":             _adj_dyn_hdiff_coef,
    "dyn_hdiff_apply_diff":       _adj_dyn_hdiff_apply_diff,
    "dyn_hdiff_apply_update":     _adj_dyn_hdiff_apply_update,
    "bnd_read_bc_scatter":        _adj_bnd_read_bc_scatter,
    "bocoh_strip_2d":             _adj_bocoh_strip_2d,
    "bocoh_strip_3d":             _adj_bocoh_strip_3d,
    "bnd_bocoh_blend_strip":      _adj_bnd_bocoh_blend_strip,
    "bnd_bocoh_blend_corners":    _adj_bnd_bocoh_blend_corners,
    "bnd_bocoh_blend_pint_edges": _adj_bnd_bocoh_blend_pint_edges,
    "dyn_pgforce_geopot":         _adj_dyn_pgforce_geopot,
    "dyn_pgforce_pgf":            _adj_dyn_pgforce_pgf,
    "dyn_pgforce_divcor":         _adj_dyn_pgforce_divcor,
    "dyn_pgforce_uvupdate":       _adj_dyn_pgforce_uvupdate,
    "dyn_updateuv":               _adj_dyn_updateuv,
    "bocov_sn_3d":                _adj_bocov_sn_3d,
    "bocov_we_3d":                _adj_bocov_we_3d,
    "bocov_blend_side":           _adj_bocov_blend_side,
    "dht_flux":                   _adj_dht_flux,
    "dht_div":                    _adj_dht_div,
    "dht_cum":                    _adj_dht_cum,
    "ddamp_apd_dive":             _adj_ddamp_apd_dive,
    "ddamp_rdd":                  _adj_ddamp_rdd,
    "ddamp_uv":                   _adj_ddamp_uv,
    "pdtsdt_col":                 _adj_pdtsdt_col,
    "dyn_updates":                _adj_dyn_updates,
    "dyn_vtoa":                   _adj_dyn_vtoa,
    "dyn_updatet":                _adj_dyn_updatet,
    "drv_update_water":           _adj_drv_update_water,
    "rdtemp_apply":               _adj_rdtemp_apply,
    "h_to_v_tend_3d":             _adj_h_to_v_tend_3d,
    "drv_tqadjust":               _adj_drv_tqadjust,
    "timing_stamp":               _adj_timing_stamp,
}
