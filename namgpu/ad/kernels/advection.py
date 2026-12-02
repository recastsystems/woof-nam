"""Adjoints of the advection kernels (namgpu.ad).

Hand-written reverse-mode kernels for the forward kernels in namgpu/kernels/: dyn_adv1_bndry_t.cu, dyn_adv1_bndry_uv.cu, dyn_adv1_coriolis.cu, dyn_adv1_horiz_t.cu, dyn_adv1_horiz_uv.cu, dyn_adv1_vert_t.cu, dyn_adv1_vert_uv.cu, dyn_adv2_bndry.cu, dyn_adv2_horiz.cu, dyn_adv2_q2_mid.cu, dyn_adv2_vert.cu, dyn_cdwdt_boundary_smooth.cu, dyn_cdwdt_diffusion.cu, dyn_cdwdt_extmode.cu, dyn_cdwdt_filter.cu, dyn_cdwdt_horiz_adv.cu, dyn_cdwdt_local_deriv.cu, dyn_cdwdt_vert_adv.cu, dyn_cdzdt_advect_z.cu, dyn_cdzdt_extmode.cu, dyn_cdzdt_nonhydro.cu, dyn_mono_fix.cu, dyn_mono_global_sum.cu, dyn_mono_q2_back.cu, dyn_vsound.cu.
Forward lineage: NOAA/NCEP NAM (NMMB dynamics), a US Government work. These derivatives carry the same notices (see NOTICE).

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
    return _compile.module('advection', filename, extra_opts)


def _fn(filename: str, name: str):
    return _get_mod(filename).get_function(name)


def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _grid2d(IM: int, JM: int, LM: int = 1):
    return ((_cdiv(IM, 32), _cdiv(JM, 8), int(LM)), (32, 8, 1))


def _grid1d(n: int, b: int = 128):
    return ((_cdiv(n, b), 1, 1), (b, 1, 1))


def _reduce_3d_to_l(IM: int, JM: int, LM: int, buf: cp.ndarray, out: cp.ndarray):
    g, b = _grid1d(LM, 64)
    _fn("adj_adv1.cu", "a2_reduce_3d_to_l")(g, b, (np.int32(IM), np.int32(JM), np.int32(LM), buf, out))


def _reduce_3d_to_j(IM: int, JM: int, LM: int, buf: cp.ndarray, out: cp.ndarray):
    g, b = _grid1d(JM, 64)
    _fn("adj_adv1.cu", "a2_reduce_3d_to_j")(g, b, (np.int32(IM), np.int32(JM), np.int32(LM), buf, out))


def _reduce_3d_to_ij(IM: int, JM: int, LM: int, buf: cp.ndarray, out: cp.ndarray):
    g, b = _grid2d(IM, JM, 1)
    _fn("adj_adv1.cu", "a2_reduce_3d_to_ij")(g, b, (np.int32(IM), np.int32(JM), np.int32(LM), buf, out))


def _reduce_3d_to_scalar(IM: int, JM: int, LM: int, buf: cp.ndarray, out: cp.ndarray, out_idx: int):
    _fn("adj_adv1.cu", "a2_reduce_3d_to_scalar")(
        (1, 1, 1), (1, 1, 1), (np.int32(IM), np.int32(JM), np.int32(LM), buf, out, np.int32(out_idx))
    )


def _gather_3x3_3d(IM: int, JM: int, LM: int, buf: cp.ndarray, out: cp.ndarray):
    g, b = _grid2d(IM, JM, LM)
    _fn("adj_adv1.cu", "a2_gather_3x3_3d")(g, b, (np.int32(IM), np.int32(JM), np.int32(LM), buf, out))


def _gather_2slot_3d(IM: int, JM: int, LM: int, di0: int, dj0: int, di1: int, dj1: int, buf: cp.ndarray, out: cp.ndarray):
    g, b = _grid2d(IM, JM, LM)
    _fn("adj_adv1.cu", "a2_gather_2slot_3d")(
        g, b,
        (np.int32(IM), np.int32(JM), np.int32(LM),
         np.int32(di0), np.int32(dj0), np.int32(di1), np.int32(dj1), buf, out),
    )


def _gather_2x2m_uniform_3d(IM: int, JM: int, LM: int, buf: cp.ndarray, out: cp.ndarray):
    g, b = _grid2d(IM, JM, LM)
    _fn("adj_adv1.cu", "a2_gather_2x2m_uniform_3d")(g, b, (np.int32(IM), np.int32(JM), np.int32(LM), buf, out))


def _gather_2x2p_uniform_3d(IM: int, JM: int, LM_buf: int, buf: cp.ndarray, out: cp.ndarray):
    g, b = _grid2d(IM, JM, LM_buf)
    _fn("adj_adv1.cu", "a2_gather_2x2p_uniform_3d")(g, b, (np.int32(IM), np.int32(JM), np.int32(LM_buf), buf, out))


def _gather_2x2p_uniform_2d(IM: int, JM: int, buf: cp.ndarray, out: cp.ndarray):
    g, b = _grid2d(IM, JM, 1)
    _fn("adj_adv1.cu", "a2_gather_2x2p_uniform_2d")(g, b, (np.int32(IM), np.int32(JM), buf, out))


def _gather_5pt_2d(IM: int, JM: int, wa: float, wb: float, buf: cp.ndarray, out: cp.ndarray):
    g, b = _grid2d(IM, JM, 1)
    _fn("adj_adv1.cu", "a2_gather_5pt_2d")(g, b, (np.int32(IM), np.int32(JM), np.float64(wa), np.float64(wb), buf, out))


def _gather_5pt_3d(IM: int, JM: int, LM_buf: int, wa: float, wb: float, buf: cp.ndarray, out: cp.ndarray):
    g, b = _grid2d(IM, JM, LM_buf)
    _fn("adj_adv1.cu", "a2_gather_5pt_3d")(
        g, b, (np.int32(IM), np.int32(JM), np.int32(LM_buf), np.float64(wa), np.float64(wb), buf, out)
    )


def _nthreads(grid, block) -> int:
    return int(grid[0]) * int(grid[1]) * int(grid[2]) * int(block[0]) * int(block[1]) * int(block[2])


# ===========================================================================
# GROUP A: ADV1 (9 kernels)
# ===========================================================================

def adj_adv1_vert_t(grid, block, orig_args, adj_args):
    IM, JM, LM, dt = int(orig_args[0]), int(orig_args[1]), int(orig_args[2]), np.float32(orig_args[3])
    t, psgdt, pd, pdo, dsg2, pdsg1 = orig_args[4:10]
    d_t, d_psgdt, d_pd, d_pdo, d_dsg2, d_pdsg1, d_rcmt, d_crt, d_tct = adj_args[4:13]

    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    cap = 8192

    for tid_base, tid_count in tape_chunks(_nthreads(grid, block), cap * TAPE_NODE_BYTES):
      nodes, adjs, ovf = get_tape_buffers(tid_count, cap_per_thread=cap)
      _fn("adj_adv1.cu", "adv1_vert_t_adj")(
          grid, block,
          (np.int32(IM), np.int32(JM), np.int32(LM), dt,
           t, psgdt, pd, pdo, dsg2, pdsg1,
           d_t, d_psgdt, d_pd, d_pdo, buf_dsg2, buf_pdsg1,
           d_rcmt, d_crt, d_tct,
           nodes, adjs, np.int32(cap), ovf, np.int32(tid_base), np.int32(tid_count)),
      )
      if int(ovf[0]) != 0:
          raise RuntimeError("adv1_vert_t_adj Wengert tape overflow")
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)


def adj_adv1_pdop_h(grid, block, orig_args, adj_args):
    IM, JM = int(orig_args[0]), int(orig_args[1])
    d_pd, d_pdo, d_pdop = adj_args[2], adj_args[3], adj_args[4]
    _fn("adj_adv1.cu", "adv1_pdop_h_adj")(grid, block, (np.int32(IM), np.int32(JM), d_pd, d_pdo, d_pdop))


def adj_adv1_t_ab_col(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    d_t, d_tp, d_t1 = adj_args[3], adj_args[4], adj_args[5]
    _fn("adj_adv1.cu", "adv1_t_ab_col_adj")(
        grid, block, (np.int32(IM), np.int32(JM), np.int32(LM), d_t, d_tp, d_t1)
    )


def adj_adv1_t_horiz_std(grid, block, orig_args, adj_args):
    IM, JM, LM, lnsad = int(orig_args[0]), int(orig_args[1]), int(orig_args[2]), int(orig_args[3])
    t1, pfx, pfy, pfne, pfnw, fah, dsg2, pdsg1, pdop = orig_args[4:13]
    JOFF, JMG = int(orig_args[15]), int(orig_args[16])
    d_t1, d_pfx, d_pfy, d_pfne, d_pfnw, d_fah, d_dsg2, d_pdsg1, d_pdop, d_omgalf, d_tct = adj_args[4:15]
    d_tct_snap = d_tct.copy()

    buf_t1 = cp.zeros((9, LM, JM, IM), dtype=cp.float64)
    buf_pfx = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfy = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfne = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfnw = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_fah = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdop = cp.zeros((LM, JM, IM), dtype=cp.float64)

    _fn("adj_adv1.cu", "adv1_t_horiz_std_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM), np.int32(lnsad),
         t1, pfx, pfy, pfne, pfnw, fah, dsg2, pdsg1, pdop,
         d_tct_snap,
         buf_t1, buf_pfx, buf_pfy, buf_pfne, buf_pfnw,
         buf_fah, buf_dsg2, buf_pdsg1, buf_pdop, d_omgalf,
         np.int32(JOFF), np.int32(JMG)),
    )
    _gather_3x3_3d(IM, JM, LM, buf_t1, d_t1)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 1, 0, buf_pfx, d_pfx)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 0, 1, buf_pfy, d_pfy)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 1, 1, buf_pfne, d_pfne)
    _gather_2slot_3d(IM, JM, LM, 0, 1, 1, 0, buf_pfnw, d_pfnw)
    _reduce_3d_to_j(IM, JM, LM, buf_fah, d_fah)
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)
    _reduce_3d_to_ij(IM, JM, LM, buf_pdop, d_pdop)


def adj_dyn_adv1_bndry_t(grid, block, orig_args, adj_args):
    IM, JM, LM, lnsad = int(orig_args[0]), int(orig_args[1]), int(orig_args[2]), int(orig_args[3])
    dt, rdyh = np.float32(orig_args[4]), np.float32(orig_args[5])
    rdxh, u, v, t = orig_args[6:10]
    JOFF, JMG = int(orig_args[12]), int(orig_args[13])
    d_rdxh, d_u, d_v, d_t, d_omgalf, d_tct = adj_args[6:12]
    d_tct_snap = d_tct.copy()

    buf_rdxh = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_u = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_v = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_t = cp.zeros((9, LM, JM, IM), dtype=cp.float64)

    _fn("adj_adv1.cu", "dyn_adv1_bndry_t_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM), np.int32(lnsad), dt, rdyh,
         rdxh, u, v, t, d_tct_snap,
         buf_rdxh, buf_u, buf_v, buf_t, d_omgalf,
         np.int32(JOFF), np.int32(JMG)),
    )
    _reduce_3d_to_j(IM, JM, LM, buf_rdxh, d_rdxh)
    _gather_2x2m_uniform_3d(IM, JM, LM, buf_u, d_u)
    _gather_2x2m_uniform_3d(IM, JM, LM, buf_v, d_v)
    _gather_3x3_3d(IM, JM, LM, buf_t, d_t)


def adj_dyn_adv1_vert_uv(grid, block, orig_args, adj_args):
    IM, JM, LM, dt = int(orig_args[0]), int(orig_args[1]), int(orig_args[2]), np.float32(orig_args[3])
    dsg2, pdsg1, pd, pdo, psgdt, u, v = orig_args[4:11]
    d_dsg2, d_pdsg1, d_pd, d_pdo, d_psgdt, d_u, d_v = adj_args[4:11]
    d_tcu, d_tcv, d_rcmw, d_crw, d_rstu, d_rstv, d_pdop_out = adj_args[11:18]

    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pd = cp.zeros((JM, IM), dtype=cp.float64)
    buf_pdo = cp.zeros((JM, IM), dtype=cp.float64)
    buf_psgdt = cp.zeros((LM, JM, IM), dtype=cp.float64)

    cap = 16384

    for tid_base, tid_count in tape_chunks(_nthreads(grid, block), cap * TAPE_NODE_BYTES):
      nodes, adjs, ovf = get_tape_buffers(tid_count, cap_per_thread=cap)
      _fn("adj_adv1.cu", "dyn_adv1_vert_uv_adj")(
          grid, block,
          (np.int32(IM), np.int32(JM), np.int32(LM), dt,
           dsg2, pdsg1, pd, pdo, psgdt, u, v,
           buf_dsg2, buf_pdsg1, buf_pd, buf_pdo, buf_psgdt,
           d_u, d_v, d_tcu, d_tcv, d_rcmw, d_crw, d_rstu, d_rstv, d_pdop_out,
           nodes, adjs, np.int32(cap), ovf, np.int32(tid_base), np.int32(tid_count)),
      )
      if int(ovf[0]) != 0:
          raise RuntimeError("dyn_adv1_vert_uv_adj Wengert tape overflow")
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)
    _gather_2x2p_uniform_2d(IM, JM, buf_pd, d_pd)
    _gather_2x2p_uniform_2d(IM, JM, buf_pdo, d_pdo)
    _gather_2x2p_uniform_3d(IM, JM, LM - 1, buf_psgdt, d_psgdt)


def adj_adv1_coriolis(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    dt, cfc, bfc = np.float32(orig_args[3]), np.float32(orig_args[4]), np.float32(orig_args[5])
    u, v, up, vp, curv, f = orig_args[6:12]
    d_u, d_v, d_up, d_vp, d_curv, d_f, d_u1d, d_v1d, d_tcu, d_tcv = adj_args[6:16]
    d_pfx, d_pfy, d_pfne, d_pfnw = adj_args[16:20]
    d_pfxx1, d_pfyx1, d_pfnex1, d_pfnwx1, d_pfxy1, d_pfyy1, d_pfney1, d_pfnwy1 = adj_args[20:28]

    buf_curv = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_f = cp.zeros((LM, JM, IM), dtype=cp.float64)

    _fn("adj_adv1.cu", "adv1_coriolis_adj_0a")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM), dt, cfc, bfc,
         u, v, up, vp, curv, f,
         d_u, d_v, d_up, d_vp, buf_curv, buf_f, d_u1d, d_v1d, d_tcu, d_tcv),
    )
    _reduce_3d_to_j(IM, JM, LM, buf_curv, d_curv)
    _reduce_3d_to_ij(IM, JM, LM, buf_f, d_f)

    # Snapshot pf*1 adjoints before zeroing for aliasing safety
    s_pfxx1, s_pfyx1, s_pfnex1, s_pfnwx1 = d_pfxx1.copy(), d_pfyx1.copy(), d_pfnex1.copy(), d_pfnwx1.copy()
    s_pfxy1, s_pfyy1, s_pfney1, s_pfnwy1 = d_pfxy1.copy(), d_pfyy1.copy(), d_pfney1.copy(), d_pfnwy1.copy()

    _fn("adj_adv1.cu", "adv1_coriolis_adj_b_zero")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM),
         d_pfxx1, d_pfyx1, d_pfnex1, d_pfnwx1,
         d_pfxy1, d_pfyy1, d_pfney1, d_pfnwy1),
    )
    _fn("adj_adv1.cu", "adv1_coriolis_adj_b_gather")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM),
         s_pfxx1, s_pfyx1, s_pfnex1, s_pfnwx1,
         s_pfxy1, s_pfyy1, s_pfney1, s_pfnwy1,
         d_pfx, d_pfy, d_pfne, d_pfnw),
    )


def adj_adv1_uv_horiz(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    ib, ie, jb, je = int(orig_args[3]), int(orig_args[4]), int(orig_args[5]), int(orig_args[6])
    dyv, rdyv = np.float32(orig_args[7]), np.float32(orig_args[8])
    (dxv, rdxv, fad, dsg2, pdsg1, pdop, u1d, v1d,
     pfxx1, pfyx1, pfnex1, pfnwx1, pfxy1, pfyy1, pfney1, pfnwy1) = orig_args[9:25]
    (d_dxv, d_rdxv, d_fad, d_dsg2, d_pdsg1, d_pdop, d_u1d, d_v1d,
     d_pfxx1, d_pfyx1, d_pfnex1, d_pfnwx1, d_pfxy1, d_pfyy1, d_pfney1, d_pfnwy1,
     d_tcu, d_tcv) = adj_args[9:27]
    d_tcu_snap, d_tcv_snap = d_tcu.copy(), d_tcv.copy()

    buf_dxv = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_rdxv = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_fad = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdop = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_u1d = cp.zeros((9, LM, JM, IM), dtype=cp.float64)
    buf_v1d = cp.zeros((9, LM, JM, IM), dtype=cp.float64)
    buf_pfxx1 = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfyx1 = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfnex1 = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfnwx1 = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfxy1 = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfyy1 = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfney1 = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfnwy1 = cp.zeros((2, LM, JM, IM), dtype=cp.float64)

    _fn("adj_adv1.cu", "adv1_uv_horiz_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM),
         np.int32(ib), np.int32(ie), np.int32(jb), np.int32(je),
         dyv, rdyv,
         dxv, rdxv, fad, dsg2, pdsg1, pdop, u1d, v1d,
         pfxx1, pfyx1, pfnex1, pfnwx1, pfxy1, pfyy1, pfney1, pfnwy1,
         d_tcu_snap, d_tcv_snap,
         buf_dxv, buf_rdxv, buf_fad, buf_dsg2, buf_pdsg1, buf_pdop,
         buf_u1d, buf_v1d,
         buf_pfxx1, buf_pfyx1, buf_pfnex1, buf_pfnwx1,
         buf_pfxy1, buf_pfyy1, buf_pfney1, buf_pfnwy1),
    )
    _reduce_3d_to_j(IM, JM, LM, buf_dxv, d_dxv)
    _reduce_3d_to_j(IM, JM, LM, buf_rdxv, d_rdxv)
    _reduce_3d_to_j(IM, JM, LM, buf_fad, d_fad)
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)
    _reduce_3d_to_ij(IM, JM, LM, buf_pdop, d_pdop)
    _gather_3x3_3d(IM, JM, LM, buf_u1d, d_u1d)
    _gather_3x3_3d(IM, JM, LM, buf_v1d, d_v1d)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 1, 0, buf_pfxx1, d_pfxx1)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 0, 1, buf_pfyx1, d_pfyx1)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 1, 1, buf_pfnex1, d_pfnex1)
    _gather_2slot_3d(IM, JM, LM, 0, 1, 1, 0, buf_pfnwx1, d_pfnwx1)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 1, 0, buf_pfxy1, d_pfxy1)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 0, 1, buf_pfyy1, d_pfyy1)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 1, 1, buf_pfney1, d_pfney1)
    _gather_2slot_3d(IM, JM, LM, 0, 1, 1, 0, buf_pfnwy1, d_pfnwy1)


def adj_dyn_adv1_bndry_uv(grid, block, orig_args, adj_args):
    IM, JM, LM, lnsad = int(orig_args[0]), int(orig_args[1]), int(orig_args[2]), int(orig_args[3])
    dt, rdyv = np.float32(orig_args[4]), np.float32(orig_args[5])
    rdxv, u, v = orig_args[6:9]
    JOFF, JMG = int(orig_args[11]), int(orig_args[12])
    d_rdxv, d_u, d_v, d_tcu, d_tcv = adj_args[6:11]
    d_tcu_snap, d_tcv_snap = d_tcu.copy(), d_tcv.copy()

    buf_rdxv = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_u = cp.zeros((9, LM, JM, IM), dtype=cp.float64)
    buf_v = cp.zeros((9, LM, JM, IM), dtype=cp.float64)

    _fn("adj_adv1.cu", "dyn_adv1_bndry_uv_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM), np.int32(lnsad), dt, rdyv,
         rdxv, u, v, d_tcu_snap, d_tcv_snap,
         buf_rdxv, buf_u, buf_v, np.int32(JOFF), np.int32(JMG)),
    )
    _reduce_3d_to_j(IM, JM, LM, buf_rdxv, d_rdxv)
    _gather_3x3_3d(IM, JM, LM, buf_u, d_u)
    _gather_3x3_3d(IM, JM, LM, buf_v, d_v)


# ===========================================================================
# GROUP B: ADV2 + MONO (11 kernels)
# ===========================================================================

def adj_adv2_q2_mid_col(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    kss, kse, indx_q2 = int(orig_args[3]), int(orig_args[4]), int(orig_args[5])
    epsq2, s = orig_args[6], orig_args[7]
    d_epsq2, d_s, d_s1, d_pd, d_pdo, d_pdop = adj_args[6:12]

    buf_epsq2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    _fn("adj_adv2_mono.cu", "adv2_q2_mid_col_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM),
         np.int32(kss), np.int32(kse), np.int32(indx_q2),
         epsq2, s, buf_epsq2, d_s, d_s1, d_pd, d_pdo, d_pdop),
    )
    if kss <= indx_q2 <= kse:
        _reduce_3d_to_l(IM, JM, LM, buf_epsq2, d_epsq2)


def adj_adv2_vert(grid, block, orig_args, adj_args):
    IM, JM, LM, NTR = int(orig_args[0]), int(orig_args[1]), int(orig_args[2]), int(orig_args[3])
    kss0, kse0 = int(orig_args[4]), int(orig_args[5])
    dt, idtadt = np.float32(orig_args[6]), int(orig_args[7])
    pd, pdo, psgdt, dsg2, pdsg1, s1 = orig_args[8:14]
    d_pd, d_pdo, d_psgdt, d_dsg2, d_pdsg1, d_s1, d_rcms, d_crs, d_tcs = adj_args[8:17]

    buf_pd = cp.zeros((JM, IM), dtype=cp.float64)
    buf_pdo = cp.zeros((JM, IM), dtype=cp.float64)
    buf_psgdt = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)

    nspec = max(1, kse0 - kss0 + 1)
    cap = 4096 + 3072 * nspec

    for tid_base, tid_count in tape_chunks(_nthreads(grid, block), cap * TAPE_NODE_BYTES):
      nodes, adjs, ovf = get_tape_buffers(tid_count, cap_per_thread=cap)
      _fn("adj_adv2_mono.cu", "adv2_vert_adj")(
          grid, block,
          (np.int32(IM), np.int32(JM), np.int32(LM), np.int32(NTR),
           np.int32(kss0), np.int32(kse0), dt, np.int32(idtadt),
           pd, pdo, psgdt, dsg2, pdsg1, s1,
           buf_pd, buf_pdo, buf_psgdt, buf_dsg2, buf_pdsg1,
           d_s1, d_rcms, d_crs, d_tcs,
           nodes, adjs, np.int32(cap), ovf, np.int32(tid_base), np.int32(tid_count)),
      )
      if int(ovf[0]) != 0:
          raise RuntimeError("adv2_vert_adj Wengert tape overflow")

    wb = 1.0
    wa = (1.0 - wb) * 0.25
    _gather_5pt_2d(IM, JM, wa, wb, buf_pd, d_pd)
    _gather_5pt_2d(IM, JM, wa, wb, buf_pdo, d_pdo)
    _gather_5pt_3d(IM, JM, LM - 1, wa, wb, buf_psgdt, d_psgdt)
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)


def adj_adv2_h_ss1(grid, block, orig_args, adj_args):
    IM, JM, LM, n0 = int(orig_args[0]), int(orig_args[1]), int(orig_args[2]), int(orig_args[3])
    d_s1, d_sp, d_ss1 = adj_args[4], adj_args[5], adj_args[6]
    _fn("adj_adv2_mono.cu", "adv2_h_ss1_adj")(
        grid, block, (np.int32(IM), np.int32(JM), np.int32(LM), np.int32(n0), d_s1, d_sp, d_ss1)
    )


def adj_adv2_h_flux_std(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    ibeg, iend, jbeg, jend = int(orig_args[3]), int(orig_args[4]), int(orig_args[5]), int(orig_args[6])
    idtadt, n0 = int(orig_args[7]), int(orig_args[8])
    ss1, pfx, pfy, pfne, pfnw, fah, dsg2, pdsg1, pdop = orig_args[9:18]
    d_ss1, d_pfx, d_pfy, d_pfne, d_pfnw, d_fah, d_dsg2, d_pdsg1, d_pdop, d_tcs = adj_args[9:19]
    d_tcs_snap = d_tcs.copy()

    buf_ss1 = cp.zeros((9, LM, JM, IM), dtype=cp.float64)
    buf_pfx = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfy = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfne = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfnw = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_fah = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdop = cp.zeros((LM, JM, IM), dtype=cp.float64)

    _fn("adj_adv2_mono.cu", "adv2_h_flux_std_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM),
         np.int32(ibeg), np.int32(iend), np.int32(jbeg), np.int32(jend),
         np.int32(idtadt), np.int32(n0),
         ss1, pfx, pfy, pfne, pfnw, fah, dsg2, pdsg1, pdop,
         d_tcs_snap,
         buf_ss1, buf_pfx, buf_pfy, buf_pfne, buf_pfnw,
         buf_fah, buf_dsg2, buf_pdsg1, buf_pdop),
    )
    _gather_3x3_3d(IM, JM, LM, buf_ss1, d_ss1)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 1, 0, buf_pfx, d_pfx)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 0, 1, buf_pfy, d_pfy)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 1, 1, buf_pfne, d_pfne)
    _gather_2slot_3d(IM, JM, LM, 0, 1, 1, 0, buf_pfnw, d_pfnw)
    _reduce_3d_to_j(IM, JM, LM, buf_fah, d_fah)
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)
    _reduce_3d_to_ij(IM, JM, LM, buf_pdop, d_pdop)


def adj_dyn_adv2_bndry_upstream(grid, block, orig_args, adj_args):
    im, jm, lm = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    kss, kse, lnsad = int(orig_args[3]), int(orig_args[4]), int(orig_args[5])
    dt, rdyh, idtadt = np.float32(orig_args[6]), np.float32(orig_args[7]), int(orig_args[8])
    rdxh, up, vp, s1 = orig_args[9:13]
    JOFF, JMG = int(orig_args[14]), int(orig_args[15])
    d_rdxh, d_up, d_vp, d_s1, d_tcs = adj_args[9:14]
    d_tcs_snap = d_tcs.copy()

    buf_rdxh = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_up = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_vp = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_s1_sp = cp.zeros((9, lm, jm, im), dtype=cp.float64)

    for ks in range(kss, kse + 1):
        buf_s1_sp.fill(0.0)
        _fn("adj_adv2_mono.cu", "dyn_adv2_bndry_upstream_adj_sp")(
            grid, block,
            (np.int32(im), np.int32(jm), np.int32(lm),
             np.int32(ks), np.int32(lnsad), dt, rdyh, np.int32(idtadt),
             rdxh, up, vp, s1, d_tcs_snap,
             buf_rdxh, buf_up, buf_vp, buf_s1_sp,
             np.int32(JOFF), np.int32(JMG)),
        )
        _gather_3x3_3d(im, jm, lm, buf_s1_sp, d_s1[ks - 1])

    _reduce_3d_to_j(im, jm, lm, buf_rdxh, d_rdxh)
    _gather_2x2m_uniform_3d(im, jm, lm, buf_up, d_up)
    _gather_2x2m_uniform_3d(im, jm, lm, buf_vp, d_vp)


def adj_dyn_mono_fix(grid, block, orig_args, adj_args):
    im, jm, lm = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    idtadt, kss, kse, ntr, use_allreduce = (
        int(orig_args[3]), int(orig_args[4]), int(orig_args[5]), int(orig_args[6]), int(orig_args[7])
    )
    s, s1, tcs, pd, dare, dsg2, pdsg1 = orig_args[8:15]
    joff, jmg, nwx = int(orig_args[15]), int(orig_args[16]), int(orig_args[17])
    d_s, d_s1, d_tcs, d_pd, d_dare, d_dsg2, d_pdsg1 = adj_args[8:15]
    d_wpart = adj_args[18]
    d_wpart_snap = d_wpart.copy() if d_wpart is not None else cp.zeros(1, dtype=cp.float64)

    buf_pd = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_dare = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_dsg2 = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_s_sp = cp.zeros((11, lm, jm, im), dtype=cp.float64)

    g2d, b2d = _grid2d(im, jm, lm)
    for ks in range(kss, kse + 1):
        buf_s_sp.fill(0.0)
        _fn("adj_adv2_mono.cu", "dyn_mono_fix_adj_sp")(
            grid, block,
            (np.int32(im), np.int32(jm), np.int32(lm),
             np.int32(idtadt), np.int32(ks), np.int32(kss), np.int32(ntr),
             np.int32(use_allreduce),
             s, s1, tcs, pd, dare, dsg2, pdsg1,
             np.int32(joff), np.int32(jmg), np.int32(nwx),
             d_wpart_snap, buf_s_sp, d_s1, d_tcs,
             buf_pd, buf_dare, buf_dsg2, buf_pdsg1),
        )
        _fn("adj_adv2_mono.cu", "dyn_mono_fix_gather_s")(
            g2d, b2d,
            (np.int32(im), np.int32(jm), np.int32(lm), np.int32(ks - 1), buf_s_sp, d_s),
        )

    if use_allreduce and d_wpart is not None:
        total = (kse - kss + 1) * 2 * lm * jm * nwx
        gz, bz = _grid1d(total, 256)
        _fn("adj_adv2_mono.cu", "dyn_mono_fix_zero_wpart")(
            gz, bz,
            (np.int32(jm), np.int32(lm), np.int32(nwx),
             np.int32(kss), np.int32(kse), np.int32(ntr), d_wpart),
        )

    _reduce_3d_to_ij(im, jm, lm, buf_pd, d_pd)
    _reduce_3d_to_j(im, jm, lm, buf_dare, d_dare)
    _reduce_3d_to_l(im, jm, lm, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(im, jm, lm, buf_pdsg1, d_pdsg1)


def adj_mono_row_partials(grid, block, orig_args, adj_args):
    jm, lm, nwx, kss, kse, ntr = (
        int(orig_args[0]), int(orig_args[1]), int(orig_args[2]),
        int(orig_args[3]), int(orig_args[4]), int(orig_args[5]),
    )
    d_wpart, d_rowp = adj_args[6], adj_args[7]
    d_rowp_snap = d_rowp.copy()
    d_rowp[:jm, :2 * ntr] = 0.0

    total = (kse - kss + 1) * 2 * lm * jm * nwx
    g, b = _grid1d(total, 256)
    _fn("adj_adv2_mono.cu", "mono_row_partials_adj")(
        g, b,
        (np.int32(jm), np.int32(lm), np.int32(nwx),
         np.int32(kss), np.int32(kse), np.int32(ntr),
         d_wpart, d_rowp_snap),
    )


def adj_mono_rows_total(grid, block, orig_args, adj_args):
    nranks, nmax, nown, ntr, kss, kse = (
        int(orig_args[0]), int(orig_args[1]), orig_args[2],
        int(orig_args[3]), int(orig_args[4]), int(orig_args[5]),
    )
    d_growp, d_xsums = adj_args[6], adj_args[7]
    d_xsums_snap = d_xsums.copy()
    d_xsums[:2 * ntr] = 0.0

    g, b = _grid1d(2 * ntr, 64)
    _fn("adj_adv2_mono.cu", "mono_rows_total_adj")(
        g, b,
        (np.int32(nranks), np.int32(nmax), nown,
         np.int32(ntr), np.int32(kss), np.int32(kse),
         d_growp, d_xsums_snap),
    )


def adj_mono_global_sum_reduce(grid, block, orig_args, adj_args):
    kss, kse, IM, JM, LM, use_allreduce = (
        int(orig_args[0]), int(orig_args[1]), int(orig_args[2]),
        int(orig_args[3]), int(orig_args[4]), int(orig_args[5]),
    )
    xsums, s1 = orig_args[6], orig_args[7]
    d_xsums, d_s1, d_gsums, d_sfac = adj_args[6], adj_args[7], adj_args[8], adj_args[9]
    _fn("adj_adv2_mono.cu", "mono_global_sum_reduce_adj")(
        (int(grid[0]), 1, 1), (1, 1, 1),
        (np.int32(kss), np.int32(kse), np.int32(IM), np.int32(JM), np.int32(LM),
         np.int32(use_allreduce), xsums, s1, d_xsums, d_s1, d_gsums, d_sfac),
    )


def adj_mono_global_sum_rescale(grid, block, orig_args, adj_args):
    kss, kse, IM, JM, LM = (
        int(orig_args[0]), int(orig_args[1]), int(orig_args[2]), int(orig_args[3]), int(orig_args[4])
    )
    pd, dsg2, pdsg1, dare, s1, sfac = orig_args[5:11]
    joff, JMG = int(orig_args[12]), int(orig_args[13])
    d_pd, d_dsg2, d_pdsg1, d_dare, d_s1, d_sfac, d_tcs = adj_args[5:12]
    d_tcs_snap = d_tcs.copy()

    nspec = kse - kss + 1
    buf_pd = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_dare = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_sfac = cp.zeros((2 * nspec, LM, JM, IM), dtype=cp.float64)

    _fn("adj_adv2_mono.cu", "mono_global_sum_rescale_adj")(
        grid, block,
        (np.int32(kss), np.int32(kse), np.int32(IM), np.int32(JM), np.int32(LM),
         pd, dsg2, pdsg1, dare, s1, sfac, d_tcs_snap,
         buf_pd, buf_dsg2, buf_pdsg1, buf_dare, d_s1, buf_sfac,
         np.int32(joff), np.int32(JMG)),
    )
    _reduce_3d_to_ij(IM, JM, LM, buf_pd, d_pd)
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)
    _reduce_3d_to_j(IM, JM, LM, buf_dare, d_dare)
    for kk in range(nspec):
        k0 = (kss - 1) + kk
        _reduce_3d_to_scalar(IM, JM, LM, buf_sfac[2 * kk], d_sfac, 2 * k0)
        _reduce_3d_to_scalar(IM, JM, LM, buf_sfac[2 * kk + 1], d_sfac, 2 * k0 + 1)


def adj_dyn_mono_q2_back(grid, block, orig_args, adj_args):
    tcs_q2, q2, pd, dsg2, pdsg1, epsq2 = orig_args[0:6]
    im, jm, lm = int(orig_args[6]), int(orig_args[7]), int(orig_args[8])
    d_tcs_q2, d_q2, d_pd, d_dsg2, d_pdsg1, d_epsq2 = adj_args[0:6]

    buf_dsg2 = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_epsq2 = cp.zeros((lm, jm, im), dtype=cp.float64)

    _fn("adj_adv2_mono.cu", "dyn_mono_q2_back_adj")(
        grid, block,
        (tcs_q2, q2, pd, dsg2, pdsg1, epsq2,
         d_tcs_q2, d_q2, d_pd, buf_dsg2, buf_pdsg1, buf_epsq2,
         np.int32(im), np.int32(jm), np.int32(lm)),
    )
    _reduce_3d_to_l(im, jm, lm, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(im, jm, lm, buf_pdsg1, d_pdsg1)
    _reduce_3d_to_l(im, jm, lm, buf_epsq2, d_epsq2)


# ===========================================================================
# GROUP C: CDZDT + CDWDT + VSOUND (11 kernels)
# ===========================================================================

def adj_dyn_cdzdt_nonhydro(grid, block, orig_args, adj_args):
    IM, JM, LM, hydro = int(orig_args[0]), int(orig_args[1]), int(orig_args[2]), int(orig_args[3])
    dt = np.float32(orig_args[4])
    dsg2, pdsg1, fis, pd, pdo, psgdt, cw, q, rtop, t, pint = orig_args[5:16]
    (d_dsg2, d_pdsg1, d_fis, d_pd, d_pdo, d_psgdt, d_cw, d_q, d_rtop, d_t, d_pint,
     d_dwdt, d_pdwdt, d_w, d_z) = adj_args[5:20]

    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)

    _fn("adj_cdz_cdw_vs.cu", "dyn_cdzdt_nonhydro_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM), np.int32(hydro), dt,
         dsg2, pdsg1, fis, pd, pdo, psgdt, cw, q, rtop, t, pint,
         buf_dsg2, buf_pdsg1, d_fis, d_pd, d_pdo, d_psgdt, d_cw, d_q, d_rtop, d_t, d_pint,
         d_dwdt, d_pdwdt, d_w, d_z),
    )
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)


def adj_dyn_cdzdt_advect_z(grid, block, orig_args, adj_args):
    z, pfx, pfy, pfne, pfnw, fah, dsg2, pdsg1, pdo = orig_args[0:9]
    dt = np.float32(orig_args[10])
    im, jm, lm, glob, s_bdy, n_bdy, w_bdy, e_bdy = [int(orig_args[k]) for k in range(11, 19)]
    d_z, d_pfx, d_pfy, d_pfne, d_pfnw, d_fah, d_dsg2, d_pdsg1, d_pdo, d_w = adj_args[0:10]

    buf_z = cp.zeros((9, lm, jm, im), dtype=cp.float64)
    buf_pfx = cp.zeros((2, lm, jm, im), dtype=cp.float64)
    buf_pfy = cp.zeros((2, lm, jm, im), dtype=cp.float64)
    buf_pfne = cp.zeros((2, lm, jm, im), dtype=cp.float64)
    buf_pfnw = cp.zeros((2, lm, jm, im), dtype=cp.float64)
    buf_fah = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_dsg2 = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((lm, jm, im), dtype=cp.float64)
    buf_pdo = cp.zeros((lm, jm, im), dtype=cp.float64)

    _fn("adj_cdz_cdw_vs.cu", "dyn_cdzdt_advect_z_adj")(
        grid, block,
        (z, pfx, pfy, pfne, pfnw, fah, dsg2, pdsg1, pdo,
         d_w, buf_z, buf_pfx, buf_pfy, buf_pfne, buf_pfnw,
         buf_fah, buf_dsg2, buf_pdsg1, buf_pdo,
         dt, np.int32(im), np.int32(jm), np.int32(lm),
         np.int32(glob), np.int32(s_bdy), np.int32(n_bdy), np.int32(w_bdy), np.int32(e_bdy)),
    )
    _gather_3x3_3d(im, jm, lm, buf_z, d_z)
    _gather_2slot_3d(im, jm, lm, 0, 0, 1, 0, buf_pfx, d_pfx)
    _gather_2slot_3d(im, jm, lm, 0, 0, 0, 1, buf_pfy, d_pfy)
    _gather_2slot_3d(im, jm, lm, 0, 0, 1, 1, buf_pfne, d_pfne)
    _gather_2slot_3d(im, jm, lm, 0, 1, 1, 0, buf_pfnw, d_pfnw)
    _reduce_3d_to_j(im, jm, lm, buf_fah, d_fah)
    _reduce_3d_to_l(im, jm, lm, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(im, jm, lm, buf_pdsg1, d_pdsg1)
    _reduce_3d_to_ij(im, jm, lm, buf_pdo, d_pdo)


def adj_cdzdt_extmode_col(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    dsg2, pdsg1, pdo, w = orig_args[3:7]
    d_dsg2, d_pdsg1, d_pdo, d_w, d_baro = adj_args[3:8]

    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)

    _fn("adj_cdz_cdw_vs.cu", "cdzdt_extmode_col_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM),
         dsg2, pdsg1, pdo, w,
         buf_dsg2, buf_pdsg1, d_pdo, d_w, d_baro),
    )
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)


def adj_cdwdt_setup(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    dsg2, pd = orig_args[3], orig_args[5]
    d_dsg2, d_pdsg1, d_pd, d_dwdt, d_pdwdt, d_pint = adj_args[3:9]

    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)

    _fn("adj_cdz_cdw_vs.cu", "cdwdt_setup_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM),
         dsg2, pd, buf_dsg2, buf_pdsg1, d_pd, d_dwdt, d_pdwdt, d_pint),
    )
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)


def adj_dyn_cdwdt_local_deriv(grid, block, orig_args, adj_args):
    lm, im, jm = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    rdt = np.float32(orig_args[3])
    d_w, d_dwdt = adj_args[4], adj_args[5]
    _fn("adj_cdz_cdw_vs.cu", "dyn_cdwdt_local_deriv_adj")(
        grid, block, (np.int32(lm), np.int32(im), np.int32(jm), rdt, d_w, d_dwdt)
    )


def adj_cdwdt_diffusion(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    dt = np.float32(orig_args[3])
    if not (float(dt) > 0.0):
        return
    w, def_, hdacx, hdacy = orig_args[4:8]
    d_w, d_def, d_hdacx, d_hdacy, d_dwdt = adj_args[4:9]
    d_dwdt_snap = d_dwdt.copy()

    buf_w = cp.zeros((9, LM, JM, IM), dtype=cp.float64)
    buf_def = cp.zeros((9, LM, JM, IM), dtype=cp.float64)
    buf_hdacx = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_hdacy = cp.zeros((LM, JM, IM), dtype=cp.float64)

    _fn("adj_cdz_cdw_vs.cu", "cdwdt_diffusion_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM), dt,
         w, def_, hdacx, hdacy, d_dwdt_snap,
         buf_w, buf_def, buf_hdacx, buf_hdacy),
    )
    _gather_3x3_3d(IM, JM, LM, buf_w, d_w)
    _gather_3x3_3d(IM, JM, LM, buf_def, d_def)
    _reduce_3d_to_ij(IM, JM, LM, buf_hdacx, d_hdacx)
    _reduce_3d_to_ij(IM, JM, LM, buf_hdacy, d_hdacy)


def adj_cdwdt_vert_adv_col(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    dsg2, pdsg1, pdo, w, psgdt = orig_args[3:8]
    d_dsg2, d_pdsg1, d_pdo, d_w, d_psgdt, d_dwdt = adj_args[3:9]
    d_dwdt_snap = d_dwdt.copy()

    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)

    _fn("adj_cdz_cdw_vs.cu", "cdwdt_vert_adv_col_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM),
         dsg2, pdsg1, pdo, w, psgdt, d_dwdt_snap,
         buf_dsg2, buf_pdsg1, d_pdo, d_w, d_psgdt),
    )
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)


def adj_cdwdt_horiz_adv(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    dt, epsvw = np.float32(orig_args[3]), np.float32(orig_args[4])
    fah, dsg2, pdsg1, pdo, w, pfx, pfy, pfne, pfnw = orig_args[5:14]
    d_fah, d_dsg2, d_pdsg1, d_pdo, d_w, d_pfx, d_pfy, d_pfne, d_pfnw, d_dwdt = adj_args[5:15]
    d_dwdt_snap = d_dwdt.copy()

    buf_fah = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdo = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_w = cp.zeros((9, LM, JM, IM), dtype=cp.float64)
    buf_pfx = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfy = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfne = cp.zeros((2, LM, JM, IM), dtype=cp.float64)
    buf_pfnw = cp.zeros((2, LM, JM, IM), dtype=cp.float64)

    _fn("adj_cdz_cdw_vs.cu", "cdwdt_horiz_adv_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM), dt, epsvw,
         fah, dsg2, pdsg1, pdo, w, pfx, pfy, pfne, pfnw, d_dwdt_snap,
         buf_fah, buf_dsg2, buf_pdsg1, buf_pdo, buf_w,
         buf_pfx, buf_pfy, buf_pfne, buf_pfnw),
    )
    _reduce_3d_to_j(IM, JM, LM, buf_fah, d_fah)
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)
    _reduce_3d_to_ij(IM, JM, LM, buf_pdo, d_pdo)
    _gather_3x3_3d(IM, JM, LM, buf_w, d_w)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 1, 0, buf_pfx, d_pfx)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 0, 1, buf_pfy, d_pfy)
    _gather_2slot_3d(IM, JM, LM, 0, 0, 1, 1, buf_pfne, d_pfne)
    _gather_2slot_3d(IM, JM, LM, 0, 1, 1, 0, buf_pfnw, d_pfnw)


def adj_dwdt_extmode_col(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    fwhy, slpd = np.float32(orig_args[3]), np.float32(orig_args[4])
    psgml1, dsg2, pdsg1, pdo, dwdt = orig_args[5:10]
    d_psgml1, d_dsg2, d_pdsg1, d_pdo, d_dwdt = adj_args[5:10]

    buf_psgml1 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)

    _fn("adj_cdz_cdw_vs.cu", "dwdt_extmode_col_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM), fwhy, slpd,
         psgml1, dsg2, pdsg1, pdo, dwdt,
         buf_psgml1, buf_dsg2, buf_pdsg1, d_pdo, d_dwdt),
    )
    _reduce_3d_to_l(IM, JM, LM, buf_psgml1, d_psgml1)
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)


def adj_cdwdt_clamp_bdy(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    rg, wp = np.float32(orig_args[3]), np.float32(orig_args[4])
    s_bdy, n_bdy, w_bdy, e_bdy = int(orig_args[5]), int(orig_args[6]), int(orig_args[7]), int(orig_args[8])
    dwdt_orig = orig_args[9]
    d_dwdt, d_pdwdt = adj_args[9], adj_args[10]

    _fn("adj_cdz_cdw_vs.cu", "cdwdt_clamp_bdy_adj")(
        grid, block,
        (np.int32(IM), np.int32(JM), np.int32(LM), rg, wp,
         np.int32(s_bdy), np.int32(n_bdy), np.int32(w_bdy), np.int32(e_bdy),
         dwdt_orig, d_dwdt, d_pdwdt),
    )


def adj_vsound_col(grid, block, orig_args, adj_args):
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    dt, pt = np.float32(orig_args[3]), np.float32(orig_args[4])
    s_bdy, n_bdy, w_bdy, e_bdy, global_flag = [int(orig_args[k]) for k in range(5, 10)]
    dsg2, pdsg1, pd, cw, q, rtop, baro, dwdt, t, w = orig_args[10:20]
    pint = orig_args[21]
    (d_dsg2, d_pdsg1, d_pd, d_cw, d_q, d_rtop, d_baro,
     d_dwdt, d_t, d_w, d_w_tot, d_pint) = adj_args[10:22]

    buf_dsg2 = cp.zeros((LM, JM, IM), dtype=cp.float64)
    buf_pdsg1 = cp.zeros((LM, JM, IM), dtype=cp.float64)

    cap = 16384

    for tid_base, tid_count in tape_chunks(_nthreads(grid, block), cap * TAPE_NODE_BYTES):
      nodes, adjs, ovf = get_tape_buffers(tid_count, cap_per_thread=cap)
      _fn("adj_cdz_cdw_vs.cu", "vsound_col_adj")(
          grid, block,
          (np.int32(IM), np.int32(JM), np.int32(LM), dt, pt,
           np.int32(s_bdy), np.int32(n_bdy), np.int32(w_bdy), np.int32(e_bdy), np.int32(global_flag),
           dsg2, pdsg1, pd, cw, q, rtop, baro, dwdt, t, w, pint,
           buf_dsg2, buf_pdsg1, d_pd, d_cw, d_q, d_rtop, d_baro,
           d_dwdt, d_t, d_w, d_w_tot, d_pint,
           nodes, adjs, np.int32(cap), ovf, np.int32(tid_base), np.int32(tid_count)),
      )
      if int(ovf[0]) != 0:
          raise RuntimeError("vsound_col_adj Wengert tape overflow")
    _reduce_3d_to_l(IM, JM, LM, buf_dsg2, d_dsg2)
    _reduce_3d_to_l(IM, JM, LM, buf_pdsg1, d_pdsg1)


ADJOINT_REGISTRY: dict[str, Callable] = {
    # ADV1 (9)
    "adv1_vert_t": adj_adv1_vert_t,
    "adv1_pdop_h": adj_adv1_pdop_h,
    "adv1_t_ab_col": adj_adv1_t_ab_col,
    "adv1_t_horiz_std": adj_adv1_t_horiz_std,
    "dyn_adv1_bndry_t": adj_dyn_adv1_bndry_t,
    "dyn_adv1_vert_uv": adj_dyn_adv1_vert_uv,
    "adv1_coriolis": adj_adv1_coriolis,
    "adv1_uv_horiz": adj_adv1_uv_horiz,
    "dyn_adv1_bndry_uv": adj_dyn_adv1_bndry_uv,
    # ADV2 + MONO (11)
    "adv2_q2_mid_col": adj_adv2_q2_mid_col,
    "adv2_vert": adj_adv2_vert,
    "adv2_h_ss1": adj_adv2_h_ss1,
    "adv2_h_flux_std": adj_adv2_h_flux_std,
    "dyn_adv2_bndry_upstream": adj_dyn_adv2_bndry_upstream,
    "dyn_mono_fix": adj_dyn_mono_fix,
    "mono_row_partials": adj_mono_row_partials,
    "mono_rows_total": adj_mono_rows_total,
    "mono_global_sum_reduce": adj_mono_global_sum_reduce,
    "mono_global_sum_rescale": adj_mono_global_sum_rescale,
    "dyn_mono_q2_back": adj_dyn_mono_q2_back,
    # CDZDT + CDWDT + VSOUND (11)
    "dyn_cdzdt_nonhydro": adj_dyn_cdzdt_nonhydro,
    "dyn_cdzdt_advect_z": adj_dyn_cdzdt_advect_z,
    "cdzdt_extmode_col": adj_cdzdt_extmode_col,
    "cdwdt_setup": adj_cdwdt_setup,
    "dyn_cdwdt_local_deriv": adj_dyn_cdwdt_local_deriv,
    "cdwdt_diffusion": adj_cdwdt_diffusion,
    "cdwdt_vert_adv_col": adj_cdwdt_vert_adv_col,
    "cdwdt_horiz_adv": adj_cdwdt_horiz_adv,
    "dwdt_extmode_col": adj_dwdt_extmode_col,
    "cdwdt_clamp_bdy": adj_cdwdt_clamp_bdy,
    "vsound_col": adj_vsound_col,
}
