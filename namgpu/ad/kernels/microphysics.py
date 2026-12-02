"""Adjoints of the microphysics kernels (namgpu.ad).

Hand-written reverse-mode kernels for the forward kernels in namgpu/kernels/: phys_fer_driver.cu, phys_fer_fer_hires.cu.
Forward lineage: NOAA/NCEP NAM (Ferrier-Aligo microphysics and its NMMB driver), a US Government work. These derivatives carry the same notices (see NOTICE).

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


_TBL_SCRATCH_POOL: dict[str, cp.ndarray] = {}

_FER_TBL_TOTAL = 24914
_FER_CAP_PER_THREAD = 131072



def _get_mod(filename: str, extra_opts: tuple = ()):
    """The compiled adjoint module ``filename`` of this family (NVRTC, the forward kernels' options)."""
    return _compile.module('microphysics', filename, extra_opts)


def _ptr(arr) -> np.uint64:
    return np.uint64(0 if arr is None else arr.data.ptr)



_FER_FRAME_BYTES = 65536  # >= sizeof(FerFrameRev) (~54 KiB); avoids ~10-15 GiB CUDA driver local-mem reservation
_FER_FRAME_BUF = None


def _get_frame_scratch(n_threads: int):
    import cupy as cp
    global _FER_FRAME_BUF
    need = n_threads * _FER_FRAME_BYTES
    if _FER_FRAME_BUF is None or _FER_FRAME_BUF.nbytes < need:
        _FER_FRAME_BUF = cp.empty(need, dtype=cp.uint8)
    return _FER_FRAME_BUF


def release_frame_scratch() -> None:
    """Drop the Ferrier-Aligo adjoint's frame buffer (namgpu.ad.session.Adjoint.close)."""
    global _FER_FRAME_BUF
    _FER_FRAME_BUF = None

def _get_tbl_scratch(n_threads: int) -> cp.ndarray:
    need = int(n_threads) * _FER_TBL_TOTAL
    buf = _TBL_SCRATCH_POOL.get("tbl")
    if buf is None or buf.size < need:
        buf = cp.zeros(need, dtype=cp.float64)
        _TBL_SCRATCH_POOL["tbl"] = buf
    else:
        buf[:need].fill(0.0)
    return buf


# ---------------------------------------------------------------------------
# 1. phys_fer_driver_prep
# ---------------------------------------------------------------------------
def adj_phys_fer_driver_prep(grid, block, orig_args, adj_args):
    im, jm, lm = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    pd, t, q, dsg2, sgml2, pdsg1, psgml1 = orig_args[3:10]
    mod = _get_mod("phys_fer_driver_adj.cu")

    # Stage 1: deterministic 1D pass for dsg2, sgml2, pdsg1, psgml1 (before output adj zeroing)
    if any(adj_args[i] is not None for i in (6, 7, 8, 9)):
        k1 = mod.get_function("phys_fer_driver_prep_adj_1d")
        g1 = ((lm + 63) // 64, 1, 1)
        k1(
            g1,
            (64, 1, 1),
            (
                np.int32(im), np.int32(jm), np.int32(lm),
                pd, t, q, dsg2, sgml2, pdsg1, psgml1,
                _ptr(adj_args[10]), _ptr(adj_args[11]), _ptr(adj_args[12]),
                _ptr(adj_args[13]), _ptr(adj_args[14]),
                _ptr(adj_args[6]), _ptr(adj_args[7]), _ptr(adj_args[8]), _ptr(adj_args[9]),
            ),
        )

    # Stage 2: deterministic 2D column pass for pd, t, q + pure-output zeroing
    k2 = mod.get_function("phys_fer_driver_prep_adj_2d")
    b2 = (32, 8, 1)
    g2 = ((im + 31) // 32, (jm + 7) // 8, 1)
    k2(
        g2,
        b2,
        (
            np.int32(im), np.int32(jm), np.int32(lm),
            pd, t, q, dsg2, sgml2, pdsg1, psgml1,
            _ptr(adj_args[3]), _ptr(adj_args[4]), _ptr(adj_args[5]),
            _ptr(adj_args[10]), _ptr(adj_args[11]), _ptr(adj_args[12]),
            _ptr(adj_args[13]), _ptr(adj_args[14]),
            _ptr(adj_args[16]), _ptr(adj_args[17]),
        ),
    )


# ---------------------------------------------------------------------------
# 2. fer_hires (exact RevVar Wengert-tape reverse pass)
# ---------------------------------------------------------------------------
def adj_fer_hires(grid, block, orig_args, adj_args):
    global _FER_CAP_PER_THREAD
    (
        dz8w, rho_phy, p_phy, pi_phy,
        th_phy, q, qt, qc, qr, qs,
        f_ice_phy, f_rain_phy, f_rimef_phy,
        refl_10cm, rainnc, rainncv, sr,
        lowlyr, mprates, d_ss,
        mp_state, tbpvs, tbpvs0,
        dt, rhgrd, im, jm, lm,
        its_b1, ite_b1, jts_b1, jte_b1,
        massi, vsnowi, accri, venti1, venti2,
        massr, vrain, accrr, ventr1, ventr2,
        vel_rf, growth, sc, nonconv, warn2,
    ) = orig_args

    im_i, jm_i, lm_i = int(im), int(jm), int(lm)
    n_threads = int(grid[0]) * int(grid[1]) * int(grid[2]) * int(block[0]) * int(block[1]) * int(block[2])

    tbl_indices = (21, 22, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44)
    track_tables = 1 if any(adj_args[i] is not None for i in tbl_indices) else 0

    mod = _get_mod("fer_hires_adj.cu")
    k_adj = mod.get_function("fer_hires_adj")

    cap = _FER_CAP_PER_THREAD
    per_thread = cap * TAPE_NODE_BYTES + _FER_FRAME_BYTES + (_FER_TBL_TOTAL * 8 if track_tables else 0)
    for tid_base, tid_count in tape_chunks(n_threads, per_thread):
        nodes, adjs, overflow = get_tape_buffers(tid_count, cap)
        tbl_scratch = _get_tbl_scratch(tid_count) if track_tables else None
        frame_scratch = _get_frame_scratch(tid_count)
        k_adj(
            grid,
            block,
            (
                dz8w, rho_phy, p_phy, pi_phy,
                th_phy, q, qt,
                f_ice_phy, f_rain_phy, f_rimef_phy,
                rainnc, lowlyr,
                tbpvs, tbpvs0,
                np.float32(dt), np.float32(rhgrd), np.int32(d_ss),
                np.int32(im_i), np.int32(jm_i), np.int32(lm_i),
                np.int32(its_b1), np.int32(ite_b1), np.int32(jts_b1), np.int32(jte_b1),
                massi, vsnowi, accri, venti1, venti2,
                massr, vrain, accrr, ventr1, ventr2,
                vel_rf, growth, sc,
                _ptr(adj_args[0]), _ptr(adj_args[1]), _ptr(adj_args[2]), _ptr(adj_args[3]),
                _ptr(adj_args[4]), _ptr(adj_args[5]), _ptr(adj_args[6]),
                _ptr(adj_args[7]), _ptr(adj_args[8]), _ptr(adj_args[9]),
                _ptr(adj_args[10]), _ptr(adj_args[11]), _ptr(adj_args[12]),
                _ptr(adj_args[13]),
                _ptr(adj_args[14]), _ptr(adj_args[15]), _ptr(adj_args[16]),
                _ptr(adj_args[18]),
                nodes, adjs, np.int32(cap), overflow,
                _ptr(tbl_scratch), np.int32(track_tables),
                frame_scratch,
                np.int32(tid_base), np.int32(tid_count),
            ),
        )
        ov = int(overflow[0].get())
        if ov != 0:
            raise RuntimeError(
                f"fer_hires_adj Wengert tape overflow at cap_per_thread={cap}; increase _FER_CAP_PER_THREAD"
            )
        if track_tables:
            _reduce_tables(mod, tbl_scratch, tid_count, adj_args)


def _reduce_tables(mod, tbl_scratch, n_threads, adj_args):
    """Add the per-thread table gradients of one range of threads into the tables' adjoints."""
    k_red = mod.get_function("fer_hires_reduce_tables")
    g_red = ((_FER_TBL_TOTAL + 255) // 256, 1, 1)
    k_red(
        g_red,
        (256, 1, 1),
        (
            tbl_scratch, np.int32(n_threads),
            _ptr(adj_args[21]), _ptr(adj_args[22]),
            _ptr(adj_args[32]), _ptr(adj_args[33]), _ptr(adj_args[34]),
            _ptr(adj_args[35]), _ptr(adj_args[36]), _ptr(adj_args[37]),
            _ptr(adj_args[38]), _ptr(adj_args[39]), _ptr(adj_args[40]),
            _ptr(adj_args[41]), _ptr(adj_args[42]), _ptr(adj_args[43]),
            _ptr(adj_args[44]),
        ),
    )


# ---------------------------------------------------------------------------
# 3. phys_fer_driver_post
# ---------------------------------------------------------------------------
def adj_phys_fer_driver_post(grid, block, orig_args, adj_args):
    im, jm, lm = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    th_phy, pi_phy, dfi_tten, t, train = orig_args[3:8]
    rdtphs = np.float32(orig_args[8])
    use_radar = np.int32(orig_args[9])

    mod = _get_mod("phys_fer_driver_adj.cu")
    k = mod.get_function("phys_fer_driver_post_adj")
    k(
        grid,
        block,
        (
            np.int32(im), np.int32(jm), np.int32(lm),
            th_phy, pi_phy, dfi_tten, t,
            _ptr(adj_args[3]), _ptr(adj_args[4]), _ptr(adj_args[5]),
            _ptr(adj_args[6]), _ptr(adj_args[7]),
            rdtphs, use_radar,
        ),
    )


# ---------------------------------------------------------------------------
# 4. phys_fer_driver_precip
# ---------------------------------------------------------------------------
def adj_phys_fer_driver_precip(grid, block, orig_args, adj_args):
    im, jm = int(orig_args[0]), int(orig_args[1])
    mod = _get_mod("phys_fer_driver_adj.cu")
    k = mod.get_function("phys_fer_driver_precip_adj")
    k(
        grid,
        block,
        (
            np.int32(im), np.int32(jm),
            _ptr(adj_args[2]), _ptr(adj_args[3]), _ptr(adj_args[4]), _ptr(adj_args[5]),
        ),
    )


# ---------------------------------------------------------------------------
# 5. phys_fer_driver_snownc  (elementwise: acc += r * s)
# ---------------------------------------------------------------------------
def adj_phys_fer_driver_snownc(grid, block, orig_args, adj_args):
    r, s, _acc = orig_args
    adj_r, adj_s, adj_acc = adj_args
    if adj_acc is None:
        return
    if adj_r is not None:
        adj_r += adj_acc * s.astype(cp.float64)
    if adj_s is not None:
        adj_s += adj_acc * r.astype(cp.float64)
    # adj_acc unchanged (acc_new = acc_old + r * s)


ADJOINT_REGISTRY: dict[str, Callable] = {
    "phys_fer_driver_prep": adj_phys_fer_driver_prep,
    "fer_hires": adj_fer_hires,
    "phys_fer_driver_post": adj_phys_fer_driver_post,
    "phys_fer_driver_precip": adj_phys_fer_driver_precip,
    "phys_fer_driver_snownc": adj_phys_fer_driver_snownc,
}
