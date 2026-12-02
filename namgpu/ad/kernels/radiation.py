"""Adjoints of the radiation kernels and of the whole radiation unit (namgpu.ad).

Forward: the RRTMGP kernels of gpuwm (gpuwm/core/kernels/rrtmgp_*.cu, as gpuwm.core.rrtmgp launches them) and
the NAM radiation seam of namgpu/physics/rrtmgp/rrtmgp_call.py with namgpu/kernels/phys_rad_driver.cu,
phys_rrtm_radupdate.cu and phys_rrtm_sol_update.cu. Forward lineage: RTE+RRTMGP (AER and contributors,
BSD-3-Clause) and NOAA/NCEP NAM (a US Government work). These derivatives carry the same notices (NOTICE).

``ADJOINT_REGISTRY`` maps each radiation kernel to its adjoint. ``phys_rad_driver_vjp`` is the adjoint of
the radiation unit as one piece: it replays the unit's forward intermediates with the released kernels
from the state the unit started from, checks the replay against what the forward wrote (``expect``), and
runs the adjoint kernels and the seam's adjoint backwards through them.

McICA's random cloud masks are held at the forward draw (a 0/1 mask has no derivative). With
``consistent_mcica_cldfra=True`` (the session's ``cloud_fraction="held"``, its default) cloud fraction is
also held where it scales the in-cloud water path; with ``False`` (``"live"``) that path is differentiated.
docs/adjoint.md says what each one is the derivative of.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import cupy as cp

from namgpu.ad import _compile
import numpy as np





def _get_mod(filename: str, extra_opts: tuple = ()):
    """The compiled adjoint module ``filename`` of this family (NVRTC, the forward kernels' options)."""
    return _compile.module('radiation', filename, extra_opts)


def _ptr_or_null(arr: Optional[cp.ndarray]):
    return arr if arr is not None else np.uint64(0)


# =============================================================================
# PART 1: THE 18 RADIATION KERNEL ADJOINTS
# =============================================================================

# 1. rad_zero_outputs (phys_rad_driver.cu) — pure zero overwrite
def adj_rad_zero_outputs(grid, block, orig, adj):
    for i in range(3, 9):
        if adj[i] is not None:
            adj[i].fill(0.0)


# 2. phys_rrtm_radupdate (phys_rrtm_radupdate.cu) — integer calendar flags (no-grad)
def adj_phys_rrtm_radupdate(grid, block, orig, adj):
    return None


# 3. sol_update_nmmb (phys_rrtm_sol_update.cu) — time/date-only solar constant (no-grad)
def adj_sol_update_nmmb(grid, block, orig, adj):
    for i in (9, 10):
        if adj[i] is not None:
            adj[i].fill(0.0)


# 4. rrtmgp_validate_call (rrtmgp_validation.cu) — read-only validation into uint32 flags (no-grad)
def adj_rrtmgp_validate_call(grid, block, orig, adj):
    return None


# 5. cupy_interp (elementwise linear interpolation in rrtmgp.py)
def adj_cupy_interp(grid, block, orig, adj):
    x, idx, fx, fy, length, left, right, y = orig
    g_x, _, g_fx, g_fy, _, g_left, g_right, g_y = adj
    if g_y is None:
        return
    n = int(x.size)
    length_i = int(length)
    mod = _get_mod("rrtmgp_simple_adj.cu")
    threads = 256
    if g_x is not None:
        mod.get_function("cupy_interp_adj_x")(
            ((n + threads - 1) // threads,), (threads,),
            (x, idx, fx, fy, np.int32(length_i), g_y, g_x, np.int32(n)),
        )
    if any(a is not None for a in (g_fx, g_fy, g_left, g_right)):
        ntab = length_i + 2
        mod.get_function("cupy_interp_adj_table")(
            ((ntab + 63) // 64,), (64,),
            (x, idx, fx, fy, np.int32(length_i), g_y,
             _ptr_or_null(g_fx), _ptr_or_null(g_fy),
             _ptr_or_null(g_left), _ptr_or_null(g_right), np.int32(n)),
        )
    g_y.fill(0.0)


def _adj_strides_2d(arr: Optional[cp.ndarray], fallback_c: int, fallback_l: int):
    if arr is None:
        return np.int32(fallback_c), np.int32(fallback_l)
    return np.int32(arr.strides[0] // arr.itemsize), np.int32(arr.strides[1] // arr.itemsize)


# 6. rrtmgp_append_lw_profile (rrtmgp_cloud.cu)
def adj_rrtmgp_append_lw_profile(grid, block, orig, adj):
    ncol = int(orig[15])
    model_nlay = int(orig[16])
    upper_nlay = int(orig[17])
    spc, spl = _adj_strides_2d(adj[5], int(orig[18]), int(orig[19]))
    sec, sel = _adj_strides_2d(adj[6], int(orig[20]), int(orig[21]))
    stc, stl = _adj_strides_2d(adj[7], int(orig[22]), int(orig[23]))
    sic, sil = _adj_strides_2d(adj[8], int(orig[24]), int(orig[25]))
    sqc, sql = _adj_strides_2d(adj[9], int(orig[26]), int(orig[27]))
    mod = _get_mod("rrtmgp_simple_adj.cu")
    threads = 128
    mod.get_function("rrtmgp_append_lw_profile_adj")(
        ((ncol + threads - 1) // threads,), (threads,),
        (_ptr_or_null(adj[0]), _ptr_or_null(adj[1]), _ptr_or_null(adj[2]),
         _ptr_or_null(adj[3]), _ptr_or_null(adj[4]),
         _ptr_or_null(adj[5]), _ptr_or_null(adj[6]), _ptr_or_null(adj[7]),
         _ptr_or_null(adj[8]), _ptr_or_null(adj[9]),
         adj[10], adj[11], adj[12], adj[13], adj[14],
         np.int32(ncol), np.int32(model_nlay), np.int32(upper_nlay),
         spc, spl, sec, sel, stc, stl, sic, sil, sqc, sql),
    )


# 7. rrtmgp_clear_upper_layers (rrtmgp_cloud.cu)
def adj_rrtmgp_clear_upper_layers(grid, block, orig, adj):
    ncol = int(orig[10])
    model_nlay = int(orig[11])
    nlay = int(orig[12])
    n = ncol * nlay
    threads = 256
    mod = _get_mod("rrtmgp_simple_adj.cu")
    mod.get_function("rrtmgp_clear_upper_layers_adj")(
        ((n + threads - 1) // threads,), (threads,),
        (_ptr_or_null(adj[0]), _ptr_or_null(adj[1]), _ptr_or_null(adj[2]),
         _ptr_or_null(adj[3]), _ptr_or_null(adj[4]),
         adj[5], adj[6], adj[7], adj[8], adj[9],
         np.int32(ncol), np.int32(model_nlay), np.int32(nlay)),
    )


# 8. rrtmgp_solver_temperatures (rrtmgp_cloud.cu)
def adj_rrtmgp_solver_temperatures(grid, block, orig, adj):
    ncol = int(orig[4])
    nlay = int(orig[5])
    n = ncol * (nlay + 1)
    threads = 256
    mod = _get_mod("rrtmgp_simple_adj.cu")
    mod.get_function("rrtmgp_solver_temperatures_adj")(
        ((n + threads - 1) // threads,), (threads,),
        (_ptr_or_null(adj[0]), _ptr_or_null(adj[1]), adj[2], adj[3],
         np.int32(ncol), np.int32(nlay)),
    )


# 9. rrtmgp_interpolation_prepass (rrtmgp_gas_default.cu)
def adj_rrtmgp_interpolation_prepass(grid, block, orig, adj):
    ncell = int(orig[10])
    ntemp = int(orig[11])
    npres = int(orig[12])
    threads = 256
    mod = _get_mod("rrtmgp_simple_adj.cu")
    mod.get_function("rrtmgp_interpolation_prepass_adj")(
        ((ncell + threads - 1) // threads,), (threads,),
        (orig[0], orig[1], orig[2], orig[3],
         _ptr_or_null(adj[0]), _ptr_or_null(adj[1]),
         adj[8], adj[9],
         np.int32(ncell), np.int32(ntemp), np.int32(npres)),
    )


# 10. rrtmgp_gas_vmr_fill (rrtmgp_gas_default.cu)
def adj_rrtmgp_gas_vmr_fill(grid, block, orig, adj):
    h2o_scale = np.float32(orig[5])
    h2o_index = np.int32(orig[6])
    o3_index = np.int32(orig[7])
    ntrace = int(orig[8])
    ncells = int(orig[9])
    nslot = int(orig[10])
    mod = _get_mod("rrtmgp_simple_adj.cu")
    if adj[3] is not None and ntrace > 0:
        mod.get_function("rrtmgp_gas_vmr_fill_adj_trace")(
            ((ntrace + 63) // 64,), (64,),
            (orig[2], adj[4], adj[3],
             np.int32(ntrace), np.int32(ncells), np.int32(nslot)),
        )
    threads = 256
    mod.get_function("rrtmgp_gas_vmr_fill_adj_cell")(
        ((ncells + threads - 1) // threads,), (threads,),
        (orig[2], _ptr_or_null(adj[0]), _ptr_or_null(adj[1]), adj[4],
         h2o_scale, h2o_index, o3_index,
         np.int32(ntrace), np.int32(ncells), np.int32(nslot)),
    )


# 11. rrtmgp_gas_optics (rrtmgp_gas_default.cu) — BOTH LW (072) and SW (078)!
def adj_rrtmgp_gas_optics(grid, block, orig, adj):
    ncol = int(orig[34])
    nlay = int(orig[35])
    ncell = ncol * nlay
    mod = _get_mod("rrtmgp_gas_adj.cu")
    g_dp_signed = cp.empty((ncol, nlay), dtype=cp.float64) if adj[1] is not None else None
    threads = 128
    mod.get_function("rrtmgp_gas_optics_adj")(
        ((ncell + threads - 1) // threads,), (threads,),
        (orig[0], orig[1], orig[2], orig[3], orig[4], orig[5], orig[6], orig[7], orig[8],
         orig[9], orig[10], orig[11], orig[12], orig[13], orig[14],
         orig[15], orig[16], orig[17], orig[18], orig[19], orig[20],
         orig[21], orig[22], orig[23], orig[24], orig[25], orig[26],
         orig[27], orig[28], orig[29], orig[30], orig[31],
         _ptr_or_null(adj[0]), _ptr_or_null(g_dp_signed),
         _ptr_or_null(adj[2]), _ptr_or_null(adj[3]),
         _ptr_or_null(adj[7]), _ptr_or_null(adj[8]),
         adj[32], _ptr_or_null(adj[33]),
         np.int32(ncol), np.int32(nlay),
         np.int32(orig[36]), np.int32(orig[37]), np.int32(orig[38]),
         np.int32(orig[39]), np.int32(orig[40]), np.int32(orig[41]),
         np.int32(orig[42]), np.int32(orig[43]), np.int32(orig[44]),
         np.int32(orig[45]), np.int32(orig[46]), np.int32(orig[47])),
    )
    if g_dp_signed is not None:
        nlev_tot = ncol * (nlay + 1)
        mod.get_function("rrtmgp_gas_plev_scatter")(
            ((nlev_tot + 255) // 256,), (256,),
            (g_dp_signed, adj[1], np.int32(ncol), np.int32(nlay)),
        )


# 12. rrtmgp_cloud_optics (rrtmgp_cloud.cu) — BOTH LW (073) and SW (079)!
def adj_rrtmgp_cloud_optics(grid, block, orig, adj):
    ncell = int(orig[13])
    threads = 256
    mod = _get_mod("rrtmgp_simple_adj.cu")
    mod.get_function("rrtmgp_cloud_optics_adj")(
        ((ncell + threads - 1) // threads,), (threads,),
        (orig[0], orig[1], orig[2], orig[3],
         orig[4], orig[5], orig[6], orig[7], orig[8], orig[9],
         _ptr_or_null(adj[0]), _ptr_or_null(adj[1]),
         _ptr_or_null(adj[2]), _ptr_or_null(adj[3]),
         adj[10], adj[11], adj[12],
         np.int32(ncell), np.int32(orig[14]), np.int32(orig[15]),
         np.int32(orig[16]), np.int32(orig[17]),
         np.float32(orig[18]), np.float32(orig[19]),
         np.float32(orig[20]), np.float32(orig[21])),
    )


# 13. rrtmgp_mcica_maxran (rrtmgp_mcica.cu) — discrete 0/1 Monte Carlo mask; seeds held (zero grad a.e.)
def adj_rrtmgp_mcica_maxran(grid, block, orig, adj):
    return None


# 14. rrtmgp_lw_noscat_pair (rrtmgp_rte_default.cu)
def adj_rrtmgp_lw_noscat_pair(grid, block, orig, adj):
    ncol = int(orig[10])
    nlay = int(orig[11])
    ngpt = int(orig[12])
    gpt0 = int(orig[13])
    gpt_tile = int(orig[14])
    top_at_1 = int(orig[15])
    pk_on = int(orig[47])
    mod = _get_mod("rrtmgp_rte_adj.cu", (f"-DRRTMGP_MAX_LAYERS={max(64, nlay)}",))
    # Note: when pk_on > 0, args[1..3] are dummy pointers aliased to args[0] (tau)!
    g_lay_s = _ptr_or_null(None if pk_on else adj[1])
    g_lev_s = _ptr_or_null(None if pk_on else adj[2])
    g_sfc_s = _ptr_or_null(None if pk_on else adj[3])
    mod.get_function("rrtmgp_lw_noscat_pair_adj")(
        (ncol,), (gpt_tile,),
        (orig[0], orig[1], orig[2], orig[3], orig[4], orig[5],
         adj[6], adj[7], adj[8], adj[9],
         _ptr_or_null(adj[0]), g_lay_s, g_lev_s, g_sfc_s,
         _ptr_or_null(adj[4]), _ptr_or_null(adj[5]),
         np.int32(ncol), np.int32(nlay), np.int32(ngpt),
         np.int32(gpt0), np.int32(gpt_tile), np.int32(top_at_1),
         orig[16], orig[17], orig[19], orig[20],
         np.int32(orig[21]), np.int32(orig[22]), np.int32(orig[23]),
         _ptr_or_null(adj[16]), _ptr_or_null(adj[17]),
         orig[24], orig[25], orig[26], orig[27], orig[28],
         orig[29], orig[30], orig[31], orig[32], orig[33],
         orig[34], orig[35], orig[36], orig[37], orig[38], orig[39], orig[40],
         np.int32(orig[41]), np.int32(orig[42]), np.int32(orig[43]),
         np.int32(orig[44]), np.int32(orig[45]), np.int32(orig[46]), np.int32(pk_on),
         _ptr_or_null(adj[25]), _ptr_or_null(adj[26]), _ptr_or_null(adj[27]),
         _ptr_or_null(adj[28]), _ptr_or_null(adj[32]), _ptr_or_null(adj[33])),
    )


# 15. rrtmgp_store_model_flux_pair (rrtmgp_cloud.cu) — BOTH LW (076) and SW (083)!
def adj_rrtmgp_store_model_flux_pair(grid, block, orig, adj):
    ncol = int(orig[5])
    source_nlev = int(orig[6])
    model_nlev = int(orig[7])
    apply_daylight = int(orig[8])
    n = ncol * model_nlev
    threads = 256
    mod = _get_mod("rrtmgp_simple_adj.cu")
    mod.get_function("rrtmgp_store_model_flux_pair_adj")(
        ((n + threads - 1) // threads,), (threads,),
        (orig[2], _ptr_or_null(adj[0]), _ptr_or_null(adj[1]),
         adj[3], adj[4],
         np.int32(ncol), np.int32(source_nlev), np.int32(model_nlev),
         np.int32(apply_daylight)),
    )


# 16. rrtmgp_append_profile_fp32 (rrtmgp_cloud.cu)
def adj_rrtmgp_append_profile_fp32(grid, block, orig, adj):
    ncol = int(orig[15])
    model_nlay = int(orig[16])
    upper_nlay = int(orig[17])
    spc, spl = _adj_strides_2d(adj[5], int(orig[18]), int(orig[19]))
    sec, sel = _adj_strides_2d(adj[6], int(orig[20]), int(orig[21]))
    stc, stl = _adj_strides_2d(adj[7], int(orig[22]), int(orig[23]))
    sic, sil = _adj_strides_2d(adj[8], int(orig[24]), int(orig[25]))
    sqc, sql = _adj_strides_2d(adj[9], int(orig[26]), int(orig[27]))
    mod = _get_mod("rrtmgp_simple_adj.cu")
    threads = 128
    mod.get_function("rrtmgp_append_profile_fp32_adj")(
        ((ncol + threads - 1) // threads,), (threads,),
        (_ptr_or_null(adj[0]), _ptr_or_null(adj[1]), _ptr_or_null(adj[2]),
         _ptr_or_null(adj[3]), _ptr_or_null(adj[4]),
         _ptr_or_null(adj[5]), _ptr_or_null(adj[6]), _ptr_or_null(adj[7]),
         _ptr_or_null(adj[8]), _ptr_or_null(adj[9]),
         adj[10], adj[11], adj[12], adj[13], adj[14],
         np.int32(ncol), np.int32(model_nlay), np.int32(upper_nlay),
         spc, spl, sec, sel, stc, stl, sic, sil, sqc, sql),
    )


# 17. rrtmgp_prepare_sw_inputs (rrtmgp_cloud.cu)
def adj_rrtmgp_prepare_sw_inputs(grid, block, orig, adj):
    ncol = int(orig[6])
    ngpt = int(orig[7])
    nlay = int(orig[8])
    mod = _get_mod("rrtmgp_simple_adj.cu")
    mod.get_function("rrtmgp_prepare_sw_inputs_adj_col")(
        ((ncol + 127) // 128,), (128,),
        (_ptr_or_null(adj[0]), _ptr_or_null(adj[2]), adj[3], adj[5],
         np.int32(ncol), np.int32(ngpt), np.int32(nlay)),
    )
    mod.get_function("rrtmgp_prepare_sw_inputs_adj_gpt")(
        ((ngpt + 63) // 64,), (64,),
        (_ptr_or_null(adj[1]), adj[4], np.int32(ncol), np.int32(ngpt)),
    )


# 18. rrtmgp_sw_2stream_pair (rrtmgp_rte_default.cu)
def adj_rrtmgp_sw_2stream_pair(grid, block, orig, adj):
    ncol = int(orig[11])
    nlay = int(orig[12])
    ngpt = int(orig[13])
    gpt0 = int(orig[14])
    gpt_tile = int(orig[15])
    mod = _get_mod("rrtmgp_rte_adj.cu", (f"-DRRTMGP_MAX_LAYERS={max(64, nlay)}",))
    mod.get_function("rrtmgp_sw_2stream_pair_adj")(
        (ncol,), (gpt_tile,),
        (orig[0], orig[1], orig[2], orig[3], orig[4], orig[5],
         adj[6], adj[7], adj[8], adj[9], adj[10],
         _ptr_or_null(adj[0]), _ptr_or_null(adj[1]), _ptr_or_null(adj[2]),
         _ptr_or_null(adj[3]), _ptr_or_null(adj[4]), _ptr_or_null(adj[5]),
         np.int32(ncol), np.int32(nlay), np.int32(ngpt),
         np.int32(gpt0), np.int32(gpt_tile),
         orig[16], orig[17], orig[18], orig[19], orig[20],
         np.int32(orig[21]), np.int32(orig[22]), np.float32(orig[23]),
         _ptr_or_null(adj[16]), _ptr_or_null(adj[17]), _ptr_or_null(adj[18])),
    )


ADJOINT_REGISTRY = {
    "rad_zero_outputs": adj_rad_zero_outputs,
    "phys_rrtm_radupdate": adj_phys_rrtm_radupdate,
    "sol_update_nmmb": adj_sol_update_nmmb,
    "rrtmgp_validate_call": adj_rrtmgp_validate_call,
    "cupy_interp": adj_cupy_interp,
    "rrtmgp_append_lw_profile": adj_rrtmgp_append_lw_profile,
    "rrtmgp_clear_upper_layers": adj_rrtmgp_clear_upper_layers,
    "rrtmgp_solver_temperatures": adj_rrtmgp_solver_temperatures,
    "rrtmgp_interpolation_prepass": adj_rrtmgp_interpolation_prepass,
    "rrtmgp_gas_vmr_fill": adj_rrtmgp_gas_vmr_fill,
    "rrtmgp_gas_optics": adj_rrtmgp_gas_optics,
    "rrtmgp_cloud_optics": adj_rrtmgp_cloud_optics,
    "rrtmgp_mcica_maxran": adj_rrtmgp_mcica_maxran,
    "rrtmgp_lw_noscat_pair": adj_rrtmgp_lw_noscat_pair,
    "rrtmgp_store_model_flux_pair": adj_rrtmgp_store_model_flux_pair,
    "rrtmgp_append_profile_fp32": adj_rrtmgp_append_profile_fp32,
    "rrtmgp_prepare_sw_inputs": adj_rrtmgp_prepare_sw_inputs,
    "rrtmgp_sw_2stream_pair": adj_rrtmgp_sw_2stream_pair,
}


# =============================================================================
# PART 2: EXACT END-TO-END `phys_rad_driver_vjp` (SEAM + ALL  RRTMGP KERNELS)
# =============================================================================

def _interface_temperatures_vjp(play, plev, tlay, g_tlev, g_play, g_plev, g_tlay):
    """Exact FP64 reverse-mode VJP of gpuwm.core.rrtmgp._interface_temperatures."""
    pl = play.astype(cp.float64)
    pe = plev.astype(cp.float64)
    tl = tlay.astype(cp.float64)

    # Bottom boundary: tlev[:, 0] = tl[:, 0] + (pe[:, 0] - pl[:, 0]) * (tl[:, 1] - tl[:, 0]) / (pl[:, 1] - pl[:, 0])
    g0 = g_tlev[:, 0]
    dp0 = pl[:, 1] - pl[:, 0]
    dt0 = tl[:, 1] - tl[:, 0]
    num0 = pe[:, 0] - pl[:, 0]
    frac0 = num0 / dp0
    slope0 = dt0 / dp0
    g_tlay[:, 0] += g0 * (1.0 - frac0)
    g_tlay[:, 1] += g0 * frac0
    g_plev[:, 0] += g0 * slope0
    g_play[:, 0] += g0 * (slope0 * (frac0 - 1.0))
    g_play[:, 1] += g0 * (-slope0 * frac0)

    # Top boundary: tlev[:, -1] = tl[:, -1] + (pe[:, -1] - pl[:, -1]) * (tl[:, -1] - tl[:, -2]) / (pl[:, -1] - pl[:, -2])
    gm = g_tlev[:, -1]
    dpm = pl[:, -1] - pl[:, -2]
    dtm = tl[:, -1] - tl[:, -2]
    numm = pe[:, -1] - pl[:, -1]
    fracm = numm / dpm
    slopem = dtm / dpm
    g_tlay[:, -1] += gm * (1.0 + fracm)
    g_tlay[:, -2] += gm * (-fracm)
    g_plev[:, -1] += gm * slopem
    g_play[:, -1] += gm * (-slopem * (1.0 + fracm))
    g_play[:, -2] += gm * (slopem * fracm)

    # Interior: tlev[:, 1:-1] = (pl0*tl0*(pe1 - pl1) + pl1*tl1*(pl0 - pe1)) / (pe1 * (pl0 - pl1))
    gi = g_tlev[:, 1:-1]
    pl0 = pl[:, :-1]
    pl1 = pl[:, 1:]
    tl0 = tl[:, :-1]
    tl1 = tl[:, 1:]
    pe1 = pe[:, 1:-1]
    dpl = pl0 - pl1
    den = pe1 * dpl
    num = pl0 * tl0 * (pe1 - pl1) + pl1 * tl1 * (pl0 - pe1)
    val = num / den
    g_num = gi / den
    g_den = -gi * val / den

    g_tlay[:, :-1] += g_num * (pl0 * (pe1 - pl1))
    g_tlay[:, 1:]  += g_num * (pl1 * (pl0 - pe1))
    g_play[:, :-1] += g_num * (tl0 * (pe1 - pl1) + pl1 * tl1) + g_den * pe1
    g_play[:, 1:]  += g_num * (-pl0 * tl0 + tl1 * (pl0 - pe1)) - g_den * pe1
    g_plev[:, 1:-1] += g_num * (pl0 * tl0 - pl1 * tl1) + g_den * dpl


def _cal_cldfra1_vjp(qv, qc, qi, qs, tlay, play, *, f_qi: bool, f_qs: bool, mp_physics: int,
                     g_cldfra, g_qv, g_qc, g_qi, g_qs, g_tlay, g_play):
    """Exact FP64 reverse-mode VJP of gpuwm.core.rrtmgp.cal_cldfra1."""
    qv64 = qv.astype(cp.float64)
    qc64 = qc.astype(cp.float64)
    qi64 = qi.astype(cp.float64)
    qs64 = qs.astype(cp.float64)
    t64 = tlay.astype(cp.float64)
    p64 = play.astype(cp.float64)

    qcldmin = 1.0e-12
    svpt0 = 273.15
    tc = t64 - svpt0
    a_w, b_w = 17.2693882, 35.86
    a_i, b_i = 21.8745584, 7.66
    esw = 610.78 * cp.exp(a_w * tc / (t64 - b_w))
    esi = 610.78 * cp.exp(a_i * tc / (t64 - b_i))
    desw_dt = esw * a_w * (svpt0 - b_w) / ((t64 - b_w) ** 2)
    desi_dt = esi * a_i * (svpt0 - b_i) / ((t64 - b_i) ** 2)

    ep2 = 287.0 / 461.6
    qvsw = ep2 * esw / (p64 - esw)
    qvsi = ep2 * esi / (p64 - esi)

    if f_qi and f_qs:
        qcld = qi64 + qc64 + qs64
        safe_q = cp.maximum(qcld, qcldmin)
        weight = cp.where(qcld < qcldmin, 0.0, (qi64 + qs64) / safe_q)
    elif f_qi:
        qcld = qi64 + qc64
        safe_q = cp.maximum(qcld, qcldmin)
        weight = cp.where(qcld < qcldmin, 0.0, qi64 / safe_q)
        if mp_physics in (5, 15):
            weight = cp.where(qcld < qcldmin, 0.0, cp.where(tc < -40.0, 1.0, weight))
    else:
        qcld = qc64
        weight = cp.where(qcld < qcldmin, 0.0, cp.where(t64 > svpt0, 0.0, 1.0))

    qvs_weight = (1.0 - weight) * qvsw + weight * qvsi
    rhum = qv64 / qvs_weight
    subsat_raw = qvs_weight - qv64
    subsat = cp.maximum(1.0e-10, subsat_raw)
    subsat_p = cp.power(subsat, 0.49)
    arg_raw = -100.0 * qcld / subsat_p
    arg = cp.maximum(-6.9, arg_raw)
    exp_arg = cp.exp(arg)
    rhum_c = cp.maximum(1.0e-10, rhum)
    rhum_p = cp.power(rhum_c, 0.25)
    frac_raw = rhum_p * (1.0 - exp_arg)

    active = (qcld >= qcldmin) & (rhum < 1.0) & (frac_raw >= 0.01)
    g_frac = cp.where(active, g_cldfra, 0.0)

    g_rhum_c = g_frac * (0.25 * rhum_p / rhum_c) * (1.0 - exp_arg)
    g_rhum = cp.where(rhum > 1.0e-10, g_rhum_c, 0.0)
    g_arg = g_frac * rhum_p * (-exp_arg)
    g_arg_raw = cp.where(arg_raw > -6.9, g_arg, 0.0)

    g_qcld = g_arg_raw * (-100.0 / subsat_p)
    g_subsat = g_arg_raw * (49.0 * qcld / (subsat_p * subsat))
    g_subsat_raw = cp.where(subsat_raw > 1.0e-10, g_subsat, 0.0)

    g_qv += g_rhum / qvs_weight - g_subsat_raw
    g_qvs_w = g_rhum * (-rhum / qvs_weight) + g_subsat_raw

    g_weight = g_qvs_w * (qvsi - qvsw)
    g_qvsw = g_qvs_w * (1.0 - weight)
    g_qvsi = g_qvs_w * weight

    if f_qi and f_qs:
        g_qc += g_qcld
        g_qi += g_qcld
        g_qs += g_qcld
        w_act = qcld >= qcldmin
        inv_q2 = cp.where(w_act, 1.0 / (safe_q * safe_q), 0.0)
        g_qi += g_weight * qc64 * inv_q2
        g_qs += g_weight * qc64 * inv_q2
        g_qc += g_weight * (-(qi64 + qs64)) * inv_q2
    elif f_qi:
        g_qc += g_qcld
        g_qi += g_qcld
        w_act = (qcld >= qcldmin) & ((tc >= -40.0) if (mp_physics in (5, 15)) else True)
        inv_q2 = cp.where(w_act, 1.0 / (safe_q * safe_q), 0.0)
        g_qi += g_weight * qc64 * inv_q2
        g_qc += g_weight * (-qi64) * inv_q2
    else:
        g_qc += g_qcld

    # qvsw = ep2 * esw / (p - esw)
    denom_w = p64 - esw
    denom_i = p64 - esi
    g_esw = g_qvsw * (ep2 * p64 / (denom_w * denom_w))
    g_esi = g_qvsi * (ep2 * p64 / (denom_i * denom_i))
    g_play += g_qvsw * (-qvsw / denom_w) + g_qvsi * (-qvsi / denom_i)
    g_tlay += g_esw * desw_dt + g_esi * desi_dt


def _hydrometeor_paths_vjp(plev, qc, qi, qs, cldfra, *, scheme: str,
                           g_clwp, g_ciwp, g_plev, g_qc, g_qi, g_qs, g_cldfra):
    """Exact FP64 reverse-mode VJP of hydrometeor_paths for ferrier/kessler/gsfcgce."""
    pe = plev.astype(cp.float64)
    dp_raw = pe[:, 1:] - pe[:, :-1]
    dp = cp.abs(dp_raw)
    sgn = cp.where(dp_raw >= 0.0, 1.0, -1.0)
    scale = 1000.0 / 9.80665
    mass_path = dp * scale
    cf64 = cldfra.astype(cp.float64)
    incloud = cp.maximum(0.01, cf64)
    qc64 = qc.astype(cp.float64)
    qi64 = qi.astype(cp.float64)
    qs64 = qs.astype(cp.float64)

    g_qc += g_clwp * (mass_path / incloud)
    g_qfrozen = g_ciwp * (mass_path / incloud)
    g_qi += g_qfrozen
    g_qs += g_qfrozen
    g_mass = (g_clwp * qc64 + g_ciwp * (qi64 + qs64)) / incloud
    g_incloud = -(g_clwp * qc64 * mass_path + g_ciwp * (qi64 + qs64) * mass_path) / (incloud * incloud)
    g_cldfra += cp.where(cf64 > 0.01, g_incloud, 0.0)
    g_dp_signed = g_mass * scale * sgn
    g_plev[:, 1:]  += g_dp_signed
    g_plev[:, :-1] -= g_dp_signed


def phys_rad_driver_vjp(ctx_before, adj_st: dict[str, cp.ndarray], mcica_seed_override=None,
                        consistent_mcica_cldfra: bool = True, expect: Optional[dict] = None):
    """Exact reverse-mode VJP of the entire unmodified `phys_rad_driver.run(ctx)` unit.

    Composes all real `rrtmgp_*.cu` adjoint kernels + exact Python/CuPy seam adjoints.
    Reads cotangents from outputs (`RSWTT`, `RLWTT`, `RSWIN`, `RSWOUT`, `RSWINC`, `RSWTOA`,
    `RLWIN`, `RLWTOA`, `SIGT4`, `CLDFRA`, `CFRACL`, `CFRACM`, `CFRACH`, `ACFRST`, `ACFRCV`, `CZMEAN`),
    accumulates exact gradients into inputs (`T`, `Q`, `PD`, `QC`, `QR`, `QS`, `QI`, `QG`,
    `TSKIN`, `ALBEDO`, `EPSR`), and zeroes overwritten output adjoints!
    """
    from gpuwm.core import constants as gconst
    from gpuwm.core.kernels import get_kernel
    from gpuwm.core.rrtmgp import (
        DTYPE,
        MCICA_PERMUTESEED_LW,
        MCICA_PERMUTESEED_SW,
        RRTMGP_TOA_PRESSURE_PA,
        FusedCloudOptics,
        PlanckInputs,
        _above_model_rows,
        _append_profile_fields,
        _clear_upper_fields,
        _cloud_optics,
        _expand_band_to_gpoint,
        _fused_cloud_args,
        _gas_optics,
        _interface_temperatures,
        _interpolation_metadata,
        _lw_rte,
        _mcica_cloud_masks,
        _planck_solver_args,
        _prepare_sw_inputs,
        _radiation_reads_nonnegative,
        _rte_gpt_tile,
        _rte_kernel,
        _rte_launch,
        _solar_source_device,
        _solver_temperature_profile,
        _store_model_flux_pair,
        _surface_emissivity_bands,
        _sw_rte,
        _trace_vmr_device,
        cal_cldfra1,
        cloud_optics,
        cloud_optics_scheme,
        hydrometeor_paths,
        mcica_cloud_masks,
        rrtmgp_above_model_layer_counts,
        scheme_has_snow_species,
        scheme_is_ice_active,
    )
    from namgpu.physics.driver.phys_rad_driver import clock_jdat
    from namgpu.physics.rrtmgp.rrtmgp_call import (
        PTOPC_DEFAULT_PA,
        STBOLT,
        WRF_MP,
        _czmean,
        _scheme,
    )
    from namgpu.physics.rrtm import phys_rrtm_radupdate as _radupd

    cfg, st, g = ctx_before.cfg, ctx_before.st, ctx_before.grid
    im, jm, lm = int(g.im), int(g.jm), int(g.lm)
    ny, nx, nz = jm, im, lm
    ncol = ny * nx
    nts = int(ctx_before.ntimestep_rad)
    dt = float(ctx_before.dt or cfg.dt)
    nrads, nradl = int(cfg.nrads), int(cfg.nradl)
    lsswr = (nts % nrads == 0)
    lslwr = (nts % nradl == 0)
    if not (lsswr or lslwr):
        return

    # -------------------------------------------------------------------------
    # STEP 0: Helper to fetch/zero output cotangents cleanly
    # -------------------------------------------------------------------------
    def get_adj(name: str, shape):
        a = adj_st.get(name)
        if a is None:
            return cp.zeros(shape, dtype=cp.float64)
        return a

    def take_overwritten(name: str, shape):
        a = adj_st.get(name)
        if a is None:
            return cp.zeros(shape, dtype=cp.float64)
        out = a.copy()
        a.fill(0.0)
        return out

    # Read scalar SOLCON (time/date-only; run on a scratch copy or use cached/computed solcon)
    jdat = clock_jdat(ctx_before)
    dtsw = nrads * dt
    # Compute SOLCON without mutating ctx_before.st (or check cached rrtm_call_flags if matching)
    cached_flags = ctx_before.tables.get("rrtm_call_flags")
    if cached_flags is not None and cached_flags.get("ntimestep") == nts and "solcon" in cached_flags:
        solcon = float(cached_flags["solcon"])
    else:
        import os
        from namgpu.steps.drv_physics_initialize import FIX_DIR
        fix = str(getattr(ctx_before, "fix_dir", None) or os.environ.get("NAMGPU_FIX_DIR") or FIX_DIR)
        cwd = os.getcwd()
        os.chdir(fix)
        try:
            out_upd = _radupd.run(ctx_before, jdat=jdat, dtsw=dtsw, dtx=dt, lssw=lsswr)
            solcon = float(out_upd["SOLCON"])
        finally:
            os.chdir(cwd)

    # -------------------------------------------------------------------------
    # STEP 1: Forward Replay of Seam Inputs & RRTMGP Intermediates (using  unmodified kernels!)
    # -------------------------------------------------------------------------
    f32 = cp.float32
    mp = str(cfg.microphysics).strip()
    mp_physics = WRF_MP[mp]
    scheme_name = cloud_optics_scheme(mp_physics)
    ice_active = scheme_is_ice_active(scheme_name)
    snow_species = scheme_has_snow_species(scheme_name)

    pd = st["PD"]
    sgml2 = cp.asarray(st["SGML2"], dtype=f32).reshape(lm, 1, 1)
    dsg2 = cp.asarray(st["DSG2"], dtype=f32).reshape(lm, 1, 1)
    pdsg1 = cp.asarray(np.asarray(g.pdsg1, np.float32)).reshape(lm, 1, 1)
    psgml1 = cp.asarray(np.asarray(g.psgml1, np.float32)).reshape(lm, 1, 1)
    pt = f32(g.pt)

    p_lay_td = sgml2 * pd[None] + psgml1
    p_lay = p_lay_td[::-1]
    dp_td = pdsg1 + dsg2 * pd[None]
    p_int_td = cp.empty((lm + 1, jm, im), dtype=f32)
    p_int_td[0] = pt
    p_int_td[1:] = pt + cp.cumsum(dp_td, axis=0)
    p_int = p_int_td[::-1]

    t_bu = st["T"][::-1]
    q_bu = st["Q"][::-1]
    qv_bu = q_bu / (f32(1.0) - q_bu)
    qc_bu = st["QC"][::-1]

    frozen_names = [nm for nm in ("QS", "QI", "QG")
                    if st.fields.get(nm) is not None and tuple(st.fields[nm].shape) == (lm, jm, im)]
    frozen_td = None
    for nm in frozen_names:
        arr = st.fields[nm]
        frozen_td = arr.copy() if frozen_td is None else frozen_td + arr
    qi_bu = frozen_td[::-1]
    qs_bu = cp.zeros_like(qc_bu)

    def to_cols(a):
        return cp.ascontiguousarray(a.reshape(a.shape[0], ncol).T)

    play = to_cols(p_lay)
    plev_raw = to_cols(p_int)
    plev = plev_raw.copy()
    plev[:, -1] = cp.maximum(plev[:, -1], DTYPE(RRTMGP_TOA_PRESSURE_PA))
    tlay = to_cols(t_bu)
    qv = _radiation_reads_nonnegative(to_cols(qv_bu))
    qc_cols = _radiation_reads_nonnegative(to_cols(qc_bu))
    qi_cols = _radiation_reads_nonnegative(to_cols(qi_bu))
    qs_cols = _radiation_reads_nonnegative(to_cols(qs_bu))
    tsfc = cp.ascontiguousarray(st["TSKIN"].reshape(-1), dtype=f32)
    albedo_surface = cp.ascontiguousarray(st["ALBEDO"].reshape(-1), dtype=f32)
    emiss_in = cp.ascontiguousarray(st["EPSR"], dtype=f32)

    p_top = float(pt)
    profile_p_top = max(p_top, RRTMGP_TOA_PRESSURE_PA)
    uniform_top = bool(cp.all(plev[:, -1] == plev[0, -1]))
    tlev = _interface_temperatures(play, plev, tlay)

    cldfra = cal_cldfra1(
        qv, qc_cols, qi_cols, qs_cols, tlay, play,
        f_qc=True, f_qi=ice_active, f_qs=snow_species, mp_physics=mp_physics,
    )
    paths = hydrometeor_paths(
        plev, qc_cols, None, qi_cols, qs_cols,
        microphysics=scheme_name, cldfra=cldfra, validate=False,
    )

    lat = cp.rad2deg(cp.asarray(st["GLAT"], dtype=f32))
    lon = cp.rad2deg(cp.asarray(st["GLON"], dtype=f32))
    scheme_obj = _scheme(ctx_before, lat, lon, lslwr, lsswr)
    elapsed = float(ctx_before.ntimestep) * dt
    valid_time = scheme_obj.start_time + timedelta(seconds=elapsed)
    czmean = _czmean(scheme_obj, valid_time, dtsw)
    scheme_obj._nmmb_czmean = czmean
    scheme_obj._nmmb_solcon = solcon

    emiss_bands = _surface_emissivity_bands(emiss_in, scheme_obj.lw_tables, ny, nx, validate=False)
    lw_upper, sw_upper = rrtmgp_above_model_layer_counts(profile_p_top, pressure_floor=RRTMGP_TOA_PRESSURE_PA)

    # -------------------------------------------------------------------------
    # Seed the output cotangents and reverse the post-processing (`rrtmgp_call.py`)
    # -------------------------------------------------------------------------
    # Overwritten outputs (read cotangents & zero them!)
    g_cldfra_td = take_overwritten("CLDFRA", (lm, jm, im))
    g_cfracl = take_overwritten("CFRACL", (jm, im))
    g_cfracm = take_overwritten("CFRACM", (jm, im))
    g_cfrach = take_overwritten("CFRACH", (jm, im))
    _ = take_overwritten("CZMEAN", (jm, im))  # CZMEAN depends only on GLAT/GLON/time

    # Accumulated cloud diagnostics (INOUT: read cotangents, DO NOT zero!)
    g_acfrst = get_adj("ACFRST", (jm, im))
    g_acfrcv = get_adj("ACFRCV", (jm, im))
    cuppt_pos = (st["CUPPT"] > f32(0.0))

    # Reverse cloud band diagnostics (lines 222-242 of rrtmgp_call.py)
    cld_td = cldfra.reshape(ny, nx, nz).transpose(2, 0, 1)[::-1]
    mismatch: dict[str, int] = {}

    def _check(name, replayed, start=None, stop=None):
        if expect is None or name not in expect:
            return
        want = expect[name].reshape(-1)[start:stop] if start is not None else expect[name]
        got = cp.ascontiguousarray(replayed.reshape(want.shape).astype(want.dtype))
        want = cp.ascontiguousarray(want)
        n = int(cp.count_nonzero(got.view(cp.uint8) != want.view(cp.uint8)))
        if n:
            mismatch[name] = mismatch.get(name, 0) + n

    _check("CLDFRA", cld_td)
    ptopc = None
    tbl = ctx_before.tables.get("rrtm_init")
    if tbl is not None and "ptopc" in tbl:
        ptopc = cp.asnumpy(tbl["ptopc"]).astype(np.float64)
        if not np.all(np.isfinite(ptopc)) or ptopc.max() <= 0:
            ptopc = None
    if ptopc is None:
        ptopc = np.asarray(PTOPC_DEFAULT_PA)
    band_ranges = ((ptopc[1], 2.0e5), (ptopc[2], ptopc[1]), (-1.0, ptopc[2]))
    bands = []
    band_masks = []
    for lo_p, hi_p in band_ranges:
        m = (p_lay_td > f32(lo_p)) & (p_lay_td <= f32(hi_p))
        band_masks.append(m)
        bands.append(cp.max(cp.where(m, cld_td, f32(0.0)), axis=0))

    b0, b1, b2 = (b.astype(cp.float64) for b in bands)
    g_tot = g_acfrst + cp.where(cuppt_pos, g_acfrcv, 0.0)
    g_bands = [
        g_cfracl + g_tot * (1.0 - b1) * (1.0 - b2),
        g_cfracm + g_tot * (1.0 - b0) * (1.0 - b2),
        g_cfrach + g_tot * (1.0 - b0) * (1.0 - b1),
    ]
    for m, bval, gb in zip(band_masks, bands, g_bands):
        vals = cp.where(m, cld_td, f32(0.0))
        is_max = m & (vals == bval[None, :, :]) & (bval[None, :, :] > f32(0.0))
        cnt = cp.sum(is_max, axis=0)
        w = cp.where(is_max & (cnt[None, :, :] > 0), 1.0 / cp.maximum(cnt[None, :, :], 1), 0.0)
        g_cldfra_td += w * gb[None, :, :]

    # Convert g_cldfra_td -> bottom-up (ncol, nz)
    g_cldfra = cp.ascontiguousarray(g_cldfra_td[::-1].reshape(nz, ncol).T)

    # LW & SW output cotangents
    g_lw_up = cp.zeros((ncol, nz + 1), dtype=cp.float64)
    g_lw_dn = cp.zeros((ncol, nz + 1), dtype=cp.float64)
    g_lw_up_toa = cp.zeros((ncol,), dtype=cp.float64)
    g_sw_up = cp.zeros((ncol, nz + 1), dtype=cp.float64)
    g_sw_dn = cp.zeros((ncol, nz + 1), dtype=cp.float64)
    g_swdnbc = cp.zeros((ncol,), dtype=cp.float64)
    g_swupt = cp.zeros((ncol,), dtype=cp.float64)

    g_plev_total = cp.zeros((ncol, nz + 1), dtype=cp.float64)
    g_play_total = cp.zeros((ncol, nz), dtype=cp.float64)
    g_tlay_total = cp.zeros((ncol, nz), dtype=cp.float64)
    g_tlev_total = cp.zeros((ncol, nz + 1), dtype=cp.float64)
    g_qv_total = cp.zeros((ncol, nz), dtype=cp.float64)
    g_tsfc_total = cp.zeros((ncol,), dtype=cp.float64)
    g_albedo_total = cp.zeros((ncol,), dtype=cp.float64)
    g_emiss_total = cp.zeros((ncol,), dtype=cp.float64)
    g_clwp_total = cp.zeros((ncol, nz), dtype=cp.float64)
    g_ciwp_total = cp.zeros((ncol, nz), dtype=cp.float64)
    g_reliq_total = cp.zeros((ncol, nz), dtype=cp.float64)
    g_dgice_total = cp.zeros((ncol, nz), dtype=cp.float64)

    # SIGT4 = STBOLT * T[lm-1]**4
    if lslwr:
        g_sigt4 = take_overwritten("SIGT4", (jm, im))
        tl_sfc = st["T"][lm - 1].astype(cp.float64)
        if "T" in adj_st and adj_st["T"] is not None:
            adj_st["T"][lm - 1] += g_sigt4 * (4.0 * float(STBOLT) * tl_sfc * tl_sfc * tl_sfc)
        g_rlwtt_td = take_overwritten("RLWTT", (lm, jm, im))
        g_rlwin = take_overwritten("RLWIN", (jm, im))
        g_rlwtoa = take_overwritten("RLWTOA", (jm, im))
        g_lw_dn[:, 0] += g_rlwin.reshape(-1)
        g_lw_up_toa += g_rlwtoa.reshape(-1)
        g_rthratenlw = cp.ascontiguousarray(g_rlwtt_td[::-1].reshape(nz, ncol).T)
    else:
        g_rthratenlw = None

    if lsswr:
        g_rswtt_td = take_overwritten("RSWTT", (lm, jm, im))
        g_rswin = take_overwritten("RSWIN", (jm, im))
        g_rswout = take_overwritten("RSWOUT", (jm, im))
        g_rswinc = take_overwritten("RSWINC", (jm, im))
        g_rswtoa = take_overwritten("RSWTOA", (jm, im))
        # RSWIN = sw_dn[:, 0]; RSWOUT = swdown - gsw = sw_up[:, 0]; RSWINC = swdnbc; RSWTOA = swupt
        g_sw_dn[:, 0] += g_rswin.reshape(-1)
        g_sw_up[:, 0] += g_rswout.reshape(-1)
        g_swdnbc += g_rswinc.reshape(-1)
        g_swupt += g_rswtoa.reshape(-1)
        g_rthratensw = cp.ascontiguousarray(g_rswtt_td[::-1].reshape(nz, ncol).T)
    else:
        g_rthratensw = None

    # Helper to reverse theta_heating(flux_up, flux_dn, plev) -> g_flux_up, g_flux_dn, g_plev
    g_over_cp = float(DTYPE(gconst.G / gconst.CP))
    dp_col_raw = plev[:, 1:].astype(cp.float64) - plev[:, :-1].astype(cp.float64)
    dp_col = cp.abs(dp_col_raw)
    dp_col_sgn = cp.where(dp_col_raw >= 0.0, 1.0, -1.0)

    def _reverse_theta_heating(flux_up_mod, flux_dn_mod, g_rate, g_fup, g_fdn):
        # rate = (G/CP) * ((fdn[:,1:]-fup[:,1:]) - (fdn[:,:-1]-fup[:,:-1])) / dp
        net_dn = flux_dn_mod.astype(cp.float64) - flux_up_mod.astype(cp.float64)
        conv = net_dn[:, 1:] - net_dn[:, :-1]
        g_conv = g_rate * (g_over_cp / dp_col)
        g_dp = -g_rate * (g_over_cp * conv / (dp_col * dp_col))
        g_fdn[:, 1:]  += g_conv
        g_fdn[:, :-1] -= g_conv
        g_fup[:, 1:]  -= g_conv
        g_fup[:, :-1] += g_conv
        g_dp_s = g_dp * dp_col_sgn
        g_plev_total[:, 1:]  += g_dp_s
        g_plev_total[:, :-1] -= g_dp_s

    # -------------------------------------------------------------------------
    # STEP 3: LW CHUNK LOOP (Forward chunk -> Reverse through  adjoint kernels!)
    # -------------------------------------------------------------------------
    if lslwr:
        lw_tables = scheme_obj.lw_tables
        lw_cld_tables = scheme_obj.lw_cloud_tables
        d_lw = lw_tables.to_device()
        dc_lw = lw_cld_tables.to_device()
        lw_trace = tuple(
            (int(lw_tables.gas_index[gas]), float(val))
            for gas, val in scheme_obj.trace_vmr.items()
            if lw_tables.gas_index.get(gas) is not None
        )
        lw_trace_idx, lw_trace_val = _trace_vmr_device(lw_trace, xp=cp)

        for start in range(0, ncol, scheme_obj.column_chunk):
            sl = slice(start, min(start + scheme_obj.column_chunk, ncol))
            c_ncol = sl.stop - sl.start

            # --- Forward LW chunk ---
            play_c, plev_c, tlay_c, tlev_c, qv_c = (
                play[sl], plev[sl], tlay[sl], tlev[sl], qv[sl]
            )
            if lw_upper > 0:
                rows_lw = _above_model_rows("lw", lw_upper, profile_p_top, RRTMGP_TOA_PRESSURE_PA, xp=cp)
                plev_row, play_row, climo_top, climo_upper = rows_lw
                up_play = cp.broadcast_to(play_row, (c_ncol, lw_upper))
                up_plev = cp.broadcast_to(plev_row, (c_ncol, lw_upper))
                up_tlay = cp.broadcast_to(climo_top, (c_ncol, 1))
                up_tlev = cp.broadcast_to(climo_upper, (c_ncol, lw_upper))
                up_qv = cp.broadcast_to(qv_c[:, -1:], (c_ncol, lw_upper))
                prof_out = _append_profile_fields(
                    (play_c, plev_c, tlay_c, tlev_c, qv_c),
                    (up_play, up_plev, up_tlay, up_tlev, up_qv),
                    xp=cp, derive_lw_temperature=True,
                )
                lw_play, lw_plev, lw_tlay_64, lw_tlev_64, lw_qv = prof_out
                lw_nlay = nz + lw_upper
                lw_tlay = cp.empty((c_ncol, lw_nlay), dtype=DTYPE)
                lw_tlev = cp.empty((c_ncol, lw_nlay + 1), dtype=DTYPE)
                get_kernel("rrtmgp_cloud", "rrtmgp_solver_temperatures")(
                    ((c_ncol * (lw_nlay + 1) + 255) // 256,), (256,),
                    (lw_tlay_64, lw_tlev_64, lw_tlay, lw_tlev, np.int32(c_ncol), np.int32(lw_nlay)),
                )
                clr_out = _clear_upper_fields(
                    (paths.clwp[sl], paths.ciwp[sl], paths.reliq[sl], paths.dgice[sl], cldfra[sl]),
                    lw_upper, xp=cp,
                )
                lw_clwp, lw_ciwp, lw_reliq, lw_dgice, lw_cldfra = clr_out
            else:
                lw_play, lw_plev, lw_tlay, lw_tlev, lw_qv = play_c, plev_c, tlay_c, tlev_c, qv_c
                lw_nlay = nz
                lw_clwp, lw_ciwp, lw_reliq, lw_dgice, lw_cldfra = (
                    paths.clwp[sl], paths.ciwp[sl], paths.reliq[sl], paths.dgice[sl], cldfra[sl]
                )

            meta_lw = _interpolation_metadata(lw_tables, lw_play, lw_tlay, validate=False)
            logp_lw = cp.log(lw_play).ravel()
            o3_idx_lw = cp.searchsorted(scheme_obj._ozone_logp, logp_lw, side="right")
            o3_lw = cp.interp(logp_lw, scheme_obj._ozone_logp, scheme_obj._ozone_vmr)
            vmr_lw = cp.empty((c_ncol, lw_nlay, lw_tables.ngas + 1), dtype=DTYPE)
            ncells_lw = c_ncol * lw_nlay
            get_kernel("rrtmgp_gas", "rrtmgp_gas_vmr_fill")(
                ((ncells_lw * (lw_tables.ngas + 1) + 255) // 256,), (256,),
                (lw_qv, o3_lw, lw_trace_idx, lw_trace_val, vmr_lw,
                 DTYPE(0.028964 / 0.018016),
                 np.int32(lw_tables.gas_index["h2o"]),
                 np.int32(lw_tables.gas_index["o3"]),
                 np.int32(len(lw_trace)), np.int32(ncells_lw),
                 np.int32(lw_tables.ngas + 1)),
            )
            gas_lw = _gas_optics(lw_tables, lw_play, lw_plev, lw_tlay, vmr_lw,
                                 metadata=meta_lw, validate=False, zero_g_sentinel=True,
                                 compute_col_dry=False)
            cld_lw = cloud_optics(lw_cld_tables, lw_clwp, lw_ciwp, lw_reliq, lw_dgice)
            # McICA mask (honor seed override if provided)
            if mcica_seed_override is not None and "lw_mask" in mcica_seed_override:
                mask_lw = mcica_seed_override["lw_mask"][sl]
            else:
                seed_play = lw_play
                if mcica_seed_override is not None and "lw_play" in mcica_seed_override:
                    seed_play = mcica_seed_override["lw_play"][sl]
                mask_lw = mcica_cloud_masks(seed_play, lw_cldfra, lw_tables.ngpt,
                                            MCICA_PERMUTESEED_LW, validate=False)
            emiss_gpt = _expand_band_to_gpoint(emiss_bands[sl], lw_tables, "surface emissivity")
            planck_in = PlanckInputs(
                tables=lw_tables, play=lw_play, plev=lw_plev, tlay=lw_tlay, tlev=lw_tlev,
                tsfc=tsfc[sl], vmr=vmr_lw, metadata=meta_lw,
            )
            fused_lw = FusedCloudOptics(tables=lw_tables, cloud=cld_lw, mask=mask_lw)
            flux_lw, clear_lw = _lw_rte(
                gas_lw.tau, None, None, None, emiss_gpt, top_at_1=False,
                out=None, incident_out=None, fused_cloud=fused_lw,
                planck=planck_in, planck_staged=True, with_clear=True,
            )
            lw_up_mod = cp.empty((c_ncol, nz + 1), dtype=DTYPE)
            lw_dn_mod = cp.empty((c_ncol, nz + 1), dtype=DTYPE)
            _store_model_flux_pair(flux_lw.flux_up, flux_lw.flux_dn, nz, lw_up_mod, lw_dn_mod, xp=cp)
            _check("RLWIN", lw_dn_mod[:, 0], sl.start, sl.stop)

            # Reverse theta_heating for this chunk
            g_fup_mod = g_lw_up[sl].copy()
            g_fdn_mod = g_lw_dn[sl].copy()
            # Accumulate heating-rate gradients into g_fup_mod, g_fdn_mod, and g_plev_total[sl]
            net_dn = lw_dn_mod.astype(cp.float64) - lw_up_mod.astype(cp.float64)
            conv = net_dn[:, 1:] - net_dn[:, :-1]
            dp_c = dp_col[sl]
            g_rate_c = g_rthratenlw[sl]
            g_conv = g_rate_c * (g_over_cp / dp_c)
            g_dp = -g_rate_c * (g_over_cp * conv / (dp_c * dp_c))
            g_fdn_mod[:, 1:]  += g_conv
            g_fdn_mod[:, :-1] -= g_conv
            g_fup_mod[:, 1:]  -= g_conv
            g_fup_mod[:, :-1] += g_conv
            g_dp_s = g_dp * dp_col_sgn[sl]
            g_plev_total[sl, 1:]  += g_dp_s
            g_plev_total[sl, :-1] -= g_dp_s

            # --- Reverse LW chunk through  adjoint kernels ---
            lw_nlev = lw_nlay + 1
            g_flw_up = cp.zeros((c_ncol, lw_nlev), dtype=cp.float64)
            g_flw_dn = cp.zeros((c_ncol, lw_nlev), dtype=cp.float64)
            g_clw_up = cp.zeros((c_ncol, lw_nlev), dtype=cp.float64)
            g_clw_dn = cp.zeros((c_ncol, lw_nlev), dtype=cp.float64)
            # 1. rrtmgp_store_model_flux_pair_adj + lw_up_toa
            adj_rrtmgp_store_model_flux_pair(
                None, None,
                [flux_lw.flux_up, flux_lw.flux_dn, flux_lw.flux_up, lw_up_mod, lw_dn_mod,
                 np.int32(c_ncol), np.int32(lw_nlev), np.int32(nz + 1), np.int32(0)],
                [g_flw_up, g_flw_dn, None, g_fup_mod, g_fdn_mod, None, None, None, None],
            )
            g_flw_up[:, -1] += g_lw_up_toa[sl]

            # 2. rrtmgp_lw_noscat_pair_adj (all g-point tiles in REVERSE order!)
            fz_args = _fused_cloud_args(fused_lw, gas_lw.tau, c_ncol, lw_nlay, lw_tables.ngpt)
            pk_args = _planck_solver_args(planck_in, gas_lw.tau, c_ncol, lw_nlay, lw_tables.ngpt)
            pk_args = pk_args[:-1] + (np.int32(2),)
            stage_lw = _rte_kernel("rrtmgp_lw_noscat", lw_nlay)
            tile_lw = _rte_gpt_tile(stage_lw, c_ncol, lw_tables.ngpt, fold=True, longwave=True)
            inc_lw = cp.zeros((c_ncol, lw_tables.ngpt), dtype=DTYPE)

            g_tau_lw = cp.zeros_like(gas_lw.tau, dtype=cp.float64)
            g_emiss_gpt = cp.zeros_like(emiss_gpt, dtype=cp.float64)
            g_cld_tau_lw = cp.zeros_like(cld_lw.tau, dtype=cp.float64)
            g_cld_ssa_lw = cp.zeros_like(cld_lw.ssa, dtype=cp.float64)
            g_cld_asy_lw = cp.zeros_like(cld_lw.g, dtype=cp.float64)
            g_lw_tlay = cp.zeros_like(lw_tlay, dtype=cp.float64)
            g_lw_tlev = cp.zeros_like(lw_tlev, dtype=cp.float64)
            g_lw_tsfc = cp.zeros((c_ncol,), dtype=cp.float64)
            g_vmr_lw = cp.zeros_like(vmr_lw, dtype=cp.float64)
            g_ftemp_lw = cp.zeros_like(meta_lw.ftemp, dtype=cp.float64)
            g_fpress_lw = cp.zeros_like(meta_lw.fpress, dtype=cp.float64)

            tiles_lw = list(range(0, lw_tables.ngpt, tile_lw))
            for gpt0 in reversed(tiles_lw):
                orig_lw = [
                    gas_lw.tau, gas_lw.tau, gas_lw.tau, gas_lw.tau, emiss_gpt, inc_lw,
                    flux_lw.flux_up, flux_lw.flux_dn, clear_lw.flux_up, clear_lw.flux_dn,
                    np.int32(c_ncol), np.int32(lw_nlay), np.int32(lw_tables.ngpt),
                    np.int32(gpt0), np.int32(tile_lw), np.int32(0),
                ] + list(fz_args) + list(pk_args)
                adj_lw = [None] * len(orig_lw)
                adj_lw[0] = g_tau_lw
                adj_lw[4] = g_emiss_gpt
                adj_lw[6] = g_flw_up
                adj_lw[7] = g_flw_dn
                adj_lw[8] = g_clw_up
                adj_lw[9] = g_clw_dn
                adj_lw[16] = g_cld_tau_lw
                adj_lw[17] = g_cld_ssa_lw
                adj_lw[25] = g_lw_tlay
                adj_lw[26] = g_lw_tlev
                adj_lw[27] = g_lw_tsfc
                adj_lw[28] = g_vmr_lw
                adj_lw[32] = g_ftemp_lw
                adj_lw[33] = g_fpress_lw
                adj_rrtmgp_lw_noscat_pair(None, None, orig_lw, adj_lw)

            g_emiss_total[sl] += cp.sum(g_emiss_gpt, axis=1)
            g_tsfc_total[sl] += g_lw_tsfc

            # 3. rrtmgp_cloud_optics_adj (LW)
            g_lw_clwp = cp.zeros_like(lw_clwp, dtype=cp.float64)
            g_lw_ciwp = cp.zeros_like(lw_ciwp, dtype=cp.float64)
            g_lw_reliq = cp.zeros_like(lw_reliq, dtype=cp.float64)
            g_lw_dgice = cp.zeros_like(lw_dgice, dtype=cp.float64)
            adj_rrtmgp_cloud_optics(
                None, None,
                [lw_clwp, lw_ciwp, lw_reliq, lw_dgice,
                 dc_lw.extliq, dc_lw.ssaliq, dc_lw.asyliq,
                 dc_lw.extice, dc_lw.ssaice, dc_lw.asyice,
                 cld_lw.tau, cld_lw.ssa, cld_lw.g,
                 np.int32(ncells_lw), np.int32(lw_cld_tables.nband),
                 np.int32(lw_cld_tables.extliq.shape[0]),
                 np.int32(lw_cld_tables.extice.shape[0]),
                 np.int32(lw_cld_tables.extice.shape[2]),
                 DTYPE(lw_cld_tables.radliq_lwr), DTYPE(lw_cld_tables.liq_step_size),
                 DTYPE(lw_cld_tables.diamice_lwr), DTYPE(lw_cld_tables.ice_step_size)],
                [g_lw_clwp, g_lw_ciwp, g_lw_reliq, g_lw_dgice,
                 None, None, None, None, None, None,
                 g_cld_tau_lw, g_cld_ssa_lw, g_cld_asy_lw] + [None] * 9,
            )

            # 4. rrtmgp_gas_optics_adj (LW)
            g_lw_play = cp.zeros_like(lw_play, dtype=cp.float64)
            g_lw_plev = cp.zeros_like(lw_plev, dtype=cp.float64)
            dummy_ray = cp.empty((1,), dtype=DTYPE)
            orig_gas_lw = [
                lw_play, lw_plev, lw_tlay, vmr_lw,
                meta_lw.iatm, meta_lw.jt, meta_lw.jp, meta_lw.ftemp, meta_lw.fpress,
                d_lw.vmr_ref, d_lw.flavor, d_lw.gpoint_flavor, d_lw.kmajor,
                d_lw.kminor_lower, d_lw.kminor_upper,
                d_lw.minor_limits_gpt_lower, d_lw.minor_limits_gpt_upper,
                d_lw.minor_scales_with_density_lower, d_lw.minor_scales_with_density_upper,
                d_lw.scale_by_complement_lower, d_lw.scale_by_complement_upper,
                d_lw.idx_minor_lower, d_lw.idx_minor_upper,
                d_lw.idx_minor_scaling_lower, d_lw.idx_minor_scaling_upper,
                d_lw.kminor_start_lower, d_lw.kminor_start_upper,
                d_lw.minor_gpt_start_lower, d_lw.minor_gpt_list_lower,
                d_lw.minor_gpt_start_upper, d_lw.minor_gpt_list_upper,
                dummy_ray, gas_lw.tau, dummy_ray,
                np.int32(c_ncol), np.int32(lw_nlay), np.int32(lw_tables.ngas),
                np.int32(lw_tables.nflav), np.int32(lw_tables.ngpt),
                np.int32(lw_tables.ntemp), np.int32(lw_tables.npres),
                np.int32(lw_tables.neta),
                np.int32(lw_tables.kminor_lower.shape[2]),
                np.int32(lw_tables.kminor_upper.shape[2]),
                np.int32(lw_tables.gas_index["h2o"]), np.int32(0),
                np.int32(lw_tables.minor_limits_gpt_lower.shape[0]),
                np.int32(lw_tables.minor_limits_gpt_upper.shape[0]),
            ]
            adj_gas_lw = [None] * len(orig_gas_lw)
            adj_gas_lw[0] = g_lw_play
            adj_gas_lw[1] = g_lw_plev
            adj_gas_lw[2] = g_lw_tlay
            adj_gas_lw[3] = g_vmr_lw
            adj_gas_lw[7] = g_ftemp_lw
            adj_gas_lw[8] = g_fpress_lw
            adj_gas_lw[32] = g_tau_lw
            adj_rrtmgp_gas_optics(None, None, orig_gas_lw, adj_gas_lw)

            # 5. rrtmgp_gas_vmr_fill_adj + cupy_interp_adj + log(play) adj
            g_lw_qv = cp.zeros_like(lw_qv, dtype=cp.float64)
            g_o3_lw = cp.zeros_like(o3_lw, dtype=cp.float64)
            adj_rrtmgp_gas_vmr_fill(
                None, None,
                [lw_qv, o3_lw, lw_trace_idx, lw_trace_val, vmr_lw,
                 DTYPE(0.028964 / 0.018016),
                 np.int32(lw_tables.gas_index["h2o"]),
                 np.int32(lw_tables.gas_index["o3"]),
                 np.int32(len(lw_trace)), np.int32(ncells_lw),
                 np.int32(lw_tables.ngas + 1)],
                [g_lw_qv, g_o3_lw, None, None, g_vmr_lw, None, None, None, None, None, None],
            )
            g_logp_lw = cp.zeros_like(logp_lw, dtype=cp.float64)
            adj_cupy_interp(
                None, None,
                [logp_lw, o3_idx_lw, scheme_obj._ozone_logp, scheme_obj._ozone_vmr,
                 int(scheme_obj._ozone_logp.size), scheme_obj._ozone_vmr[0], scheme_obj._ozone_vmr[-1], o3_lw],
                [g_logp_lw, None, None, None, None, None, None, g_o3_lw],
            )
            g_lw_play += g_logp_lw.reshape(lw_play.shape) / lw_play.astype(cp.float64)

            # 6. rrtmgp_interpolation_prepass_adj
            adj_rrtmgp_interpolation_prepass(
                None, None,
                [lw_play, lw_tlay, d_lw.press_ref, d_lw.temp_ref,
                 DTYPE(lw_tables.press_ref_trop),
                 meta_lw.iatm, meta_lw.jt, meta_lw.jp, meta_lw.ftemp, meta_lw.fpress,
                 np.int32(ncells_lw), np.int32(lw_tables.ntemp), np.int32(lw_tables.npres)],
                [g_lw_play, g_lw_tlay, None, None, None, None, None, None,
                 g_ftemp_lw, g_fpress_lw, None, None, None],
            )

            # 7. rrtmgp_solver_temperatures_adj + rrtmgp_clear_upper_layers_adj + rrtmgp_append_lw_profile_adj
            if lw_upper > 0:
                g_lw_tlay_64 = cp.zeros_like(lw_tlay_64, dtype=cp.float64)
                g_lw_tlev_64 = cp.zeros_like(lw_tlev_64, dtype=cp.float64)
                adj_rrtmgp_solver_temperatures(
                    None, None,
                    [lw_tlay_64, lw_tlev_64, lw_tlay, lw_tlev, np.int32(c_ncol), np.int32(lw_nlay)],
                    [g_lw_tlay_64, g_lw_tlev_64, g_lw_tlay, g_lw_tlev, None, None],
                )
                g_lw_cldfra = cp.zeros_like(lw_cldfra, dtype=cp.float64)
                adj_rrtmgp_clear_upper_layers(
                    None, None,
                    [paths.clwp[sl], paths.ciwp[sl], paths.reliq[sl], paths.dgice[sl], cldfra[sl],
                     lw_clwp, lw_ciwp, lw_reliq, lw_dgice, lw_cldfra,
                     np.int32(c_ncol), np.int32(nz), np.int32(lw_nlay)],
                    [g_clwp_total[sl], g_ciwp_total[sl], g_reliq_total[sl], g_dgice_total[sl], g_cldfra[sl],
                     g_lw_clwp, g_lw_ciwp, g_lw_reliq, g_lw_dgice, g_lw_cldfra,
                     None, None, None],
                )
                g_up_qv_lw = cp.zeros((c_ncol, lw_upper), dtype=cp.float64)
                adj_rrtmgp_append_lw_profile(
                    None, None,
                    [play_c, plev_c, tlay_c, tlev_c, qv_c,
                     up_play, up_plev, up_tlay, up_tlev, up_qv,
                     lw_play, lw_plev, lw_tlay_64, lw_tlev_64, lw_qv,
                     np.int32(c_ncol), np.int32(nz), np.int32(lw_upper),
                     np.int32(0), np.int32(1), np.int32(0), np.int32(1),
                     np.int32(0), np.int32(1), np.int32(0), np.int32(1),
                     np.int32(lw_upper), np.int32(1)],
                    [g_play_total[sl], g_plev_total[sl], g_tlay_total[sl], g_tlev_total[sl], g_qv_total[sl],
                     None, None, None, None, g_up_qv_lw,
                     g_lw_play, g_lw_plev, g_lw_tlay_64, g_lw_tlev_64, g_lw_qv] + [None] * 13,
                )
                # up_qv was broadcast from qv_c[:, -1:]
                g_qv_total[sl, -1] += cp.sum(g_up_qv_lw, axis=1)
            else:
                g_clwp_total[sl] += g_lw_clwp
                g_ciwp_total[sl] += g_lw_ciwp
                g_reliq_total[sl] += g_lw_reliq
                g_dgice_total[sl] += g_lw_dgice
                g_play_total[sl] += g_lw_play
                g_plev_total[sl] += g_lw_plev
                g_tlay_total[sl] += g_lw_tlay
                g_tlev_total[sl] += g_lw_tlev
                g_qv_total[sl] += g_lw_qv

    # -------------------------------------------------------------------------
    # STEP 4: SW CHUNK LOOP (Forward chunk -> Reverse through  adjoint kernels!)
    # -------------------------------------------------------------------------
    if lsswr:
        sw_tables = scheme_obj.sw_tables
        sw_cld_tables = scheme_obj.sw_cloud_tables
        d_sw = sw_tables.to_device()
        dc_sw = sw_cld_tables.to_device()
        sw_trace = tuple(
            (int(sw_tables.gas_index[gas]), float(val))
            for gas, val in scheme_obj.trace_vmr.items()
            if sw_tables.gas_index.get(gas) is not None
        )
        sw_trace_idx, sw_trace_val = _trace_vmr_device(sw_trace, xp=cp)

        mu_raw = czmean
        daylight = (mu_raw > DTYPE(0.0)).reshape(-1)
        mu = cp.where(daylight, mu_raw.reshape(-1), DTYPE(1.0))
        solar_dev = _solar_source_device(sw_tables)
        source_total = float(np.sum(np.asarray(sw_tables.solar_source, dtype=np.float64)))
        solar = solar_dev * DTYPE(solcon / source_total)

        sw_ncol = int(cp.count_nonzero(daylight))
        sw_columns = None
        if 0 < sw_ncol < ncol:
            sw_columns = cp.flatnonzero(daylight)

        for start in range(0, sw_ncol, scheme_obj.column_chunk):
            stop = min(start + scheme_obj.column_chunk, sw_ncol)
            sl = slice(start, stop) if sw_columns is None else sw_columns[start:stop]
            c_ncol = stop - start
            day_c = daylight[sl] if sw_columns is None else None

            play_c, plev_c, tlay_c, tlev_c, qv_c = (
                play[sl], plev[sl], tlay[sl], tlev[sl], qv[sl]
            )
            if sw_upper > 0:
                rows_sw = _above_model_rows("sw", sw_upper, profile_p_top, RRTMGP_TOA_PRESSURE_PA, xp=cp)
                plev_row, play_row, _, _ = rows_sw
                up_play = cp.broadcast_to(play_row, (c_ncol, sw_upper))
                up_plev = cp.broadcast_to(plev_row, (c_ncol, sw_upper))
                up_tlay = tlev_c[:, -1:]
                up_tlev = tlev_c[:, -1:]
                up_qv = cp.broadcast_to(qv_c[:, -1:], (c_ncol, sw_upper))
                prof_sw = _append_profile_fields(
                    (play_c, plev_c, tlay_c, tlev_c, qv_c),
                    (up_play, up_plev, up_tlay, up_tlev, up_qv),
                    xp=cp, derive_lw_temperature=False,
                )
                sw_play, sw_plev, sw_tlay, sw_tlev, sw_qv = prof_sw
                sw_nlay = nz + sw_upper
                clr_out = _clear_upper_fields(
                    (paths.clwp[sl], paths.ciwp[sl], paths.reliq[sl], paths.dgice[sl], cldfra[sl]),
                    sw_upper, xp=cp,
                )
                sw_clwp, sw_ciwp, sw_reliq, sw_dgice, sw_cldfra = clr_out
            else:
                sw_play, sw_plev, sw_tlay, sw_tlev, sw_qv = play_c, plev_c, tlay_c, tlev_c, qv_c
                sw_nlay = nz
                sw_clwp, sw_ciwp, sw_reliq, sw_dgice, sw_cldfra = (
                    paths.clwp[sl], paths.ciwp[sl], paths.reliq[sl], paths.dgice[sl], cldfra[sl]
                )

            meta_sw = _interpolation_metadata(sw_tables, sw_play, sw_tlay, validate=False)
            logp_sw = cp.log(sw_play).ravel()
            o3_idx_sw = cp.searchsorted(scheme_obj._ozone_logp, logp_sw, side="right")
            o3_sw = cp.interp(logp_sw, scheme_obj._ozone_logp, scheme_obj._ozone_vmr)
            vmr_sw = cp.empty((c_ncol, sw_nlay, sw_tables.ngas + 1), dtype=DTYPE)
            ncells_sw = c_ncol * sw_nlay
            get_kernel("rrtmgp_gas", "rrtmgp_gas_vmr_fill")(
                ((ncells_sw * (sw_tables.ngas + 1) + 255) // 256,), (256,),
                (sw_qv, o3_sw, sw_trace_idx, sw_trace_val, vmr_sw,
                 DTYPE(0.028964 / 0.018016),
                 np.int32(sw_tables.gas_index["h2o"]),
                 np.int32(sw_tables.gas_index["o3"]),
                 np.int32(len(sw_trace)), np.int32(ncells_sw),
                 np.int32(sw_tables.ngas + 1)),
            )
            gas_sw = _gas_optics(sw_tables, sw_play, sw_plev, sw_tlay, vmr_sw,
                                 metadata=meta_sw, validate=False, zero_g_sentinel=True,
                                 compute_col_dry=False)
            cld_sw = cloud_optics(sw_cld_tables, sw_clwp, sw_ciwp, sw_reliq, sw_dgice)
            if mcica_seed_override is not None and "sw_mask" in mcica_seed_override:
                mask_sw = mcica_seed_override["sw_mask"][sl]
            else:
                seed_play = sw_play
                if mcica_seed_override is not None and "sw_play" in mcica_seed_override:
                    seed_play = mcica_seed_override["sw_play"][sl]
                mask_sw = mcica_cloud_masks(seed_play, sw_cldfra, sw_tables.ngpt,
                                            MCICA_PERMUTESEED_SW, validate=False)
            alb_gpt, inc_gpt, mu_chunk = _prepare_sw_inputs(
                albedo_surface[sl], solar, mu[sl], sw_nlay, xp=cp,
            )
            fused_sw = FusedCloudOptics(tables=sw_tables, cloud=cld_sw, mask=mask_sw)
            flux_sw, clear_sw = _sw_rte(
                gas_sw.tau, gas_sw.ssa, None, mu_chunk, alb_gpt, alb_gpt, inc_gpt,
                top_at_1=False, out=None, fused_cloud=fused_sw, with_clear=True,
            )
            sw_up_mod = cp.empty((c_ncol, nz + 1), dtype=DTYPE)
            sw_dn_mod = cp.empty((c_ncol, nz + 1), dtype=DTYPE)
            _store_model_flux_pair(flux_sw.flux_up, flux_sw.flux_dn, nz, sw_up_mod, sw_dn_mod,
                                   daylight=day_c, xp=cp)
            _check("RSWIN", sw_dn_mod[:, 0], sl.start, sl.stop)

            # Reverse theta_heating for SW chunk
            g_fup_mod = g_sw_up[sl].copy()
            g_fdn_mod = g_sw_dn[sl].copy()
            net_dn = sw_dn_mod.astype(cp.float64) - sw_up_mod.astype(cp.float64)
            conv = net_dn[:, 1:] - net_dn[:, :-1]
            dp_c = dp_col[sl]
            g_rate_c = g_rthratensw[sl]
            g_conv = g_rate_c * (g_over_cp / dp_c)
            g_dp = -g_rate_c * (g_over_cp * conv / (dp_c * dp_c))
            g_fdn_mod[:, 1:]  += g_conv
            g_fdn_mod[:, :-1] -= g_conv
            g_fup_mod[:, 1:]  -= g_conv
            g_fup_mod[:, :-1] += g_conv
            g_dp_s = g_dp * dp_col_sgn[sl]
            g_plev_total[sl, 1:]  += g_dp_s
            g_plev_total[sl, :-1] -= g_dp_s

            # --- Reverse SW chunk through  adjoint kernels ---
            sw_nlev = sw_nlay + 1
            g_fsw_up = cp.zeros((c_ncol, sw_nlev), dtype=cp.float64)
            g_fsw_dn = cp.zeros((c_ncol, sw_nlev), dtype=cp.float64)
            g_fsw_dir = cp.zeros((c_ncol, sw_nlev), dtype=cp.float64)
            g_csw_up = cp.zeros((c_ncol, sw_nlev), dtype=cp.float64)
            g_csw_dn = cp.zeros((c_ncol, sw_nlev), dtype=cp.float64)

            adj_rrtmgp_store_model_flux_pair(
                None, None,
                [flux_sw.flux_up, flux_sw.flux_dn,
                 day_c if day_c is not None else flux_sw.flux_up,
                 sw_up_mod, sw_dn_mod,
                 np.int32(c_ncol), np.int32(sw_nlev), np.int32(nz + 1),
                 np.int32(day_c is not None)],
                [g_fsw_up, g_fsw_dn, None, g_fup_mod, g_fdn_mod, None, None, None, None],
            )
            # Boundary fluxes: swupt = flux_sw.flux_up[:, -1], swdnbc = clear_sw.flux_dn[:, 0]
            if day_c is not None:
                dm = day_c.astype(cp.float64)
                g_fsw_up[:, -1] += g_swupt[sl] * dm
                g_csw_dn[:, 0]  += g_swdnbc[sl] * dm
            else:
                g_fsw_up[:, -1] += g_swupt[sl]
                g_csw_dn[:, 0]  += g_swdnbc[sl]

            # 2. rrtmgp_sw_2stream_pair_adj (all g-point tiles in REVERSE order!)
            fz_args_sw = _fused_cloud_args(fused_sw, gas_sw.tau, c_ncol, sw_nlay, sw_tables.ngpt)
            stage_sw = _rte_kernel("rrtmgp_sw_2stream", sw_nlay)
            tile_sw = _rte_gpt_tile(stage_sw, c_ncol, sw_tables.ngpt, fold=True)

            g_tau_sw = cp.zeros_like(gas_sw.tau, dtype=cp.float64)
            g_ssa_sw = cp.zeros_like(gas_sw.ssa, dtype=cp.float64)
            g_mu_sw = cp.zeros_like(mu_chunk, dtype=cp.float64)
            g_alb_gpt = cp.zeros_like(alb_gpt, dtype=cp.float64)
            g_inc_gpt = cp.zeros_like(inc_gpt, dtype=cp.float64)
            g_cld_tau_sw = cp.zeros_like(cld_sw.tau, dtype=cp.float64)
            g_cld_ssa_sw = cp.zeros_like(cld_sw.ssa, dtype=cp.float64)
            g_cld_asy_sw = cp.zeros_like(cld_sw.g, dtype=cp.float64)

            tiles_sw = list(range(0, sw_tables.ngpt, tile_sw))
            for gpt0 in reversed(tiles_sw):
                orig_sw = [
                    gas_sw.tau, gas_sw.ssa, mu_chunk, alb_gpt, alb_gpt, inc_gpt,
                    flux_sw.flux_up, flux_sw.flux_dn, flux_sw.flux_dir,
                    clear_sw.flux_up, clear_sw.flux_dn,
                    np.int32(c_ncol), np.int32(sw_nlay), np.int32(sw_tables.ngpt),
                    np.int32(gpt0), np.int32(tile_sw),
                ] + list(fz_args_sw[:-1]) + [DTYPE(0.0)]
                adj_sw = [None] * len(orig_sw)
                adj_sw[0] = g_tau_sw
                adj_sw[1] = g_ssa_sw
                adj_sw[2] = g_mu_sw
                adj_sw[3] = g_alb_gpt
                adj_sw[4] = g_alb_gpt  # Aliased dir & dif!
                adj_sw[5] = g_inc_gpt
                adj_sw[6] = g_fsw_up
                adj_sw[7] = g_fsw_dn
                adj_sw[8] = g_fsw_dir
                adj_sw[9] = g_csw_up
                adj_sw[10] = g_csw_dn
                adj_sw[16] = g_cld_tau_sw
                adj_sw[17] = g_cld_ssa_sw
                adj_sw[18] = g_cld_asy_sw
                adj_rrtmgp_sw_2stream_pair(None, None, orig_sw, adj_sw)

            # 3. rrtmgp_prepare_sw_inputs_adj
            g_alb_c = cp.zeros((c_ncol,), dtype=cp.float64)
            adj_rrtmgp_prepare_sw_inputs(
                None, None,
                [albedo_surface[sl], solar, mu[sl], alb_gpt, inc_gpt, mu_chunk,
                 np.int32(c_ncol), np.int32(sw_tables.ngpt), np.int32(sw_nlay)],
                [g_alb_c, None, None, g_alb_gpt, g_inc_gpt, g_mu_sw, None, None, None],
            )
            g_albedo_total[sl] += g_alb_c

            # 4. rrtmgp_cloud_optics_adj (SW)
            g_sw_clwp = cp.zeros_like(sw_clwp, dtype=cp.float64)
            g_sw_ciwp = cp.zeros_like(sw_ciwp, dtype=cp.float64)
            g_sw_reliq = cp.zeros_like(sw_reliq, dtype=cp.float64)
            g_sw_dgice = cp.zeros_like(sw_dgice, dtype=cp.float64)
            adj_rrtmgp_cloud_optics(
                None, None,
                [sw_clwp, sw_ciwp, sw_reliq, sw_dgice,
                 dc_sw.extliq, dc_sw.ssaliq, dc_sw.asyliq,
                 dc_sw.extice, dc_sw.ssaice, dc_sw.asyice,
                 cld_sw.tau, cld_sw.ssa, cld_sw.g,
                 np.int32(ncells_sw), np.int32(sw_cld_tables.nband),
                 np.int32(sw_cld_tables.extliq.shape[0]),
                 np.int32(sw_cld_tables.extice.shape[0]),
                 np.int32(sw_cld_tables.extice.shape[2]),
                 DTYPE(sw_cld_tables.radliq_lwr), DTYPE(sw_cld_tables.liq_step_size),
                 DTYPE(sw_cld_tables.diamice_lwr), DTYPE(sw_cld_tables.ice_step_size)],
                [g_sw_clwp, g_sw_ciwp, g_sw_reliq, g_sw_dgice,
                 None, None, None, None, None, None,
                 g_cld_tau_sw, g_cld_ssa_sw, g_cld_asy_sw] + [None] * 9,
            )

            # 5. rrtmgp_gas_optics_adj (SW)
            g_sw_play = cp.zeros_like(sw_play, dtype=cp.float64)
            g_sw_plev = cp.zeros_like(sw_plev, dtype=cp.float64)
            g_sw_tlay = cp.zeros_like(sw_tlay, dtype=cp.float64)
            g_sw_tlev = cp.zeros_like(sw_tlev, dtype=cp.float64)
            g_vmr_sw = cp.zeros_like(vmr_sw, dtype=cp.float64)
            g_ftemp_sw = cp.zeros_like(meta_sw.ftemp, dtype=cp.float64)
            g_fpress_sw = cp.zeros_like(meta_sw.fpress, dtype=cp.float64)
            orig_gas_sw = [
                sw_play, sw_plev, sw_tlay, vmr_sw,
                meta_sw.iatm, meta_sw.jt, meta_sw.jp, meta_sw.ftemp, meta_sw.fpress,
                d_sw.vmr_ref, d_sw.flavor, d_sw.gpoint_flavor, d_sw.kmajor,
                d_sw.kminor_lower, d_sw.kminor_upper,
                d_sw.minor_limits_gpt_lower, d_sw.minor_limits_gpt_upper,
                d_sw.minor_scales_with_density_lower, d_sw.minor_scales_with_density_upper,
                d_sw.scale_by_complement_lower, d_sw.scale_by_complement_upper,
                d_sw.idx_minor_lower, d_sw.idx_minor_upper,
                d_sw.idx_minor_scaling_lower, d_sw.idx_minor_scaling_upper,
                d_sw.kminor_start_lower, d_sw.kminor_start_upper,
                d_sw.minor_gpt_start_lower, d_sw.minor_gpt_list_lower,
                d_sw.minor_gpt_start_upper, d_sw.minor_gpt_list_upper,
                d_sw.rayleigh, gas_sw.tau, gas_sw.ssa,
                np.int32(c_ncol), np.int32(sw_nlay), np.int32(sw_tables.ngas),
                np.int32(sw_tables.nflav), np.int32(sw_tables.ngpt),
                np.int32(sw_tables.ntemp), np.int32(sw_tables.npres),
                np.int32(sw_tables.neta),
                np.int32(sw_tables.kminor_lower.shape[2]),
                np.int32(sw_tables.kminor_upper.shape[2]),
                np.int32(sw_tables.gas_index["h2o"]), np.int32(1),
                np.int32(sw_tables.minor_limits_gpt_lower.shape[0]),
                np.int32(sw_tables.minor_limits_gpt_upper.shape[0]),
            ]
            adj_gas_sw = [None] * len(orig_gas_sw)
            adj_gas_sw[0] = g_sw_play
            adj_gas_sw[1] = g_sw_plev
            adj_gas_sw[2] = g_sw_tlay
            adj_gas_sw[3] = g_vmr_sw
            adj_gas_sw[7] = g_ftemp_sw
            adj_gas_sw[8] = g_fpress_sw
            adj_gas_sw[32] = g_tau_sw
            adj_gas_sw[33] = g_ssa_sw
            adj_rrtmgp_gas_optics(None, None, orig_gas_sw, adj_gas_sw)

            # 6. rrtmgp_gas_vmr_fill_adj + cupy_interp_adj + log(play) adj
            g_sw_qv = cp.zeros_like(sw_qv, dtype=cp.float64)
            g_o3_sw = cp.zeros_like(o3_sw, dtype=cp.float64)
            adj_rrtmgp_gas_vmr_fill(
                None, None,
                [sw_qv, o3_sw, sw_trace_idx, sw_trace_val, vmr_sw,
                 DTYPE(0.028964 / 0.018016),
                 np.int32(sw_tables.gas_index["h2o"]),
                 np.int32(sw_tables.gas_index["o3"]),
                 np.int32(len(sw_trace)), np.int32(ncells_sw),
                 np.int32(sw_tables.ngas + 1)],
                [g_sw_qv, g_o3_sw, None, None, g_vmr_sw, None, None, None, None, None, None],
            )
            g_logp_sw = cp.zeros_like(logp_sw, dtype=cp.float64)
            adj_cupy_interp(
                None, None,
                [logp_sw, o3_idx_sw, scheme_obj._ozone_logp, scheme_obj._ozone_vmr,
                 int(scheme_obj._ozone_logp.size), scheme_obj._ozone_vmr[0], scheme_obj._ozone_vmr[-1], o3_sw],
                [g_logp_sw, None, None, None, None, None, None, g_o3_sw],
            )
            g_sw_play += g_logp_sw.reshape(sw_play.shape) / sw_play.astype(cp.float64)

            # 7. rrtmgp_interpolation_prepass_adj
            adj_rrtmgp_interpolation_prepass(
                None, None,
                [sw_play, sw_tlay, d_sw.press_ref, d_sw.temp_ref,
                 DTYPE(sw_tables.press_ref_trop),
                 meta_sw.iatm, meta_sw.jt, meta_sw.jp, meta_sw.ftemp, meta_sw.fpress,
                 np.int32(ncells_sw), np.int32(sw_tables.ntemp), np.int32(sw_tables.npres)],
                [g_sw_play, g_sw_tlay, None, None, None, None, None, None,
                 g_ftemp_sw, g_fpress_sw, None, None, None],
            )

            # 8. rrtmgp_clear_upper_layers_adj + rrtmgp_append_profile_fp32_adj
            if sw_upper > 0:
                g_sw_cldfra = cp.zeros_like(sw_cldfra, dtype=cp.float64)
                g_clwp_c = cp.zeros((c_ncol, nz), dtype=cp.float64)
                g_ciwp_c = cp.zeros((c_ncol, nz), dtype=cp.float64)
                g_reliq_c = cp.zeros((c_ncol, nz), dtype=cp.float64)
                g_dgice_c = cp.zeros((c_ncol, nz), dtype=cp.float64)
                g_cf_c = cp.zeros((c_ncol, nz), dtype=cp.float64)
                adj_rrtmgp_clear_upper_layers(
                    None, None,
                    [paths.clwp[sl], paths.ciwp[sl], paths.reliq[sl], paths.dgice[sl], cldfra[sl],
                     sw_clwp, sw_ciwp, sw_reliq, sw_dgice, sw_cldfra,
                     np.int32(c_ncol), np.int32(nz), np.int32(sw_nlay)],
                    [g_clwp_c, g_ciwp_c, g_reliq_c, g_dgice_c, g_cf_c,
                     g_sw_clwp, g_sw_ciwp, g_sw_reliq, g_sw_dgice, g_sw_cldfra,
                     None, None, None],
                )
                g_clwp_total[sl] += g_clwp_c
                g_ciwp_total[sl] += g_ciwp_c
                g_reliq_total[sl] += g_reliq_c
                g_dgice_total[sl] += g_dgice_c
                g_cldfra[sl] += g_cf_c

                g_pl_c = cp.zeros((c_ncol, nz), dtype=cp.float64)
                g_pe_c = cp.zeros((c_ncol, nz + 1), dtype=cp.float64)
                g_tl_c = cp.zeros((c_ncol, nz), dtype=cp.float64)
                g_te_c = cp.zeros((c_ncol, nz + 1), dtype=cp.float64)
                g_qv_c = cp.zeros((c_ncol, nz), dtype=cp.float64)
                g_up_t = cp.zeros((c_ncol, sw_upper), dtype=cp.float64)
                g_up_qv_sw = cp.zeros((c_ncol, sw_upper), dtype=cp.float64)
                adj_rrtmgp_append_profile_fp32(
                    None, None,
                    [play_c, plev_c, tlay_c, tlev_c, qv_c,
                     up_play, up_plev, up_tlay, up_tlev, up_qv,
                     sw_play, sw_plev, sw_tlay, sw_tlev, sw_qv,
                     np.int32(c_ncol), np.int32(nz), np.int32(sw_upper),
                     np.int32(0), np.int32(1), np.int32(0), np.int32(1),
                     np.int32(sw_upper), np.int32(1), np.int32(sw_upper), np.int32(1),
                     np.int32(sw_upper), np.int32(1)],
                    [g_pl_c, g_pe_c, g_tl_c, g_te_c, g_qv_c,
                     None, None, g_up_t, g_up_t, g_up_qv_sw,
                     g_sw_play, g_sw_plev, g_sw_tlay, g_sw_tlev, g_sw_qv] + [None] * 13,
                )
                g_te_c[:, -1] += cp.sum(g_up_t, axis=1)
                g_qv_c[:, -1] += cp.sum(g_up_qv_sw, axis=1)
                g_play_total[sl] += g_pl_c
                g_plev_total[sl] += g_pe_c
                g_tlay_total[sl] += g_tl_c
                g_tlev_total[sl] += g_te_c
                g_qv_total[sl] += g_qv_c
            else:
                g_clwp_total[sl] += g_sw_clwp
                g_ciwp_total[sl] += g_sw_ciwp
                g_reliq_total[sl] += g_sw_reliq
                g_dgice_total[sl] += g_sw_dgice
                g_play_total[sl] += g_sw_play
                g_plev_total[sl] += g_sw_plev
                g_tlay_total[sl] += g_sw_tlay
                g_tlev_total[sl] += g_sw_tlev
                g_qv_total[sl] += g_sw_qv

    # -------------------------------------------------------------------------
    # STEP 5: Reverse hydrometeor_paths, cal_cldfra1, _interface_temperatures, & NMMB Seam!
    # -------------------------------------------------------------------------
    g_qc_cols = cp.zeros((ncol, nz), dtype=cp.float64)
    g_qi_cols = cp.zeros((ncol, nz), dtype=cp.float64)
    g_qs_cols = cp.zeros((ncol, nz), dtype=cp.float64)

    g_cldfra_hp = cp.zeros_like(g_cldfra) if consistent_mcica_cldfra else g_cldfra
    _hydrometeor_paths_vjp(
        plev, qc_cols, qi_cols, qs_cols, cldfra, scheme=scheme_name,
        g_clwp=g_clwp_total, g_ciwp=g_ciwp_total,
        g_plev=g_plev_total, g_qc=g_qc_cols, g_qi=g_qi_cols, g_qs=g_qs_cols,
        g_cldfra=g_cldfra_hp,
    )

    _cal_cldfra1_vjp(
        qv, qc_cols, qi_cols, qs_cols, tlay, play,
        f_qi=ice_active, f_qs=snow_species, mp_physics=mp_physics,
        g_cldfra=g_cldfra, g_qv=g_qv_total, g_qc=g_qc_cols, g_qi=g_qi_cols,
        g_qs=g_qs_cols, g_tlay=g_tlay_total, g_play=g_play_total,
    )

    _interface_temperatures_vjp(
        play, plev, tlay, g_tlev_total, g_play_total, g_plev_total, g_tlay_total,
    )

    # Clamp on plev[:, -1] = max(plev_raw[:, -1], RRTMGP_TOA_PRESSURE_PA)
    g_plev_total[:, -1] = cp.where(plev_raw[:, -1] >= DTYPE(RRTMGP_TOA_PRESSURE_PA), g_plev_total[:, -1], 0.0)

    # Back from (ncol, nz) bottom-up -> (lm, jm, im) top-down
    def cols_to_td(a):
        return a.T.reshape(a.shape[1], ny, nx)[::-1]

    g_p_lay_td = cols_to_td(g_play_total)
    g_p_int_td = cols_to_td(g_plev_total)
    g_T_td = cols_to_td(g_tlay_total)
    g_qv_td = cols_to_td(g_qv_total)
    g_qc_td = cols_to_td(g_qc_cols)
    g_qi_td = cols_to_td(g_qi_cols)

    if mismatch:
        raise RuntimeError(
            "namgpu.ad: the radiation adjoint's replay of the forward differs from what the forward wrote "
            f"(words differing: {mismatch}); the installed gpuwm radiation no longer matches the adjoint")

    # Accumulate into adj_st
    if adj_st.get("T") is not None:
        adj_st["T"] += g_T_td
    if adj_st.get("Q") is not None:
        q_td = st["Q"].astype(cp.float64)
        omq = 1.0 - q_td
        adj_st["Q"] += g_qv_td / (omq * omq)
    if adj_st.get("PD") is not None:
        g_dp_td = cp.cumsum(g_p_int_td[1:][::-1], axis=0)[::-1]
        adj_st["PD"] += cp.sum(
            g_p_lay_td * sgml2.astype(cp.float64) + g_dp_td * dsg2.astype(cp.float64),
            axis=0,
        )
    if adj_st.get("QC") is not None:
        adj_st["QC"] += g_qc_td
    for nm in frozen_names:
        if adj_st.get(nm) is not None:
            adj_st[nm] += g_qi_td
    if adj_st.get("TSKIN") is not None:
        adj_st["TSKIN"] += g_tsfc_total.reshape(ny, nx)
    if adj_st.get("ALBEDO") is not None:
        adj_st["ALBEDO"] += g_albedo_total.reshape(ny, nx)
    if adj_st.get("EPSR") is not None:
        adj_st["EPSR"] += g_emiss_total.reshape(ny, nx)
