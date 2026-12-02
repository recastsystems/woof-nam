// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family radiation.
// Derived from the forward kernels in namgpu/kernels/ (phys_rad_driver.cu, phys_rrtm_radupdate.cu, phys_rrtm_sol_update.cu).
// Forward lineage: RTE+RRTMGP (AER and contributors, BSD-3-Clause) as gpuwm.core.rrtmgp runs it, and the NAM radiation seam of namgpu/physics/rrtmgp; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// Exact Reverse-Mode Adjoints of RRTMGP RTE Solvers:
//   1) rrtmgp_lw_noscat_pair_adj (2-pass upward/downward all-sky + clear-sky LW solver + fused cloud + in-solver Planck)
//   2) rrtmgp_sw_2stream_pair_adj (delta-Eddington 2-stream adding all-sky + clear-sky SW solver + fused cloud)
// 1 block per column, blockDim.x = gpt_tile -> deterministic shared-memory reductions,
// no atomics, bitwise repeatable, FP64 accumulation!

#include "rrtmgp_planck_common_default.cuh"
#include "rrtmgp_planck_staged_default.cuh"

#ifndef RRTMGP_MAX_LAYERS
#define RRTMGP_MAX_LAYERS 128
#endif
#define MAX_LW_TILE 256
#define MAX_SW_TILE 64

// ============================================================================
// 1. LW No-Scattering Pair Adjoint Helpers
// ============================================================================
__device__ __forceinline__ double pk_interp_deriv(
    float t, int band, const float* table, int nplanck, int nband,
    float temp_min, float delta)
{
    const float val = __fdiv_rn(__fsub_rn(t, temp_min), delta);
    int idx = (int)truncf(val);
    idx = max(0, min(nplanck - 2, idx));
    const double lo = (double)table[idx * nband + band];
    const double hi = (double)table[(idx + 1) * nband + band];
    return (hi - lo) / (double)delta;
}

__device__ __forceinline__ void lw_layer_bwd(
    double tau_in, double lays, double lo, double hi,
    double d, double tau_thresh,
    double g_tr, double g_inc, double g_dec,
    double& g_tau, double& g_lays, double& g_lo, double& g_hi)
{
    const double path = tau_in * d;
    const double tr = exp(-path);
    double fact, dfact_dpath;
    if (path > tau_thresh) {
        fact = (1.0 - tr) / path - tr;
        dfact_dpath = (path * tr - (1.0 - tr)) / (path * path) + tr;
    } else {
        fact = path * (0.5 + path * (-1.0 / 3.0 + 0.125 * path));
        dfact_dpath = 0.5 + path * (-2.0 / 3.0 + 0.375 * path);
    }
    const double two_fact = 2.0 * fact;
    g_lays += two_fact * (g_inc + g_dec);
    g_hi   += g_inc * (1.0 - tr - two_fact);
    g_lo   += g_dec * (1.0 - tr - two_fact);
    const double g_fact = 2.0 * (g_inc * (lays - hi) + g_dec * (lays - lo));
    const double g_tr_tot = g_tr - g_inc * hi - g_dec * lo;
    const double g_path = -g_tr_tot * tr + g_fact * dfact_dpath;
    g_tau += g_path * d;
}

__device__ __forceinline__ void pk_fraction_bwd(
    int col, int lay, int gpt, int nlay, int ngas, int ngpt,
    int ntemp, int npres, int neta,
    const float* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const float* ftemp_meta, const float* fpress_meta,
    const float* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const float* planck_fraction,
    double g_pf,
    double& g_ft, double& g_fp,
    int& out_gas1, double& out_gv1, int& out_gas2, double& out_gv2)
{
    const int npressk = npres + 1;
    const int cell = col * nlay + lay;
    const int iatm = iatm_meta[cell];
    const int iflav = gpoint_flavor[iatm * ngpt + gpt];
    const int gas1 = flavor[iflav * 2];
    const int gas2 = flavor[iflav * 2 + 1];
    out_gas1 = gas1; out_gas2 = gas2;
    out_gv1 = 0.0; out_gv2 = 0.0;
    g_ft = 0.0; g_fp = 0.0;
    if (g_pf == 0.0) return;

    const int jt = jt_meta[cell];
    const int jp = jp_meta[cell];
    const double ft = (double)ftemp_meta[cell];
    const double fp = (double)fpress_meta[cell];
    const double amount1 = (gas1 == 0) ? 1.0 : (double)vmr[cell * (ngas + 1) + gas1];
    const double amount2 = (gas2 == 0) ? 1.0 : (double)vmr[cell * (ngas + 1) + gas2];
    const double tiny2 = 2.0 * 1.17549435e-38;

    for (int itemp = 0; itemp < 2; ++itemp) {
        const int jtr = jt + itemp;
        const double ratio = (double)vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr]
                           / (double)vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
        const double mix = amount1 + ratio * amount2;
        const double eta = (mix > tiny2) ? (amount1 / mix) : 0.5;
        const double loce = eta * (double)(neta - 1);
        const int je = min((int)loce, neta - 2);
        const double fe = loce - trunc(loce);
        const double wt = (itemp == 0) ? (1.0 - ft) : ft;
        const double omfp = 1.0 - fp;
        const double omfe = 1.0 - fe;

        const double p00 = (double)planck_fraction[rrtmgp_pk_km_index(jtr, je,     jp,     gpt, neta, npressk, ngpt)];
        const double p10 = (double)planck_fraction[rrtmgp_pk_km_index(jtr, je + 1, jp,     gpt, neta, npressk, ngpt)];
        const double p01 = (double)planck_fraction[rrtmgp_pk_km_index(jtr, je,     jp + 1, gpt, neta, npressk, ngpt)];
        const double p11 = (double)planck_fraction[rrtmgp_pk_km_index(jtr, je + 1, jp + 1, gpt, neta, npressk, ngpt)];

        const double g_w00 = g_pf * p00;
        const double g_w10 = g_pf * p10;
        const double g_w01 = g_pf * p01;
        const double g_w11 = g_pf * p11;

        const double g_wt = g_w00 * omfp * omfe + g_w10 * omfp * fe
                          + g_w01 * fp   * omfe + g_w11 * fp   * fe;
        g_ft += (itemp == 0) ? (-g_wt) : g_wt;
        g_fp += ((g_w01 - g_w00) * omfe + (g_w11 - g_w10) * fe) * wt;
        const double g_fe = ((g_w10 - g_w00) * omfp + (g_w11 - g_w01) * fp) * wt;

        if (mix > tiny2) {
            const double g_eta = g_fe * (double)(neta - 1);
            const double g_a1 = g_eta * (ratio * amount2) / (mix * mix);
            const double g_a2 = -g_eta * (amount1 * ratio) / (mix * mix);
            if (gas1 != 0) out_gv1 += g_a1;
            if (gas2 != 0) out_gv2 += g_a2;
        }
    }
}

// Launch: grid = (ncol,), block = (gpt_tile,)
extern "C" __global__ void rrtmgp_lw_noscat_pair_adj(
    const float* __restrict__ tau,
    const float* __restrict__ lay_source, const float* __restrict__ lev_source,
    const float* __restrict__ sfc_source, const float* __restrict__ sfc_emis,
    const float* __restrict__ incident_flux,
    // Adjoints of outputs (read, then zeroed if gpt0 == 0)
    double* __restrict__ g_part_up, double* __restrict__ g_part_dn,
    double* __restrict__ g_clr_up,  double* __restrict__ g_clr_dn,
    // Adjoints of primary inputs
    double* __restrict__ g_tau,
    double* __restrict__ g_lay_source, double* __restrict__ g_lev_source,
    double* __restrict__ g_sfc_source, double* __restrict__ g_sfc_emis,
    double* __restrict__ g_incident_flux,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1,
    // Fused cloud inputs & adjoints
    const float* __restrict__ fz_cld_tau, const float* __restrict__ fz_cld_ssa,
    const int* __restrict__ fz_gpt_bands, const unsigned char* __restrict__ fz_mask,
    int fz_nband, int fz_have_mask, int fz_on,
    double* __restrict__ g_fz_cld_tau, double* __restrict__ g_fz_cld_ssa,
    // In-solver Planck inputs & adjoints
    const float* __restrict__ pk_play, const float* __restrict__ pk_tlay,
    const float* __restrict__ pk_tlev, const float* __restrict__ pk_tsfc,
    const float* __restrict__ pk_vmr,
    const int* __restrict__ pk_iatm, const int* __restrict__ pk_jt,
    const int* __restrict__ pk_jp,
    const float* __restrict__ pk_ftemp, const float* __restrict__ pk_fpress,
    const float* __restrict__ pk_temp_ref, const float* __restrict__ pk_vmr_ref,
    const int* __restrict__ pk_flavor, const int* __restrict__ pk_gpoint_flavor,
    const int* __restrict__ pk_gpoint_bands, const float* __restrict__ pk_planck_fraction,
    const float* __restrict__ pk_totplnk,
    int pk_ngas, int pk_ntemp, int pk_npres, int pk_neta,
    int pk_nband, int pk_nplanck, int pk_on,
    double* __restrict__ g_pk_tlay, double* __restrict__ g_pk_tlev,
    double* __restrict__ g_pk_tsfc, double* __restrict__ g_pk_vmr,
    double* __restrict__ g_pk_ftemp, double* __restrict__ g_pk_fpress)
{
    const int col = blockIdx.x;
    const int gl = threadIdx.x;
    if (col >= ncol || nlay > RRTMGP_MAX_LAYERS) return;
    const int gpt = gpt0 + gl;
    const bool active = (gl < gpt_tile) && (gpt < ngpt);
    const int ntile = min(gpt_tile, ngpt - gpt0);

    const int nlev = nlay + 1;
    const int top = top_at_1 ? 0 : nlay;
    const int sfc = top_at_1 ? nlay : 0;
    const double d = 1.0 / 0.6096748751;
    const double pi = 3.14159265358979323846;
    const double tau_thresh = sqrt(sqrt(1.1920928955078125e-7));

    __shared__ double s_d0[MAX_LW_TILE];
    __shared__ double s_d1[MAX_LW_TILE];
    __shared__ double s_d2[MAX_LW_TILE];
    __shared__ double s_d3[MAX_LW_TILE];
    __shared__ int    s_i0[MAX_LW_TILE];
    __shared__ int    s_i1[MAX_LW_TILE];
    __shared__ int    s_band[MAX_LW_TILE];

    const int pk_band = (active && pk_on) ? pk_gpoint_bands[gpt] : 0;
    const int fz_b = (active && fz_on) ? fz_gpt_bands[gpt] : -1;
    if (gl < MAX_LW_TILE) s_band[gl] = fz_b;
    __syncthreads();

    const float pk_dpl = pk_on
        ? __fdiv_rn(__fsub_rn(pk_temp_ref[pk_ntemp - 1], pk_temp_ref[0]), (float)(pk_nplanck - 1))
        : 1.0f;
    const float pk_t0 = pk_on ? pk_temp_ref[0] : 0.0f;
    const int pk_sfc_lay = pk_on
        ? (pk_play[col * nlay] < pk_play[col * nlay + nlay - 1] ? nlay - 1 : 0)
        : 0;

    // Local forward buffers
    float tr_a[RRTMGP_MAX_LAYERS];
    float tr_c[RRTMGP_MAX_LAYERS];
    float dnv_arr[RRTMGP_MAX_LAYERS + 1];
    float dnv_c_arr[RRTMGP_MAX_LAYERS + 1];
    float upv_arr[RRTMGP_MAX_LAYERS + 1];
    float upv_c_arr[RRTMGP_MAX_LAYERS + 1];
    float pfrac_arr[RRTMGP_MAX_LAYERS];
    double g_pfrac[RRTMGP_MAX_LAYERS];
    double g_tr_a[RRTMGP_MAX_LAYERS];
    double g_tr_c[RRTMGP_MAX_LAYERS];
    double g_src_up_a[RRTMGP_MAX_LAYERS];
    double g_src_up_c[RRTMGP_MAX_LAYERS];

    if (active) {
        if (pk_on) {
            for (int l = 0; l < nlay; ++l) {
                pfrac_arr[l] = (pk_on == 2)
                    ? rrtmgp_pks_fraction_at(col, l, gpt, nlay, pk_ngas, ngpt,
                        pk_ntemp, pk_npres, pk_neta, pk_vmr, pk_iatm, pk_jt, pk_jp,
                        pk_ftemp, pk_fpress, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
                        pk_planck_fraction)
                    : rrtmgp_pk_fraction_at(col, l, gpt, nlay, pk_ngas, ngpt,
                        pk_ntemp, pk_npres, pk_neta, pk_vmr, pk_iatm, pk_jt, pk_jp,
                        pk_ftemp, pk_fpress, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
                        pk_planck_fraction);
                g_pfrac[l] = 0.0;
            }
        }

        // Forward downward pass
        float src_up_a[RRTMGP_MAX_LAYERS];
        float src_up_c[RRTMGP_MAX_LAYERS];
        float dnv = __fdiv_rn(incident_flux[col * ngpt + gpt], (float)pi);
        float dnv_c = dnv;
        dnv_arr[top] = dnv;
        dnv_c_arr[top] = dnv_c;

        for (int j = 0; j < nlay; ++j) {
            const int lay = top_at_1 ? j : nlay - 1 - j;
            const int cell_lay = col * nlay + lay;
            const int cellg = cell_lay * ngpt + gpt;
            const float tau_g = tau[cellg];
            float tau_v = tau_g;
            if (fz_on) {
                const int fz_idx = cell_lay * fz_nband + fz_b;
                float fz_tc = fz_cld_tau[fz_idx];
                if (fz_have_mask) fz_tc = __fmul_rn(fz_tc, (float)fz_mask[cellg]);
                tau_v = __fadd_rn(tau_v, __fmul_rn(fz_tc, __fsub_rn(1.0f, fz_cld_ssa[fz_idx])));
            }
            float lays, lo, hi;
            if (pk_on) {
                const float pf = pfrac_arr[lay];
                const float lo_pf = (lay == 0) ? pf : sqrtf(__fmul_rn(pfrac_arr[lay - 1], pf));
                const float hi_pf = (lay + 1 == nlay) ? pf : sqrtf(__fmul_rn(pf, pfrac_arr[lay + 1]));
                lays = __fmul_rn(pf, (pk_on == 2)
                    ? rrtmgp_pks_interp(pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl)
                    : rrtmgp_pk_interp(pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl));
                lo = __fmul_rn(lo_pf, (pk_on == 2)
                    ? rrtmgp_pks_interp(pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl)
                    : rrtmgp_pk_interp(pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl));
                hi = __fmul_rn(hi_pf, (pk_on == 2)
                    ? rrtmgp_pks_interp(pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl)
                    : rrtmgp_pk_interp(pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl));
            } else {
                lays = lay_source[cellg];
                lo = lev_source[(col * nlev + lay) * ngpt + gpt];
                hi = lev_source[(col * nlev + lay + 1) * ngpt + gpt];
            }
            // Clear-sky layer
            float tc_v, inc_c, dec_c;
            {
                const float path = __fmul_rn(tau_g, (float)d);
                const float tr = expf(-path);
                const float fact = path > (float)tau_thresh
                    ? __fsub_rn(__fdiv_rn(__fsub_rn(1.0f, tr), path), tr)
                    : __fmul_rn(path, __fmaf_rn(path, __fmaf_rn(path, 0.125f, -1.0f / 3.0f), 0.5f));
                const float omtr = __fsub_rn(1.0f, tr);
                const float fact2 = __fadd_rn(fact, fact);
                tc_v = tr;
                inc_c = __fmaf_rn(hi, omtr, __fmul_rn(fact2, __fsub_rn(lays, hi)));
                dec_c = __fmaf_rn(lo, omtr, __fmul_rn(fact2, __fsub_rn(lays, lo)));
            }
            float ta_v = tc_v, inc_a = inc_c, dec_a = dec_c;
            if (__float_as_uint(tau_v) != __float_as_uint(tau_g)) {
                const float path = __fmul_rn(tau_v, (float)d);
                const float tr = expf(-path);
                const float fact = path > (float)tau_thresh
                    ? __fsub_rn(__fdiv_rn(__fsub_rn(1.0f, tr), path), tr)
                    : __fmul_rn(path, __fmaf_rn(path, __fmaf_rn(path, 0.125f, -1.0f / 3.0f), 0.5f));
                const float omtr = __fsub_rn(1.0f, tr);
                const float fact2 = __fadd_rn(fact, fact);
                ta_v = tr;
                inc_a = __fmaf_rn(hi, omtr, __fmul_rn(fact2, __fsub_rn(lays, hi)));
                dec_a = __fmaf_rn(lo, omtr, __fmul_rn(fact2, __fsub_rn(lays, lo)));
            }
            tr_a[lay] = ta_v;
            tr_c[lay] = tc_v;
            src_up_a[lay] = top_at_1 ? dec_a : inc_a;
            src_up_c[lay] = top_at_1 ? dec_c : inc_c;

            dnv   = __fmaf_rn(ta_v, dnv,   top_at_1 ? inc_a : dec_a);
            dnv_c = __fmaf_rn(tc_v, dnv_c, top_at_1 ? inc_c : dec_c);
            const int dlev = top_at_1 ? lay + 1 : lay;
            dnv_arr[dlev] = dnv;
            dnv_c_arr[dlev] = dnv_c;
        }

        // Surface reflection & forward upward pass
        const int sg = col * ngpt + gpt;
        float pk_sfc;
        if (pk_on) {
            pk_sfc = __fmul_rn(pfrac_arr[pk_sfc_lay], (pk_on == 2)
                ? rrtmgp_pks_interp(pk_tsfc[col], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl)
                : rrtmgp_pk_interp(pk_tsfc[col], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl));
        } else {
            pk_sfc = sfc_source[sg];
        }
        const float emis = sfc_emis[sg];
        float upv   = __fmaf_rn(__fsub_rn(1.0f, emis), dnv,   __fmul_rn(emis, pk_sfc));
        float upv_c = __fmaf_rn(__fsub_rn(1.0f, emis), dnv_c, __fmul_rn(emis, pk_sfc));
        upv_arr[sfc] = upv;
        upv_c_arr[sfc] = upv_c;
        for (int j = 0; j < nlay; ++j) {
            const int lay = top_at_1 ? nlay - 1 - j : j;
            upv   = __fmaf_rn(tr_a[lay], upv,   src_up_a[lay]);
            upv_c = __fmaf_rn(tr_c[lay], upv_c, src_up_c[lay]);
            const int ulev = top_at_1 ? lay : lay + 1;
            upv_arr[ulev] = upv;
            upv_c_arr[ulev] = upv_c;
        }
    }

    // ------------------------------------------------------------------------
    // REVERSE PASS
    // ------------------------------------------------------------------------
    double g_dnv = 0.0, g_dnv_c = 0.0;
    double g_tsfc_gpt = 0.0;
    if (active) {
        // 1. Reverse upward walk
        double g_upv = 0.0, g_upv_c = 0.0;
        for (int j = nlay - 1; j >= 0; --j) {
            const int lay = top_at_1 ? nlay - 1 - j : j;
            const int ulev  = top_at_1 ? lay : lay + 1;
            const int uprev = top_at_1 ? lay + 1 : lay;
            g_upv += pi * g_part_up[col * nlev + ulev];
            if (ulev == top) g_upv_c += pi * g_clr_up[col * nlev + top];
            g_tr_a[lay]     = g_upv   * (double)upv_arr[uprev];
            g_src_up_a[lay] = g_upv;
            g_upv          *= (double)tr_a[lay];
            g_tr_c[lay]     = g_upv_c * (double)upv_c_arr[uprev];
            g_src_up_c[lay] = g_upv_c;
            g_upv_c        *= (double)tr_c[lay];
        }
        // 2. Reverse surface reflection
        g_upv   += pi * g_part_up[col * nlev + sfc];
        g_upv_c += pi * g_clr_up[col * nlev + sfc];
        const int sg = col * ngpt + gpt;
        const double emis = (double)sfc_emis[sg];
        double pk_sfc_val = 0.0;
        double B_sfc = 0.0;
        if (pk_on) {
            B_sfc = (double)((pk_on == 2)
                ? rrtmgp_pks_interp(pk_tsfc[col], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl)
                : rrtmgp_pk_interp(pk_tsfc[col], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl));
            pk_sfc_val = (double)pfrac_arr[pk_sfc_lay] * B_sfc;
        } else {
            pk_sfc_val = (double)sfc_source[sg];
        }
        if (g_sfc_emis) {
            g_sfc_emis[sg] += g_upv   * (pk_sfc_val - (double)dnv_arr[sfc])
                            + g_upv_c * (pk_sfc_val - (double)dnv_c_arr[sfc]);
        }
        const double g_pk_sfc = (g_upv + g_upv_c) * emis;
        g_dnv   = g_upv   * (1.0 - emis);
        g_dnv_c = g_upv_c * (1.0 - emis);
        if (pk_on) {
            g_pfrac[pk_sfc_lay] += g_pk_sfc * B_sfc;
            const double dB_sfc = pk_interp_deriv(pk_tsfc[col], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl);
            g_tsfc_gpt = g_pk_sfc * (double)pfrac_arr[pk_sfc_lay] * dB_sfc;
        } else {
            if (g_sfc_source) g_sfc_source[sg] += g_pk_sfc;
        }
    }

    // Reduce tsfc across block deterministically
    if (pk_on && g_pk_tsfc) {
        s_d0[gl] = active ? g_tsfc_gpt : 0.0;
        __syncthreads();
        if (gl == 0) {
            double sum = 0.0;
            for (int g = 0; g < ntile; ++g) sum += s_d0[g];
            g_pk_tsfc[col] += sum;
        }
        __syncthreads();
    }

    // 3. Reverse downward walk (lockstep over j so block reduces per-layer terms deterministically!)
    for (int j = nlay - 1; j >= 0; --j) {
        const int lay   = top_at_1 ? j : nlay - 1 - j;
        const int dlev  = top_at_1 ? lay + 1 : lay;
        const int dprev = top_at_1 ? lay : lay + 1;
        const int cell_lay = col * nlay + lay;

        double gt_cld_gpt = 0.0, gs_cld_gpt = 0.0;
        double g_tlay_gpt = 0.0, g_tlev_lo_gpt = 0.0, g_tlev_hi_gpt = 0.0;

        if (active) {
            g_dnv += pi * g_part_dn[col * nlev + dlev];
            if (dlev == sfc) g_dnv_c += pi * g_clr_dn[col * nlev + sfc];

            const double g_tr_a_tot = g_tr_a[lay] + g_dnv   * (double)dnv_arr[dprev];
            const double g_src_dn_a = g_dnv;
            g_dnv *= (double)tr_a[lay];

            const double g_tr_c_tot = g_tr_c[lay] + g_dnv_c * (double)dnv_c_arr[dprev];
            const double g_src_dn_c = g_dnv_c;
            g_dnv_c *= (double)tr_c[lay];

            const double g_inc_a = top_at_1 ? g_src_dn_a : g_src_up_a[lay];
            const double g_dec_a = top_at_1 ? g_src_up_a[lay] : g_src_dn_a;
            const double g_inc_c = top_at_1 ? g_src_dn_c : g_src_up_c[lay];
            const double g_dec_c = top_at_1 ? g_src_up_c[lay] : g_src_dn_c;

            const int cellg = cell_lay * ngpt + gpt;
            const double tau_g = (double)tau[cellg];
            double tau_v = tau_g;
            double mask_val = 1.0;
            int fz_idx = 0;
            if (fz_on) {
                fz_idx = cell_lay * fz_nband + fz_b;
                mask_val = fz_have_mask ? (double)fz_mask[cellg] : 1.0;
                const double fz_tc = (double)fz_cld_tau[fz_idx] * mask_val;
                tau_v = tau_g + fz_tc * (1.0 - (double)fz_cld_ssa[fz_idx]);
            }

            double lays = 0.0, lo = 0.0, hi = 0.0;
            double B_lay = 0.0, B_lo = 0.0, B_hi = 0.0;
            double lo_pf = 0.0, hi_pf = 0.0;
            if (pk_on) {
                const double pf = (double)pfrac_arr[lay];
                lo_pf = (lay == 0) ? pf : sqrt((double)pfrac_arr[lay - 1] * pf);
                hi_pf = (lay + 1 == nlay) ? pf : sqrt(pf * (double)pfrac_arr[lay + 1]);
                B_lay = (double)((pk_on == 2)
                    ? rrtmgp_pks_interp(pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl)
                    : rrtmgp_pk_interp(pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl));
                B_lo = (double)((pk_on == 2)
                    ? rrtmgp_pks_interp(pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl)
                    : rrtmgp_pk_interp(pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl));
                B_hi = (double)((pk_on == 2)
                    ? rrtmgp_pks_interp(pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl)
                    : rrtmgp_pk_interp(pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl));
                lays = pf * B_lay;
                lo = lo_pf * B_lo;
                hi = hi_pf * B_hi;
            } else {
                lays = (double)lay_source[cellg];
                lo = (double)lev_source[(col * nlev + lay) * ngpt + gpt];
                hi = (double)lev_source[(col * nlev + lay + 1) * ngpt + gpt];
            }

            double g_tau_g = 0.0, g_tau_v = 0.0;
            double g_lays = 0.0, g_lo = 0.0, g_hi = 0.0;
            lw_layer_bwd(tau_g, lays, lo, hi, d, tau_thresh,
                         g_tr_c_tot, g_inc_c, g_dec_c,
                         g_tau_g, g_lays, g_lo, g_hi);
            lw_layer_bwd(tau_v, lays, lo, hi, d, tau_thresh,
                         g_tr_a_tot, g_inc_a, g_dec_a,
                         g_tau_v, g_lays, g_lo, g_hi);

            if (g_tau) g_tau[cellg] += g_tau_g + g_tau_v;
            if (fz_on) {
                gt_cld_gpt = g_tau_v * mask_val * (1.0 - (double)fz_cld_ssa[fz_idx]);
                gs_cld_gpt = -g_tau_v * (double)fz_cld_tau[fz_idx] * mask_val;
            }

            if (pk_on) {
                const double pf = (double)pfrac_arr[lay];
                g_pfrac[lay] += g_lays * B_lay;
                g_tlay_gpt = g_lays * pf * pk_interp_deriv(
                    pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl);

                const double g_lo_pf = g_lo * B_lo;
                g_tlev_lo_gpt = g_lo * lo_pf * pk_interp_deriv(
                    pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl);
                if (lay == 0) {
                    g_pfrac[0] += g_lo_pf;
                } else if (lo_pf > 0.0) {
                    g_pfrac[lay - 1] += g_lo_pf * 0.5 * pf / lo_pf;
                    g_pfrac[lay]     += g_lo_pf * 0.5 * (double)pfrac_arr[lay - 1] / lo_pf;
                }

                const double g_hi_pf = g_hi * B_hi;
                g_tlev_hi_gpt = g_hi * hi_pf * pk_interp_deriv(
                    pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl);
                if (lay + 1 == nlay) {
                    g_pfrac[nlay - 1] += g_hi_pf;
                } else if (hi_pf > 0.0) {
                    g_pfrac[lay]     += g_hi_pf * 0.5 * (double)pfrac_arr[lay + 1] / hi_pf;
                    g_pfrac[lay + 1] += g_hi_pf * 0.5 * pf / hi_pf;
                }
            } else {
                if (g_lay_source) g_lay_source[cellg] += g_lays;
                if (g_lev_source) {
                    g_lev_source[(col * nlev + lay) * ngpt + gpt]     += g_lo;
                    g_lev_source[(col * nlev + lay + 1) * ngpt + gpt] += g_hi;
                }
            }
        }

        // Deterministic shared-memory reductions for this layer
        if (fz_on && (g_fz_cld_tau || g_fz_cld_ssa)) {
            s_d0[gl] = active ? gt_cld_gpt : 0.0;
            s_d1[gl] = active ? gs_cld_gpt : 0.0;
            __syncthreads();
            for (int b = gl; b < fz_nband; b += blockDim.x) {
                double st = 0.0, ss = 0.0;
                for (int g = 0; g < ntile; ++g) {
                    if (s_band[g] == b) {
                        st += s_d0[g];
                        ss += s_d1[g];
                    }
                }
                const int bidx = cell_lay * fz_nband + b;
                if (g_fz_cld_tau) g_fz_cld_tau[bidx] += st;
                if (g_fz_cld_ssa) g_fz_cld_ssa[bidx] += ss;
            }
            __syncthreads();
        }
        if (pk_on && (g_pk_tlay || g_pk_tlev)) {
            s_d0[gl] = active ? g_tlay_gpt : 0.0;
            s_d1[gl] = active ? g_tlev_lo_gpt : 0.0;
            s_d2[gl] = active ? g_tlev_hi_gpt : 0.0;
            __syncthreads();
            if (gl == 0) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                for (int g = 0; g < ntile; ++g) {
                    s0 += s_d0[g]; s1 += s_d1[g]; s2 += s_d2[g];
                }
                if (g_pk_tlay) g_pk_tlay[cell_lay] += s0;
                if (g_pk_tlev) {
                    g_pk_tlev[col * nlev + lay]     += s1;
                    g_pk_tlev[col * nlev + lay + 1] += s2;
                }
            }
            __syncthreads();
        }
    }

    // 4. Reverse incident flux at top
    if (active) {
        g_dnv   += pi * g_part_dn[col * nlev + top];
        g_dnv_c += pi * g_clr_dn[col * nlev + top];
        if (g_incident_flux) g_incident_flux[col * ngpt + gpt] += (g_dnv + g_dnv_c) / pi;
    }

    // 5. Reverse pfrac[0..nlay-1] -> pk_ftemp, pk_fpress, pk_vmr
    if (pk_on && (g_pk_ftemp || g_pk_fpress || g_pk_vmr)) {
        for (int lay = 0; lay < nlay; ++lay) {
            double gft = 0.0, gfp = 0.0, gv1 = 0.0, gv2 = 0.0;
            int gas1 = -1, gas2 = -1;
            if (active) {
                pk_fraction_bwd(col, lay, gpt, nlay, pk_ngas, ngpt,
                    pk_ntemp, pk_npres, pk_neta, pk_vmr, pk_iatm, pk_jt, pk_jp,
                    pk_ftemp, pk_fpress, pk_vmr_ref, pk_flavor, pk_gpoint_flavor,
                    pk_planck_fraction, g_pfrac[lay],
                    gft, gfp, gas1, gv1, gas2, gv2);
            }
            s_d0[gl] = gft;
            s_d1[gl] = gfp;
            s_d2[gl] = gv1;
            s_d3[gl] = gv2;
            s_i0[gl] = gas1;
            s_i1[gl] = gas2;
            __syncthreads();
            const int cell_lay = col * nlay + lay;
            if (gl == 0) {
                double sft = 0.0, sfp = 0.0;
                for (int g = 0; g < ntile; ++g) { sft += s_d0[g]; sfp += s_d1[g]; }
                if (g_pk_ftemp)  g_pk_ftemp[cell_lay]  += sft;
                if (g_pk_fpress) g_pk_fpress[cell_lay] += sfp;
            }
            if (g_pk_vmr) {
                for (int gs = gl; gs <= pk_ngas; gs += blockDim.x) {
                    double sv = 0.0;
                    for (int g = 0; g < ntile; ++g) {
                        if (s_i0[g] == gs) sv += s_d2[g];
                        if (s_i1[g] == gs) sv += s_d3[g];
                    }
                    g_pk_vmr[cell_lay * (pk_ngas + 1) + gs] += sv;
                }
            }
            __syncthreads();
        }
    }

    // 6. Zero written output adjoints if gpt0 == 0
    __syncthreads();
    if (gpt0 == 0) {
        for (int lev = gl; lev < nlev; lev += blockDim.x) {
            g_part_up[col * nlev + lev] = 0.0;
            g_part_dn[col * nlev + lev] = 0.0;
        }
        if (gl == 0) {
            g_clr_up[col * nlev + sfc] = 0.0;
            g_clr_up[col * nlev + top] = 0.0;
            g_clr_dn[col * nlev + sfc] = 0.0;
            g_clr_dn[col * nlev + top] = 0.0;
        }
    }
}

// ============================================================================
// 2. SW 2-Stream Pair Adjoint Helpers
// ============================================================================
__device__ __forceinline__ void sw_pair_combine_fwd(
    double tau_g, double ssa_g, double tc, double wc, double gc,
    double& ts, double& ws, double& gs)
{
    const double fl = 3.0 * 1.17549435e-38;
    const double total_tau = tau_g + tc;
    const double gas_scat = tau_g * ssa_g;
    const double cld_scat = tc * wc;
    const double scatter = gas_scat + cld_scat;
    const double total_ssa = scatter / fmax(fl, total_tau);
    const double gscatter = cld_scat * gc;
    const double total_g = gscatter / fmax(fl, scatter);
    const double f = total_g * total_g;
    const double wf = total_ssa * f;
    ts = (1.0 - wf) * total_tau;
    ws = (total_ssa - wf) / fmax(fl, 1.0 - wf);
    gs = (total_g - f) / fmax(fl, 1.0 - f);
}

__device__ __forceinline__ void sw_pair_combine_bwd(
    double tau_g, double ssa_g, double tc, double wc, double gc,
    double g_ts, double g_ws, double g_gs,
    double& g_tau_g, double& g_ssa_g, double& g_tc, double& g_wc, double& g_gc)
{
    const double fl = 3.0 * 1.17549435e-38;
    const double total_tau = tau_g + tc;
    const double gas_scat = tau_g * ssa_g;
    const double cld_scat = tc * wc;
    const double scatter = gas_scat + cld_scat;
    const double d_tau = fmax(fl, total_tau);
    const double total_ssa = scatter / d_tau;
    const double gscatter = cld_scat * gc;
    const double d_scat = fmax(fl, scatter);
    const double total_g = gscatter / d_scat;
    const double f = total_g * total_g;
    const double wf = total_ssa * f;
    const double d_omwf = fmax(fl, 1.0 - wf);
    const double ws = (total_ssa - wf) / d_omwf;
    const double d_omf = fmax(fl, 1.0 - f);
    const double gs = (total_g - f) / d_omf;

    double g_total_g = g_gs / d_omf;
    double g_f = -g_gs / d_omf + ((1.0 - f > fl) ? (g_gs * gs / d_omf) : 0.0);

    double g_total_ssa = g_ws / d_omwf;
    double g_wf = -g_ws / d_omwf + ((1.0 - wf > fl) ? (g_ws * ws / d_omwf) : 0.0);

    double g_total_tau = g_ts * (1.0 - wf);
    g_wf -= g_ts * total_tau;

    g_total_ssa += g_wf * f;
    g_f += g_wf * total_ssa;
    g_total_g += 2.0 * total_g * g_f;

    const double g_gscat = g_total_g / d_scat;
    double g_scat = (scatter > fl) ? (-g_total_g * total_g / d_scat) : 0.0;

    double g_cld_scat = g_gscat * gc;
    g_gc = g_gscat * cld_scat;

    g_scat += g_total_ssa / d_tau;
    if (total_tau > fl) g_total_tau -= g_total_ssa * total_ssa / d_tau;

    const double g_gas_scat = g_scat;
    g_cld_scat += g_scat;

    g_tau_g = g_total_tau + g_gas_scat * ssa_g;
    g_ssa_g = g_gas_scat * tau_g;
    g_tc = g_total_tau + g_cld_scat * wc;
    g_wc = g_cld_scat * tc;
}

__device__ __forceinline__ void sw_pair_layer_fwd(
    double ts, double ws, double gs, double mu0_lay,
    double& rdif, double& tdif, double& rdir, double& tdir, double& tnoscat)
{
    const double eps = 1.1920928955078125e-7;
    const double min_k = 1.0e4 * eps;
    const double min_mu = 3.4526698300124393e-4;
    const double gamma1 = (8.0 - ws * (5.0 + 3.0 * gs)) * 0.25;
    const double gamma2 = 3.0 * ws * (1.0 - gs) * 0.25;
    const double kval = sqrt(fmax((gamma1 - gamma2) * (gamma1 + gamma2), min_k));
    const double ex = exp(-ts * kval);
    const double ex2 = ex * ex;
    double rt = 1.0 / (kval * (1.0 + ex2) + gamma1 * (1.0 - ex2));
    rdif = rt * gamma2 * (1.0 - ex2);
    tdif = rt * 2.0 * kval * ex;
    const double mu = fmax(min_mu, mu0_lay);
    const double kmu = kval * mu;
    double dterm = 1.0 - kmu * kmu;
    if (fabs(dterm) < eps) dterm = eps;
    rt = ws * rt / dterm;
    const double gamma3 = (2.0 - 3.0 * mu * gs) * 0.25;
    const double gamma4 = 1.0 - gamma3;
    const double alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
    const double alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
    const double kg3 = kval * gamma3, kg4 = kval * gamma4;
    tnoscat = exp(-ts / mu);
    rdir = rt * (
        (1.0 - kmu) * (alpha2 + kg3)
      - (1.0 + kmu) * (alpha2 - kg3) * ex2
      - 2.0 * (kg3 - alpha2 * kmu) * ex * tnoscat);
    tdir = -rt * (
        (1.0 + kmu) * (alpha1 + kg4) * tnoscat
      - (1.0 - kmu) * (alpha1 - kg4) * ex2 * tnoscat
      - 2.0 * (kg4 + alpha1 * kmu) * ex);
    rdir = fmax(0.0, fmin(rdir, 1.0 - tnoscat));
    tdir = fmax(0.0, fmin(tdir, 1.0 - tnoscat - rdir));
}

__device__ __forceinline__ void sw_pair_layer_bwd(
    double ts, double ws, double gs, double mu0_lay,
    double g_rdif, double g_tdif, double g_rdir, double g_tdir, double g_tnoscat,
    double& g_ts, double& g_ws, double& g_gs, double& g_mu0)
{
    const double eps = 1.1920928955078125e-7;
    const double min_k = 1.0e4 * eps;
    const double min_mu = 3.4526698300124393e-4;
    const double gamma1 = (8.0 - ws * (5.0 + 3.0 * gs)) * 0.25;
    const double gamma2 = 3.0 * ws * (1.0 - gs) * 0.25;
    const double k2 = (gamma1 - gamma2) * (gamma1 + gamma2);
    const double kval = sqrt(fmax(k2, min_k));
    const double ex = exp(-ts * kval);
    const double ex2 = ex * ex;
    const double rt0 = 1.0 / (kval * (1.0 + ex2) + gamma1 * (1.0 - ex2));
    const double mu = fmax(min_mu, mu0_lay);
    const double kmu = kval * mu;
    const double dterm_raw = 1.0 - kmu * kmu;
    const double dterm = (fabs(dterm_raw) < eps) ? eps : dterm_raw;
    const double rt = ws * rt0 / dterm;
    const double gamma3 = (2.0 - 3.0 * mu * gs) * 0.25;
    const double gamma4 = 1.0 - gamma3;
    const double alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
    const double alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
    const double kg3 = kval * gamma3, kg4 = kval * gamma4;
    const double tnoscat = exp(-ts / mu);
    const double rdir_num =
        (1.0 - kmu) * (alpha2 + kg3)
      - (1.0 + kmu) * (alpha2 - kg3) * ex2
      - 2.0 * (kg3 - alpha2 * kmu) * ex * tnoscat;
    const double tdir_num =
        (1.0 + kmu) * (alpha1 + kg4) * tnoscat
      - (1.0 - kmu) * (alpha1 - kg4) * ex2 * tnoscat
      - 2.0 * (kg4 + alpha1 * kmu) * ex;
    const double rdir0 = rt * rdir_num;
    const double tdir0 = -rt * tdir_num;
    const double rdir1 = fmin(rdir0, 1.0 - tnoscat);
    const double rdir  = fmax(0.0, rdir1);
    const double tdir1 = fmin(tdir0, 1.0 - tnoscat - rdir);

    // Reverse clamps
    double g_rdir_eff = g_rdir;
    double g_tdir0 = 0.0;
    const double g_tdir1 = (tdir1 >= 0.0) ? g_tdir : 0.0;
    if (tdir0 <= 1.0 - tnoscat - rdir) {
        g_tdir0 = g_tdir1;
    } else {
        g_tnoscat -= g_tdir1;
        g_rdir_eff -= g_tdir1;
    }
    double g_rdir0 = 0.0;
    const double g_rdir1 = (rdir1 >= 0.0) ? g_rdir_eff : 0.0;
    if (rdir0 <= 1.0 - tnoscat) {
        g_rdir0 = g_rdir1;
    } else {
        g_tnoscat -= g_rdir1;
    }

    const double g_rt = g_rdir0 * rdir_num - g_tdir0 * tdir_num;
    const double g_rn = g_rdir0 * rt;
    const double g_tn = -g_tdir0 * rt;

    double g_kmu = g_tn * ((alpha1 + kg4) * tnoscat + (alpha1 - kg4) * ex2 * tnoscat - 2.0 * alpha1 * ex)
                 + g_rn * (-(alpha2 + kg3) - (alpha2 - kg3) * ex2 + 2.0 * alpha2 * ex * tnoscat);
    const double g_alpha1 = g_tn * ((1.0 + kmu) * tnoscat - (1.0 - kmu) * ex2 * tnoscat - 2.0 * kmu * ex);
    const double g_kg4    = g_tn * ((1.0 + kmu) * tnoscat + (1.0 - kmu) * ex2 * tnoscat - 2.0 * ex);
    const double g_alpha2 = g_rn * ((1.0 - kmu) - (1.0 + kmu) * ex2 + 2.0 * kmu * ex * tnoscat);
    const double g_kg3    = g_rn * ((1.0 - kmu) + (1.0 + kmu) * ex2 - 2.0 * ex * tnoscat);
    double g_ex2 = g_tn * (-(1.0 - kmu) * (alpha1 - kg4) * tnoscat)
                 + g_rn * (-(1.0 + kmu) * (alpha2 - kg3));
    double g_ex  = g_tn * (-2.0 * (kg4 + alpha1 * kmu))
                 + g_rn * (-2.0 * (kg3 - alpha2 * kmu) * tnoscat);
    g_tnoscat   += g_tn * ((1.0 + kmu) * (alpha1 + kg4) - (1.0 - kmu) * (alpha1 - kg4) * ex2)
                 + g_rn * (-2.0 * (kg3 - alpha2 * kmu) * ex);

    g_ts = -g_tnoscat * tnoscat / mu;
    double g_mu = g_tnoscat * tnoscat * ts / (mu * mu);

    double g_kval = g_kg3 * gamma3 + g_kg4 * gamma4;
    double g_gamma3 = g_kg3 * kval;
    double g_gamma4 = g_kg4 * kval;

    double g_gamma1 = g_alpha1 * gamma4 + g_alpha2 * gamma3;
    double g_gamma2 = g_alpha1 * gamma3 + g_alpha2 * gamma4;
    g_gamma3 += g_alpha1 * gamma2 + g_alpha2 * gamma1;
    g_gamma4 += g_alpha1 * gamma1 + g_alpha2 * gamma2;

    g_gamma3 -= g_gamma4;
    g_mu += g_gamma3 * (-0.75 * gs);
    g_gs = g_gamma3 * (-0.75 * mu);

    g_ws = g_rt * rt0 / dterm;
    double g_rt0 = g_rt * ws / dterm;
    const double g_dterm = -g_rt * rt / dterm;
    if (fabs(dterm_raw) >= eps) {
        g_kmu += -2.0 * kmu * g_dterm;
    }
    g_kval += g_kmu * mu;
    g_mu   += g_kmu * kval;
    g_mu0 = (mu0_lay >= min_mu) ? g_mu : 0.0;

    g_rt0    += g_tdif * (2.0 * kval * ex) + g_rdif * (gamma2 * (1.0 - ex2));
    g_kval   += g_tdif * (2.0 * rt0 * ex);
    g_ex     += g_tdif * (2.0 * rt0 * kval);
    g_gamma2 += g_rdif * (rt0 * (1.0 - ex2));
    g_ex2    += g_rdif * (-rt0 * gamma2);

    const double g_den = -g_rt0 * rt0 * rt0;
    g_kval   += g_den * (1.0 + ex2);
    g_gamma1 += g_den * (1.0 - ex2);
    g_ex2    += g_den * (kval - gamma1);

    g_ex   += 2.0 * ex * g_ex2;
    g_ts   += -g_ex * ex * kval;
    g_kval += -g_ex * ex * ts;

    if (k2 > min_k) {
        const double g_k2 = g_kval * 0.5 / kval;
        g_gamma1 += 2.0 * gamma1 * g_k2;
        g_gamma2 -= 2.0 * gamma2 * g_k2;
    }
    g_ws += g_gamma1 * (-0.25 * (5.0 + 3.0 * gs)) + g_gamma2 * (0.75 * (1.0 - gs));
    g_gs += g_gamma1 * (-0.75 * ws) + g_gamma2 * (-0.75 * ws);
}

// Launch: grid = (ncol,), block = (gpt_tile,)
extern "C" __global__ void rrtmgp_sw_2stream_pair_adj(
    const float* __restrict__ tau, const float* __restrict__ ssa,
    const float* __restrict__ mu0,
    const float* __restrict__ sfc_alb_dir, const float* __restrict__ sfc_alb_dif,
    const float* __restrict__ inc_flux,
    // Adjoints of outputs (read, then zeroed if gpt0 == 0)
    double* __restrict__ g_part_up, double* __restrict__ g_part_dn,
    double* __restrict__ g_part_dir,
    double* __restrict__ g_clr_up, double* __restrict__ g_clr_dn,
    // Adjoints of primary inputs (NOTE: g_sfc_alb_dir and g_sfc_alb_dif MAY ALIAS -> no __restrict__!)
    double* __restrict__ g_tau, double* __restrict__ g_ssa,
    double* __restrict__ g_mu0,
    double* g_sfc_alb_dir, double* g_sfc_alb_dif,
    double* __restrict__ g_inc_flux,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile,
    // Fused cloud inputs & adjoints
    const float* __restrict__ fz_cld_tau, const float* __restrict__ fz_cld_ssa,
    const float* __restrict__ fz_cld_asy,
    const int* __restrict__ fz_gpt_bands, const unsigned char* __restrict__ fz_mask,
    int fz_nband, int fz_have_mask, float zero,
    double* __restrict__ g_fz_cld_tau, double* __restrict__ g_fz_cld_ssa,
    double* __restrict__ g_fz_cld_asy)
{
    const int col = blockIdx.x;
    const int gl = threadIdx.x;
    if (col >= ncol || nlay > RRTMGP_MAX_LAYERS) return;
    const int gpt = gpt0 + gl;
    const bool active = (gl < gpt_tile) && (gpt < ngpt);
    const int ntile = min(gpt_tile, ngpt - gpt0);
    const int nlev = nlay + 1;
    const int top = nlay;
    const int top_lay = nlay - 1;
    const int sfc = 0;
    const int sfc_lay = 0;
    const int spec = col * ngpt + gpt;

    __shared__ double s_d0[MAX_SW_TILE];
    __shared__ double s_d1[MAX_SW_TILE];
    __shared__ double s_d2[MAX_SW_TILE];
    __shared__ double s_d3[MAX_SW_TILE];
    __shared__ int    s_band[MAX_SW_TILE];

    const int fz_b = active ? fz_gpt_bands[gpt] : -1;
    if (gl < MAX_SW_TILE) s_band[gl] = fz_b;
    __syncthreads();

    // Forward state (double precision replay matches FP32 within 1e-6 and keeps exact derivatives!)
    double opt_rdif[RRTMGP_MAX_LAYERS], opt_tdif[RRTMGP_MAX_LAYERS];
    double opt_sdn[RRTMGP_MAX_LAYERS],  opt_sup[RRTMGP_MAX_LAYERS];
    double optc_rdif[RRTMGP_MAX_LAYERS], optc_tdif[RRTMGP_MAX_LAYERS];
    double optc_sdn[RRTMGP_MAX_LAYERS],  optc_sup[RRTMGP_MAX_LAYERS];
    double direct[RRTMGP_MAX_LAYERS + 1];
    double direct_c[RRTMGP_MAX_LAYERS + 1];
    double add_x[RRTMGP_MAX_LAYERS + 1], add_y[RRTMGP_MAX_LAYERS + 1];
    double addc_x[RRTMGP_MAX_LAYERS + 1], addc_y[RRTMGP_MAX_LAYERS + 1];
    double dnv_arr[RRTMGP_MAX_LAYERS + 1], dnvc_arr[RRTMGP_MAX_LAYERS + 1];

    // Adjoint accumulators
    double g_rdif[RRTMGP_MAX_LAYERS], g_tdif[RRTMGP_MAX_LAYERS];
    double g_sdn[RRTMGP_MAX_LAYERS],  g_sup[RRTMGP_MAX_LAYERS];
    double gc_rdif[RRTMGP_MAX_LAYERS], gc_tdif[RRTMGP_MAX_LAYERS];
    double gc_sdn[RRTMGP_MAX_LAYERS],  gc_sup[RRTMGP_MAX_LAYERS];
    double g_dir[RRTMGP_MAX_LAYERS + 1], g_dirc[RRTMGP_MAX_LAYERS + 1];
    double g_ax[RRTMGP_MAX_LAYERS + 1], g_ay[RRTMGP_MAX_LAYERS + 1];
    double g_axc[RRTMGP_MAX_LAYERS + 1], g_ayc[RRTMGP_MAX_LAYERS + 1];

    if (active) {
        // 1. Forward top-down direct beam & layer optics
        direct[top] = (double)inc_flux[spec] * (double)mu0[col * nlay + top_lay];
        direct_c[top] = direct[top];
        for (int j = 0; j < nlay; ++j) {
            const int lay = nlay - j - 1;
            const int idx = (col * nlay + lay) * ngpt + gpt;
            const int fz_idx = (col * nlay + lay) * fz_nband + fz_b;
            const double mask_v = fz_have_mask ? (double)fz_mask[idx] : 1.0;
            const double fz_tc = (double)fz_cld_tau[fz_idx] * mask_v;
            const double fz_wc = (double)fz_cld_ssa[fz_idx];
            const double fz_gc = (double)fz_cld_asy[fz_idx];
            const double tg = (double)tau[idx];
            const double wg = (double)ssa[idx];
            double ts, ws, gs, tsc, wsc, gsc;
            sw_pair_combine_fwd(tg, wg, fz_tc, fz_wc, fz_gc, ts, ws, gs);
            sw_pair_combine_fwd(tg, wg, (double)zero, (double)zero, (double)zero, tsc, wsc, gsc);

            const double mu0_lay = (double)mu0[col * nlay + lay];
            double rd_a, td_a, rdir_a, tdir_a, tns_a;
            double rd_c, td_c, rdir_c, tdir_c, tns_c;
            sw_pair_layer_fwd(tsc, wsc, gsc, mu0_lay, rd_c, td_c, rdir_c, tdir_c, tns_c);
            sw_pair_layer_fwd(ts,  ws,  gs,  mu0_lay, rd_a, td_a, rdir_a, tdir_a, tns_a);

            const bool lit = (mu0_lay > 0.0);
            opt_rdif[lay]  = rd_a;  opt_tdif[lay]  = td_a;
            opt_sdn[lay]   = lit ? (tdir_a * direct[lay + 1]) : 0.0;
            opt_sup[lay]   = lit ? (rdir_a * direct[lay + 1]) : 0.0;
            direct[lay]    = tns_a * direct[lay + 1];

            optc_rdif[lay] = rd_c;  optc_tdif[lay] = td_c;
            optc_sdn[lay]  = lit ? (tdir_c * direct_c[lay + 1]) : 0.0;
            optc_sup[lay]  = lit ? (rdir_c * direct_c[lay + 1]) : 0.0;
            direct_c[lay]  = tns_c * direct_c[lay + 1];
        }

        const bool lit_sfc = ((double)mu0[col * nlay + sfc_lay] > 0.0);
        const double alb_dir = (double)sfc_alb_dir[spec];
        const double alb_dif = (double)sfc_alb_dif[spec];
        add_x[0] = alb_dif;
        add_y[0] = lit_sfc ? (direct[0] * alb_dir) : 0.0;
        addc_x[0] = alb_dif;
        addc_y[0] = lit_sfc ? (direct_c[0] * alb_dir) : 0.0;

        // 2. Forward bottom-up adding
        for (int lev = 0; lev < nlay; ++lev) {
            const double dn_ = 1.0 / (1.0 - opt_rdif[lev] * add_x[lev]);
            add_x[lev + 1] = opt_rdif[lev] + opt_tdif[lev] * opt_tdif[lev] * add_x[lev] * dn_;
            add_y[lev + 1] = opt_sup[lev] + opt_tdif[lev] * dn_ * (add_y[lev] + add_x[lev] * opt_sdn[lev]);

            const double dnc_ = 1.0 / (1.0 - optc_rdif[lev] * addc_x[lev]);
            addc_x[lev + 1] = optc_rdif[lev] + optc_tdif[lev] * optc_tdif[lev] * addc_x[lev] * dnc_;
            addc_y[lev + 1] = optc_sup[lev] + optc_tdif[lev] * dnc_ * (addc_y[lev] + addc_x[lev] * optc_sdn[lev]);
        }

        // 3. Forward top-down back-substitution
        dnv_arr[nlay] = 0.0;
        dnvc_arr[nlay] = 0.0;
        for (int lev = nlay - 1; lev >= 0; --lev) {
            const double dn_  = 1.0 / (1.0 - opt_rdif[lev] * add_x[lev]);
            dnv_arr[lev]  = (opt_tdif[lev] * dnv_arr[lev + 1] + opt_rdif[lev] * add_y[lev] + opt_sdn[lev]) * dn_;

            const double dnc_ = 1.0 / (1.0 - optc_rdif[lev] * addc_x[lev]);
            dnvc_arr[lev] = (optc_tdif[lev] * dnvc_arr[lev + 1] + optc_rdif[lev] * addc_y[lev] + optc_sdn[lev]) * dnc_;
        }

        // --------------------------------------------------------------------
        // REVERSE PASS
        // --------------------------------------------------------------------
        for (int l = 0; l < nlay; ++l) {
            g_rdif[l] = g_tdif[l] = g_sdn[l] = g_sup[l] = 0.0;
            gc_rdif[l] = gc_tdif[l] = gc_sdn[l] = gc_sup[l] = 0.0;
        }
        for (int l = 0; l <= nlay; ++l) {
            g_dir[l] = g_dirc[l] = 0.0;
            g_ax[l] = g_ay[l] = g_axc[l] = g_ayc[l] = 0.0;
        }

        // R1. Reverse top-down back-substitution (ascending lev = 0..nlay-1)
        double g_dnv = 0.0, g_dnvc = 0.0;
        for (int lev = 0; lev < nlay; ++lev) {
            // All-sky
            const double g_up = g_part_up[col * nlev + lev];
            const double g_dn = g_part_dn[col * nlev + lev];
            const double g_dr = g_part_dir[col * nlev + lev];
            g_dir[lev] += g_dn + g_dr;
            const double g_dnv_tot = g_dnv + g_dn + g_up * add_x[lev];
            g_ax[lev] += g_up * dnv_arr[lev];
            g_ay[lev] += g_up;

            const double dn_ = 1.0 / (1.0 - opt_rdif[lev] * add_x[lev]);
            const double g_num = g_dnv_tot * dn_;
            const double g_prod = g_dnv_tot * dnv_arr[lev] * dn_;
            g_rdif[lev] += g_num * add_y[lev] + g_prod * add_x[lev];
            g_ax[lev]   += g_prod * opt_rdif[lev];
            g_ay[lev]   += g_num * opt_rdif[lev];
            g_tdif[lev] += g_num * dnv_arr[lev + 1];
            g_sdn[lev]  += g_num;
            g_dnv        = g_num * opt_tdif[lev];

            // Clear-sky (only lev == 0 emits clr_up/clr_dn!)
            const double g_upc = (lev == sfc) ? g_clr_up[col * nlev + sfc] : 0.0;
            const double g_dnc = (lev == sfc) ? g_clr_dn[col * nlev + sfc] : 0.0;
            if (lev == sfc) g_dirc[sfc] += g_dnc;
            const double g_dnvc_tot = g_dnvc + g_dnc + g_upc * addc_x[lev];
            g_axc[lev] += g_upc * dnvc_arr[lev];
            g_ayc[lev] += g_upc;

            const double dnc_ = 1.0 / (1.0 - optc_rdif[lev] * addc_x[lev]);
            const double g_numc = g_dnvc_tot * dnc_;
            const double g_prodc = g_dnvc_tot * dnvc_arr[lev] * dnc_;
            gc_rdif[lev] += g_numc * addc_y[lev] + g_prodc * addc_x[lev];
            g_axc[lev]   += g_prodc * optc_rdif[lev];
            g_ayc[lev]   += g_numc * optc_rdif[lev];
            gc_tdif[lev] += g_numc * dnvc_arr[lev + 1];
            gc_sdn[lev]  += g_numc;
            g_dnvc        = g_numc * optc_tdif[lev];
        }
        // Top level lev == nlay
        g_ay[nlay]  += g_part_up[col * nlev + nlay];
        g_dir[nlay] += g_part_dn[col * nlev + nlay] + g_part_dir[col * nlev + nlay];
        g_ayc[nlay] += g_clr_up[col * nlev + nlay];
        // Note forward line 949: clr_dn[nlay] emits dnv_c + direct[nlay] (which equals direct_c[nlay])
        g_dir[nlay] += g_clr_dn[col * nlev + nlay];

        // R2. Reverse bottom-up adding (descending lev = nlay-1..0)
        for (int lev = nlay - 1; lev >= 0; --lev) {
            // All-sky
            {
                const double gx = g_ax[lev + 1];
                const double gy = g_ay[lev + 1];
                const double r = opt_rdif[lev], t = opt_tdif[lev];
                const double ax = add_x[lev], ay = add_y[lev];
                const double dn_ = 1.0 / (1.0 - r * ax);
                const double s = ay + ax * opt_sdn[lev];
                const double g_dn_ = gx * (t * t * ax) + gy * t * s;
                const double g_prod = g_dn_ * dn_ * dn_;
                g_rdif[lev] += gx + g_prod * ax;
                g_tdif[lev] += gx * (2.0 * t * ax * dn_) + gy * dn_ * s;
                g_sup[lev]  += gy;
                const double g_s = gy * t * dn_;
                g_sdn[lev]  += g_s * ax;
                g_ay[lev]   += g_s;
                g_ax[lev]   += gx * (t * t * dn_) + g_s * opt_sdn[lev] + g_prod * r;
            }
            // Clear-sky
            {
                const double gx = g_axc[lev + 1];
                const double gy = g_ayc[lev + 1];
                const double r = optc_rdif[lev], t = optc_tdif[lev];
                const double ax = addc_x[lev], ay = addc_y[lev];
                const double dn_ = 1.0 / (1.0 - r * ax);
                const double s = ay + ax * optc_sdn[lev];
                const double g_dn_ = gx * (t * t * ax) + gy * t * s;
                const double g_prod = g_dn_ * dn_ * dn_;
                gc_rdif[lev] += gx + g_prod * ax;
                gc_tdif[lev] += gx * (2.0 * t * ax * dn_) + gy * dn_ * s;
                gc_sup[lev]  += gy;
                const double g_s = gy * t * dn_;
                gc_sdn[lev]  += g_s * ax;
                g_ayc[lev]   += g_s;
                g_axc[lev]   += gx * (t * t * dn_) + g_s * optc_sdn[lev] + g_prod * r;
            }
        }

        // R3. Reverse surface boundary (sequential write handles g_sfc_alb_dir == g_sfc_alb_dif alias!)
        if (g_sfc_alb_dif) g_sfc_alb_dif[spec] += g_ax[0] + g_axc[0];
        if (lit_sfc) {
            if (g_sfc_alb_dir) g_sfc_alb_dir[spec] += g_ay[0] * direct[0] + g_ayc[0] * direct_c[0];
            g_dir[0]  += g_ay[0]  * alb_dir;
            g_dirc[0] += g_ayc[0] * alb_dir;
        }
    }

    // R4. Reverse top-down direct beam & layer optics (ascending lay = 0..nlay-1, lockstep for reductions!)
    for (int lay = 0; lay < nlay; ++lay) {
        double g_mu0_gpt = 0.0;
        double g_ct_gpt = 0.0, g_cw_gpt = 0.0, g_cg_gpt = 0.0;
        if (active) {
            const int idx = (col * nlay + lay) * ngpt + gpt;
            const int fz_idx = (col * nlay + lay) * fz_nband + fz_b;
            const double mask_v = fz_have_mask ? (double)fz_mask[idx] : 1.0;
            const double fz_tc = (double)fz_cld_tau[fz_idx] * mask_v;
            const double fz_wc = (double)fz_cld_ssa[fz_idx];
            const double fz_gc = (double)fz_cld_asy[fz_idx];
            const double tg = (double)tau[idx];
            const double wg = (double)ssa[idx];
            const double mu0_lay = (double)mu0[col * nlay + lay];
            const bool lit = (mu0_lay > 0.0);

            double ts, ws, gs, tsc, wsc, gsc;
            sw_pair_combine_fwd(tg, wg, fz_tc, fz_wc, fz_gc, ts, ws, gs);
            sw_pair_combine_fwd(tg, wg, (double)zero, (double)zero, (double)zero, tsc, wsc, gsc);

            double rd_a, td_a, rdir_a, tdir_a, tns_a;
            double rd_c, td_c, rdir_c, tdir_c, tns_c;
            sw_pair_layer_fwd(tsc, wsc, gsc, mu0_lay, rd_c, td_c, rdir_c, tdir_c, tns_c);
            sw_pair_layer_fwd(ts,  ws,  gs,  mu0_lay, rd_a, td_a, rdir_a, tdir_a, tns_a);

            // Reverse direct/source scaling
            const double g_tns_a  = g_dir[lay] * direct[lay + 1];
            const double g_rdir_a = lit ? (g_sup[lay] * direct[lay + 1]) : 0.0;
            const double g_tdir_a = lit ? (g_sdn[lay] * direct[lay + 1]) : 0.0;
            g_dir[lay + 1] += g_dir[lay] * tns_a + (lit ? (g_sup[lay] * rdir_a + g_sdn[lay] * tdir_a) : 0.0);

            const double g_tns_c  = g_dirc[lay] * direct_c[lay + 1];
            const double g_rdir_c = lit ? (gc_sup[lay] * direct_c[lay + 1]) : 0.0;
            const double g_tdir_c = lit ? (gc_sdn[lay] * direct_c[lay + 1]) : 0.0;
            g_dirc[lay + 1] += g_dirc[lay] * tns_c + (lit ? (gc_sup[lay] * rdir_c + gc_sdn[lay] * tdir_c) : 0.0);

            // Reverse layer optics
            double g_ts_a, g_ws_a, g_gs_a, g_mu0_a;
            sw_pair_layer_bwd(ts, ws, gs, mu0_lay,
                              g_rdif[lay], g_tdif[lay], g_rdir_a, g_tdir_a, g_tns_a,
                              g_ts_a, g_ws_a, g_gs_a, g_mu0_a);
            double g_ts_c, g_ws_c, g_gs_c, g_mu0_c;
            sw_pair_layer_bwd(tsc, wsc, gsc, mu0_lay,
                              gc_rdif[lay], gc_tdif[lay], g_rdir_c, g_tdir_c, g_tns_c,
                              g_ts_c, g_ws_c, g_gs_c, g_mu0_c);

            // Reverse combine + delta-scale
            double g_tg_a, g_wg_a, g_tc_a, g_wc_a, g_gc_a;
            sw_pair_combine_bwd(tg, wg, fz_tc, fz_wc, fz_gc,
                                g_ts_a, g_ws_a, g_gs_a,
                                g_tg_a, g_wg_a, g_tc_a, g_wc_a, g_gc_a);
            double g_tg_c, g_wg_c, g_tc_c, g_wc_c, g_gc_c;
            sw_pair_combine_bwd(tg, wg, (double)zero, (double)zero, (double)zero,
                                g_ts_c, g_ws_c, g_gs_c,
                                g_tg_c, g_wg_c, g_tc_c, g_wc_c, g_gc_c);

            if (g_tau) g_tau[idx] += g_tg_a + g_tg_c;
            if (g_ssa) g_ssa[idx] += g_wg_a + g_wg_c;
            g_mu0_gpt = g_mu0_a + g_mu0_c;
            g_ct_gpt  = g_tc_a * mask_v;
            g_cw_gpt  = g_wc_a;
            g_cg_gpt  = g_gc_a;
        }

        // Deterministic shared-memory reductions for mu0 and band cloud optics
        s_d0[gl] = active ? g_mu0_gpt : 0.0;
        s_d1[gl] = active ? g_ct_gpt  : 0.0;
        s_d2[gl] = active ? g_cw_gpt  : 0.0;
        s_d3[gl] = active ? g_cg_gpt  : 0.0;
        __syncthreads();
        const int cell_lay = col * nlay + lay;
        if (gl == 0 && g_mu0) {
            double sm = 0.0;
            for (int g = 0; g < ntile; ++g) sm += s_d0[g];
            g_mu0[cell_lay] += sm;
        }
        if (g_fz_cld_tau || g_fz_cld_ssa || g_fz_cld_asy) {
            for (int b = gl; b < fz_nband; b += blockDim.x) {
                double st = 0.0, sw = 0.0, sg = 0.0;
                for (int g = 0; g < ntile; ++g) {
                    if (s_band[g] == b) {
                        st += s_d1[g];
                        sw += s_d2[g];
                        sg += s_d3[g];
                    }
                }
                const int bidx = cell_lay * fz_nband + b;
                if (g_fz_cld_tau) g_fz_cld_tau[bidx] += st;
                if (g_fz_cld_ssa) g_fz_cld_ssa[bidx] += sw;
                if (g_fz_cld_asy) g_fz_cld_asy[bidx] += sg;
            }
        }
        __syncthreads();
    }

    // R5. Reverse top direct beam: direct[top] = direct_c[top] = inc_flux[spec] * mu0[col, top_lay]
    double g_mu0_top = 0.0;
    if (active) {
        const double g_top = g_dir[top] + g_dirc[top];
        if (g_inc_flux) g_inc_flux[spec] += g_top * (double)mu0[col * nlay + top_lay];
        g_mu0_top = g_top * (double)inc_flux[spec];
    }
    s_d0[gl] = g_mu0_top;
    __syncthreads();
    if (gl == 0 && g_mu0) {
        double sm = 0.0;
        for (int g = 0; g < ntile; ++g) sm += s_d0[g];
        g_mu0[col * nlay + top_lay] += sm;
    }

    // R6. Zero written output adjoints if gpt0 == 0
    __syncthreads();
    if (gpt0 == 0) {
        for (int lev = gl; lev < nlev; lev += blockDim.x) {
            g_part_up[col * nlev + lev]  = 0.0;
            g_part_dn[col * nlev + lev]  = 0.0;
            g_part_dir[col * nlev + lev] = 0.0;
        }
        if (gl == 0) {
            g_clr_up[col * nlev + sfc] = 0.0;
            g_clr_up[col * nlev + top] = 0.0;
            g_clr_dn[col * nlev + sfc] = 0.0;
            g_clr_dn[col * nlev + top] = 0.0;
        }
    }
}
