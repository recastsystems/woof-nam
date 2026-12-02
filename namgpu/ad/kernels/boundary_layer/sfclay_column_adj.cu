// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family boundary_layer.
// Derived from the forward kernels in namgpu/kernels/ (phys_sfclayrev.cu, phys_turbl_driver.cu, phys_ysu_column.cu, phys_ysu_glue.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB turbulence driver), a US Government work; YSU and the revised MM5 surface layer of WRF v4.6.1, under the WRF public-domain statement; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// GPU Wengert-Tape Reverse-Mode Adjoint for phys_sfclayrev.cu (sfclay_column)
// Exact unmodified WRF v4.6.1 / ArWen MM5 surface-layer math executed on FP64 RevVar per thread.
#include "ad_rev_tape.cuh"

#define SF_G        ((double)9.81f)
#define SF_RD       ((double)287.0f)
#define SF_RV       ((double)461.6f)
#define SF_CP       ((double)1004.5f)
#define SF_P0       ((double)100000.0f)
#define SF_RCP      ((double)(float)(287.0f / 1004.5f))
#define SF_XLV      ((double)2500000.0f)
#define SF_SVP1     ((double)0.6112f)
#define SF_SVP2     ((double)17.67f)
#define SF_SVP3     ((double)29.65f)
#define SF_SVPT0    ((double)273.15f)
#define SF_EP2      ((double)(float)(287.0f / 461.6f))
#define SF_EP1      ((double)(float)(461.6f / 287.0f - 1.0f))

__device__ __forceinline__ RevVar sf_fmax_sym(const RevVar& a, const RevVar& b) {
    if (a.v > b.v) return a;
    if (a.v < b.v) return b;
    return RevVar(a.v, ad_get_tape()->push2(a.idx, 0.5, b.idx, 0.5));
}
__device__ __forceinline__ RevVar sf_fmax_sym(const RevVar& a, double b) {
    return sf_fmax_sym(a, RevVar(b));
}
__device__ __forceinline__ RevVar sf_fmin_sym(const RevVar& a, const RevVar& b) {
    if (a.v < b.v) return a;
    if (a.v > b.v) return b;
    return RevVar(a.v, ad_get_tape()->push2(a.idx, 0.5, b.idx, 0.5));
}
__device__ __forceinline__ RevVar sf_fmin_sym(const RevVar& a, double b) {
    return sf_fmin_sym(a, RevVar(b));
}

__device__ __forceinline__ RevVar sf_hypot_rev(const RevVar& a, const RevVar& b) {
    double h = hypot(a.v, b.v);
    double wa = (h > 0.0) ? (a.v / h) : 0.0;
    double wb = (h > 0.0) ? (b.v / h) : 0.0;
    return RevVar(h, ad_get_tape()->push2(a.idx, wa, b.idx, wb));
}

__device__ __forceinline__ RevVar sf_log_zratio_rev(const RevVar& num, const RevVar& z0) {
    if (isnan(num.v) || isnan(z0.v)) return num + z0;
    if (z0.v > 0.0) return ad_log(num) - ad_log(z0);
    return ad_log(num) - log(1.1754943508222875e-38);
}

__device__ __forceinline__ RevVar sf_psim_classic_full_rev(const RevVar& z) {
    RevVar x = ad_pow(1.0 - 16.0 * z, 0.25);
    return 2.0 * ad_log(0.5 * (1.0 + x))
         + ad_log(0.5 * (1.0 + x * x)) - 2.0 * ad_atan(x)
         + 2.0 * atan(1.0);
}

__device__ __forceinline__ RevVar sf_psih_classic_full_rev(const RevVar& z) {
    RevVar y = ad_sqrt(1.0 - 16.0 * z);
    return 2.0 * ad_log(0.5 * (1.0 + y));
}

__device__ __forceinline__ RevVar sf_classic_table_rev(const RevVar& z, bool heat) {
    RevVar x = sf_fmin_sym(sf_fmax_sym(-z, 0.0), (double)9.9999f) * 100.0;
    int n = (int)x.v;
    RevVar r = x - (double)n;
    double z0 = -0.01 * (double)n;
    double z1 = -0.01 * (double)(n + 1);
    RevVar f0 = heat ? sf_psih_classic_full_rev(RevVar(z0)) : sf_psim_classic_full_rev(RevVar(z0));
    RevVar f1 = heat ? sf_psih_classic_full_rev(RevVar(z1)) : sf_psim_classic_full_rev(RevVar(z1));
    return f0 + r * (f1 - f0);
}

__device__ __forceinline__ RevVar sf_psim_stable_full_rev(const RevVar& z) {
    return (-(double)6.1f) * ad_log(z + ad_pow(1.0 + ad_pow(z, 2.5), (double)(1.0f / 2.5f)));
}

__device__ __forceinline__ RevVar sf_psih_stable_full_rev(const RevVar& z) {
    return (-(double)5.3f) * ad_log(z + ad_pow(1.0 + ad_pow(z, (double)1.1f), (double)(1.0f / 1.1f)));
}

__device__ __forceinline__ RevVar sf_psim_unstable_full_rev(const RevVar& z) {
    RevVar x = ad_pow(1.0 - 16.0 * z, 0.25);
    RevVar psimk = 2.0 * ad_log(0.5 * (1.0 + x))
                 + ad_log(0.5 * (1.0 + x * x)) - 2.0 * ad_atan(x)
                 + 2.0 * atan(1.0);
    RevVar ym = ad_pow(1.0 - 10.0 * z, (double)0.33f);
    double rt3 = sqrt(3.0);
    RevVar psimc = 1.5 * ad_log((ym * ym + ym + 1.0) / 3.0)
                 - rt3 * ad_atan((2.0 * ym + 1.0) / rt3)
                 + 4.0 * atan(1.0) / rt3;
    return (psimk + z * z * psimc) / (1.0 + z * z);
}

__device__ __forceinline__ RevVar sf_psih_unstable_full_rev(const RevVar& z) {
    RevVar y = ad_sqrt(1.0 - 16.0 * z);
    RevVar psihk = 2.0 * ad_log((1.0 + y) * 0.5);
    RevVar yh = ad_pow(1.0 - 34.0 * z, (double)0.33f);
    double rt3 = sqrt(3.0);
    RevVar psihc = 1.5 * ad_log((yh * yh + yh + 1.0) / 3.0)
                 - rt3 * ad_atan((2.0 * yh + 1.0) / rt3)
                 + 4.0 * atan(1.0) / rt3;
    return (psihk + z * z * psihc) / (1.0 + z * z);
}

__device__ __forceinline__ RevVar sf_rev_table_rev(RevVar z, int which) {
    bool unstable = which >= 2;
    z = unstable ? sf_fmin_sym(z, 0.0) : sf_fmax_sym(z, 0.0);
    RevVar x = (unstable ? (-z) : z) * 100.0;
    int n = (int)x.v;
    if (n + 1 >= 1000) {
        if (which == 0) return sf_psim_stable_full_rev(z);
        if (which == 1) return sf_psih_stable_full_rev(z);
        if (which == 2) return sf_psim_unstable_full_rev(z);
        return sf_psih_unstable_full_rev(z);
    }
    RevVar r = x - (double)n;
    double sign = unstable ? -1.0 : 1.0;
    double z0 = sign * 0.01 * (double)n;
    double z1 = sign * 0.01 * (double)(n + 1);
    RevVar f0, f1;
    if (which == 0) { f0 = sf_psim_stable_full_rev(RevVar(z0)); f1 = sf_psim_stable_full_rev(RevVar(z1)); }
    else if (which == 1) { f0 = sf_psih_stable_full_rev(RevVar(z0)); f1 = sf_psih_stable_full_rev(RevVar(z1)); }
    else if (which == 2) { f0 = sf_psim_unstable_full_rev(RevVar(z0)); f1 = sf_psim_unstable_full_rev(RevVar(z1)); }
    else { f0 = sf_psih_unstable_full_rev(RevVar(z0)); f1 = sf_psih_unstable_full_rev(RevVar(z1)); }
    return f0 + r * (f1 - f0);
}

__device__ __forceinline__ RevVar sf_psim_stable_rev(const RevVar& z)   { return sf_rev_table_rev(z, 0); }
__device__ __forceinline__ RevVar sf_psih_stable_rev(const RevVar& z)   { return sf_rev_table_rev(z, 1); }
__device__ __forceinline__ RevVar sf_psim_unstable_rev(const RevVar& z) { return sf_rev_table_rev(z, 2); }
__device__ __forceinline__ RevVar sf_psih_unstable_rev(const RevVar& z) { return sf_rev_table_rev(z, 3); }

__device__ __forceinline__ RevVar sf_zolri_residual_rev(RevVar& zeta, const RevVar& ri,
                                                        const RevVar& z, const RevVar& z0) {
    if (zeta.v * ri.v < 0.0) zeta = RevVar(0.0);
    RevVar zeta0 = zeta * z0 / z;
    RevVar zeta3 = zeta + zeta0;
    RevVar fm, fh;
    RevVar lz = sf_log_zratio_rev(z + z0, z0);
    if (ri.v < 0.0) {
        fm = lz - (sf_psim_unstable_rev(zeta3) - sf_psim_unstable_rev(zeta0));
        fh = lz - (sf_psih_unstable_rev(zeta3) - sf_psih_unstable_rev(zeta0));
    } else {
        fm = lz - (sf_psim_stable_rev(zeta3) - sf_psim_stable_rev(zeta0));
        fh = lz - (sf_psih_stable_rev(zeta3) - sf_psih_stable_rev(zeta0));
    }
    return zeta * fh / (fm * fm) - ri;
}

__device__ __forceinline__ RevVar sf_zolri_rev(const RevVar& ri, const RevVar& z, const RevVar& z0) {
    RevVar x1(ri.v < 0.0 ? -5.0 : 0.0);
    RevVar x2(ri.v < 0.0 ?  0.0 : 5.0);
    RevVar fx1 = sf_zolri_residual_rev(x1, ri, z, z0);
    RevVar fx2 = sf_zolri_residual_rev(x2, ri, z, z0);
    RevVar result = (fabs(fx1.v) < fabs(fx2.v)) ? x1 : x2;
    int iter = 0;
    while (fabs(x1.v - x2.v) > (double)0.01f) {
        if (iter == 10 || fx1.v == fx2.v) return result;
        if (fabs(fx2.v) < fabs(fx1.v)) {
            x1 = x1 - fx1 / (fx2 - fx1) * (x2 - x1);
            fx1 = sf_zolri_residual_rev(x1, ri, z, z0);
            result = x1;
        } else {
            x2 = x2 - fx2 / (fx2 - fx1) * (x2 - x1);
            fx2 = sf_zolri_residual_rev(x2, ri, z, z0);
            result = x2;
        }
        ++iter;
    }
    return result;
}

__device__ __forceinline__ RevVar sf_rev_heat_psi_rev(const RevVar& zol, const RevVar& za,
                                                      const RevVar& rough, double height) {
    RevVar zh = zol * (height + rough) / za;
    RevVar z0 = zol * rough / za;
    if (zol.v > 0.0) return sf_psih_stable_rev(zh) - sf_psih_stable_rev(z0);
    if (zol.v < 0.0) return sf_psih_unstable_rev(zh) - sf_psih_unstable_rev(z0);
    return RevVar(0.0);
}

extern "C" __global__ void sfclay_column_adj(
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ t, const float* __restrict__ qv,
    const float* __restrict__ p, const float* __restrict__ dz8w,
    const float* __restrict__ psfc, const float* __restrict__ tsk,
    const float* __restrict__ pblh, const float* __restrict__ mavail,
    const float* __restrict__ xland, const float* __restrict__ lakemask,
    const float* __restrict__ znt, const float* __restrict__ ust, const float* __restrict__ mol,
    const float* __restrict__ hfx, const float* __restrict__ qfx, const float* __restrict__ qsfc,
    const float* __restrict__ zol_o,
    // Adjoint arrays (45 float arrays, indices 0..44)
    double* __restrict__ adj_u, double* __restrict__ adj_v,
    double* __restrict__ adj_t, double* __restrict__ adj_qv,
    double* __restrict__ adj_p, double* __restrict__ adj_dz8w,
    double* __restrict__ adj_psfc, double* __restrict__ adj_tsk,
    double* __restrict__ adj_pblh, double* __restrict__ adj_mavail,
    double* __restrict__ adj_znt, double* __restrict__ adj_ust, double* __restrict__ adj_mol,
    double* __restrict__ adj_hfx, double* __restrict__ adj_qfx, double* __restrict__ adj_qsfc,
    double* __restrict__ adj_zol_o, double* __restrict__ adj_regime_o,
    double* __restrict__ adj_psim_o, double* __restrict__ adj_psih_o,
    double* __restrict__ adj_fm_o, double* __restrict__ adj_fh_o,
    double* __restrict__ adj_lh_o, double* __restrict__ adj_u10_o,
    double* __restrict__ adj_v10_o, double* __restrict__ adj_th2_o,
    double* __restrict__ adj_t2_o, double* __restrict__ adj_q2_o,
    double* __restrict__ adj_chs_o, double* __restrict__ adj_chs2_o,
    double* __restrict__ adj_cqs2_o, double* __restrict__ adj_flhc_o,
    double* __restrict__ adj_flqc_o, double* __restrict__ adj_qgh_o,
    double* __restrict__ adj_rmol_o, double* __restrict__ adj_wspd_o,
    double* __restrict__ adj_br_o, double* __restrict__ adj_gz1_o,
    double* __restrict__ adj_cpm_o, double* __restrict__ adj_ck_o,
    double* __restrict__ adj_cka_o, double* __restrict__ adj_cd_o,
    double* __restrict__ adj_cda_o,
    const float dx_f, const int option, const int isfflx, const int isftcflx, const int iz0tlnd, const int n,
    AdTapeNode* __restrict__ tape_nodes,
    double* __restrict__ tape_adjs,
    const int tape_cap,
    int* __restrict__ overflow_flag,
    int tid_base, int tid_count)
{
    // This launch's range of threads (namgpu.ad._buffers.tape_chunks): the tape is held for these only.
    if (_ad_flat_tid() < tid_base || _ad_flat_tid() >= tid_base + tid_count) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int tid = _ad_flat_tid() - tid_base;
    AdThreadTape tape;
    tape.init(tape_nodes + (size_t)tid * (size_t)tape_cap,
              tape_adjs + (size_t)tid * (size_t)tape_cap,
              tape_cap);
    ad_bind_tape(&tape);

    const double karman = (double)0.4f;
    const double ep1 = SF_EP1;
    const double xka = (double)2.4e-5f;
    const double dx = (double)dx_f;

    bool land = xland[idx] < 1.5f;

    RevVar uu = RevVar::input(u[idx]);
    RevVar vv = RevVar::input(v[idx]);
    RevVar temp = RevVar::input(t[idx]);
    RevVar qvx = RevVar::input(qv[idx]);
    RevVar press = RevVar::input(p[idx]);
    RevVar dz8w_v = RevVar::input(dz8w[idx]);
    RevVar ps = RevVar::input(psfc[idx]);
    RevVar ground_t = RevVar::input(tsk[idx]);
    RevVar pblh_v = RevVar::input(pblh[idx]);
    RevVar mavail_v = RevVar::input(mavail[idx]);

    RevVar z0 = RevVar::input(znt[idx]);
    RevVar old_ust = RevVar::input(ust[idx]);
    RevVar old_mol = RevVar::input(mol[idx]);
    RevVar old_hfx = RevVar::input(hfx[idx]);
    RevVar old_qfx = RevVar::input(qfx[idx]);
    RevVar qs_in = RevVar::input(qsfc[idx]);
    RevVar old_zol = RevVar::input(zol_o[idx]);

    RevVar qs = qs_in;

    RevVar thgb = ground_t * ad_pow(SF_P0 / ps, SF_RCP);
    RevVar thx = temp * ad_pow(SF_P0 / press, SF_RCP);
    RevVar thvx = thx * (1.0 + ep1 * qvx);
    RevVar tv = temp * (1.0 + ep1 * qvx);
    RevVar cpm = SF_CP * (1.0 + (double)0.8f * qvx);
    RevVar es = SF_SVP1 * ad_exp(SF_SVP2 * (ground_t - SF_SVPT0) / (ground_t - SF_SVP3));
    if (!land && lakemask[idx] == 0.0f) es = es * (double)0.98f;
    if (!land || qs.v <= 0.0) qs = SF_EP2 * es / (ps / 1000.0 - es);
    RevVar es_air = SF_SVP1 * ad_exp(SF_SVP2 * (temp - SF_SVPT0) / (temp - SF_SVP3));
    RevVar qgh = SF_EP2 * es_air / (press / 1000.0 - es_air);
    RevVar rho = ps / (SF_RD * tv);
    RevVar za = 0.5 * dz8w_v;
    RevVar gz1, gz2, gz10;
    if (option == 91) {
        gz1 = sf_log_zratio_rev(za, z0);
        gz2 = sf_log_zratio_rev(RevVar(2.0), z0);
        gz10 = sf_log_zratio_rev(RevVar(10.0), z0);
    } else {
        gz1 = sf_log_zratio_rev(za + z0, z0);
        gz2 = sf_log_zratio_rev(2.0 + z0, z0);
        gz10 = sf_log_zratio_rev(10.0 + z0, z0);
    }

    RevVar tskv = thgb * (1.0 + ep1 * qs);
    RevVar dthv = thvx - tskv;
    RevVar wspd0 = sf_hypot_rev(uu, vv);
    RevVar vconv;
    if (land) {
        RevVar fluxc = sf_fmax_sym(old_hfx / rho / SF_CP + ep1 * tskv * old_qfx / rho, 0.0);
        vconv = ad_pow(SF_G / ground_t * pblh_v * fluxc, (double)0.33f);
    } else {
        vconv = ad_sqrt(sf_fmax_sym(-dthv, 0.0));
    }
    double vsgd = (double)0.32f * pow(fmax(dx / 5000.0 - 1.0, 0.0), (double)0.33f);
    RevVar wspd = sf_fmax_sym(ad_sqrt(wspd0 * wspd0 + vconv * vconv + vsgd * vsgd), (double)0.1f);
    RevVar br = SF_G / thx * za * dthv / (wspd * wspd);
    if (old_mol.v < 0.0) br = sf_fmin_sym(br, 0.0);

    RevVar psim(0.0), psih(0.0), psim10(0.0), psih10(0.0);
    RevVar psim2(0.0), psih2(0.0), pq(0.0), pq2(0.0), pq10(0.0);
    RevVar zol = old_zol;
    RevVar regime(0.0), rmol(0.0);
    if (option == 91) {
        if (br.v >= (double)0.2f) {
            regime = RevVar(1.0);
            psim = sf_fmax_sym(-10.0 * gz1, -10.0); psih = psim;
            psim10 = sf_fmax_sym(10.0 / za * psim, -10.0); psih10 = psim10;
            psim2 = sf_fmax_sym(2.0 / za * psim, -10.0); psih2 = psim2;
            RevVar za_over_l = (old_ust.v < (double)0.01f) ? (br * gz1)
                : (karman * SF_G / thx * za * old_mol / (old_ust * old_ust));
            rmol = sf_fmin_sym(za_over_l, (double)9.999f) / za;
        } else if (br.v > 0.0) {
            regime = RevVar(2.0);
            psim = sf_fmax_sym(-5.0 * br * gz1 / ((double)1.1f - 5.0 * br), -10.0);
            psih = psim;
            psim10 = sf_fmax_sym(10.0 / za * psim, -10.0); psih10 = psim10;
            psim2 = sf_fmax_sym(2.0 / za * psim, -10.0); psih2 = psim2;
            zol = br * gz1 / ((double)1.00001f - 5.0 * br);
            if (zol.v > 0.5) {
                zol = ((double)1.89f * gz1 + (double)44.2f) * br * br
                    + ((double)1.18f * gz1 - (double)1.37f) * br;
                zol = sf_fmin_sym(zol, (double)9.999f);
            }
            rmol = zol / za;
        } else if (br.v == 0.0) {
            regime = RevVar(3.0);
            zol = (old_ust.v < (double)0.01f) ? (br * gz1)
                : (karman * SF_G / thx * za * old_mol / (old_ust * old_ust));
            rmol = zol / za;
        } else {
            regime = RevVar(4.0);
            zol = (old_ust.v < (double)0.01f) ? (br * gz1)
                : (karman * SF_G / thx * za * old_mol / (old_ust * old_ust));
            RevVar zol10 = sf_fmax_sym(sf_fmin_sym(10.0 / za * zol, 0.0), -(double)9.9999f);
            RevVar zol2 = sf_fmax_sym(sf_fmin_sym(2.0 / za * zol, 0.0), -(double)9.9999f);
            zol = sf_fmax_sym(sf_fmin_sym(zol, 0.0), -(double)9.9999f);
            psim = sf_classic_table_rev(zol, false); psih = sf_classic_table_rev(zol, true);
            psim10 = sf_classic_table_rev(zol10, false); psih10 = sf_classic_table_rev(zol10, true);
            psim2 = sf_classic_table_rev(zol2, false); psih2 = sf_classic_table_rev(zol2, true);
            psih = sf_fmin_sym(psih, (double)0.9f * gz1); psim = sf_fmin_sym(psim, (double)0.9f * gz1);
            psih2 = sf_fmin_sym(psih2, (double)0.9f * gz2);
            psim10 = sf_fmin_sym(psim10, (double)0.9f * gz10);
            psih10 = sf_fmin_sym(psih10, (double)0.9f * gz10);
            rmol = zol / za;
        }
    } else {
        zol = RevVar(0.0);
        if (br.v > 0.0) zol = sf_zolri_rev(sf_fmin_sym(br, 250.0), za, z0);
        else if (br.v < 0.0)
            zol = (old_ust.v < (double)0.001f) ? (br * gz1)
                : sf_zolri_rev(sf_fmax_sym(br, -250.0), za, z0);
        RevVar zz = zol * (za + z0) / za;
        RevVar z10 = zol * (10.0 + z0) / za;
        RevVar z2 = zol * (2.0 + z0) / za;
        RevVar zz0 = zol * z0 / za;
        RevVar scalar_z = land ? (zol * (double)0.01f / za) : zz0;
        if (br.v > 0.0) {
            regime = RevVar(1.0);
            psim = sf_psim_stable_rev(zz) - sf_psim_stable_rev(zz0);
            psih = sf_psih_stable_rev(zz) - sf_psih_stable_rev(zz0);
            psim10 = sf_psim_stable_rev(z10) - sf_psim_stable_rev(zz0);
            psih10 = sf_psih_stable_rev(z10) - sf_psih_stable_rev(zz0);
            psim2 = sf_psim_stable_rev(z2) - sf_psim_stable_rev(zz0);
            psih2 = sf_psih_stable_rev(z2) - sf_psih_stable_rev(zz0);
            pq = sf_psih_stable_rev(zol) - sf_psih_stable_rev(scalar_z);
            pq2 = sf_psih_stable_rev(2.0 / za * zol) - sf_psih_stable_rev(scalar_z);
            pq10 = sf_psih_stable_rev(10.0 / za * zol) - sf_psih_stable_rev(scalar_z);
        } else if (br.v == 0.0) {
            regime = RevVar(3.0); zol = RevVar(0.0);
        } else {
            regime = RevVar(4.0);
            psim = sf_psim_unstable_rev(zz) - sf_psim_unstable_rev(zz0);
            psih = sf_psih_unstable_rev(zz) - sf_psih_unstable_rev(zz0);
            psim10 = sf_psim_unstable_rev(z10) - sf_psim_unstable_rev(zz0);
            psih10 = sf_psih_unstable_rev(z10) - sf_psih_unstable_rev(zz0);
            psim2 = sf_psim_unstable_rev(z2) - sf_psim_unstable_rev(zz0);
            psih2 = sf_psih_unstable_rev(z2) - sf_psih_unstable_rev(zz0);
            pq = sf_psih_unstable_rev(zol) - sf_psih_unstable_rev(scalar_z);
            pq2 = sf_psih_unstable_rev(2.0 / za * zol) - sf_psih_unstable_rev(scalar_z);
            pq10 = sf_psih_unstable_rev(10.0 / za * zol) - sf_psih_unstable_rev(scalar_z);
            psih = sf_fmin_sym(psih, (double)0.9f * gz1); psim = sf_fmin_sym(psim, (double)0.9f * gz1);
            psih2 = sf_fmin_sym(psih2, (double)0.9f * gz2);
            psim10 = sf_fmin_sym(psim10, (double)0.9f * gz10);
            psih10 = sf_fmin_sym(psih10, (double)0.9f * gz10);
        }
        rmol = zol / za;
    }

    RevVar psix = gz1 - psim;
    RevVar psix10 = gz10 - psim10;
    RevVar psit = (option == 91) ? sf_fmax_sym(gz1 - psih, 2.0) : (gz1 - psih);
    RevVar psit2 = gz2 - psih2;
    RevVar zl = land ? RevVar((double)0.01f) : z0;
    RevVar psiq = ad_log(karman * old_ust * za / xka + za / zl)
                - ((option == 91) ? psih : pq);
    RevVar psiq2 = ad_log(karman * old_ust * 2.0 / xka + 2.0 / zl)
                 - ((option == 91) ? psih2 : pq2);
    RevVar psiq10 = ad_log(karman * old_ust * 10.0 / xka + 10.0 / zl)
                  - ((option == 91) ? psih10 : pq10);

    if (!land) {
        RevVar visc = ((double)1.32f + (double)0.009f * (temp - (double)273.15f)) * (double)1.0e-5f;
        RevVar restar = old_ust * z0 / visc;
        RevVar z0t = sf_fmin_sym(sf_fmax_sym((double)5.5e-5f * ad_pow(restar, -(double)0.60f), (double)2.0e-9f),
                                 (double)1.0e-4f);
        if (option == 91) {
            psiq = sf_fmax_sym(ad_log((za + z0t) / z0t) - psih, 2.0);
            psit = sf_fmax_sym(ad_log((za + z0t) / z0t) - psih, 2.0);
            psiq2 = sf_fmax_sym(ad_log((2.0 + z0t) / z0t) - psih2, 2.0);
            psit2 = sf_fmax_sym(ad_log((2.0 + z0t) / z0t) - psih2, 2.0);
            psiq10 = sf_fmax_sym(ad_log((10.0 + z0t) / z0t) - psih10, 2.0);
        } else {
            // Note: height in sf_rev_heat_psi for za is RevVar za, NOT constant!
            RevVar zh_a = zol * (za + z0t) / za;
            RevVar z0_a = zol * z0t / za;
            if (zol.v > 0.0) psih = sf_psih_stable_rev(zh_a) - sf_psih_stable_rev(z0_a);
            else if (zol.v < 0.0) psih = sf_psih_unstable_rev(zh_a) - sf_psih_unstable_rev(z0_a);
            else psih = RevVar(0.0);
            psih2 = sf_rev_heat_psi_rev(zol, za, z0t, 2.0);
            psih10 = sf_rev_heat_psi_rev(zol, za, z0t, 10.0);
            psit = ad_log((za + z0t) / z0t) - psih;
            psit2 = ad_log((2.0 + z0t) / z0t) - psih2;
            psiq = psit; psiq2 = psit2;
            psiq10 = ad_log((10.0 + z0t) / z0t) - psih10;
        }
    }

    if (isftcflx == 1 && !land) {
        RevVar z0q((double)1.0e-4f);
        if (option == 91) {
            psiq = ad_log(za / z0q) - psih;
            psiq2 = ad_log(2.0 / z0q) - psih2;
            psiq10 = ad_log(10.0 / z0q) - psih10;
        } else {
            RevVar zh_a = zol * (za + z0q) / za;
            RevVar z0_a = zol * z0q / za;
            if (zol.v > 0.0) psih = sf_psih_stable_rev(zh_a) - sf_psih_stable_rev(z0_a);
            else if (zol.v < 0.0) psih = sf_psih_unstable_rev(zh_a) - sf_psih_unstable_rev(z0_a);
            else psih = RevVar(0.0);
            psih2 = sf_rev_heat_psi_rev(zol, za, z0q, 2.0);
            psih10 = sf_rev_heat_psi_rev(zol, za, z0q, 10.0);
            psiq = ad_log((za + z0q) / z0q) - psih;
            psiq2 = ad_log((2.0 + z0q) / z0q) - psih2;
            psiq10 = ad_log((10.0 + z0q) / z0q) - psih10;
        }
        psit = psiq; psit2 = psiq2;
    } else if (isftcflx == 2 && !land) {
        RevVar visc = ((double)1.32f + (double)0.009f * (temp - (double)273.15f)) * (double)1.0e-5f;
        RevVar restar = old_ust * z0 / visc;
        RevVar gz0t = (double)0.4f * ((double)7.3f * ad_pow(restar, 0.25) * sqrt((double)0.71f) - 5.0);
        RevVar gz0q = (double)0.4f * ((double)7.3f * ad_pow(restar, 0.25) * sqrt((double)0.60f) - 5.0);
        if (option == 91) {
            psit = gz1 - psih + gz0t; psiq = gz1 - psih + gz0q;
            psit2 = gz2 - psih2 + gz0t; psiq2 = gz2 - psih2 + gz0q;
            psiq10 = gz10 - psih + gz0q;
        } else {
            RevVar z0t = z0 / ad_exp(gz0t);
            RevVar z0q = z0 / ad_exp(gz0q);
            RevVar pht(0.0);
            {
                RevVar zh_a = zol * (za + z0t) / za;
                RevVar z0_a = zol * z0t / za;
                if (zol.v > 0.0) pht = sf_psih_stable_rev(zh_a) - sf_psih_stable_rev(z0_a);
                else if (zol.v < 0.0) pht = sf_psih_unstable_rev(zh_a) - sf_psih_unstable_rev(z0_a);
            }
            RevVar pht2 = sf_rev_heat_psi_rev(zol, za, z0t, 2.0);
            psit = ad_log((za + z0t) / z0t) - pht;
            psit2 = ad_log((2.0 + z0t) / z0t) - pht2;
            {
                RevVar zh_a = zol * (za + z0q) / za;
                RevVar z0_a = zol * z0q / za;
                if (zol.v > 0.0) psih = sf_psih_stable_rev(zh_a) - sf_psih_stable_rev(z0_a);
                else if (zol.v < 0.0) psih = sf_psih_unstable_rev(zh_a) - sf_psih_unstable_rev(z0_a);
                else psih = RevVar(0.0);
            }
            psih2 = sf_rev_heat_psi_rev(zol, za, z0q, 2.0);
            psih10 = sf_rev_heat_psi_rev(zol, za, z0q, 10.0);
            psiq = ad_log((za + z0q) / z0q) - psih;
            psiq2 = ad_log((2.0 + z0q) / z0q) - psih2;
            psiq10 = ad_log((10.0 + z0q) / z0q) - psih10;
        }
    }

    RevVar ck = (karman / psix10) * (karman / psiq10);
    RevVar cd = (karman / psix10) * (karman / psix10);
    RevVar cka = (karman / psix) * (karman / psiq);
    RevVar cda = (karman / psix) * (karman / psix);
    if (iz0tlnd >= 1 && land) {
        RevVar visc = ((double)1.32f + (double)0.009f * (temp - (double)273.15f)) * (double)1.0e-5f;
        RevVar restar = old_ust * z0 / visc;
        RevVar czil = (iz0tlnd == 1) ? ad_pow(10.0, -(double)0.40f * z0 / (double)0.07f) : RevVar((double)0.1f);
        if (option == 91) {
            RevVar add = czil * karman * ad_sqrt(restar);
            psit = psiq = gz1 - psih + add;
            psit2 = psiq2 = gz2 - psih2 + add;
        } else {
            RevVar z0t = z0 / ad_exp(czil * karman * ad_sqrt(restar));
            {
                RevVar zh_a = zol * (za + z0t) / za;
                RevVar z0_a = zol * z0t / za;
                if (zol.v > 0.0) psih = sf_psih_stable_rev(zh_a) - sf_psih_stable_rev(z0_a);
                else if (zol.v < 0.0) psih = sf_psih_unstable_rev(zh_a) - sf_psih_unstable_rev(z0_a);
                else psih = RevVar(0.0);
            }
            psih2 = sf_rev_heat_psi_rev(zol, za, z0t, 2.0);
            psih10 = sf_rev_heat_psi_rev(zol, za, z0t, 10.0);
            psit = psiq = ad_log((za + z0t) / z0t) - psih;
            psit2 = psiq2 = ad_log((2.0 + z0t) / z0t) - psih2;
        }
    }

    RevVar new_ust = 0.5 * old_ust + 0.5 * karman * wspd / psix;
    RevVar u10 = uu * psix10 / psix;
    RevVar v10 = vv * psix10 / psix;
    RevVar th2 = thgb + (thx - thgb) * psit2 / psit;
    RevVar q2 = qs + (qvx - qs) * psiq2 / psiq;
    RevVar t2 = th2 * ad_pow(ps / SF_P0, SF_RCP);
    if (land) new_ust = sf_fmax_sym(new_ust, (option == 91) ? (double)0.1f : (double)0.001f);
    RevVar new_mol = karman * (thx - thgb) / psit;

    RevVar z0out = z0;
    if (isfflx && !land) {
        z0out = sf_fmin_sym((double)0.0185f * new_ust * new_ust / SF_G
                            + (double)0.11f * (double)1.5e-5f / new_ust, (double)2.85e-3f);
        if (isftcflx != 0) {
            RevVar zw = sf_fmin_sym(ad_pow(new_ust / (double)1.06f, (double)0.3f), 1.0);
            RevVar zn1 = (double)0.011f * new_ust * new_ust / SF_G + (double)1.59e-5f;
            RevVar zn2 = 10.0 * ad_exp(-(double)9.5f * ad_pow(new_ust, -(double)0.3333f))
                       + (double)0.11f * (double)1.5e-5f / sf_fmax_sym(new_ust, (double)0.01f);
            z0out = sf_fmin_sym(sf_fmax_sym((1.0 - zw) * zn1 + zw * zn2, (double)1.27e-7f),
                                (double)2.85e-3f);
        }
    }

    RevVar flhc(0.0), flqc(0.0), new_hfx(0.0), new_qfx(0.0);
    RevVar lh(0.0), chs(0.0), chs2(0.0), cqs2(0.0);
    if (isfflx) {
        flqc = rho * mavail_v * new_ust * karman / psiq;
        if (fabs(thx.v - thgb.v) > (double)1.0e-5f)
            flhc = cpm * rho * new_ust * new_mol / (thx - thgb);
        new_qfx = flqc * (qs - qvx);
        lh = SF_XLV * new_qfx;
        new_hfx = flhc * (thgb - thx);
        chs = new_ust * karman / psiq;
        cqs2 = new_ust * karman / psiq2;
        chs2 = new_ust * karman / psit2;
    }

    // Check overflow
    if (tape.overflow) atomicOr(overflow_flag, 1);

    // Reverse sweep
    tape.zero_adjs();
    tape.seed(z0out.idx,   adj_znt[idx]);
    tape.seed(new_ust.idx, adj_ust[idx]);
    tape.seed(new_mol.idx, adj_mol[idx]);
    tape.seed(new_hfx.idx, adj_hfx[idx]);
    tape.seed(new_qfx.idx, adj_qfx[idx]);
    tape.seed(qs.idx,      adj_qsfc[idx]);
    tape.seed(zol.idx,     adj_zol_o[idx]);
    tape.seed(regime.idx,  adj_regime_o[idx]);
    tape.seed(psim.idx,    adj_psim_o[idx]);
    tape.seed(psih.idx,    adj_psih_o[idx]);
    tape.seed(psix.idx,    adj_fm_o[idx]);
    tape.seed(psit.idx,    adj_fh_o[idx]);
    tape.seed(lh.idx,      adj_lh_o[idx]);
    tape.seed(u10.idx,     adj_u10_o[idx]);
    tape.seed(v10.idx,     adj_v10_o[idx]);
    tape.seed(th2.idx,     adj_th2_o[idx]);
    tape.seed(t2.idx,      adj_t2_o[idx]);
    tape.seed(q2.idx,      adj_q2_o[idx]);
    tape.seed(chs.idx,     adj_chs_o[idx]);
    tape.seed(chs2.idx,    adj_chs2_o[idx]);
    tape.seed(cqs2.idx,    adj_cqs2_o[idx]);
    tape.seed(flhc.idx,    adj_flhc_o[idx]);
    tape.seed(flqc.idx,    adj_flqc_o[idx]);
    tape.seed(qgh.idx,     adj_qgh_o[idx]);
    tape.seed(rmol.idx,    adj_rmol_o[idx]);
    tape.seed(wspd.idx,    adj_wspd_o[idx]);
    tape.seed(br.idx,      adj_br_o[idx]);
    tape.seed(gz1.idx,     adj_gz1_o[idx]);
    tape.seed(cpm.idx,     adj_cpm_o[idx]);
    tape.seed(ck.idx,      adj_ck_o[idx]);
    tape.seed(cka.idx,     adj_cka_o[idx]);
    tape.seed(cd.idx,      adj_cd_o[idx]);
    tape.seed(cda.idx,     adj_cda_o[idx]);

    tape.backward();

    // Zero pure outputs
    adj_regime_o[idx] = 0.0;
    adj_psim_o[idx] = 0.0;
    adj_psih_o[idx] = 0.0;
    adj_fm_o[idx] = 0.0;
    adj_fh_o[idx] = 0.0;
    adj_lh_o[idx] = 0.0;
    adj_u10_o[idx] = 0.0;
    adj_v10_o[idx] = 0.0;
    adj_th2_o[idx] = 0.0;
    adj_t2_o[idx] = 0.0;
    adj_q2_o[idx] = 0.0;
    adj_chs_o[idx] = 0.0;
    adj_chs2_o[idx] = 0.0;
    adj_cqs2_o[idx] = 0.0;
    adj_flhc_o[idx] = 0.0;
    adj_flqc_o[idx] = 0.0;
    adj_qgh_o[idx] = 0.0;
    adj_rmol_o[idx] = 0.0;
    adj_wspd_o[idx] = 0.0;
    adj_br_o[idx] = 0.0;
    adj_gz1_o[idx] = 0.0;
    adj_cpm_o[idx] = 0.0;
    adj_ck_o[idx] = 0.0;
    adj_cka_o[idx] = 0.0;
    adj_cd_o[idx] = 0.0;
    adj_cda_o[idx] = 0.0;

    // Replace INOUT outputs with dJ/din
    adj_znt[idx]   = tape.grad(z0.idx);
    adj_ust[idx]   = tape.grad(old_ust.idx);
    adj_mol[idx]   = tape.grad(old_mol.idx);
    adj_hfx[idx]   = tape.grad(old_hfx.idx);
    adj_qfx[idx]   = tape.grad(old_qfx.idx);
    adj_qsfc[idx]  = tape.grad(qs_in.idx);
    adj_zol_o[idx] = tape.grad(old_zol.idx);

    // Accumulate into const inputs
    adj_u[idx]      += tape.grad(uu.idx);
    adj_v[idx]      += tape.grad(vv.idx);
    adj_t[idx]      += tape.grad(temp.idx);
    adj_qv[idx]     += tape.grad(qvx.idx);
    adj_p[idx]      += tape.grad(press.idx);
    adj_dz8w[idx]   += tape.grad(dz8w_v.idx);
    adj_psfc[idx]   += tape.grad(ps.idx);
    adj_tsk[idx]    += tape.grad(ground_t.idx);
    adj_pblh[idx]   += tape.grad(pblh_v.idx);
    adj_mavail[idx] += tape.grad(mavail_v.idx);
}
