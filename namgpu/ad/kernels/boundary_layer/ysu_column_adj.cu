// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family boundary_layer.
// Derived from the forward kernels in namgpu/kernels/ (phys_sfclayrev.cu, phys_turbl_driver.cu, phys_ysu_column.cu, phys_ysu_glue.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB turbulence driver), a US Government work; YSU and the revised MM5 surface layer of WRF v4.6.1, under the WRF public-domain statement; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// GPU Wengert-Tape Reverse-Mode Adjoint for phys_ysu_column.cu (ysu_column)
// Exact unmodified WRF v4.6.1 / ArWen YSU PBL column math (incl. Thomas solves) on FP64 RevVar.
#include "ad_rev_tape.cuh"

#define YSU_G       ((double)9.81f)
#define YSU_RD      ((double)287.0f)
#define YSU_RV      ((double)461.6f)
#define YSU_CP      ((double)1004.5f)
#define YSU_P0      ((double)100000.0f)
#define YSU_RCP     ((double)(float)(287.0f / 1004.5f))
#define YSU_XLV     ((double)2500000.0f)
#define YSU_EP2     ((double)(float)(287.0f / 461.6f))
#define YSU_EP1     ((double)(float)(461.6f / 287.0f - 1.0f))

#define YSU_KMAX    128
#define YSUWS_SLOTS 18
#define YSUWS_LANES 32

__device__ __forceinline__ RevVar ysu_min_rev(const RevVar& a, const RevVar& b) {
    if (a.v != a.v) return a;
    if (a.v < b.v) return a;
    if (a.v > b.v) return b;
    return RevVar(a.v, ad_get_tape()->push2(a.idx, 0.5, b.idx, 0.5));
}
__device__ __forceinline__ RevVar ysu_min_rev(const RevVar& a, double b) {
    return ysu_min_rev(a, RevVar(b));
}
__device__ __forceinline__ RevVar ysu_max_rev(const RevVar& a, const RevVar& b) {
    if (a.v != a.v) return a;
    if (a.v > b.v) return a;
    if (a.v < b.v) return b;
    return RevVar(a.v, ad_get_tape()->push2(a.idx, 0.5, b.idx, 0.5));
}
__device__ __forceinline__ RevVar ysu_max_rev(const RevVar& a, double b) {
    return ysu_max_rev(a, RevVar(b));
}
__device__ __forceinline__ RevVar ysu_clip_rev(const RevVar& x, double lo, double hi) {
    return ysu_min_rev(ysu_max_rev(x, lo), hi);
}
__device__ __forceinline__ RevVar ysu_hypot_rev(const RevVar& a, const RevVar& b) {
    double h = hypot(a.v, b.v);
    double wa = (h > 0.0) ? (a.v / h) : 0.0;
    double wb = (h > 0.0) ? (b.v / h) : 0.0;
    return RevVar(h, ad_get_tape()->push2(a.idx, wa, b.idx, wb));
}

__device__ void ysu_thomas_rev(const RevVar* lower, const RevVar* diag,
                               const RevVar* upper, RevVar* rhs, RevVar* gamma, int nz) {
    RevVar inv = 1.0 / diag[0];
    gamma[0] = upper[0] * inv;
    rhs[0] = rhs[0] * inv;
    for (int k = 1; k < nz - 1; ++k) {
        inv = 1.0 / (diag[k] - lower[k] * gamma[k - 1]);
        gamma[k] = upper[k] * inv;
        rhs[k] = (rhs[k] - lower[k] * rhs[k - 1]) * inv;
    }
    inv = 1.0 / (diag[nz - 1] - lower[nz - 1] * gamma[nz - 2]);
    rhs[nz - 1] = (rhs[nz - 1] - lower[nz - 1] * rhs[nz - 2]) * inv;
    for (int k = nz - 2; k >= 0; --k)
        rhs[k] = rhs[k] - gamma[k] * rhs[k + 1];
}

__device__ void ysu_diagnose_rev(
    const float* u, const float* v,
    const int32_t* u_id, const int32_t* v_id,
    const RevVar* thv, const RevVar* za,
    const RevVar& thermal, const RevVar& br0,
    const RevVar& brcrit, int nz, int sk, int col,
    RevVar* hpbl, int* kpbl,
    RevVar* brdn_out, RevVar* brup_out)
{
    RevVar brup = br0, brdn = brup;
    int kp = 1;
    bool crossed = false;
    for (int k = 1; k < nz; ++k) {
        if (!crossed) {
            brdn = brup;
            int q = k * sk + col;
            RevVar uk((double)u[q], u_id[k]);
            RevVar vk((double)v[q], v_id[k]);
            RevVar spdk2 = ysu_max_rev(uk * uk + vk * vk, 1.0);
            brup = (thv[k] - thermal) * (YSU_G * za[k] / thv[0]) / spdk2;
            kp = k + 1;
            crossed = brup.v > brcrit.v;
        }
    }
    RevVar frac;
    if (brdn.v >= brcrit.v) frac = RevVar(0.0);
    else if (brup.v <= brcrit.v) frac = RevVar(1.0);
    else frac = (brcrit - brdn) / (brup - brdn);
    int kh = kp - 1;
    *hpbl = za[kh - 1] + frac * (za[kh] - za[kh - 1]);
    *kpbl = kp;
    *brdn_out = brdn;
    *brup_out = brup;
}

extern "C" __global__ void ysu_column_adj(
    const float* u, const float* v, const float* theta,
    const float* qv, const float* qc, const float* qi,
    const float* p, const float* p_interface, const float* exner,
    const float* dz, const float* rlwtt, const float* rswtt,
    const float* psfc, const float* znt,
    const float* ust, const float* hfx, const float* qfx,
    const float* wspd, const float* br, const float* psim,
    const float* psih, const float* xland, const float* u10,
    const float* v10, const float* ctopo,
    // Adjoint pointers
    double* adj_u, double* adj_v, double* adj_theta,
    double* adj_qv, double* adj_qc, double* adj_qi,
    double* adj_p, double* adj_p_interface, double* adj_exner,
    double* adj_dz, double* adj_rlwtt, double* adj_rswtt,
    double* adj_psfc, double* adj_znt,
    double* adj_ust, double* adj_hfx, double* adj_qfx,
    double* adj_wspd, double* adj_br, double* adj_psim,
    double* adj_psih, double* adj_u10, double* adj_v10,
    double* adj_ctopo,
    double* adj_du, double* adj_dv, double* adj_dtheta,
    double* adj_dqv, double* adj_dqc, double* adj_dqi,
    double* adj_hpbl_out, double* adj_exch_h, double* adj_exch_m,
    double* adj_wstar_out, double* adj_delta_out,
    double* adj_topdown_radsum_out, double* adj_wstar3_2_out,
    double* adj_ws,
    const float dt_f, const int ysu_topdown_pblmix,
    const int nz, const int ny, const int nx,
    const int wskp, const int col0,
    AdTapeNode* __restrict__ tape_nodes,
    double* __restrict__ tape_adjs,
    const int tape_cap,
    int* __restrict__ overflow_flag,
    RevVar* __restrict__ ws_rev,
    int32_t* __restrict__ leaf_buf,
    int tid_base, int tid_count)
{
    // This launch's range of threads (namgpu.ad._buffers.tape_chunks): the tape is held for these only.
    if (_ad_flat_tid() < tid_base || _ad_flat_tid() >= tid_base + tid_count) return;
    int col = blockDim.x * blockIdx.x + threadIdx.x + col0;
    int st = ny * nx;
    if (col >= st || nz > YSU_KMAX) return;

    const int sk = -st;
    {
        const size_t lo = (size_t)(nz - 1) * (size_t)st;
        u += lo; v += lo; theta += lo; qv += lo; qc += lo; qi += lo;
        p += lo; exner += lo; dz += lo; rlwtt += lo; rswtt += lo;
        adj_u += lo; adj_v += lo; adj_theta += lo; adj_qv += lo; adj_qc += lo; adj_qi += lo;
        adj_p += lo; adj_exner += lo; adj_dz += lo; adj_rlwtt += lo; adj_rswtt += lo;
        adj_du += lo; adj_dv += lo; adj_dtheta += lo; adj_dqv += lo; adj_dqc += lo; adj_dqi += lo;
        adj_exch_h += lo;
        if (adj_exch_m) adj_exch_m += lo;
        p_interface += (size_t)nz * (size_t)st;
        adj_p_interface += (size_t)nz * (size_t)st;
    }

    if (ust[col] == 0.0f && hfx[col] == 0.0f && qfx[col] == 0.0f) {
        adj_dz[col] += adj_hpbl_out[col];
        adj_hpbl_out[col] = 0.0;
        adj_wstar_out[col] = 0.0;
        adj_delta_out[col] = 0.0;
        adj_topdown_radsum_out[col] = 0.0;
        adj_wstar3_2_out[col] = 0.0;
        for (int k = 0; k < nz; ++k) {
            int q = k * sk + col;
            adj_du[q] = 0.0; adj_dv[q] = 0.0; adj_dtheta[q] = 0.0;
            adj_dqv[q] = 0.0; adj_dqc[q] = 0.0; adj_dqi[q] = 0.0;
            adj_exch_h[q] = 0.0;
            if (adj_exch_m) adj_exch_m[q] = 0.0;
        }
        return;
    }

    int tid = _ad_flat_tid() - tid_base;
    AdThreadTape tape;
    tape.init(tape_nodes + (size_t)tid * (size_t)tape_cap,
              tape_adjs + (size_t)tid * (size_t)tape_cap,
              tape_cap);
    ad_bind_tape(&tape);

    RevVar* rbase = ws_rev + (size_t)tid * (size_t)YSUWS_SLOTS * (size_t)wskp;
    RevVar* thv     = rbase + (size_t)0  * (size_t)wskp;
    RevVar* thli    = rbase + (size_t)1  * (size_t)wskp;
    RevVar* zq      = rbase + (size_t)2  * (size_t)wskp;
    RevVar* za      = rbase + (size_t)3  * (size_t)wskp;
    RevVar* dza     = rbase + (size_t)4  * (size_t)wskp;
    RevVar* delp    = rbase + (size_t)5  * (size_t)wskp;
    RevVar* xkzm    = rbase + (size_t)6  * (size_t)wskp;
    RevVar* xkzh    = rbase + (size_t)7  * (size_t)wskp;
    RevVar* xkzq    = rbase + (size_t)8  * (size_t)wskp;
    RevVar* xkzml   = rbase + (size_t)9  * (size_t)wskp;
    RevVar* xkzhl   = rbase + (size_t)10 * (size_t)wskp;
    RevVar* zfacent = rbase + (size_t)11 * (size_t)wskp;
    RevVar* entfac  = rbase + (size_t)12 * (size_t)wskp;
    RevVar* lower   = rbase + (size_t)13 * (size_t)wskp;
    RevVar* diag    = rbase + (size_t)14 * (size_t)wskp;
    RevVar* upper   = rbase + (size_t)15 * (size_t)wskp;
    RevVar* rhs     = rbase + (size_t)16 * (size_t)wskp;
    RevVar* gamma   = rbase + (size_t)17 * (size_t)wskp;

    int32_t* lbase = leaf_buf + (size_t)tid * (size_t)18 * (size_t)wskp;
    int32_t* u_id     = lbase + (size_t)0  * (size_t)wskp;
    int32_t* v_id     = lbase + (size_t)1  * (size_t)wskp;
    int32_t* th_id    = lbase + (size_t)2  * (size_t)wskp;
    int32_t* qv_id    = lbase + (size_t)3  * (size_t)wskp;
    int32_t* qc_id    = lbase + (size_t)4  * (size_t)wskp;
    int32_t* qi_id    = lbase + (size_t)5  * (size_t)wskp;
    int32_t* p_id     = lbase + (size_t)6  * (size_t)wskp;
    int32_t* pi_id    = lbase + (size_t)7  * (size_t)wskp;
    int32_t* ex_id    = lbase + (size_t)8  * (size_t)wskp;
    int32_t* dz_id    = lbase + (size_t)9  * (size_t)wskp;
    int32_t* rlw_id   = lbase + (size_t)10 * (size_t)wskp;
    int32_t* rsw_id   = lbase + (size_t)11 * (size_t)wskp;
    int32_t* du_oid   = lbase + (size_t)12 * (size_t)wskp;
    int32_t* dv_oid   = lbase + (size_t)13 * (size_t)wskp;
    int32_t* dth_oid  = lbase + (size_t)14 * (size_t)wskp;
    int32_t* dqv_oid  = lbase + (size_t)15 * (size_t)wskp;
    int32_t* dqc_oid  = lbase + (size_t)16 * (size_t)wskp;
    int32_t* dqi_oid  = lbase + (size_t)17 * (size_t)wskp;

    for (int k = 0; k < nz; ++k) {
        u_id[k]   = tape.push_leaf();
        v_id[k]   = tape.push_leaf();
        th_id[k]  = tape.push_leaf();
        qv_id[k]  = tape.push_leaf();
        qc_id[k]  = tape.push_leaf();
        qi_id[k]  = tape.push_leaf();
        p_id[k]   = tape.push_leaf();
        pi_id[k]  = tape.push_leaf();
        ex_id[k]  = tape.push_leaf();
        dz_id[k]  = tape.push_leaf();
        rlw_id[k] = tape.push_leaf();
        rsw_id[k] = tape.push_leaf();
    }
    pi_id[nz] = tape.push_leaf();

    auto U_R   = [&](int k) -> RevVar { return RevVar((double)u[k * sk + col], u_id[k]); };
    auto V_R   = [&](int k) -> RevVar { return RevVar((double)v[k * sk + col], v_id[k]); };
    auto TH_R  = [&](int k) -> RevVar { return RevVar((double)theta[k * sk + col], th_id[k]); };
    auto QV_R  = [&](int k) -> RevVar { return RevVar((double)qv[k * sk + col], qv_id[k]); };
    auto QC_R  = [&](int k) -> RevVar { return RevVar((double)qc[k * sk + col], qc_id[k]); };
    auto QI_R  = [&](int k) -> RevVar { return RevVar((double)qi[k * sk + col], qi_id[k]); };
    auto P_R   = [&](int k) -> RevVar { return RevVar((double)p[k * sk + col], p_id[k]); };
    auto PI_R  = [&](int k) -> RevVar { return RevVar((double)p_interface[k * sk + col], pi_id[k]); };
    auto EX_R  = [&](int k) -> RevVar { return RevVar((double)exner[k * sk + col], ex_id[k]); };
    auto DZ_R  = [&](int k) -> RevVar { return RevVar((double)dz[k * sk + col], dz_id[k]); };
    auto RLW_R = [&](int k) -> RevVar { return RevVar((double)rlwtt[k * sk + col], rlw_id[k]); };
    auto RSW_R = [&](int k) -> RevVar { return RevVar((double)rswtt[k * sk + col], rsw_id[k]); };

    RevVar psfc_r = RevVar::input(psfc[col]);
    RevVar znt_r  = RevVar::input(znt[col]);
    RevVar us     = RevVar::input(ust[col]);
    RevVar hf     = RevVar::input(hfx[col]);
    RevVar qf     = RevVar::input(qfx[col]);
    RevVar wspd_r = RevVar::input(wspd[col]);
    RevVar br_r   = RevVar::input(br[col]);
    RevVar psim_r = RevVar::input(psim[col]);
    RevVar psih_r = RevVar::input(psih[col]);
    RevVar u10_r  = RevVar::input(u10[col]);
    RevVar v10_r  = RevVar::input(v10[col]);
    RevVar ctopo_r = ctopo ? RevVar::input(ctopo[col]) : RevVar(0.0);

    const double xkzminm = (double)0.1f, xkzminh = (double)0.01f, xkzmax = (double)1000.0f;
    const double rimin = (double)-100.0f, rlam = (double)30.0f, prmin = (double)0.25f, prmax = (double)4.0f;
    const double brcr_ub = 0.0, brcr_sb = (double)0.25f, cori = (double)1.0e-4f;
    const double afac = (double)6.8f, bfac = (double)6.8f, phifac = (double)8.0f, sfcfrac = (double)0.1f;
    const double d1 = (double)0.02f, d2 = (double)0.05f, d3 = (double)0.001f;
    const double h2 = (double)0.666666666667f;
    const double zfmin = (double)1.0e-8f, aphi5 = (double)5.0f, aphi16 = (double)16.0f;
    const double tmin = (double)0.01f, gamcrt = (double)3.0f, gamcrq = (double)0.002f;
    const double karman = (double)0.4f, ep1 = YSU_EP1;
    const double dt2 = 2.0 * (double)dt_f;
    const double rdt = 1.0 / dt2;

    zq[0] = RevVar(0.0);
    for (int k = 0; k < nz; ++k) {
        RevVar thk = TH_R(k);
        RevVar exk = EX_R(k);
        thv[k] = thk * (1.0 + ep1 * QV_R(k));
        thli[k] = (thk * exk - YSU_XLV * QC_R(k) / YSU_CP
                   - (double)2.834e6f * QI_R(k) / YSU_CP) / exk;
        zq[k + 1] = zq[k] + DZ_R(k);
        delp[k] = PI_R(k) - PI_R(k + 1);
    }
    for (int k = 0; k < nz; ++k) za[k] = 0.5 * (zq[k] + zq[k + 1]);
    dza[0] = za[0];
    for (int k = 1; k < nz; ++k) dza[k] = za[k] - za[k - 1];

    RevVar theta0 = TH_R(0), qv0 = QV_R(0);
    RevVar temp0 = theta0 * EX_R(0);
    RevVar rho = psfc_r / (YSU_RD * temp0 * (1.0 + ep1 * qv0));
    RevVar govrth = YSU_G / theta0;
    RevVar u0 = U_R(0), v0 = V_R(0);
    RevVar wspd1 = ad_sqrt(u0 * u0 + v0 * v0) + (double)1.0e-9f;
    RevVar sflux = hf / rho / YSU_CP + qf / rho * ep1 * theta0;
    RevVar thermal = thv[0], thermalli = thli[0];
    RevVar hpbl;
    int kpbl;
    RevVar brdn, brup;
    ysu_diagnose_rev(u, v, u_id, v_id, thv, za, thermal, br_r, RevVar(brcr_ub), nz, sk, col,
                     &hpbl, &kpbl, &brdn, &brup);
    // -DYSU_HOLD_HPBL (pbl_top="held", experimental, a second build of this file): the boundary-layer top
    // height is held at the forecast's value here and after its last diagnosis below, as its level kpbl always
    // is. The default build has neither line: it is the exact derivative of the branch taken.
#ifdef YSU_HOLD_HPBL
    hpbl = RevVar(hpbl.v);
#endif
    if (hpbl.v < zq[1].v) kpbl = 1;
    bool pblflg = kpbl > 1;
    bool sfcflg = br_r.v <= 0.0;
    RevVar zol1 = ysu_max_rev(br_r * psim_r * psim_r / psih_r, rimin);
    zol1 = sfcflg ? ysu_min_rev(zol1, -zfmin) : ysu_max_rev(zol1, zfmin);
    RevVar hol1 = zol1 * hpbl / za[0] * sfcfrac;
    RevVar phim, phih, wstar3, wstar;
    if (sfcflg) {
        phim = ad_pow(1.0 - aphi16 * hol1, -0.25);
        phih = ad_pow(1.0 - aphi16 * hol1, -0.5);
        wstar3 = govrth * ysu_max_rev(sflux, 0.0) * hpbl;
        wstar = ad_cbrt(ysu_max_rev(wstar3, 0.0));
    } else {
        phim = phih = 1.0 + aphi5 * hol1;
        wstar3 = wstar = RevVar(0.0);
    }
    RevVar ust3 = us * us * us;
    RevVar wscale = ad_cbrt(ysu_max_rev(ust3 + phifac * karman * wstar3 * 0.5, 0.0));
    wscale = ysu_min_rev(wscale, us * aphi16);
    wscale = ysu_max_rev(wscale, us / aphi5);
    RevVar hgamt(0.0), hgamq(0.0), hgamu(0.0), hgamv(0.0);
    if (sfcflg && sflux.v > 0.0) {
        RevVar gamfac = bfac / rho / wscale;
        hgamt = ysu_min_rev(gamfac * hf / YSU_CP, gamcrt);
        hgamq = ysu_min_rev(gamfac * qf, gamcrq);
        RevVar vpert = (hgamt + ep1 * theta0 * hgamq) / bfac * afac;
        RevVar add_vp = ysu_max_rev(vpert, 0.0) * ysu_min_rev(za[0] / (sfcfrac * hpbl), 1.0);
        thermal = thermal + add_vp;
        thermalli = thermalli + add_vp;
        hgamt = ysu_max_rev(hgamt, 0.0);
        hgamq = ysu_max_rev(hgamq, 0.0);
        RevVar cg = -(double)15.9f * us * us / ysu_max_rev(wspd_r, (double)1.0e-9f) * wstar3
                  / ysu_max_rev(wscale * wscale * wscale * wscale, (double)1.0e-20f);
        hgamu = cg * u0;
        hgamv = cg * v0;
        ysu_diagnose_rev(u, v, u_id, v_id, thv, za, thermal, br_r, RevVar(brcr_ub), nz, sk, col,
                         &hpbl, &kpbl, &brdn, &brup);
        if (hpbl.v < zq[1].v) kpbl = 1;
        pblflg = kpbl > 1;
    } else {
        pblflg = false;
    }

    if (ysu_topdown_pblmix) {
        bool definebrup = false;
        int kpblold = kpbl;
        for (int fk = kpblold; fk <= nz - 1; ++fk) {
            int k = fk - 1;
            RevVar uk = U_R(k), vk = V_R(k);
            RevVar spdk2 = ysu_max_rev(uk * uk + vk * vk, 1.0);
            RevVar bruptmp = (thli[k] - thermalli) * (YSU_G * za[k] / thli[0]) / spdk2;
            bool stable_li = bruptmp.v >= brcr_ub;
            if (definebrup) {
                kpbl = fk;
                brup = bruptmp;
                definebrup = false;
            }
            if (!stable_li) {
                brdn = bruptmp;
                definebrup = true;
                pblflg = true;
            }
        }
    }
    if (pblflg) {
        int kh = kpbl - 1;
        RevVar frac;
        if (brdn.v >= brcr_ub) frac = RevVar(0.0);
        else if (brup.v <= brcr_ub) frac = RevVar(1.0);
        else frac = (brcr_ub - brdn) / (brup - brdn);
        hpbl = za[kh - 1] + frac * (za[kh] - za[kh - 1]);
        if (hpbl.v < zq[1].v) {
            kpbl = 1;
            pblflg = false;
        }
    }

    if (!sfcflg && hpbl.v < zq[1].v) {
        RevVar brcrit(brcr_sb);
        if (xland[col] >= 1.5f) {
            RevVar ross = ysu_max_rev(ysu_hypot_rev(u10_r, v10_r), (double)1.0e-9f) / (cori * znt_r);
            brcrit = ysu_min_rev((double)0.16f * ad_pow((double)1.0e-7f * ross, -(double)0.18f), (double)0.3f);
        }
        ysu_diagnose_rev(u, v, u_id, v_id, thv, za, thermal, br_r, brcrit, nz, sk, col,
                         &hpbl, &kpbl, &brdn, &brup);
        if (hpbl.v < zq[1].v) kpbl = 1;
    }

#ifdef YSU_HOLD_HPBL
    hpbl = RevVar(hpbl.v);
#endif
    RevVar wm2(0.0), we(0.0), hfxpbl(0.0), qfxpbl(0.0);
    RevVar ufxpbl(0.0), vfxpbl(0.0), delta(0.0);
    RevVar wstar3_2(0.0), topdown_radsum(0.0);
    bool cloudflg = false;
    if (pblflg) {
        int kt = kpbl - 2;
        RevVar wm3 = wstar3 + 5.0 * ust3;
        wm2 = ad_pow(ysu_max_rev(wm3, 0.0), h2);
        RevVar bfxpbl = -(double)0.15f * thv[0] / YSU_G * wm3 / hpbl;
        RevVar dthv = ysu_max_rev(thv[kt + 1] - thv[kt], tmin);
        we = ysu_max_rev(bfxpbl / dthv, -ad_sqrt(wm2));
        if (ysu_topdown_pblmix && kpbl < nz
                && qc[kt * sk + col] + qi[kt * sk + col] > 1.0e-5f) {
            cloudflg = true;
            RevVar ptop = PI_R(kt + 1);
            RevVar templ = thli[kt] * ad_pow(ptop / 100000.0, YSU_RCP);
            RevVar rvls = 100.0 * (double)6.112f
                        * ad_exp((double)17.67f * (templ - (double)273.16f)
                                 / (templ - (double)29.65f)) * (YSU_EP2 / ptop);
            RevVar qsum = QV_R(kt) + QC_R(kt);
            RevVar temps = templ + (qsum - rvls)
                         / (YSU_CP / YSU_XLV + YSU_EP2 * YSU_XLV * rvls
                            / (YSU_RD * templ * templ));
            rvls = 100.0 * (double)6.112f
                 * ad_exp((double)17.67f * (temps - (double)273.15f)
                          / (temps - (double)29.65f)) * (YSU_EP2 / ptop);
            RevVar rcldb = ysu_max_rev(qsum - rvls, 0.0);
            int kabove = kt + 2;
            RevVar dthv_cloud = (thli[kabove]
                    + TH_R(kabove) * ep1 * (QV_R(kabove) + QC_R(kabove)))
                    - (thli[kt] + TH_R(kt) * ep1 * qsum);
            dthv_cloud = ysu_max_rev(dthv_cloud, (double)0.1f);
            RevVar tmp1 = YSU_XLV / YSU_CP * rcldb / (EX_R(kt) * dthv_cloud);
            RevVar ent_eff = (double)0.2f * 8.0 * tmp1 + (double)0.2f;
            for (int kk = 0; kk <= kt; ++kk) {
                RevVar radflux = RLW_R(kk) + RSW_R(kk);
                radflux = radflux * (YSU_CP / YSU_G * (PI_R(kk) - PI_R(kk + 1)));
                if (radflux.v < 0.0) topdown_radsum = topdown_radsum + ad_fabs(radflux);
            }
            topdown_radsum = ysu_max_rev(topdown_radsum, 0.0);
            RevVar tk = TH_R(kt) * EX_R(kt);
            RevVar rho2 = P_R(kt) / (YSU_RD * tk * (1.0 + ep1 * QV_R(kt)));

            RevVar bfx0 = ysu_max_rev(sflux, 0.0);
            wm3 = govrth * bfx0 * hpbl + 5.0 * ust3;
            wm2 = ad_pow(wm3, h2);
            bfxpbl = -(double)0.15f * thv[0] / YSU_G * wm3 / hpbl;
            dthv = ysu_max_rev(thv[kt + 1] - thv[kt], tmin);
            we = ysu_max_rev(bfxpbl / dthv, -ad_sqrt(wm2));

            bfx0 = ysu_max_rev(topdown_radsum / rho2 / YSU_CP, 0.0);
            RevVar wm3_top = YSU_G / thv[kt] * bfx0 * hpbl;
            RevVar wm2_top = ad_pow(wm3_top, h2);
            wm2 = wm2 + wm2_top;
            bfxpbl = (-ent_eff) * bfx0;
            dthv = ysu_max_rev(thv[kt + 1] - thv[kt], (double)0.1f);
            we = we + ysu_max_rev(bfxpbl / dthv, -ad_sqrt(wm2_top));
            wstar3_2 = YSU_G / thv[kt] * bfx0 * hpbl;
            wscale = ad_cbrt(ust3 + phifac * karman * (wstar3 + wstar3_2) * 0.5);
            wscale = ysu_min_rev(wscale, us * aphi16);
            wscale = ysu_max_rev(wscale, us / aphi5);
            RevVar gamfac = bfac / rho / wscale;
            hgamt = ysu_min_rev(gamfac * hf / YSU_CP, gamcrt);
            hgamq = ysu_min_rev(gamfac * qf, gamcrq);
            gamfac = bfac / rho2 / wscale;
            RevVar hgamt2 = ysu_min_rev(gamfac * topdown_radsum / YSU_CP, gamcrt);
            hgamt = ysu_max_rev(hgamt, 0.0) + ysu_max_rev(hgamt2, 0.0);
            RevVar cg = -(double)15.9f * us * us / ysu_max_rev(wspd_r, (double)1.0e-9f)
                      * (wstar3 + wstar3_2)
                      / ysu_max_rev(wscale * wscale * wscale * wscale, (double)1.0e-20f);
            hgamu = cg * u0;
            hgamv = cg * v0;
        }
        RevVar dth = ysu_max_rev(TH_R(kt + 1) - TH_R(kt), tmin);
        RevVar dqq = ysu_min_rev(QV_R(kt + 1) - QV_R(kt), 0.0);
        hfxpbl = we * dth;
        qfxpbl = we * dqq;
        RevVar dux = U_R(kt + 1) - U_R(kt);
        RevVar dvx = V_R(kt + 1) - V_R(kt);
        if (dux.v > tmin) ufxpbl = ysu_max_rev(we * dux, -(us * us));
        else if (dux.v < -tmin) ufxpbl = ysu_min_rev(we * dux, us * us);
        if (dvx.v > tmin) vfxpbl = ysu_max_rev(we * dvx, -(us * us));
        else if (dvx.v < -tmin) vfxpbl = ysu_min_rev(we * dvx, us * us);
        RevVar delb = govrth * d3 * hpbl;
        delta = ysu_min_rev(d1 * hpbl + d2 * wm2 / delb, 100.0);
    }

    for (int k = 0; k < nz; ++k) {
        entfac[k] = RevVar((double)1.0e30f);
        if (pblflg && delta.v > 0.0 && k + 1 >= kpbl) {
            RevVar e = (zq[k + 1] - hpbl) / delta;
            entfac[k] = e * e;
        }
        xkzm[k] = xkzh[k] = xkzq[k] = RevVar(0.0);
        if (k < nz - 1) {
            xkzm[k] = RevVar(xkzminm);
            xkzh[k] = xkzq[k] = RevVar(xkzminh);
        }
        xkzml[k] = xkzhl[k] = zfacent[k] = RevVar(0.0);
    }

    for (int k = 0; k < nz; ++k) {
        if (k + 1 < kpbl) {
            RevVar zfac = ysu_clip_rev(1.0 - (zq[k + 1] - za[0]) / (hpbl - za[0]),
                                       zfmin, 1.0);
            zfacent[k] = ad_pow(1.0 - zfac, 3.0);
            RevVar wsk = ad_cbrt(ysu_max_rev(ust3 + phifac * karman * wstar3 * (1.0 - zfac), 0.0));
            RevVar wsk2 = ad_cbrt(ysu_max_rev(phifac * karman * wstar3_2 * zfac, 0.0));
            RevVar prfac(0.0), prfac2(0.0), prnumfac(0.0);
            if (sfcflg) {
                prfac = RevVar(bfac * karman * sfcfrac);
                RevVar wsum = wstar3 + wstar3_2;
                if (ust3.v > 0.0) {
                    RevVar ratio = wsum / ust3;
                    prfac2 = (double)15.9f * ratio / (1.0 + 4.0 * karman * ratio);
                } else {
                    prfac2 = (wsum.v > 0.0) ? RevVar(15.9 / (4.0 * karman)) : RevVar(0.0);
                }
                RevVar zz = ysu_max_rev(zq[k + 1] - sfcfrac * hpbl, 0.0);
                prnumfac = -3.0 * zz * zz / (hpbl * hpbl);
            } else {
                wsk = ysu_max_rev(us / (1.0 + aphi5 * zol1 * zq[k + 1] / za[0]), (double)0.001f);
            }
            RevVar prnum0 = ysu_clip_rev(phih / phim + prfac, prmin, prmax);
            RevVar km = wsk * karman * zq[k + 1] * zfac * zfac
                      + wsk2 * karman * (hpbl - zq[k + 1]) * (1.0 - zfac) * (1.0 - zfac);
            if (k == kpbl - 2 && cloudflg && we.v < 0.0) km = RevVar(0.0);
            RevVar prnum = 1.0 + (prnum0 - 1.0) * ad_exp(prnumfac);
            RevVar kqq = km / prnum;
            prnum0 = prnum0 / (1.0 + prfac2 * karman * sfcfrac);
            prnum = 1.0 + (prnum0 - 1.0) * ad_exp(prnumfac);
            RevVar kh = km / prnum;
            xkzm[k] = ysu_min_rev(km + xkzminm, xkzmax);
            xkzh[k] = ysu_min_rev(kh + xkzminh, xkzmax);
            xkzq[k] = ysu_min_rev(kqq + xkzminh, xkzmax);
        }
    }

    for (int k = 0; k < nz - 1; ++k) {
        if (k + 1 >= kpbl) {
            RevVar ud = U_R(k + 1) - U_R(k);
            RevVar vd = V_R(k + 1) - V_R(k);
            RevVar ss = (ud * ud + vd * vd) / (dza[k + 1] * dza[k + 1]) + (double)1.0e-9f;
            RevVar ri = (YSU_G / (0.5 * (thv[k + 1] + thv[k])))
                      * (thv[k + 1] - thv[k]) / (ss * dza[k + 1]);
            int q0i = k * sk + col, q1i = (k + 1) * sk + col;
            if (qc[q0i] + qi[q0i] > 1.0e-5f && qc[q1i] + qi[q1i] > 1.0e-5f) {
                RevVar qmean = 0.5 * (QV_R(k) + QV_R(k + 1));
                RevVar tmean = 0.5 * (TH_R(k) * EX_R(k) + TH_R(k + 1) * EX_R(k + 1));
                RevVar alph = YSU_XLV * qmean / YSU_RD / tmean;
                RevVar chi = YSU_XLV * YSU_XLV * qmean / YSU_CP / YSU_RV / (tmean * tmean);
                ri = (1.0 + alph) * (ri - YSU_G * YSU_G / ss / tmean / YSU_CP
                                     * ((chi - alph) / (1.0 + chi)));
            }
            RevVar zk = karman * zq[k + 1];
            RevVar rlamdz = ysu_min_rev(ysu_max_rev((double)0.1f * dza[k + 1], rlam), 300.0);
            rlamdz = ysu_min_rev(dza[k + 1], rlamdz);
            RevVar rl = zk * rlamdz / (rlamdz + zk);
            RevVar dk = rl * rl * ad_sqrt(ss);
            RevVar km, kh;
            if (ri.v < 0.0) {
                ri = ysu_max_rev(ri, rimin);
                RevVar sri = ad_sqrt(-ri);
                km = dk * (1.0 + 8.0 * (-ri) / (1.0 + (double)1.746f * sri));
                kh = dk * (1.0 + 8.0 * (-ri) / (1.0 + (double)1.286f * sri));
            } else {
                kh = dk / ((1.0 + 5.0 * ri) * (1.0 + 5.0 * ri));
                km = kh * ysu_min_rev(1.0 + (double)2.1f * ri, prmax);
            }
            xkzm[k] = ysu_min_rev(km + xkzminm, xkzmax);
            xkzh[k] = ysu_min_rev(kh + xkzminh, xkzmax);
            xkzml[k] = xkzm[k];
            xkzhl[k] = xkzh[k];
        }
    }
    for (int k = kpbl - 1; k < nz - 1; ++k) xkzq[k] = xkzh[k];

    // Heat matrix
    for (int k = 0; k < nz; ++k) lower[k] = diag[k] = upper[k] = rhs[k] = RevVar(0.0);
    diag[0] = RevVar(1.0);
    rhs[0] = theta0 - 300.0 + hf / (YSU_CP / YSU_G) / delp[0] * dt2;
    for (int k = 0; k < nz - 1; ++k) {
        RevVar dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
        RevVar dsig = P_R(k) - P_R(k + 1);
        RevVar rdz = 1.0 / dza[k + 1];
        RevVar tem1 = dsig * xkzh[k] * rdz;
        if (pblflg && k + 1 < kpbl) {
            RevVar flux = tem1 * (-hgamt / hpbl - hfxpbl * zfacent[k] / xkzh[k]);
            rhs[k] = rhs[k] + dtodsd * flux;
            rhs[k + 1] = TH_R(k + 1) - 300.0 - dtodsu * flux;
        } else if (pblflg && k + 1 >= kpbl && entfac[k].v < (double)4.6f) {
            RevVar knew = (-we) * dza[kpbl - 1] * ad_exp(-entfac[k]);
            xkzh[k] = ysu_clip_rev(ad_sqrt(ysu_max_rev(knew * xkzhl[k], 0.0)),
                                   xkzminh, xkzmax);
            rhs[k + 1] = TH_R(k + 1) - 300.0;
        } else {
            rhs[k + 1] = TH_R(k + 1) - 300.0;
        }
        RevVar dsdz2 = dsig * xkzh[k] * rdz * rdz;
        upper[k] = (-dtodsd) * dsdz2;
        lower[k + 1] = (-dtodsu) * dsdz2;
        diag[k] = diag[k] - upper[k];
        diag[k + 1] = 1.0 - lower[k + 1];
    }
    ysu_thomas_rev(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        RevVar out = (rhs[k] - TH_R(k) + 300.0) * rdt;
        dth_oid[k] = out.idx;
    }

    // Vapor matrix (Kq) + qc + qi
    for (int k = 0; k < nz; ++k) lower[k] = diag[k] = upper[k] = rhs[k] = RevVar(0.0);
    diag[0] = RevVar(1.0);
    rhs[0] = qv0 + qf * YSU_G / delp[0] * dt2;
    for (int k = 0; k < nz - 1; ++k) {
        RevVar dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
        RevVar dsig = P_R(k) - P_R(k + 1);
        RevVar rdz = 1.0 / dza[k + 1];
        RevVar tem1 = dsig * xkzq[k] * rdz;
        if (pblflg && k + 1 < kpbl) {
            RevVar flux = tem1 * (-qfxpbl * zfacent[k] / xkzq[k]);
            rhs[k] = rhs[k] + dtodsd * flux;
            rhs[k + 1] = QV_R(k + 1) - dtodsu * flux;
        } else if (pblflg && k + 1 >= kpbl && entfac[k].v < (double)4.6f) {
            RevVar knew = (-we) * dza[kpbl - 1] * ad_exp(-entfac[k]);
            xkzq[k] = ysu_clip_rev(ad_sqrt(ysu_max_rev(knew * xkzhl[k], 0.0)),
                                   xkzminh, xkzmax);
            rhs[k + 1] = QV_R(k + 1);
        } else {
            rhs[k + 1] = QV_R(k + 1);
        }
        RevVar dsdz2 = dsig * xkzq[k] * rdz * rdz;
        upper[k] = (-dtodsd) * dsdz2;
        lower[k + 1] = (-dtodsu) * dsdz2;
        diag[k] = diag[k] - upper[k];
        diag[k + 1] = 1.0 - lower[k + 1];
    }
    ysu_thomas_rev(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        RevVar out = (rhs[k] - QV_R(k)) * rdt;
        dqv_oid[k] = out.idx;
    }
    for (int k = 0; k < nz; ++k) rhs[k] = QC_R(k);
    ysu_thomas_rev(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        RevVar out = (rhs[k] - QC_R(k)) * rdt;
        dqc_oid[k] = out.idx;
    }
    for (int k = 0; k < nz; ++k) rhs[k] = QI_R(k);
    ysu_thomas_rev(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        RevVar out = (rhs[k] - QI_R(k)) * rdt;
        dqi_oid[k] = out.idx;
    }

    // Momentum matrix
    for (int k = 0; k < nz; ++k) lower[k] = diag[k] = upper[k] = rhs[k] = RevVar(0.0);
    RevVar wspd_clip = ysu_max_rev(wspd_r, (double)1.0e-9f);
    RevVar fric = us * us / wspd1 * rho * YSU_G / delp[0] * dt2
                * (wspd1 / wspd_clip) * (wspd1 / wspd_clip);
    if (ctopo) {
        RevVar vconv(0.0);
        if (xland[col] < 1.5f) vconv = ad_pow(YSU_G / thv[0] * hpbl * ysu_max_rev(sflux, 0.0), (double)0.33f);
        RevVar vlim = ysu_min_rev((double)0.9f * vconv + (double)1.5f * ysu_max_rev((hpbl - 500.0) / 1000.0, 0.0), 1.0);
        diag[0] = 1.0 + fric * vlim + ctopo_r * fric * (1.0 - vlim);
    } else {
        diag[0] = 1.0 + fric;
    }
    rhs[0] = u0;
    for (int k = 0; k < nz - 1; ++k) {
        RevVar dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
        RevVar dsig = P_R(k) - P_R(k + 1);
        RevVar rdz = 1.0 / dza[k + 1];
        RevVar tem1 = dsig * xkzm[k] * rdz;
        if (pblflg && k + 1 < kpbl) {
            RevVar flux = tem1 * (-hgamu / hpbl - ufxpbl * zfacent[k] / xkzm[k]);
            rhs[k] = rhs[k] + dtodsd * flux;
            rhs[k + 1] = U_R(k + 1) - dtodsu * flux;
        } else if (pblflg && k + 1 >= kpbl && entfac[k].v < (double)4.6f) {
            RevVar knew_m = xkzh[k] * xkzml[k];
            xkzm[k] = ysu_clip_rev(ad_sqrt(ysu_max_rev(knew_m, 0.0)), xkzminm, xkzmax);
            rhs[k + 1] = U_R(k + 1);
        } else {
            rhs[k + 1] = U_R(k + 1);
        }
        RevVar dsdz2 = dsig * xkzm[k] * rdz * rdz;
        upper[k] = (-dtodsd) * dsdz2;
        lower[k + 1] = (-dtodsu) * dsdz2;
        diag[k] = diag[k] - upper[k];
        diag[k + 1] = 1.0 - lower[k + 1];
    }
    ysu_thomas_rev(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        RevVar out = (rhs[k] - U_R(k)) * rdt;
        du_oid[k] = out.idx;
    }
    for (int k = 0; k < nz; ++k) rhs[k] = V_R(k);
    for (int k = 0; k < nz - 1; ++k) {
        if (pblflg && k + 1 < kpbl) {
            RevVar dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
            RevVar dsig = P_R(k) - P_R(k + 1);
            RevVar rdz = 1.0 / dza[k + 1];
            RevVar tem1 = dsig * xkzm[k] * rdz;
            RevVar flux = tem1 * (-hgamv / hpbl - vfxpbl * zfacent[k] / xkzm[k]);
            rhs[k] = rhs[k] + dtodsd * flux;
            rhs[k + 1] = V_R(k + 1) - dtodsu * flux;
        }
    }
    ysu_thomas_rev(lower, diag, upper, rhs, gamma, nz);
    for (int k = 0; k < nz; ++k) {
        RevVar out = (rhs[k] - V_R(k)) * rdt;
        dv_oid[k] = out.idx;
    }

    if (tape.overflow) atomicOr(overflow_flag, 1);

    // Reverse sweep: seed ALL physical outputs + written ws slots BEFORE zeroing!
    tape.zero_adjs();
    for (int k = 0; k < nz; ++k) {
        int q = k * sk + col;
        tape.seed(du_oid[k],  adj_du[q]);
        tape.seed(dv_oid[k],  adj_dv[q]);
        tape.seed(dth_oid[k], adj_dtheta[q]);
        tape.seed(dqv_oid[k], adj_dqv[q]);
        tape.seed(dqc_oid[k], adj_dqc[q]);
        tape.seed(dqi_oid[k], adj_dqi[q]);
    }
    for (int k = 1; k < nz; ++k) {
        int q = k * sk + col;
        tape.seed(xkzh[k - 1].idx, adj_exch_h[q]);
        if (adj_exch_m) tape.seed(xkzm[k - 1].idx, adj_exch_m[q]);
    }
    tape.seed(hpbl.idx,           adj_hpbl_out[col]);
    tape.seed(wstar.idx,          adj_wstar_out[col]);
    tape.seed(delta.idx,          adj_delta_out[col]);
    tape.seed(topdown_radsum.idx, adj_topdown_radsum_out[col]);
    tape.seed(wstar3_2.idx,       adj_wstar3_2_out[col]);

    if (adj_ws) {
        double* adj_wsb = adj_ws
            + (size_t)blockIdx.x * (size_t)YSUWS_SLOTS * (size_t)wskp * (size_t)YSUWS_LANES
            + (size_t)threadIdx.x;
        for (int s = 0; s < YSUWS_SLOTS; ++s) {
            int kend = (s == 2) ? (nz + 1) : ((s == 17) ? (nz - 1) : nz);
            RevVar* slot = rbase + (size_t)s * (size_t)wskp;
            double* aslot = adj_wsb + (size_t)s * (size_t)wskp * (size_t)YSUWS_LANES;
            for (int k = 0; k < kend; ++k) {
                double gw = aslot[(size_t)k * (size_t)YSUWS_LANES];
                if (gw != 0.0) tape.seed(slot[k].idx, gw);
            }
        }
    }

    tape.backward();

    // Zero ALL pure outputs FIRST (handles pointer aliasing such as qi == dqi!)
    for (int k = 0; k < nz; ++k) {
        int q = k * sk + col;
        adj_du[q] = 0.0;
        adj_dv[q] = 0.0;
        adj_dtheta[q] = 0.0;
        adj_dqv[q] = 0.0;
        adj_dqc[q] = 0.0;
        adj_dqi[q] = 0.0;
        adj_exch_h[q] = 0.0;
        if (adj_exch_m) adj_exch_m[q] = 0.0;
    }
    adj_hpbl_out[col] = 0.0;
    adj_wstar_out[col] = 0.0;
    adj_delta_out[col] = 0.0;
    adj_topdown_radsum_out[col] = 0.0;
    adj_wstar3_2_out[col] = 0.0;

    if (adj_ws) {
        double* adj_wsb = adj_ws
            + (size_t)blockIdx.x * (size_t)YSUWS_SLOTS * (size_t)wskp * (size_t)YSUWS_LANES
            + (size_t)threadIdx.x;
        for (int s = 0; s < YSUWS_SLOTS; ++s) {
            int kend = (s == 2) ? (nz + 1) : ((s == 17) ? (nz - 1) : nz);
            double* aslot = adj_wsb + (size_t)s * (size_t)wskp * (size_t)YSUWS_LANES;
            for (int k = 0; k < kend; ++k) {
                aslot[(size_t)k * (size_t)YSUWS_LANES] = 0.0;
            }
        }
    }

    // Accumulate ALL input gradients AFTER zeroing pure outputs
    for (int k = 0; k < nz; ++k) {
        int q = k * sk + col;
        adj_u[q]           += tape.grad(u_id[k]);
        adj_v[q]           += tape.grad(v_id[k]);
        adj_theta[q]       += tape.grad(th_id[k]);
        adj_qv[q]          += tape.grad(qv_id[k]);
        adj_qc[q]          += tape.grad(qc_id[k]);
        adj_qi[q]          += tape.grad(qi_id[k]);
        adj_p[q]           += tape.grad(p_id[k]);
        adj_p_interface[q] += tape.grad(pi_id[k]);
        adj_exner[q]       += tape.grad(ex_id[k]);
        adj_dz[q]          += tape.grad(dz_id[k]);
        adj_rlwtt[q]       += tape.grad(rlw_id[k]);
        adj_rswtt[q]       += tape.grad(rsw_id[k]);
    }
    adj_p_interface[nz * sk + col] += tape.grad(pi_id[nz]);

    adj_psfc[col] += tape.grad(psfc_r.idx);
    adj_znt[col]  += tape.grad(znt_r.idx);
    adj_ust[col]  += tape.grad(us.idx);
    adj_hfx[col]  += tape.grad(hf.idx);
    adj_qfx[col]  += tape.grad(qf.idx);
    adj_wspd[col] += tape.grad(wspd_r.idx);
    adj_br[col]   += tape.grad(br_r.idx);
    adj_psim[col] += tape.grad(psim_r.idx);
    adj_psih[col] += tape.grad(psih_r.idx);
    adj_u10[col]  += tape.grad(u10_r.idx);
    adj_v10[col]  += tape.grad(v10_r.idx);
    if (ctopo && adj_ctopo) adj_ctopo[col] += tape.grad(ctopo_r.idx);
}
