// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family advection.
// Derived from the forward kernels in namgpu/kernels/ (dyn_adv1_bndry_t.cu, dyn_adv1_bndry_uv.cu, dyn_adv1_coriolis.cu, dyn_adv1_horiz_t.cu, dyn_adv1_horiz_uv.cu, dyn_adv1_vert_t.cu, dyn_adv1_vert_uv.cu, dyn_adv2_bndry.cu, dyn_adv2_horiz.cu, dyn_adv2_q2_mid.cu, dyn_adv2_vert.cu, dyn_cdwdt_boundary_smooth.cu, dyn_cdwdt_diffusion.cu, dyn_cdwdt_extmode.cu, dyn_cdwdt_filter.cu, dyn_cdwdt_horiz_adv.cu, dyn_cdwdt_local_deriv.cu, dyn_cdwdt_vert_adv.cu, dyn_cdzdt_advect_z.cu, dyn_cdzdt_extmode.cu, dyn_cdzdt_nonhydro.cu, dyn_mono_fix.cu, dyn_mono_global_sum.cu, dyn_mono_q2_back.cu, dyn_vsound.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB dynamics), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// Reverse-Mode Adjoints for ADV2 + MONO Kernels (11 kernels)
// 10. adv2_q2_mid_col
// 11. adv2_vert
// 12. adv2_h_ss1
// 13. adv2_h_flux_std
// 14. dyn_adv2_bndry_upstream
// 15. dyn_mono_fix
// 16. mono_row_partials
// 17. mono_rows_total
// 18. mono_global_sum_reduce
// 19. mono_global_sum_rescale
// 20. dyn_mono_q2_back
#include "nmmb_common.cuh"
#include "ad_rev_tape.cuh"
#include "a2_common.cuh"

#define ADV2_EPSQ 1.0e-20f
#define ADV2_CFC  1.533f
#define ADV2_BFC  (1.0f - 1.533f)
#define A2_LMAX   128

// ===========================================================================
// 10. adv2_q2_mid_col adjoint
// ===========================================================================
extern "C" __global__ void adv2_q2_mid_col_adj(
    const int IM, const int JM, const int LM,
    const int kss, const int kse, const int indx_q2,
    const float* __restrict__ epsq2,
    const float* __restrict__ s,
    double* __restrict__ buf_epsq2,  // [LM, JM, IM]
    double* __restrict__ d_s,
    double* __restrict__ d_s1,
    double* __restrict__ d_pd,
    double* __restrict__ d_pdo,
    double* __restrict__ d_pdop)
{
    COLUMN_IJ(IM, JM)

    // (4) pdop = (pd + pdo) * 0.5
    {
        const size_t c2 = IDX2(i0, j0, IM);
        const double g_pdop = d_pdop[c2];
        d_pdop[c2] = 0.0;
        d_pd[c2]  += 0.5 * g_pdop;
        d_pdo[c2] += 0.5 * g_pdop;
    }

    float s_in[A2_LMAX], s_p1[A2_LMAX], s_p2[A2_LMAX];
    double g_s2[A2_LMAX], g_s1_tmp[A2_LMAX];

    for (int ks = kss; ks <= kse; ++ks) {
        const int n0 = ks - 1;
        // Forward replay
        for (int l0 = 0; l0 < LM; ++l0) {
            const size_t c = IDX4(i0, j0, l0, n0, IM, JM, LM);
            s_in[l0] = s[c];
            s_p1[l0] = fmaxf(s_in[l0], ADV2_EPSQ);
            s_p2[l0] = s_p1[l0];
        }
        if (ks == indx_q2) {
            for (int L0 = LM - 1; L0 >= 1; --L0) {
                s_p2[L0] = fmaxf((s_p1[L0] + s_p1[L0 - 1]) * 0.5f,
                                 (epsq2[L0] + epsq2[L0 - 1]) * 0.5f);
            }
            s_p2[0] = fmaxf((s_p1[0] + epsq2[0]) * 0.5f, epsq2[0]);
        }

        // Reverse (3): s1 = sqrt(s_p2)
        for (int l0 = 0; l0 < LM; ++l0) {
            const size_t c = IDX4(i0, j0, l0, n0, IM, JM, LM);
            const double gs1 = d_s1[c]; d_s1[c] = 0.0;
            const double gs_out = d_s[c];
            const double sq = sqrt((double)s_p2[l0]);
            g_s2[l0] = gs_out + (sq > 0.0 ? gs1 * (0.5 / sq) : 0.0);
            g_s1_tmp[l0] = 0.0;
        }

        // Reverse (2): Q2 interface->midlayer
        if (ks == indx_q2) {
            // L0 = 0: fmaxf((s_p1[0] + epsq2[0])*0.5f, epsq2[0])
            {
                const float avg = (s_p1[0] + epsq2[0]) * 0.5f;
                const float fl  = epsq2[0];
                const double w_avg = (avg > fl) ? 1.0 : ((avg < fl) ? 0.0 : 0.5);
                const double w_fl  = 1.0 - w_avg;
                g_s1_tmp[0] += g_s2[0] * w_avg * 0.5;
                buf_epsq2[IDX3(i0, j0, 0, IM, JM)] += g_s2[0] * (w_avg * 0.5 + w_fl);
            }
            for (int L0 = 1; L0 < LM; ++L0) {
                const float avg = (s_p1[L0] + s_p1[L0 - 1]) * 0.5f;
                const float fl  = (epsq2[L0] + epsq2[L0 - 1]) * 0.5f;
                const double w_avg = (avg > fl) ? 1.0 : ((avg < fl) ? 0.0 : 0.5);
                const double w_fl  = 1.0 - w_avg;
                g_s1_tmp[L0]     += g_s2[L0] * w_avg * 0.5;
                g_s1_tmp[L0 - 1] += g_s2[L0] * w_avg * 0.5;
                buf_epsq2[IDX3(i0, j0, L0,     IM, JM)] += g_s2[L0] * w_fl * 0.5;
                buf_epsq2[IDX3(i0, j0, L0 - 1, IM, JM)] += g_s2[L0] * w_fl * 0.5;
            }
        } else {
            for (int l0 = 0; l0 < LM; ++l0) g_s1_tmp[l0] = g_s2[l0];
        }

        // Reverse (1): s_p1 = fmaxf(s_in, ADV2_EPSQ)
        for (int l0 = 0; l0 < LM; ++l0) {
            const size_t c = IDX4(i0, j0, l0, n0, IM, JM, LM);
            const double w = (s_in[l0] > ADV2_EPSQ) ? 1.0 : ((s_in[l0] < ADV2_EPSQ) ? 0.0 : 0.5);
            d_s[c] = g_s1_tmp[l0] * w;
        }
    }
}

// ===========================================================================
// 11. adv2_vert adjoint (per-column RevVar tape)
// ===========================================================================
extern "C" __global__ void adv2_vert_adj(
    const int IM, const int JM, const int LM, const int NTR,
    const int kss0, const int kse0,
    const float dt, const int idtadt,
    const float* __restrict__ pd,
    const float* __restrict__ pdo,
    const float* __restrict__ psgdt,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ s1,
    double* __restrict__ buf_pd,     // [JM, IM] 5-pt
    double* __restrict__ buf_pdo,    // [JM, IM] 5-pt
    double* __restrict__ buf_psgdt,  // [LM, JM, IM] 5-pt (levels 0..LM-2)
    double* __restrict__ buf_dsg2,   // [LM, JM, IM]
    double* __restrict__ buf_pdsg1,  // [LM, JM, IM]
    double* __restrict__ d_s1,
    double* __restrict__ d_rcms,
    double* __restrict__ d_crs,
    double* __restrict__ d_tcs,
    AdTapeNode* tape_nodes,
    double* tape_adjs,
    const int cap_per_thread,
    int* overflow_flag,
    int tid_base, int tid_count)
{
    // This launch's range of threads (namgpu.ad._buffers.tape_chunks): the tape is held for these only.
    if (_ad_flat_tid() < tid_base || _ad_flat_tid() >= tid_base + tid_count) return;
    COLUMN_IJ(IM, JM)
    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2) return;

    const int tid = _ad_flat_tid() - tid_base;
    AdThreadTape tape;
    tape.init(tape_nodes + (size_t)tid * cap_per_thread,
              tape_adjs  + (size_t)tid * cap_per_thread,
              cap_per_thread);
    ad_bind_tape(&tape);

    const double wb  = 1.0;
    const double wa  = (1.0 - wb) * 0.25;
    const double w1  = (double)0.9f;
    const double w2  = (double)(2.0f - 0.9f);
    const double dtq = (double)(dt * 0.25f * (float)idtadt);

    auto pdop_fn = [&](int ii, int jj) -> double {
        const size_t k = IDX2(ii, jj, IM);
        return ((double)pd[k] + (double)pdo[k]) * 0.5;
    };
    const double pdops_val = (pdop_fn(i0, j0 - 1) + pdop_fn(i0 - 1, j0)
                            + pdop_fn(i0 + 1, j0) + pdop_fn(i0, j0 + 1)) * wa
                            + pdop_fn(i0, j0) * wb;
    RevVar v_pdops = RevVar::input(pdops_val);

    RevVar v_dsg2[A2_LMAX], v_pdsg1[A2_LMAX], v_psg[A2_LMAX];
    for (int l0 = 0; l0 < LM; ++l0) {
        v_dsg2[l0]  = RevVar::input(dsg2[l0]);
        v_pdsg1[l0] = RevVar::input(pdsg1[l0]);
        if (l0 < LM - 1) {
            const double ps = ((double)psgdt[IDX3(i0, j0 - 1, l0, IM, JM)]
                             + (double)psgdt[IDX3(i0 - 1, j0, l0, IM, JM)]
                             + (double)psgdt[IDX3(i0 + 1, j0, l0, IM, JM)]
                             + (double)psgdt[IDX3(i0, j0 + 1, l0, IM, JM)]) * wa
                             + (double)psgdt[IDX3(i0, j0, l0, IM, JM)] * wb;
            v_psg[l0] = RevVar::input(ps);
        }
    }

    // Geometry is species-independent; compute once in RevVar
    RevVar v_rcms[A2_LMAX], v_crs[A2_LMAX], v_vvup[A2_LMAX], v_vvlo[A2_LMAX], v_cf[A2_LMAX];
    {
        RevVar pvvlo = v_psg[0] * dtq;
        RevVar vvlo  = pvvlo / (v_dsg2[0] * v_pdops + v_pdsg1[0]);
        RevVar cms   = -vvlo * w2 + 1.0;
        v_rcms[0] = 1.0 / cms;
        v_crs[0]  = vvlo * w2;
        v_vvlo[0] = vvlo;
        for (int l0 = 1; l0 < LM - 1; ++l0) {
            RevVar rdp   = 1.0 / (v_dsg2[l0] * v_pdops + v_pdsg1[l0]);
            RevVar pvvup = pvvlo;
            pvvlo = v_psg[l0] * dtq;
            RevVar vvup = pvvup * rdp;
            vvlo = pvvlo * rdp;
            RevVar cf = -vvup * w2 * v_rcms[l0 - 1];
            cms = -v_crs[l0 - 1] * cf + ((vvup - vvlo) * w2 + 1.0);
            v_rcms[l0] = 1.0 / cms;
            v_crs[l0]  = vvlo * w2;
            v_vvup[l0] = vvup;
            v_vvlo[l0] = vvlo;
            v_cf[l0]   = cf;
        }
        const int lt = LM - 1;
        RevVar pvvup = pvvlo;
        RevVar vvup  = pvvup / (v_dsg2[lt] * v_pdops + v_pdsg1[lt]);
        RevVar cf    = -vvup * w2 * v_rcms[lt - 1];
        cms = -v_crs[lt - 1] * cf + (vvup * w2 + 1.0);
        v_rcms[lt] = 1.0 / cms;
        v_crs[lt]  = RevVar(0.0);
        v_vvup[lt] = vvup;
        v_cf[lt]   = cf;
    }

    // Species sweeps: store leaf/out indices for each species
    const int nspec = kse0 - kss0 + 1;
    // Max 8 species in NMMB (NTR=7)
    int32_t s1_idx[8][A2_LMAX];
    int32_t tcs_idx[8][A2_LMAX];
    for (int sp = 0; sp < nspec; ++sp) {
        const int n0 = kss0 + sp;
        RevVar vs1[A2_LMAX], vtcs[A2_LMAX];
        for (int l0 = 0; l0 < LM; ++l0) {
            vs1[l0] = RevVar::input(s1[IDX4(i0, j0, l0, n0, IM, JM, LM)]);
            s1_idx[sp][l0] = vs1[l0].idx;
        }
        vtcs[0] = (-v_vvlo[0] * w1) * (vs1[1] - vs1[0]) + vs1[0];
        for (int l0 = 1; l0 < LM - 1; ++l0) {
            vtcs[l0] = -vtcs[l0 - 1] * v_cf[l0] + vs1[l0]
                     - (vs1[l0] - vs1[l0 - 1]) * v_vvup[l0] * w1
                     - (vs1[l0 + 1] - vs1[l0]) * v_vvlo[l0] * w1;
        }
        const int lt = LM - 1;
        RevVar rsts_top = -vtcs[lt - 1] * v_cf[lt] + vs1[lt] - (vs1[lt] - vs1[lt - 1]) * v_vvup[lt] * w1;
        vtcs[lt] = rsts_top * v_rcms[lt] - vs1[lt];
        for (int l0 = LM - 2; l0 >= 0; --l0) {
            RevVar rsts_l = vtcs[l0];
            vtcs[l0] = (-v_crs[l0] * (vs1[l0 + 1] + vtcs[l0 + 1]) + rsts_l) * v_rcms[l0] - vs1[l0];
        }
        for (int l0 = 0; l0 < LM; ++l0) tcs_idx[sp][l0] = vtcs[l0].idx;
    }

    tape.zero_adjs();
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t s3 = IDX3(i0, j0, l0, IM, JM);
        const double gr = d_rcms[s3]; d_rcms[s3] = 0.0;
        const double gc = d_crs[s3];  d_crs[s3]  = 0.0;
        tape.seed(v_rcms[l0].idx, gr);
        tape.seed(v_crs[l0].idx,  gc);
    }
    for (int sp = 0; sp < nspec; ++sp) {
        const int n0 = kss0 + sp;
        for (int l0 = 0; l0 < LM; ++l0) {
            const size_t t4 = IDX4(i0, j0, l0, n0, IM, JM, LM);
            const double gt = d_tcs[t4]; d_tcs[t4] = 0.0;
            tape.seed(tcs_idx[sp][l0], gt);
        }
    }

    tape.backward();

    const size_t c2 = IDX2(i0, j0, IM);
    const double g_pdops = tape.grad(v_pdops.idx);
    buf_pd[c2]  = 0.5 * g_pdops;
    buf_pdo[c2] = 0.5 * g_pdops;
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t s3 = IDX3(i0, j0, l0, IM, JM);
        buf_dsg2[s3]  = tape.grad(v_dsg2[l0].idx);
        buf_pdsg1[s3] = tape.grad(v_pdsg1[l0].idx);
        if (l0 < LM - 1) buf_psgdt[s3] = tape.grad(v_psg[l0].idx);
    }
    for (int sp = 0; sp < nspec; ++sp) {
        const int n0 = kss0 + sp;
        for (int l0 = 0; l0 < LM; ++l0) {
            const size_t t4 = IDX4(i0, j0, l0, n0, IM, JM, LM);
            d_s1[t4] += tape.grad(s1_idx[sp][l0]);
        }
    }

    if (tape.overflow) atomicOr(overflow_flag, 1);
}

// ===========================================================================
// 12. adv2_h_ss1 adjoint
// ===========================================================================
extern "C" __global__ void adv2_h_ss1_adj(
    const int IM, const int JM, const int LM, const int n0,
    double* __restrict__ d_s1,
    double* __restrict__ d_sp,
    double* __restrict__ d_ss1)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const size_t c4 = IDX4(i0, j0, l0, n0, IM, JM, LM);
    const size_t c3 = IDX3(i0, j0, l0, IM, JM);
    const double g_ss1 = d_ss1[c3];
    const double g_sp  = d_sp[c4];
    d_ss1[c3] = 0.0;
    d_sp[c4]  = 0.0;
    d_s1[c4] += g_ss1 * (double)ADV2_CFC + g_sp;
    d_sp[c4] += g_ss1 * (double)ADV2_BFC;
}

// ===========================================================================
// 13. adv2_h_flux_std adjoint
// ===========================================================================
extern "C" __global__ void adv2_h_flux_std_adj(
    const int IM, const int JM, const int LM,
    const int ibeg, const int iend, const int jbeg, const int jend,
    const int idtadt, const int n0,
    const float* __restrict__ ss1,
    const float* __restrict__ pfx,
    const float* __restrict__ pfy,
    const float* __restrict__ pfne,
    const float* __restrict__ pfnw,
    const float* __restrict__ fah,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ pdop,
    const double* __restrict__ d_tcs,
    double* __restrict__ buf_ss1,    // [9, LM, JM, IM]
    double* __restrict__ buf_pfx,    // [2, LM, JM, IM]
    double* __restrict__ buf_pfy,    // [2, LM, JM, IM]
    double* __restrict__ buf_pfne,   // [2, LM, JM, IM]
    double* __restrict__ buf_pfnw,   // [2, LM, JM, IM]
    double* __restrict__ buf_fah,    // [LM, JM, IM]
    double* __restrict__ buf_dsg2,   // [LM, JM, IM]
    double* __restrict__ buf_pdsg1,  // [LM, JM, IM]
    double* __restrict__ buf_pdop)   // [LM, JM, IM]
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    if (i0 < ibeg || i0 > iend || j0 < jbeg || j0 > jend) return;

    const size_t c  = IDX3(i0, j0, l0, IM, JM);
    const size_t c4 = IDX4(i0, j0, l0, n0, IM, JM, LM);
    const double g_out = d_tcs[c4];

    const size_t lo = (size_t)l0 * JM * IM;
    const float* ssl   = ss1  + lo;
    const float* pfxl  = pfx  + lo;
    const float* pfyl  = pfy  + lo;
    const float* pfnel = pfne + lo;
    const float* pfnwl = pfnw + lo;

    const int i1 = i0 + 1, j1 = j0 + 1, im1 = i0 - 1, jm1 = j0 - 1;
    const double s_mm = ssl[IDX2(im1, jm1, IM)];
    const double s_0m = ssl[IDX2(i0,  jm1, IM)];
    const double s_pm = ssl[IDX2(i1,  jm1, IM)];
    const double s_m0 = ssl[IDX2(im1, j0,  IM)];
    const double s_00 = ssl[IDX2(i0,  j0,  IM)];
    const double s_p0 = ssl[IDX2(i1,  j0,  IM)];
    const double s_mp = ssl[IDX2(im1, j1,  IM)];
    const double s_0p = ssl[IDX2(i0,  j1,  IM)];
    const double s_pp = ssl[IDX2(i1,  j1,  IM)];

    const double px00 = pfxl[IDX2(i0, j0, IM)];
    const double px10 = pfxl[IDX2(i1, j0, IM)];
    const double py00 = pfyl[IDX2(i0, j0, IM)];
    const double py01 = pfyl[IDX2(i0, j1, IM)];
    const double pn11 = pfnel[IDX2(i1, j1, IM)];
    const double pn00 = pfnel[IDX2(i0, j0, IM)];
    const double pw01 = pfnwl[IDX2(i0, j1, IM)];
    const double pw10 = pfnwl[IDX2(i1, j0, IM)];

    const double sum_x = (s_00 - s_m0) * px00 + (s_p0 - s_00) * px10
                       + (s_00 - s_0m) * py00 + (s_0p - s_00) * py01;
    const double sum_n = (s_pp - s_00) * pn11 + (s_00 - s_mm) * pn00
                       + (s_mp - s_00) * pw01 + (s_00 - s_pm) * pw10;
    const double sum_tot = sum_x + 0.25 * sum_n;
    const double fahp = (double)fah[j0] * (double)idtadt;
    const double flux = sum_tot * fahp;
    const double pdop_v = (double)pdop[IDX2(i0, j0, IM)];
    const double den = (double)dsg2[l0] * pdop_v + (double)pdsg1[l0];
    const double inv_den = 1.0 / den;

    const double g_flux = g_out * inv_den;
    const double g_den  = -g_out * flux * inv_den * inv_den;

    buf_dsg2[c]  = g_den * pdop_v;
    buf_pdsg1[c] = g_den;
    buf_pdop[c]  = g_den * (double)dsg2[l0];
    buf_fah[c]   = g_flux * sum_tot * (double)idtadt;

    const double g_sx = g_flux * fahp;
    const double g_sn = 0.25 * g_sx;
    const size_t plane = (size_t)LM * JM * IM;

    buf_pfx[c]          = g_sx * (s_00 - s_m0);
    buf_pfx[plane + c]  = g_sx * (s_p0 - s_00);
    buf_pfy[c]          = g_sx * (s_00 - s_0m);
    buf_pfy[plane + c]  = g_sx * (s_0p - s_00);
    buf_pfne[c]         = g_sn * (s_00 - s_mm);
    buf_pfne[plane + c] = g_sn * (s_pp - s_00);
    buf_pfnw[c]         = g_sn * (s_mp - s_00);
    buf_pfnw[plane + c] = g_sn * (s_00 - s_pm);

    buf_ss1[(size_t)SLOT3X3(-1, -1) * plane + c] = -g_sn * pn00;
    buf_ss1[(size_t)SLOT3X3( 0, -1) * plane + c] = -g_sx * py00;
    buf_ss1[(size_t)SLOT3X3( 1, -1) * plane + c] = -g_sn * pw10;
    buf_ss1[(size_t)SLOT3X3(-1,  0) * plane + c] = -g_sx * px00;
    buf_ss1[(size_t)SLOT3X3( 0,  0) * plane + c] =
        g_sx * (px00 - px10 + py00 - py01) + g_sn * (-pn11 + pn00 - pw01 + pw10);
    buf_ss1[(size_t)SLOT3X3( 1,  0) * plane + c] =  g_sx * px10;
    buf_ss1[(size_t)SLOT3X3(-1,  1) * plane + c] =  g_sn * pw01;
    buf_ss1[(size_t)SLOT3X3( 0,  1) * plane + c] =  g_sx * py01;
    buf_ss1[(size_t)SLOT3X3( 1,  1) * plane + c] =  g_sn * pn11;
}

// ===========================================================================
// 14. dyn_adv2_bndry_upstream adjoint (run per species ks = kss..kse)
// ===========================================================================
extern "C" __global__ void dyn_adv2_bndry_upstream_adj_sp(
    const int im, const int jm, const int lm,
    const int ks, const int lnsad,
    const float dt, const float rdyh, const int idtadt,
    const float* __restrict__ rdxh,
    const float* __restrict__ up,
    const float* __restrict__ vp,
    const float* __restrict__ s1,
    const double* __restrict__ d_tcs,
    double* __restrict__ buf_rdxh,   // [LM, JM, IM] (accumulated across ks!)
    double* __restrict__ buf_up,     // [LM, JM, IM] (accumulated across ks!)
    double* __restrict__ buf_vp,     // [LM, JM, IM] (accumulated across ks!)
    double* __restrict__ buf_s1_sp,  // [9, LM, JM, IM] for this ks
    const int JOFF, const int JMG)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    const int l0 = blockIdx.z;
    if (i0 >= im || j0 >= jm || l0 >= lm) return;
    const int jg = j0 + JOFF;
    if (NMMB_SLAB_EDGE(j0, jm, jg, JMG, 1)) return;

    const int i = i0 + 1;
    const int j = jg + 1;
    const int ids = 1, ide = im, jds = 1, jde = JMG;
    const int its = 1, ite = im, jts = 1, jte = JMG;
    const int its_b1 = max(its, ids + 1), ite_b1 = min(ite, ide - 1);
    const int jts_b1 = max(jts, jds + 1), jte_b1 = min(jte, jde - 1);

    const bool in_ib = (i >= its_b1 && i <= ite_b1);
    const bool inS = in_ib && (j >= jts_b1 && j <= min(jte, jds + lnsad));
    const bool inN = in_ib && (j >= max(jts, jde - lnsad) && j <= jte_b1);
    const bool in_jwe = (j >= max(jts, jds + 1 + lnsad) && j <= min(jte, jde - 1 - lnsad));
    const bool inW = in_jwe && (i >= its_b1 && i <= min(ite, ids + lnsad));
    const bool inE = in_jwe && (i >= max(its, ide - lnsad) && i <= ite_b1);
    const int nseg = (int)inS + (int)inN + (int)inW + (int)inE;
    if (nseg == 0) return;

    const size_t c = IDX3(i0, j0, l0, im, jm);
    const int n0 = ks - 1;
    const double g = d_tcs[IDX4(i0, j0, l0, n0, im, jm, lm)] * (double)nseg;

    const double enhp = -(double)dt * (double)rdyh * 0.25 * (double)idtadt;
    const double emhp = -(double)dt * (double)rdxh[j0] * 0.25 * (double)idtadt;

    const double usum = (double)up[IDX3(i0 - 1, j0 - 1, l0, im, jm)] + (double)up[IDX3(i0, j0 - 1, l0, im, jm)]
                      + (double)up[IDX3(i0 - 1, j0,     l0, im, jm)] + (double)up[c];
    const double vsum = (double)vp[IDX3(i0 - 1, j0 - 1, l0, im, jm)] + (double)vp[IDX3(i0, j0 - 1, l0, im, jm)]
                      + (double)vp[IDX3(i0 - 1, j0,     l0, im, jm)] + (double)vp[c];

    const float pp_f = (up[IDX3(i0 - 1, j0 - 1, l0, im, jm)] + up[IDX3(i0, j0 - 1, l0, im, jm)]
                      + up[IDX3(i0 - 1, j0, l0, im, jm)] + up[c]) * (-dt * rdxh[j0] * 0.25f * (float)idtadt);
    const float qq_f = (vp[IDX3(i0 - 1, j0 - 1, l0, im, jm)] + vp[IDX3(i0, j0 - 1, l0, im, jm)]
                      + vp[IDX3(i0 - 1, j0, l0, im, jm)] + vp[c]) * (-dt * rdyh * 0.25f * (float)idtadt);

    int iap, jap;
    double sgn_p, sgn_q;
    double pp = usum * emhp;
    double qq = vsum * enhp;
    if (pp_f <= 0.0f) { iap = -1; pp = -pp; sgn_p = -1.0; } else { iap = 1; sgn_p = 1.0; }
    if (qq_f <= 0.0f) { jap = -1; qq = -qq; sgn_q = -1.0; } else { jap = 1; sgn_q = 1.0; }

    const double s_c  = (double)s1[IDX4(i0,       j0,       l0, n0, im, jm, lm)];
    const double s_x  = (double)s1[IDX4(i0 + iap, j0,       l0, n0, im, jm, lm)];
    const double s_y  = (double)s1[IDX4(i0,       j0 + jap, l0, n0, im, jm, lm)];
    const double s_xy = (double)s1[IDX4(i0 + iap, j0 + jap, l0, n0, im, jm, lm)];
    const double scross = s_c - s_x - s_y + s_xy;

    const double g_pp = g * ((s_x - s_c) + scross * qq);
    const double g_qq = g * ((s_y - s_c) + scross * pp);
    const double g_pp_raw = g_pp * sgn_p;
    const double g_qq_raw = g_qq * sgn_q;

    buf_up[c]   += g_pp_raw * emhp;
    buf_vp[c]   += g_qq_raw * enhp;
    buf_rdxh[c] += g_pp_raw * usum * (-(double)dt * 0.25 * (double)idtadt);

    const size_t plane = (size_t)lm * jm * im;
    buf_s1_sp[(size_t)SLOT3X3(0,   0)   * plane + c] = g * (-pp - qq + pp * qq);
    buf_s1_sp[(size_t)SLOT3X3(iap, 0)   * plane + c] = g * (pp - pp * qq);
    buf_s1_sp[(size_t)SLOT3X3(0,   jap) * plane + c] = g * (qq - pp * qq);
    buf_s1_sp[(size_t)SLOT3X3(iap, jap) * plane + c] = g * (pp * qq);
}

// ===========================================================================
// 15. dyn_mono_fix adjoint (run per species ks = kss..kse)
// 11 slots for s: 0..8 = 3x3 horizontal (dl=0), 9 = (0,0,-1), 10 = (0,0,+1)
// ===========================================================================
extern "C" __global__ void dyn_mono_fix_adj_sp(
    const int im, const int jm, const int lm,
    const int idtadt, const int ks, const int kss, const int ntr,
    const int use_allreduce,
    const float* __restrict__ s,
    const float* __restrict__ s1,
    const float* __restrict__ tcs,
    const float* __restrict__ pd,
    const float* __restrict__ dare,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const int joff, const int jmg, const int nwx,
    const double* __restrict__ d_wpart,
    double* __restrict__ buf_s_sp,   // [11, LM, JM, IM]
    double* __restrict__ d_s1,
    double* __restrict__ d_tcs,
    double* __restrict__ buf_pd,     // [LM, JM, IM] (accumulated across ks!)
    double* __restrict__ buf_dare,   // [LM, JM, IM]
    double* __restrict__ buf_dsg2,   // [LM, JM, IM]
    double* __restrict__ buf_pdsg1)  // [LM, JM, IM]
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    const int l0 = blockIdx.z;
    const int k0 = ks - 1;
    const int jg = j0 + joff;
    const bool inside = (i0 >= 1) && (i0 <= im - 2) && (jg >= 1) && (jg <= jmg - 2)
                     && (j0 >= 1) && (j0 <= jm - 2) && (l0 < lm) && (k0 >= 0) && (k0 < ntr);
    if (!inside) return;

    const float steep = 1.0f - 0.040f * (float)idtadt;
    const double pdv = (double)pd[IDX2(i0, j0, im)];
    const double dsg = (double)dsg2[l0];
    const double pds = (double)pdsg1[l0];
    const double dar = (double)dare[j0];
    const double dvol_d = (dsg * pdv + pds) * dar;
    const float dvol_f = (dsg2[l0] * pd[IDX2(i0, j0, im)] + pdsg1[l0]) * dare[j0];

    const size_t ix = IDX4(i0, j0, l0, k0, im, jm, lm);
    const size_t c3 = IDX3(i0, j0, l0, im, jm);
    const size_t plane = (size_t)lm * jm * im;

    const float t_f = s1[ix] + tcs[ix];
    const float s1p_f = t_f * t_f;
    const double t_d = (double)s1[ix] + (double)tcs[ix];
    const double s1p_d = t_d * t_d;

    // Collect 11 neighborhood values of s (9 horizontal + up to 2 vertical)
    float vals[11];
    int valid[11];
    for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
            const int sl = SLOT3X3(di, dj);
            vals[sl] = s[IDX4(i0 + di, j0 + dj, l0, k0, im, jm, lm)];
            valid[sl] = 1;
        }
    }
    if (l0 > 0)      { vals[9]  = s[IDX4(i0, j0, l0 - 1, k0, im, jm, lm)]; valid[9]  = 1; }
    else             { vals[9]  = vals[4];                                  valid[9]  = 0; }
    if (l0 < lm - 1) { vals[10] = s[IDX4(i0, j0, l0 + 1, k0, im, jm, lm)]; valid[10] = 1; }
    else             { vals[10] = vals[4];                                  valid[10] = 0; }

    float smin = vals[0], smax = vals[0];
    for (int m = 1; m < 11; ++m) {
        if (!valid[m]) continue;
        smin = fminf(smin, vals[m]);
        smax = fmaxf(smax, vals[m]);
    }

    float sn_f = s1p_f;
    int sn_mode = 0; // 0: s1p, 1: smax, 2: smin
    if (sn_f > steep * smax) { sn_f = smax; sn_mode = 1; }
    if (sn_f < smin)         { sn_f = smin; sn_mode = 2; }

    const double dsp = (double)((sn_f - s1p_f) * dvol_f);

    // Read output adjoints
    const double g_tcs_out = d_tcs[ix];
    double g_dsp = 0.0;
    double g_s1_old_ext = 0.0;
    if (use_allreduce) {
        const int kk = ks - kss;
        const size_t base = (((size_t)(kk * 2) * lm + l0) * jm + j0) * nwx + blockIdx.x;
        const double g_pos = d_wpart[base];
        const double g_neg = d_wpart[base + (size_t)lm * jm * nwx];
        if (dsp > 0.0)       g_dsp = g_pos;
        else if (dsp < 0.0)  g_dsp = g_neg;
        else                 g_dsp = 0.5 * (g_pos + g_neg);
    } else {
        g_dsp = d_s1[ix];
        d_s1[ix] = 0.0;
    }

    // Backprop dsp = (sn - s1p) * dvol
    double g_s1p = g_tcs_out;
    double g_smax = 0.0, g_smin = 0.0;
    if (sn_mode == 1) {
        // sn = smax
        g_smax += g_dsp * dvol_d;
        g_s1p  -= g_dsp * dvol_d;
        const double g_dvol = g_dsp * ((double)smax - s1p_d);
        buf_dare[c3]  += g_dvol * (dsg * pdv + pds);
        buf_dsg2[c3]  += g_dvol * dar * pdv;
        buf_pdsg1[c3] += g_dvol * dar;
        buf_pd[c3]    += g_dvol * dar * dsg;
    } else if (sn_mode == 2) {
        // sn = smin
        g_smin += g_dsp * dvol_d;
        g_s1p  -= g_dsp * dvol_d;
        const double g_dvol = g_dsp * ((double)smin - s1p_d);
        buf_dare[c3]  += g_dvol * (dsg * pdv + pds);
        buf_dsg2[c3]  += g_dvol * dar * pdv;
        buf_pdsg1[c3] += g_dvol * dar;
        buf_pd[c3]    += g_dvol * dar * dsg;
    }
    // Note: if sn_mode == 0, sn - s1p == 0 identically, zero contribution from g_dsp!

    // Backprop tcs_new = s1p - s[ix], s1p = (s1 + tcs_old)^2
    const double g_t = g_s1p * (2.0 * t_d);
    d_tcs[ix] = g_t;          // replaces d_tcs with dJ/d(tcs_old)
    d_s1[ix] += g_t;          // accumulates into d_s1 (was zeroed if !use_allreduce)

    // Center s[ix] gets -g_tcs_out
    buf_s_sp[(size_t)SLOT3X3(0, 0) * plane + c3] += -g_tcs_out;

    // Distribute g_smax / g_smin symmetrically across tied winners (Clarke subgradient)
    if (g_smax != 0.0) {
        int cnt = 0;
        for (int m = 0; m < 11; ++m) if (valid[m] && vals[m] == smax) ++cnt;
        const double w = g_smax / (double)cnt;
        for (int m = 0; m < 11; ++m) {
            if (valid[m] && vals[m] == smax) buf_s_sp[(size_t)m * plane + c3] += w;
        }
    }
    if (g_smin != 0.0) {
        int cnt = 0;
        for (int m = 0; m < 11; ++m) if (valid[m] && vals[m] == smin) ++cnt;
        const double w = g_smin / (double)cnt;
        for (int m = 0; m < 11; ++m) {
            if (valid[m] && vals[m] == smin) buf_s_sp[(size_t)m * plane + c3] += w;
        }
    }
}

// Deterministic 11-slot gather for dyn_mono_fix s[k0]
extern "C" __global__ void dyn_mono_fix_gather_s(
    const int im, const int jm, const int lm, const int k0,
    const double* __restrict__ buf_s_sp,  // [11, LM, JM, IM]
    double* __restrict__ d_s)             // [NTR, LM, JM, IM]
{
    POINT_IJL
    if (i0 >= im || j0 >= jm || l0 >= lm) return;
    const size_t plane = (size_t)lm * jm * im;
    double acc = 0.0;
    for (int dj = -1; dj <= 1; ++dj) {
        const int sj = j0 - dj;
        if (sj < 0 || sj >= jm) continue;
        for (int di = -1; di <= 1; ++di) {
            const int si = i0 - di;
            if (si < 0 || si >= im) continue;
            const int sl = SLOT3X3(di, dj);
            acc += buf_s_sp[(size_t)sl * plane + IDX3(si, sj, l0, im, jm)];
        }
    }
    // Slot 9: writer (i0, j0, l0+1) wrote to (i0, j0, l0) [dl = -1]
    if (l0 + 1 < lm) acc += buf_s_sp[(size_t)9  * plane + IDX3(i0, j0, l0 + 1, im, jm)];
    // Slot 10: writer (i0, j0, l0-1) wrote to (i0, j0, l0) [dl = +1]
    if (l0 - 1 >= 0) acc += buf_s_sp[(size_t)10 * plane + IDX3(i0, j0, l0 - 1, im, jm)];

    d_s[IDX4(i0, j0, l0, k0, im, jm, lm)] += acc;
}

extern "C" __global__ void dyn_mono_fix_zero_wpart(
    const int jm, const int lm, const int nwx,
    const int kss, const int kse, const int ntr,
    double* __restrict__ d_wpart)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int nspec = kse - kss + 1;
    const size_t total = (size_t)nspec * 2 * lm * jm * nwx;
    if (idx < total) d_wpart[idx] = 0.0;
}

// ===========================================================================
// 16. mono_row_partials adjoint
// ===========================================================================
extern "C" __global__ void mono_row_partials_adj(
    const int jm, const int lm, const int nwx,
    const int kss, const int kse, const int ntr,
    double* __restrict__ d_wpart,
    const double* __restrict__ d_rowp_snap)
{
    const int nspec = kse - kss + 1;
    const size_t total = (size_t)nspec * 2 * lm * jm * nwx;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    size_t t = idx;
    const int w   = (int)(t % nwx); t /= nwx;
    const int j0  = (int)(t % jm);  t /= jm;
    const int l0  = (int)(t % lm);  t /= lm;
    const int sgn = (int)(t % 2);   t /= 2;
    const int kk  = (int)t;
    (void)w; (void)l0;

    const int k0 = (kss - 1) + kk;
    if (k0 >= 0 && k0 < ntr) {
        const int e = 2 * k0 + sgn;
        d_wpart[idx] += d_rowp_snap[(size_t)j0 * 2 * ntr + e];
    }
}

// ===========================================================================
// 17. mono_rows_total adjoint
// ===========================================================================
extern "C" __global__ void mono_rows_total_adj(
    const int nranks, const int nmax, const int* __restrict__ nown,
    const int ntr, const int kss, const int kse,
    double* __restrict__ d_growp,
    const double* __restrict__ d_xsums_snap)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= 2 * ntr) return;
    const int ks = (e >> 1) + 1;
    if (ks < kss || ks > kse) return;
    const double g = d_xsums_snap[e];
    for (int r = 0; r < nranks; ++r) {
        double* blk = d_growp + (size_t)r * nmax * 2 * ntr;
        for (int q = 0; q < nown[r]; ++q) {
            blk[(size_t)q * 2 * ntr + e] += g;
        }
    }
}

// ===========================================================================
// 18. mono_global_sum_reduce adjoint
// ===========================================================================
extern "C" __global__ void mono_global_sum_reduce_adj(
    const int kss, const int kse, const int IM, const int JM, const int LM,
    const int use_allreduce,
    const double* __restrict__ xsums,
    const float* __restrict__ s1,
    double* __restrict__ d_xsums,
    double* __restrict__ d_s1,
    double* __restrict__ d_gsums,
    double* __restrict__ d_sfac)
{
    const int k0 = (kss - 1) + (int)blockIdx.x;
    if (threadIdx.x != 0) return;

    double sumps = 0.0, sumns = 0.0;
    if (use_allreduce) {
        sumps = xsums[2 * k0];
        sumns = xsums[2 * k0 + 1];
    } else {
        for (int j0 = 1; j0 <= JM - 2; ++j0) {
            for (int i0 = 1; i0 <= IM - 2; ++i0) {
                float cs = 0.0f;
                for (int l0 = 0; l0 < LM; ++l0) {
                    cs = (float)((double)cs + (double)s1[IDX4(i0, j0, l0, k0, IM, JM, LM)]);
                }
                if (cs > 0.0f) sumps += (double)cs;
                else           sumns += (double)cs;
            }
        }
    }

    const double g_gp = d_gsums[2 * k0];     d_gsums[2 * k0]     = 0.0;
    const double g_gn = d_gsums[2 * k0 + 1]; d_gsums[2 * k0 + 1] = 0.0;
    const double g_sf = d_sfac[2 * k0];      d_sfac[2 * k0]      = 0.0;
    const double g_rf = d_sfac[2 * k0 + 1];  d_sfac[2 * k0 + 1]  = 0.0;

    double g_sumps = g_gp;
    double g_sumns = g_gn;
    if (sumps * (-sumns) > 1.0) {
        const double sfacs = -sumns / sumps;
        const double g_sf_tot = g_sf - g_rf / (sfacs * sfacs);
        g_sumns += g_sf_tot * (-1.0 / sumps);
        g_sumps += g_sf_tot * (sumns / (sumps * sumps));
    }

    if (use_allreduce) {
        d_xsums[2 * k0]     += g_sumps;
        d_xsums[2 * k0 + 1] += g_sumns;
    } else {
        for (int j0 = 1; j0 <= JM - 2; ++j0) {
            for (int i0 = 1; i0 <= IM - 2; ++i0) {
                float cs = 0.0f;
                for (int l0 = 0; l0 < LM; ++l0) {
                    cs = (float)((double)cs + (double)s1[IDX4(i0, j0, l0, k0, IM, JM, LM)]);
                }
                const double g_col = (cs > 0.0f) ? g_sumps : g_sumns;
                for (int l0 = 0; l0 < LM; ++l0) {
                    d_s1[IDX4(i0, j0, l0, k0, IM, JM, LM)] += g_col;
                }
            }
        }
    }
}

// ===========================================================================
// 19. mono_global_sum_rescale adjoint
// ===========================================================================
extern "C" __global__ void mono_global_sum_rescale_adj(
    const int kss, const int kse, const int IM, const int JM, const int LM,
    const float* __restrict__ pd,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ dare,
    const float* __restrict__ s1,
    const double* __restrict__ sfac,
    const double* __restrict__ d_tcs,
    double* __restrict__ buf_pd,      // [LM, JM, IM]
    double* __restrict__ buf_dsg2,    // [LM, JM, IM]
    double* __restrict__ buf_pdsg1,   // [LM, JM, IM]
    double* __restrict__ buf_dare,    // [LM, JM, IM]
    double* __restrict__ d_s1,        // [NTR, LM, JM, IM]
    double* __restrict__ buf_sfac,    // [2*(kse-kss+1), LM, JM, IM]
    const int joff, const int JMG)
{
    POINT_IJL
    const int jg = j0 + joff;
    if (i0 < 1 || i0 > IM - 2 || jg < 1 || jg > JMG - 2 || j0 >= JM || l0 >= LM) return;

    const double pdv = (double)pd[IDX2(i0, j0, IM)];
    const double dsg = (double)dsg2[l0];
    const double pds = (double)pdsg1[l0];
    const double dar = (double)dare[j0];
    const double dvol = (dsg * pdv + pds) * dar;
    const double rdvol = 1.0 / dvol;

    const size_t c3 = IDX3(i0, j0, l0, IM, JM);
    const size_t plane = (size_t)LM * JM * IM;

    double g_dvol = 0.0;
    for (int k0 = kss - 1; k0 <= kse - 1; ++k0) {
        const int kk = k0 - (kss - 1);
        const double sfacs = sfac[2 * k0];
        const double rfacs = sfac[2 * k0 + 1];
        const size_t n4 = IDX4(i0, j0, l0, k0, IM, JM, LM);
        const double s1v = (double)s1[n4];
        const double dsp0 = s1v * rdvol;
        const double g_out = d_tcs[n4];

        double g_dsp0 = g_out;
        if (sfacs < 1.0) {
            if (dsp0 > 0.0) {
                g_dsp0 = g_out * sfacs;
                buf_sfac[(size_t)(2 * kk) * plane + c3] = g_out * dsp0;
            }
        } else {
            if (dsp0 < 0.0) {
                g_dsp0 = g_out * rfacs;
                buf_sfac[(size_t)(2 * kk + 1) * plane + c3] = g_out * dsp0;
            }
        }
        d_s1[n4] += g_dsp0 * rdvol;
        g_dvol   += g_dsp0 * (-s1v * rdvol * rdvol);
    }

    buf_dare[c3]  = g_dvol * (dsg * pdv + pds);
    buf_dsg2[c3]  = g_dvol * dar * pdv;
    buf_pdsg1[c3] = g_dvol * dar;
    buf_pd[c3]    = g_dvol * dar * dsg;
}

// ===========================================================================
// 20. dyn_mono_q2_back adjoint
// ===========================================================================
extern "C" __global__ void dyn_mono_q2_back_adj(
    const float* __restrict__ tcs_q2,
    const float* __restrict__ q2,
    const float* __restrict__ pd,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ epsq2,
    double* __restrict__ d_tcs_q2,
    double* __restrict__ d_q2,
    double* __restrict__ d_pd,
    double* __restrict__ buf_dsg2,
    double* __restrict__ buf_pdsg1,
    double* __restrict__ buf_epsq2,
    const int im, const int jm, const int lm)
{
    COLUMN_IJ(im, jm)
    if (i0 < 1 || i0 > im - 2 || j0 < 1 || j0 > jm - 2) return;

    const size_t c2 = IDX2(i0, j0, im);
    const double pdv = (double)pd[c2];

    double f[A2_LMAX], tcs_in[A2_LMAX], tcs_A[A2_LMAX];
    float  q2_in[A2_LMAX];
    double g_tcs_A[A2_LMAX], g_f[A2_LMAX], g_q2_in[A2_LMAX];

    for (int l0 = 0; l0 < lm; ++l0) {
        const size_t c = IDX3(i0, j0, l0, im, jm);
        f[l0]      = (double)dsg2[l0] * pdv + (double)pdsg1[l0];
        tcs_in[l0] = (double)tcs_q2[c];
        tcs_A[l0]  = f[l0] * tcs_in[l0];
        q2_in[l0]  = q2[c];
        g_tcs_A[l0] = 0.0;
        g_f[l0]     = 0.0;
        g_q2_in[l0] = 0.0;
    }

    // [C] l0 = lm-1: tcs_q2 = 0, q2 = epsq2[lm-1]
    {
        const size_t cl = IDX3(i0, j0, lm - 1, im, jm);
        buf_epsq2[cl] = d_q2[cl];
    }

    // [B] l0 = 0..lm-2
    for (int l0 = 0; l0 < lm - 1; ++l0) {
        const size_t c = IDX3(i0, j0, l0, im, jm);
        const double g_to = d_tcs_q2[c];
        const double g_qo = d_q2[c];

        const double den = f[l0] + f[l0 + 1];
        const double inv_den = 1.0 / den;
        const double val = (tcs_A[l0] + tcs_A[l0 + 1]) * inv_den;
        g_tcs_A[l0]     += g_to * inv_den;
        g_tcs_A[l0 + 1] += g_to * inv_den;
        const double g_den = -g_to * val * inv_den;
        g_f[l0]     += g_den;
        g_f[l0 + 1] += g_den;

        // q2 = fmaxf(0.5f * (q2_in[l0] + q2_in[l0+1]), epsq2[l0])
        // Exact symmetric Clarke subgradient (0.5, 0.5) at ties!
        const float mid = 0.5f * (q2_in[l0] + q2_in[l0 + 1]);
        const float ep  = epsq2[l0];
        const double w_mid = (mid > ep) ? 1.0 : ((mid < ep) ? 0.0 : 0.5);
        const double w_ep  = 1.0 - w_mid;
        g_q2_in[l0]     += g_qo * w_mid * 0.5;
        g_q2_in[l0 + 1] += g_qo * w_mid * 0.5;
        buf_epsq2[c]     = g_qo * w_ep;
    }

    // [A] replace d_tcs_q2 and d_q2, accumulate f -> pd, dsg2, pdsg1
    double g_pd = 0.0;
    for (int l0 = 0; l0 < lm; ++l0) {
        const size_t c = IDX3(i0, j0, l0, im, jm);
        d_tcs_q2[c] = g_tcs_A[l0] * f[l0];
        d_q2[c]     = g_q2_in[l0];
        const double gf = g_f[l0] + g_tcs_A[l0] * tcs_in[l0];
        buf_dsg2[c]  = gf * pdv;
        buf_pdsg1[c] = gf;
        g_pd        += gf * (double)dsg2[l0];
    }
    d_pd[c2] += g_pd;
}
