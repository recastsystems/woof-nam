// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family advection.
// Derived from the forward kernels in namgpu/kernels/ (dyn_adv1_bndry_t.cu, dyn_adv1_bndry_uv.cu, dyn_adv1_coriolis.cu, dyn_adv1_horiz_t.cu, dyn_adv1_horiz_uv.cu, dyn_adv1_vert_t.cu, dyn_adv1_vert_uv.cu, dyn_adv2_bndry.cu, dyn_adv2_horiz.cu, dyn_adv2_q2_mid.cu, dyn_adv2_vert.cu, dyn_cdwdt_boundary_smooth.cu, dyn_cdwdt_diffusion.cu, dyn_cdwdt_extmode.cu, dyn_cdwdt_filter.cu, dyn_cdwdt_horiz_adv.cu, dyn_cdwdt_local_deriv.cu, dyn_cdwdt_vert_adv.cu, dyn_cdzdt_advect_z.cu, dyn_cdzdt_extmode.cu, dyn_cdzdt_nonhydro.cu, dyn_mono_fix.cu, dyn_mono_global_sum.cu, dyn_mono_q2_back.cu, dyn_vsound.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB dynamics), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// Reverse-Mode Adjoints for ADV1 Kernels (9 kernels)
// 1. adv1_vert_t
// 2. adv1_pdop_h
// 3. adv1_t_ab_col
// 4. adv1_t_horiz_std
// 5. dyn_adv1_bndry_t
// 6. dyn_adv1_vert_uv
// 7. adv1_coriolis
// 8. adv1_uv_horiz
// 9. dyn_adv1_bndry_uv
#include "nmmb_common.cuh"
#include "ad_rev_tape.cuh"
#include "a2_common.cuh"

#define ADV1_CFC 1.533f
#define ADV1_BFC (1.0f - 1.533f)
#define A2_LMAX  128

// ===========================================================================
// 1. adv1_vert_t adjoint (per-column RevVar tape -> deterministic)
// ===========================================================================
extern "C" __global__ void adv1_vert_t_adj(
    const int IM, const int JM, const int LM,
    const float dt,
    const float* __restrict__ t,
    const float* __restrict__ psgdt,
    const float* __restrict__ pd,
    const float* __restrict__ pdo,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    double* __restrict__ d_t,
    double* __restrict__ d_psgdt,
    double* __restrict__ d_pd,
    double* __restrict__ d_pdo,
    double* __restrict__ buf_dsg2,
    double* __restrict__ buf_pdsg1,
    double* __restrict__ d_rcmt,
    double* __restrict__ d_crt,
    double* __restrict__ d_tct,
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

    const double w1  = (double)0.9f;
    const double w2  = (double)(2.0f - 0.9f);
    const double dtq = (double)(dt * 0.25f);

    RevVar v_t[A2_LMAX], v_psgdt[A2_LMAX], v_dsg2[A2_LMAX], v_pdsg1[A2_LMAX];
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c = IDX3(i0, j0, l0, IM, JM);
        v_t[l0]     = RevVar::input(t[c]);
        v_dsg2[l0]  = RevVar::input(dsg2[l0]);
        v_pdsg1[l0] = RevVar::input(pdsg1[l0]);
        if (l0 < LM - 1) v_psgdt[l0] = RevVar::input(psgdt[c]);
    }
    const size_t c2 = IDX2(i0, j0, IM);
    RevVar v_pd  = RevVar::input(pd[c2]);
    RevVar v_pdo = RevVar::input(pdo[c2]);

    RevVar v_rcmt[A2_LMAX], v_crt[A2_LMAX], v_tct[A2_LMAX];

    RevVar pdop = (v_pd + v_pdo) * 0.5;

    // [F1] l0 = 0
    RevVar pvvlo = v_psgdt[0] * dtq;
    RevVar vvlo  = pvvlo / (v_dsg2[0] * pdop + v_pdsg1[0]);
    RevVar cmt   = -vvlo * w2 + 1.0;
    v_rcmt[0] = 1.0 / cmt;
    v_crt[0]  = vvlo * w2;
    RevVar rstt_prev = (-vvlo * w1) * (v_t[1] - v_t[0]) + v_t[0];
    v_tct[0] = rstt_prev;

    // [F2] l0 = 1..LM-2
    for (int l0 = 1; l0 < LM - 1; ++l0) {
        RevVar rdp   = 1.0 / (v_dsg2[l0] * pdop + v_pdsg1[l0]);
        RevVar pvvup = pvvlo;
        pvvlo = v_psgdt[l0] * dtq;
        RevVar vvup = pvvup * rdp;
        vvlo = pvvlo * rdp;
        RevVar cf = -vvup * w2 * v_rcmt[l0 - 1];
        cmt = -v_crt[l0 - 1] * cf + ((vvup - vvlo) * w2 + 1.0);
        v_rcmt[l0] = 1.0 / cmt;
        v_crt[l0]  = vvlo * w2;
        RevVar rstt = -rstt_prev * cf + v_t[l0]
                    - ((v_t[l0] - v_t[l0 - 1]) * vvup + (v_t[l0 + 1] - v_t[l0]) * vvlo) * w1;
        v_tct[l0] = rstt;
        rstt_prev = rstt;
    }

    // [F3] l0 = LM-1
    {
        const int lt = LM - 1;
        RevVar pvvup = pvvlo;
        RevVar vvup  = pvvup / (v_dsg2[lt] * pdop + v_pdsg1[lt]);
        RevVar cf    = -vvup * w2 * v_rcmt[lt - 1];
        cmt = -v_crt[lt - 1] * cf + (vvup * w2 + 1.0);
        v_rcmt[lt] = 1.0 / cmt;
        v_crt[lt]  = RevVar(0.0);
        RevVar rstt_lm = -rstt_prev * cf + v_t[lt] - (v_t[lt] - v_t[lt - 1]) * vvup * w1;
        v_tct[lt] = rstt_lm * v_rcmt[lt] - v_t[lt];
    }

    // [F4] l0 = LM-2..0
    for (int l0 = LM - 2; l0 >= 0; --l0) {
        RevVar rstt_l = v_tct[l0];
        v_tct[l0] = (-v_crt[l0] * (v_t[l0 + 1] + v_tct[l0 + 1]) + rstt_l) * v_rcmt[l0] - v_t[l0];
    }

    tape.zero_adjs();
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c = IDX3(i0, j0, l0, IM, JM);
        const double gr = d_rcmt[c]; d_rcmt[c] = 0.0;
        const double gc = d_crt[c];  d_crt[c]  = 0.0;
        const double gt = d_tct[c];  d_tct[c]  = 0.0;
        tape.seed(v_rcmt[l0].idx, gr);
        tape.seed(v_crt[l0].idx,  gc);
        tape.seed(v_tct[l0].idx,  gt);
    }

    tape.backward();

    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c = IDX3(i0, j0, l0, IM, JM);
        d_t[c] += tape.grad(v_t[l0].idx);
        if (l0 < LM - 1) d_psgdt[c] += tape.grad(v_psgdt[l0].idx);
        buf_dsg2[c]  = tape.grad(v_dsg2[l0].idx);
        buf_pdsg1[c] = tape.grad(v_pdsg1[l0].idx);
    }
    d_pd[c2]  += tape.grad(v_pd.idx);
    d_pdo[c2] += tape.grad(v_pdo.idx);

    if (tape.overflow) atomicOr(overflow_flag, 1);
}

// ===========================================================================
// 2. adv1_pdop_h adjoint
// ===========================================================================
extern "C" __global__ void adv1_pdop_h_adj(
    const int IM, const int JM,
    double* __restrict__ d_pd,
    double* __restrict__ d_pdo,
    double* __restrict__ d_pdop)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 >= IM || j0 >= JM) return;
    const size_t c2 = IDX2(i0, j0, IM);
    const double g = d_pdop[c2];
    d_pdop[c2] = 0.0;
    d_pd[c2]  += 0.5 * g;
    d_pdo[c2] += 0.5 * g;
}

// ===========================================================================
// 3. adv1_t_ab_col adjoint
// ===========================================================================
extern "C" __global__ void adv1_t_ab_col_adj(
    const int IM, const int JM, const int LM,
    double* __restrict__ d_t,
    double* __restrict__ d_tp,
    double* __restrict__ d_t1)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const size_t c = IDX3(i0, j0, l0, IM, JM);
    const double g_t1 = d_t1[c];
    const double g_tp = d_tp[c];
    d_t1[c] = 0.0;
    d_tp[c] = 0.0;
    d_t[c]  += g_t1 * (double)ADV1_CFC + g_tp;
    d_tp[c] += g_t1 * (double)ADV1_BFC;
}

// ===========================================================================
// 4. adv1_t_horiz_std adjoint (scatter to slot buffers -> deterministic gather/reduce)
// ===========================================================================
extern "C" __global__ void adv1_t_horiz_std_adj(
    const int IM, const int JM, const int LM, const int lnsad,
    const float* __restrict__ t1,
    const float* __restrict__ pfx,
    const float* __restrict__ pfy,
    const float* __restrict__ pfne,
    const float* __restrict__ pfnw,
    const float* __restrict__ fah,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ pdop,
    const double* __restrict__ d_tct,
    double* __restrict__ buf_t1,     // [9, LM, JM, IM]
    double* __restrict__ buf_pfx,    // [2, LM, JM, IM] (0,0), (+1,0)
    double* __restrict__ buf_pfy,    // [2, LM, JM, IM] (0,0), (0,+1)
    double* __restrict__ buf_pfne,   // [2, LM, JM, IM] (0,0), (+1,+1)
    double* __restrict__ buf_pfnw,   // [2, LM, JM, IM] (0,+1), (+1,0)
    double* __restrict__ buf_fah,    // [LM, JM, IM]
    double* __restrict__ buf_dsg2,   // [LM, JM, IM]
    double* __restrict__ buf_pdsg1,  // [LM, JM, IM]
    double* __restrict__ buf_pdop,   // [LM, JM, IM]
    double* __restrict__ d_omgalf,   // [LM, JM, IM]
    const int JOFF, const int JMG)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const int jg = j0 + JOFF;
    if (NMMB_SLAB_EDGE(j0, JM, jg, JMG, 1)) return;

    const int ibeg = 1 + lnsad;
    const int iend = IM - 2 - lnsad;
    const int jbeg = 1 + lnsad;
    const int jend = JMG - 2 - lnsad;
    if (i0 < ibeg || i0 > iend || jg < jbeg || jg > jend) return;

    const size_t c = IDX3(i0, j0, l0, IM, JM);
    const double g_out = d_tct[c];
    d_omgalf[c] += g_out;

    const size_t lo = (size_t)l0 * JM * IM;
    const float* t1l   = t1   + lo;
    const float* pfxl  = pfx  + lo;
    const float* pfyl  = pfy  + lo;
    const float* pfnel = pfne + lo;
    const float* pfnwl = pfnw + lo;

    const int i1 = i0 + 1, j1 = j0 + 1, im1 = i0 - 1, jm1 = j0 - 1;
    const double t_mm = t1l[IDX2(im1, jm1, IM)];
    const double t_0m = t1l[IDX2(i0,  jm1, IM)];
    const double t_pm = t1l[IDX2(i1,  jm1, IM)];
    const double t_m0 = t1l[IDX2(im1, j0,  IM)];
    const double t_00 = t1l[IDX2(i0,  j0,  IM)];
    const double t_p0 = t1l[IDX2(i1,  j0,  IM)];
    const double t_mp = t1l[IDX2(im1, j1,  IM)];
    const double t_0p = t1l[IDX2(i0,  j1,  IM)];
    const double t_pp = t1l[IDX2(i1,  j1,  IM)];

    const double px00 = pfxl[IDX2(i0, j0, IM)];
    const double px10 = pfxl[IDX2(i1, j0, IM)];
    const double py00 = pfyl[IDX2(i0, j0, IM)];
    const double py01 = pfyl[IDX2(i0, j1, IM)];
    const double pn11 = pfnel[IDX2(i1, j1, IM)];
    const double pn00 = pfnel[IDX2(i0, j0, IM)];
    const double pw01 = pfnwl[IDX2(i0, j1, IM)];
    const double pw10 = pfnwl[IDX2(i1, j0, IM)];

    const double tx_00 = (t_00 - t_m0) * px00;
    const double tx_10 = (t_p0 - t_00) * px10;
    const double ty_00 = (t_00 - t_0m) * py00;
    const double ty_01 = (t_0p - t_00) * py01;
    const double tne_11 = (t_pp - t_00) * pn11;
    const double tne_00 = (t_00 - t_mm) * pn00;
    const double tnw_01 = (t_mp - t_00) * pw01;
    const double tnw_10 = (t_00 - t_pm) * pw10;

    const double sum_x = tx_00 + tx_10 + ty_00 + ty_01;
    const double sum_n = tne_11 + tne_00 + tnw_01 + tnw_10;
    const double sum_tot = sum_x + 0.25 * sum_n;
    const double fahp = (double)fah[j0];
    const double flux = sum_tot * fahp;
    const double pdop_v = (double)pdop[IDX2(i0, j0, IM)];
    const double den = (double)dsg2[l0] * pdop_v + (double)pdsg1[l0];
    const double inv_den = 1.0 / den;

    const double g_flux = g_out * inv_den;
    const double g_den  = -g_out * flux * inv_den * inv_den;

    buf_dsg2[c]  = g_den * pdop_v;
    buf_pdsg1[c] = g_den;
    buf_pdop[c]  = g_den * (double)dsg2[l0];
    buf_fah[c]   = g_flux * sum_tot;

    const double g_sx = g_flux * fahp;
    const double g_sn = 0.25 * g_sx;

    const size_t plane = (size_t)LM * JM * IM;
    buf_pfx[c]          = g_sx * (t_00 - t_m0);
    buf_pfx[plane + c]  = g_sx * (t_p0 - t_00);
    buf_pfy[c]          = g_sx * (t_00 - t_0m);
    buf_pfy[plane + c]  = g_sx * (t_0p - t_00);
    buf_pfne[c]         = g_sn * (t_00 - t_mm);
    buf_pfne[plane + c] = g_sn * (t_pp - t_00);
    buf_pfnw[c]         = g_sn * (t_mp - t_00);
    buf_pfnw[plane + c] = g_sn * (t_00 - t_pm);

    // 3x3 contributions to t1
    buf_t1[(size_t)SLOT3X3(-1, -1) * plane + c] = -g_sn * pn00;
    buf_t1[(size_t)SLOT3X3( 0, -1) * plane + c] = -g_sx * py00;
    buf_t1[(size_t)SLOT3X3( 1, -1) * plane + c] = -g_sn * pw10;
    buf_t1[(size_t)SLOT3X3(-1,  0) * plane + c] = -g_sx * px00;
    buf_t1[(size_t)SLOT3X3( 0,  0) * plane + c] =
        g_sx * (px00 - px10 + py00 - py01) + g_sn * (-pn11 + pn00 - pw01 + pw10);
    buf_t1[(size_t)SLOT3X3( 1,  0) * plane + c] =  g_sx * px10;
    buf_t1[(size_t)SLOT3X3(-1,  1) * plane + c] =  g_sn * pw01;
    buf_t1[(size_t)SLOT3X3( 0,  1) * plane + c] =  g_sx * py01;
    buf_t1[(size_t)SLOT3X3( 1,  1) * plane + c] =  g_sn * pn11;
}

// ===========================================================================
// 5. dyn_adv1_bndry_t adjoint
// ===========================================================================
extern "C" __global__ void dyn_adv1_bndry_t_adj(
    const int IM, const int JM, const int LM,
    const int lnsad,
    const float dt,
    const float rdyh,
    const float* __restrict__ rdxh,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ t,
    const double* __restrict__ d_tct,
    double* __restrict__ buf_rdxh,   // [LM, JM, IM]
    double* __restrict__ buf_u,      // [LM, JM, IM] uniform 2x2m
    double* __restrict__ buf_v,      // [LM, JM, IM] uniform 2x2m
    double* __restrict__ buf_t,      // [9, LM, JM, IM]
    double* __restrict__ d_omgalf,   // [LM, JM, IM]
    const int JOFF, const int JMG)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const int jg = j0 + JOFF;
    if (NMMB_SLAB_EDGE(j0, JM, jg, JMG, 1)) return;

    const int i = i0 + 1;
    const int j = jg + 1;
    const int jsouth_hi = (1 + lnsad < JMG) ? (1 + lnsad) : JMG;
    const int jnorth_lo = (JMG - lnsad > 1) ? (JMG - lnsad) : 1;
    const int jside_lo  = (2 + lnsad > 1) ? (2 + lnsad) : 1;
    const int jside_hi  = (JMG - 1 - lnsad < JMG) ? (JMG - 1 - lnsad) : JMG;
    const int iwest_hi  = (1 + lnsad < IM) ? (1 + lnsad) : IM;
    const int ieast_lo  = (IM - lnsad > 1) ? (IM - lnsad) : 1;

    const bool south = (j >= 2 && j <= jsouth_hi) && (i >= 2 && i <= IM - 1);
    const bool north = (j >= jnorth_lo && j <= JMG - 1) && (i >= 2 && i <= IM - 1);
    const bool west  = (j >= jside_lo && j <= jside_hi) && (i >= 2 && i <= iwest_hi);
    const bool east  = (j >= jside_lo && j <= jside_hi) && (i >= ieast_lo && i <= IM - 1);
    if (!(south || north || west || east)) return;

    const size_t c = IDX3(i0, j0, l0, IM, JM);
    const double g = d_tct[c];
    d_omgalf[c] += g;

    const double emhp = -(double)dt * (double)rdxh[j0] * 0.25;
    const double enhp = -(double)dt * (double)rdyh * 0.25;

    const double usum = (double)u[IDX3(i0 - 1, j0 - 1, l0, IM, JM)] + (double)u[IDX3(i0, j0 - 1, l0, IM, JM)]
                      + (double)u[IDX3(i0 - 1, j0,     l0, IM, JM)] + (double)u[c];
    const double vsum = (double)v[IDX3(i0 - 1, j0 - 1, l0, IM, JM)] + (double)v[IDX3(i0, j0 - 1, l0, IM, JM)]
                      + (double)v[IDX3(i0 - 1, j0,     l0, IM, JM)] + (double)v[c];

    const float pp_f = (u[IDX3(i0 - 1, j0 - 1, l0, IM, JM)] + u[IDX3(i0, j0 - 1, l0, IM, JM)]
                      + u[IDX3(i0 - 1, j0, l0, IM, JM)] + u[c]) * (-dt * rdxh[j0] * 0.25f);
    const float qq_f = (v[IDX3(i0 - 1, j0 - 1, l0, IM, JM)] + v[IDX3(i0, j0 - 1, l0, IM, JM)]
                      + v[IDX3(i0 - 1, j0, l0, IM, JM)] + v[c]) * (-dt * rdyh * 0.25f);

    int iap, jap;
    double sgn_p, sgn_q;
    double pp = usum * emhp;
    double qq = vsum * enhp;
    if (pp_f <= 0.0f) { iap = -1; pp = -pp; sgn_p = -1.0; } else { iap = 1; sgn_p = 1.0; }
    if (qq_f <= 0.0f) { jap = -1; qq = -qq; sgn_q = -1.0; } else { jap = 1; sgn_q = 1.0; }

    const double tc  = (double)t[c];
    const double tip = (double)t[IDX3(i0 + iap, j0,       l0, IM, JM)];
    const double tjp = (double)t[IDX3(i0,       j0 + jap, l0, IM, JM)];
    const double tij = (double)t[IDX3(i0 + iap, j0 + jap, l0, IM, JM)];
    const double tcross = tc - tip - tjp + tij;

    const double g_pp = g * ((tip - tc) + tcross * qq);
    const double g_qq = g * ((tjp - tc) + tcross * pp);
    const double g_pp_raw = g_pp * sgn_p;
    const double g_qq_raw = g_qq * sgn_q;

    buf_u[c]    = g_pp_raw * emhp;
    buf_v[c]    = g_qq_raw * enhp;
    buf_rdxh[c] = g_pp_raw * usum * (-(double)dt * 0.25);

    const size_t plane = (size_t)LM * JM * IM;
    buf_t[(size_t)SLOT3X3(0,   0)   * plane + c] = g * (-pp - qq + pp * qq);
    buf_t[(size_t)SLOT3X3(iap, 0)   * plane + c] = g * (pp - pp * qq);
    buf_t[(size_t)SLOT3X3(0,   jap) * plane + c] = g * (qq - pp * qq);
    buf_t[(size_t)SLOT3X3(iap, jap) * plane + c] = g * (pp * qq);
}

// ===========================================================================
// 6. dyn_adv1_vert_uv adjoint (per-column RevVar tape)
// ===========================================================================
extern "C" __global__ void dyn_adv1_vert_uv_adj(
    const int IM, const int JM, const int LM,
    const float dt,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ pd,
    const float* __restrict__ pdo,
    const float* __restrict__ psgdt,
    const float* __restrict__ u,
    const float* __restrict__ v,
    double* __restrict__ buf_dsg2,   // [LM, JM, IM]
    double* __restrict__ buf_pdsg1,  // [LM, JM, IM]
    double* __restrict__ buf_pd,     // [JM, IM] uniform 2x2p
    double* __restrict__ buf_pdo,    // [JM, IM] uniform 2x2p
    double* __restrict__ buf_psgdt,  // [LM, JM, IM] uniform 2x2p (levels 0..LM-2)
    double* __restrict__ d_u,
    double* __restrict__ d_v,
    double* __restrict__ d_tcu,
    double* __restrict__ d_tcv,
    double* __restrict__ d_rcmw,
    double* __restrict__ d_crw,
    double* __restrict__ d_rstu,
    double* __restrict__ d_rstv,
    double* __restrict__ d_pdop_out,
    AdTapeNode* tape_nodes,
    double* tape_adjs,
    const int cap_per_thread,
    int* overflow_flag,
    int tid_base, int tid_count)
{
    // This launch's range of threads (namgpu.ad._buffers.tape_chunks): the tape is held for these only.
    if (_ad_flat_tid() < tid_base || _ad_flat_tid() >= tid_base + tid_count) return;
    COLUMN_IJ(IM, JM)
    if (i0 < 1 || i0 > IM - 3 || j0 < 1 || j0 > JM - 3) return;

    const int tid = _ad_flat_tid() - tid_base;
    AdThreadTape tape;
    tape.init(tape_nodes + (size_t)tid * cap_per_thread,
              tape_adjs  + (size_t)tid * cap_per_thread,
              cap_per_thread);
    ad_bind_tape(&tape);

    const double dts = (double)(dt * (0.25f * 0.25f));
    const double w1  = (double)0.9f;
    const double w2  = (double)(2.0f - 0.9f);

    const size_t c2 = IDX2(i0, j0, IM);
    const double pd4 = (double)pd[c2] + (double)pd[IDX2(i0 + 1, j0, IM)]
                     + (double)pd[IDX2(i0, j0 + 1, IM)] + (double)pd[IDX2(i0 + 1, j0 + 1, IM)];
    const double pdo4 = (double)pdo[c2] + (double)pdo[IDX2(i0 + 1, j0, IM)]
                      + (double)pdo[IDX2(i0, j0 + 1, IM)] + (double)pdo[IDX2(i0 + 1, j0 + 1, IM)];
    RevVar v_pd4  = RevVar::input(pd4);
    RevVar v_pdo4 = RevVar::input(pdo4);

    RevVar v_dsg2[A2_LMAX], v_pdsg1[A2_LMAX], v_psg4[A2_LMAX], v_u[A2_LMAX], v_v[A2_LMAX];
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c = IDX3(i0, j0, l0, IM, JM);
        v_dsg2[l0]  = RevVar::input(dsg2[l0]);
        v_pdsg1[l0] = RevVar::input(pdsg1[l0]);
        v_u[l0]     = RevVar::input(u[c]);
        v_v[l0]     = RevVar::input(v[c]);
        if (l0 < LM - 1) {
            const double p4 = (double)psgdt[IDX3(i0,     j0,     l0, IM, JM)]
                            + (double)psgdt[IDX3(i0 + 1, j0,     l0, IM, JM)]
                            + (double)psgdt[IDX3(i0,     j0 + 1, l0, IM, JM)]
                            + (double)psgdt[IDX3(i0 + 1, j0 + 1, l0, IM, JM)];
            v_psg4[l0] = RevVar::input(p4);
        }
    }

    RevVar v_rcmw[A2_LMAX], v_crw[A2_LMAX], v_rstu[A2_LMAX], v_rstv[A2_LMAX];
    RevVar v_tcu[A2_LMAX], v_tcv[A2_LMAX];

    RevVar pdop = (v_pd4 + v_pdo4) * 0.125;

    // [1] l0 = 0
    RevVar pvvlo = v_psg4[0] * dts;
    RevVar vvlo  = pvvlo / (v_dsg2[0] * pdop + v_pdsg1[0]);
    RevVar cmw   = -vvlo * w2 + 1.0;
    RevVar rcmw_p = 1.0 / cmw;
    RevVar crw_p  = vvlo * w2;
    RevVar rstu_p = (-vvlo * w1) * (v_u[1] - v_u[0]) + v_u[0];
    RevVar rstv_p = (-vvlo * w1) * (v_v[1] - v_v[0]) + v_v[0];
    v_rcmw[0] = rcmw_p; v_crw[0] = crw_p; v_rstu[0] = rstu_p; v_rstv[0] = rstv_p;

    // [2] l0 = 1..LM-2
    for (int l0 = 1; l0 <= LM - 2; ++l0) {
        RevVar rdp   = 1.0 / (v_dsg2[l0] * pdop + v_pdsg1[l0]);
        RevVar pvvup = pvvlo;
        pvvlo = v_psg4[l0] * dts;
        RevVar vvup = pvvup * rdp;
        vvlo = pvvlo * rdp;
        RevVar cf = -vvup * w2 * rcmw_p;
        cmw = -crw_p * cf + ((vvup - vvlo) * w2 + 1.0);
        RevVar rcmw_l = 1.0 / cmw;
        RevVar crw_l  = vvlo * w2;
        RevVar rstu_l = -rstu_p * cf + v_u[l0] - ((v_u[l0] - v_u[l0 - 1]) * vvup + (v_u[l0 + 1] - v_u[l0]) * vvlo) * w1;
        RevVar rstv_l = -rstv_p * cf + v_v[l0] - ((v_v[l0] - v_v[l0 - 1]) * vvup + (v_v[l0 + 1] - v_v[l0]) * vvlo) * w1;
        v_rcmw[l0] = rcmw_l; v_crw[l0] = crw_l; v_rstu[l0] = rstu_l; v_rstv[l0] = rstv_l;
        rcmw_p = rcmw_l; crw_p = crw_l; rstu_p = rstu_l; rstv_p = rstv_l;
    }

    // [3] l0 = LM-1
    const int lt = LM - 1;
    RevVar pvvup_t = pvvlo;
    RevVar vvup_t  = pvvup_t / (v_dsg2[lt] * pdop + v_pdsg1[lt]);
    RevVar cf_t    = -vvup_t * w2 * rcmw_p;
    cmw = -crw_p * cf_t + (vvup_t * w2 + 1.0);
    RevVar rcmw_t = 1.0 / cmw;
    RevVar crw_t  = vvlo;  // l=lm-1 value, matches forward verbatim!
    RevVar rstu_t = -rstu_p * cf_t + v_u[lt] - (v_u[lt] - v_u[lt - 1]) * vvup_t * w1;
    RevVar rstv_t = -rstv_p * cf_t + v_v[lt] - (v_v[lt] - v_v[lt - 1]) * vvup_t * w1;
    v_rcmw[lt] = rcmw_t; v_crw[lt] = crw_t; v_rstu[lt] = rstu_t; v_rstv[lt] = rstv_t;
    RevVar tcu_next = rstu_t * rcmw_t - v_u[lt];
    RevVar tcv_next = rstv_t * rcmw_t - v_v[lt];
    v_tcu[lt] = tcu_next; v_tcv[lt] = tcv_next;

    // [4] l0 = LM-2..0
    for (int l0 = LM - 2; l0 >= 0; --l0) {
        RevVar tcu_l = (-v_crw[l0] * (v_u[l0 + 1] + tcu_next) + v_rstu[l0]) * v_rcmw[l0] - v_u[l0];
        RevVar tcv_l = (-v_crw[l0] * (v_v[l0 + 1] + tcv_next) + v_rstv[l0]) * v_rcmw[l0] - v_v[l0];
        v_tcu[l0] = tcu_l; v_tcv[l0] = tcv_l;
        tcu_next = tcu_l; tcv_next = tcv_l;
    }

    tape.zero_adjs();
    {
        const double g_pdop = d_pdop_out[c2]; d_pdop_out[c2] = 0.0;
        tape.seed(pdop.idx, g_pdop);
    }
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c = IDX3(i0, j0, l0, IM, JM);
        const double g_tcu  = d_tcu[c];  d_tcu[c]  = 0.0;
        const double g_tcv  = d_tcv[c];  d_tcv[c]  = 0.0;
        const double g_rcmw = d_rcmw[c]; d_rcmw[c] = 0.0;
        const double g_crw  = d_crw[c];  d_crw[c]  = 0.0;
        const double g_rstu = d_rstu[c]; d_rstu[c] = 0.0;
        const double g_rstv = d_rstv[c]; d_rstv[c] = 0.0;
        tape.seed(v_tcu[l0].idx,  g_tcu);
        tape.seed(v_tcv[l0].idx,  g_tcv);
        tape.seed(v_rcmw[l0].idx, g_rcmw);
        tape.seed(v_crw[l0].idx,  g_crw);
        tape.seed(v_rstu[l0].idx, g_rstu);
        tape.seed(v_rstv[l0].idx, g_rstv);
    }

    tape.backward();

    buf_pd[c2]  = tape.grad(v_pd4.idx);
    buf_pdo[c2] = tape.grad(v_pdo4.idx);
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c = IDX3(i0, j0, l0, IM, JM);
        buf_dsg2[c]  = tape.grad(v_dsg2[l0].idx);
        buf_pdsg1[c] = tape.grad(v_pdsg1[l0].idx);
        d_u[c] += tape.grad(v_u[l0].idx);
        d_v[c] += tape.grad(v_v[l0].idx);
        if (l0 < LM - 1) buf_psgdt[c] = tape.grad(v_psg4[l0].idx);
    }

    if (tape.overflow) atomicOr(overflow_flag, 1);
}

// ===========================================================================
// 7. adv1_coriolis adjoint (Stages [0]+[A] pointwise + Stage [B] pure gather)
// ===========================================================================
extern "C" __global__ void adv1_coriolis_adj_0a(
    const int IM, const int JM, const int LM,
    const float dt, const float cfc, const float bfc,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ up,
    const float* __restrict__ vp,
    const float* __restrict__ curv,
    const float* __restrict__ f,
    double* __restrict__ d_u,
    double* __restrict__ d_v,
    double* __restrict__ d_up,
    double* __restrict__ d_vp,
    double* __restrict__ buf_curv,  // [LM, JM, IM]
    double* __restrict__ buf_f,     // [LM, JM, IM]
    double* __restrict__ d_u1d,
    double* __restrict__ d_v1d,
    const double* __restrict__ d_tcu,
    const double* __restrict__ d_tcv)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const size_t ij3 = IDX3(i0, j0, l0, IM, JM);

    const double u1d_val = (double)u[ij3] * (double)cfc + (double)up[ij3] * (double)bfc;
    const double v1d_val = (double)v[ij3] * (double)cfc + (double)vp[ij3] * (double)bfc;

    double g_u1d = d_u1d[ij3]; d_u1d[ij3] = 0.0;
    double g_v1d = d_v1d[ij3]; d_v1d[ij3] = 0.0;

    if (i0 >= 1 && i0 <= IM - 3 && j0 >= 1 && j0 <= JM - 3) {
        const double crv = (double)curv[j0] * (double)dt;
        const double fp  = (double)f[IDX2(i0, j0, IM)] * (double)dt;
        const double fpp = u1d_val * crv + fp;

        const double g_tcu = d_tcu[ij3];
        const double g_tcv = d_tcv[ij3];

        const double g_fpp = g_tcu * v1d_val - g_tcv * u1d_val;
        g_v1d += g_tcu * fpp;
        g_u1d += -g_tcv * fpp + g_fpp * crv;

        buf_curv[ij3] = g_fpp * u1d_val * (double)dt;
        buf_f[ij3]    = g_fpp * (double)dt;
    }

    const double g_up_new = d_up[ij3]; d_up[ij3] = 0.0;
    const double g_vp_new = d_vp[ij3]; d_vp[ij3] = 0.0;

    d_u[ij3]  += g_u1d * (double)cfc + g_up_new;
    d_v[ij3]  += g_v1d * (double)cfc + g_vp_new;
    d_up[ij3] += g_u1d * (double)bfc;
    d_vp[ij3] += g_v1d * (double)bfc;
}

// Pure gather adjoint for Stage [B] of adv1_coriolis
extern "C" __global__ void adv1_coriolis_adj_b_gather(
    const int IM, const int JM, const int LM,
    const double* __restrict__ d_pfxx1,
    const double* __restrict__ d_pfyx1,
    const double* __restrict__ d_pfnex1,
    const double* __restrict__ d_pfnwx1,
    const double* __restrict__ d_pfxy1,
    const double* __restrict__ d_pfyy1,
    const double* __restrict__ d_pfney1,
    const double* __restrict__ d_pfnwy1,
    double* __restrict__ d_pfx,
    double* __restrict__ d_pfy,
    double* __restrict__ d_pfne,
    double* __restrict__ d_pfnw)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    double gx = 0.0, gy = 0.0, gne = 0.0, gnw = 0.0;

    // Writer (p, q) in [1..IM-2, 1..JM-2] reads:
    //   pf*x1(p,q) <- pf(p,q) + pf(p+1,q+1)
    //   pf*y1(p,q) <- pf(p+1,q) + pf(p,q+1)
    if (i0 >= 1 && i0 <= IM - 2 && j0 >= 1 && j0 <= JM - 2) {
        const size_t k = IDX3(i0, j0, l0, IM, JM);
        gx  += d_pfxx1[k];  gy  += d_pfyx1[k];
        gne += d_pfnex1[k]; gnw += d_pfnwx1[k];
    }
    if (i0 - 1 >= 1 && i0 - 1 <= IM - 2 && j0 - 1 >= 1 && j0 - 1 <= JM - 2) {
        const size_t k = IDX3(i0 - 1, j0 - 1, l0, IM, JM);
        gx  += d_pfxx1[k];  gy  += d_pfyx1[k];
        gne += d_pfnex1[k]; gnw += d_pfnwx1[k];
    }
    if (i0 - 1 >= 1 && i0 - 1 <= IM - 2 && j0 >= 1 && j0 <= JM - 2) {
        const size_t k = IDX3(i0 - 1, j0, l0, IM, JM);
        gx  += d_pfxy1[k];  gy  += d_pfyy1[k];
        gne += d_pfney1[k]; gnw += d_pfnwy1[k];
    }
    if (i0 >= 1 && i0 <= IM - 2 && j0 - 1 >= 1 && j0 - 1 <= JM - 2) {
        const size_t k = IDX3(i0, j0 - 1, l0, IM, JM);
        gx  += d_pfxy1[k];  gy  += d_pfyy1[k];
        gne += d_pfney1[k]; gnw += d_pfnwy1[k];
    }

    const size_t c = IDX3(i0, j0, l0, IM, JM);
    d_pfx[c]  += gx;
    d_pfy[c]  += gy;
    d_pfne[c] += gne;
    d_pfnw[c] += gnw;
}

extern "C" __global__ void adv1_coriolis_adj_b_zero(
    const int IM, const int JM, const int LM,
    double* __restrict__ d_pfxx1,
    double* __restrict__ d_pfyx1,
    double* __restrict__ d_pfnex1,
    double* __restrict__ d_pfnwx1,
    double* __restrict__ d_pfxy1,
    double* __restrict__ d_pfyy1,
    double* __restrict__ d_pfney1,
    double* __restrict__ d_pfnwy1)
{
    POINT_IJL
    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2 || l0 >= LM) return;
    const size_t c = IDX3(i0, j0, l0, IM, JM);
    d_pfxx1[c]  = 0.0; d_pfyx1[c]  = 0.0; d_pfnex1[c] = 0.0; d_pfnwx1[c] = 0.0;
    d_pfxy1[c]  = 0.0; d_pfyy1[c]  = 0.0; d_pfney1[c] = 0.0; d_pfnwy1[c] = 0.0;
}

// ===========================================================================
// 8. adv1_uv_horiz adjoint
// ===========================================================================
__device__ __forceinline__ double mom_comp_d(
    const float* __restrict__ a,
    const float* __restrict__ pf_ne,
    const float* __restrict__ pf_nw,
    const float* __restrict__ pf_xx,
    const float* __restrict__ pf_yx,
    const int IM, const int JM, const int l0,
    const int p, const int q)
{
    const double a_mm = a[IDX3(p - 1, q - 1, l0, IM, JM)];
    const double a_0m = a[IDX3(p,     q - 1, l0, IM, JM)];
    const double a_pm = a[IDX3(p + 1, q - 1, l0, IM, JM)];
    const double a_m0 = a[IDX3(p - 1, q,     l0, IM, JM)];
    const double a_00 = a[IDX3(p,     q,     l0, IM, JM)];
    const double a_p0 = a[IDX3(p + 1, q,     l0, IM, JM)];
    const double a_mp = a[IDX3(p - 1, q + 1, l0, IM, JM)];
    const double a_0p = a[IDX3(p,     q + 1, l0, IM, JM)];
    const double a_pp = a[IDX3(p + 1, q + 1, l0, IM, JM)];

    const double diag =
        ((a_pp - a_00) * (double)pf_ne[IDX3(p + 1, q + 1, l0, IM, JM)]
       + (a_00 - a_mm) * (double)pf_ne[IDX3(p,     q,     l0, IM, JM)]
       + (a_mp - a_00) * (double)pf_nw[IDX3(p,     q + 1, l0, IM, JM)]
       + (a_00 - a_pm) * (double)pf_nw[IDX3(p + 1, q,     l0, IM, JM)]) * 0.25;
    const double axis =
        (a_00 - a_m0) * (double)pf_xx[IDX3(p,     q,     l0, IM, JM)]
      + (a_p0 - a_00) * (double)pf_xx[IDX3(p + 1, q,     l0, IM, JM)]
      + (a_00 - a_0m) * (double)pf_yx[IDX3(p,     q,     l0, IM, JM)]
      + (a_0p - a_00) * (double)pf_yx[IDX3(p,     q + 1, l0, IM, JM)];
    return diag + axis;
}

__device__ __forceinline__ void mom_comp_bwd(
    const double g_mc,
    const float* __restrict__ a,
    const float* __restrict__ pf_ne,
    const float* __restrict__ pf_nw,
    const float* __restrict__ pf_xx,
    const float* __restrict__ pf_yx,
    const int IM, const int JM, const int LM, const int l0,
    const int p, const int q,
    double* __restrict__ buf_a,      // [9, LM, JM, IM] (accumulated!)
    double* __restrict__ buf_pf_ne,  // [2, LM, JM, IM] (0,0), (+1,+1) (accumulated!)
    double* __restrict__ buf_pf_nw,  // [2, LM, JM, IM] (0,+1), (+1,0)
    double* __restrict__ buf_pf_xx,  // [2, LM, JM, IM] (0,0), (+1,0)
    double* __restrict__ buf_pf_yx)  // [2, LM, JM, IM] (0,0), (0,+1)
{
    const size_t c = IDX3(p, q, l0, IM, JM);
    const size_t plane = (size_t)LM * JM * IM;

    const double a_mm = a[IDX3(p - 1, q - 1, l0, IM, JM)];
    const double a_0m = a[IDX3(p,     q - 1, l0, IM, JM)];
    const double a_pm = a[IDX3(p + 1, q - 1, l0, IM, JM)];
    const double a_m0 = a[IDX3(p - 1, q,     l0, IM, JM)];
    const double a_00 = a[c];
    const double a_p0 = a[IDX3(p + 1, q,     l0, IM, JM)];
    const double a_mp = a[IDX3(p - 1, q + 1, l0, IM, JM)];
    const double a_0p = a[IDX3(p,     q + 1, l0, IM, JM)];
    const double a_pp = a[IDX3(p + 1, q + 1, l0, IM, JM)];

    const double pn11 = pf_ne[IDX3(p + 1, q + 1, l0, IM, JM)];
    const double pn00 = pf_ne[c];
    const double pw01 = pf_nw[IDX3(p,     q + 1, l0, IM, JM)];
    const double pw10 = pf_nw[IDX3(p + 1, q,     l0, IM, JM)];
    const double px00 = pf_xx[c];
    const double px10 = pf_xx[IDX3(p + 1, q,     l0, IM, JM)];
    const double py00 = pf_yx[c];
    const double py01 = pf_yx[IDX3(p,     q + 1, l0, IM, JM)];

    const double gd = 0.25 * g_mc;
    const double ga = g_mc;

    buf_pf_ne[c]         += gd * (a_00 - a_mm);
    buf_pf_ne[plane + c] += gd * (a_pp - a_00);
    buf_pf_nw[c]         += gd * (a_mp - a_00);
    buf_pf_nw[plane + c] += gd * (a_00 - a_pm);
    buf_pf_xx[c]         += ga * (a_00 - a_m0);
    buf_pf_xx[plane + c] += ga * (a_p0 - a_00);
    buf_pf_yx[c]         += ga * (a_00 - a_0m);
    buf_pf_yx[plane + c] += ga * (a_0p - a_00);

    buf_a[(size_t)SLOT3X3(-1, -1) * plane + c] += -gd * pn00;
    buf_a[(size_t)SLOT3X3( 0, -1) * plane + c] += -ga * py00;
    buf_a[(size_t)SLOT3X3( 1, -1) * plane + c] += -gd * pw10;
    buf_a[(size_t)SLOT3X3(-1,  0) * plane + c] += -ga * px00;
    buf_a[(size_t)SLOT3X3( 0,  0) * plane + c] +=
        ga * (px00 - px10 + py00 - py01) + gd * (-pn11 + pn00 - pw01 + pw10);
    buf_a[(size_t)SLOT3X3( 1,  0) * plane + c] +=  ga * px10;
    buf_a[(size_t)SLOT3X3(-1,  1) * plane + c] +=  gd * pw01;
    buf_a[(size_t)SLOT3X3( 0,  1) * plane + c] +=  ga * py01;
    buf_a[(size_t)SLOT3X3( 1,  1) * plane + c] +=  gd * pn11;
}

extern "C" __global__ void adv1_uv_horiz_adj(
    const int IM, const int JM, const int LM,
    const int ib, const int ie, const int jb, const int je,
    const float dyv, const float rdyv,
    const float* __restrict__ dxv,
    const float* __restrict__ rdxv,
    const float* __restrict__ fad,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ pdop,
    const float* __restrict__ u1d,
    const float* __restrict__ v1d,
    const float* __restrict__ pfxx1,
    const float* __restrict__ pfyx1,
    const float* __restrict__ pfnex1,
    const float* __restrict__ pfnwx1,
    const float* __restrict__ pfxy1,
    const float* __restrict__ pfyy1,
    const float* __restrict__ pfney1,
    const float* __restrict__ pfnwy1,
    const double* __restrict__ d_tcu,
    const double* __restrict__ d_tcv,
    double* __restrict__ buf_dxv,
    double* __restrict__ buf_rdxv,
    double* __restrict__ buf_fad,
    double* __restrict__ buf_dsg2,
    double* __restrict__ buf_pdsg1,
    double* __restrict__ buf_pdop,
    double* __restrict__ buf_u1d,
    double* __restrict__ buf_v1d,
    double* __restrict__ buf_pfxx1,
    double* __restrict__ buf_pfyx1,
    double* __restrict__ buf_pfnex1,
    double* __restrict__ buf_pfnwx1,
    double* __restrict__ buf_pfxy1,
    double* __restrict__ buf_pfyy1,
    double* __restrict__ buf_pfney1,
    double* __restrict__ buf_pfnwy1)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    if (i0 < ib || i0 > ie || j0 < jb || j0 > je) return;

    const double dxody = (double)dxv[j0] * (double)rdyv;
    const double dyodx = (double)dyv * (double)rdxv[j0];
    const double fadp  = (double)fad[j0];

    const size_t c  = IDX3(i0, j0, l0, IM, JM);
    const size_t c2 = IDX2(i0, j0, IM);
    const double pdop_v = (double)pdop[c2];
    const double den = (double)dsg2[l0] * pdop_v + (double)pdsg1[l0];
    const double fdpp = fadp / den;

    const double dux1 = mom_comp_d(u1d, pfnex1, pfnwx1, pfxx1, pfyx1, IM, JM, l0, i0, j0);
    const double dvx1 = mom_comp_d(v1d, pfnex1, pfnwx1, pfxx1, pfyx1, IM, JM, l0, i0, j0);
    const double duy1 = mom_comp_d(u1d, pfney1, pfnwy1, pfxy1, pfyy1, IM, JM, l0, i0, j0);
    const double dvy1 = mom_comp_d(v1d, pfney1, pfnwy1, pfxy1, pfyy1, IM, JM, l0, i0, j0);

    const double tu = (dvx1 - dvy1) * dxody + (dux1 + duy1);
    const double tv = (dux1 - duy1) * dyodx + (dvx1 + dvy1);

    const double g_tcu = d_tcu[c];
    const double g_tcv = d_tcv[c];

    const double g_fdpp = g_tcu * tu + g_tcv * tv;
    const double g_tu   = g_tcu * fdpp;
    const double g_tv   = g_tcv * fdpp;

    buf_fad[c]   = g_fdpp / den;
    const double g_den = -g_fdpp * fdpp / den;
    buf_dsg2[c]  = g_den * pdop_v;
    buf_pdsg1[c] = g_den;
    buf_pdop[c]  = g_den * (double)dsg2[l0];

    buf_dxv[c]  = g_tu * (dvx1 - dvy1) * (double)rdyv;
    buf_rdxv[c] = g_tv * (dux1 - duy1) * (double)dyv;

    const double g_dux1 = g_tu + g_tv * dyodx;
    const double g_duy1 = g_tu - g_tv * dyodx;
    const double g_dvx1 = g_tu * dxody + g_tv;
    const double g_dvy1 = -g_tu * dxody + g_tv;

    mom_comp_bwd(g_dux1, u1d, pfnex1, pfnwx1, pfxx1, pfyx1, IM, JM, LM, l0, i0, j0,
                 buf_u1d, buf_pfnex1, buf_pfnwx1, buf_pfxx1, buf_pfyx1);
    mom_comp_bwd(g_dvx1, v1d, pfnex1, pfnwx1, pfxx1, pfyx1, IM, JM, LM, l0, i0, j0,
                 buf_v1d, buf_pfnex1, buf_pfnwx1, buf_pfxx1, buf_pfyx1);
    mom_comp_bwd(g_duy1, u1d, pfney1, pfnwy1, pfxy1, pfyy1, IM, JM, LM, l0, i0, j0,
                 buf_u1d, buf_pfney1, buf_pfnwy1, buf_pfxy1, buf_pfyy1);
    mom_comp_bwd(g_dvy1, v1d, pfney1, pfnwy1, pfxy1, pfyy1, IM, JM, LM, l0, i0, j0,
                 buf_v1d, buf_pfney1, buf_pfnwy1, buf_pfxy1, buf_pfyy1);
}

// ===========================================================================
// 9. dyn_adv1_bndry_uv adjoint
// ===========================================================================
extern "C" __global__ void dyn_adv1_bndry_uv_adj(
    const int IM, const int JM, const int LM,
    const int lnsad,
    const float dt, const float rdyv,
    const float* __restrict__ rdxv,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const double* __restrict__ d_tcu,
    const double* __restrict__ d_tcv,
    double* __restrict__ buf_rdxv,   // [LM, JM, IM]
    double* __restrict__ buf_u,      // [9, LM, JM, IM]
    double* __restrict__ buf_v,      // [9, LM, JM, IM]
    const int JOFF, const int JMG)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const int jg = j0 + JOFF;
    if (NMMB_SLAB_EDGE(j0, JM, jg, JMG, 1)) return;

    const int I = i0 + 1;
    const int J = jg + 1;
    const int jw_lo = max(1, 2 + lnsad);
    const int jw_hi = min(JMG, JMG - 2 - lnsad);
    const int js_hi = min(JMG, 1 + lnsad);
    const int jn_lo = max(1, JMG - 1 - lnsad);
    const int jn_hi = JMG - 2;
    const int i_lo_b1 = 2;
    const int i_hi_b2 = IM - 2;
    const int iw_hi = min(IM, 1 + lnsad);
    const int ie_lo = max(1, IM - 1 - lnsad);

    int nseg = 0;
    if (J >= 2 && J <= js_hi && I >= i_lo_b1 && I <= i_hi_b2) ++nseg;
    if (J >= jn_lo && J <= jn_hi && I >= i_lo_b1 && I <= i_hi_b2) ++nseg;
    if (J >= jw_lo && J <= jw_hi && I >= i_lo_b1 && I <= iw_hi) ++nseg;
    if (J >= jw_lo && J <= jw_hi && I >= ie_lo && I <= i_hi_b2) ++nseg;
    if (nseg == 0) return;

    const size_t c = IDX3(i0, j0, l0, IM, JM);
    const double gu = d_tcu[c] * (double)nseg;
    const double gv = d_tcv[c] * (double)nseg;

    const double emvp = -((double)dt * (double)rdxv[j0]);
    const double envp = -((double)dt * (double)rdyv);

    const double uc = (double)u[c];
    const double vc = (double)v[c];

    const float pp_f = u[c] * (-(dt * rdxv[j0]));
    const float qq_f = v[c] * (-(dt * rdyv));

    int iap, jap;
    double sgn_p, sgn_q;
    double pp = uc * emvp;
    double qq = vc * envp;
    if (pp_f <= 0.0f) { iap = -1; pp = -pp; sgn_p = -1.0; } else { iap = 1; sgn_p = 1.0; }
    if (qq_f <= 0.0f) { jap = -1; qq = -qq; sgn_q = -1.0; } else { jap = 1; sgn_q = 1.0; }

    const double ux  = (double)u[IDX3(i0 + iap, j0,       l0, IM, JM)];
    const double uy  = (double)u[IDX3(i0,       j0 + jap, l0, IM, JM)];
    const double uxy = (double)u[IDX3(i0 + iap, j0 + jap, l0, IM, JM)];
    const double vx  = (double)v[IDX3(i0 + iap, j0,       l0, IM, JM)];
    const double vy  = (double)v[IDX3(i0,       j0 + jap, l0, IM, JM)];
    const double vxy = (double)v[IDX3(i0 + iap, j0 + jap, l0, IM, JM)];

    const double ucross = uc - ux - uy + uxy;
    const double vcross = vc - vx - vy + vxy;

    const double g_pp = gu * ((ux - uc) + ucross * qq) + gv * ((vx - vc) + vcross * qq);
    const double g_qq = gu * ((uy - uc) + ucross * pp) + gv * ((vy - vc) + vcross * pp);
    const double g_pp_raw = g_pp * sgn_p;
    const double g_qq_raw = g_qq * sgn_q;

    buf_rdxv[c] = g_pp_raw * uc * (-(double)dt);

    const size_t plane = (size_t)LM * JM * IM;
    buf_u[(size_t)SLOT3X3(0,   0)   * plane + c] = gu * (-pp - qq + pp * qq) + g_pp_raw * emvp;
    buf_u[(size_t)SLOT3X3(iap, 0)   * plane + c] = gu * (pp - pp * qq);
    buf_u[(size_t)SLOT3X3(0,   jap) * plane + c] = gu * (qq - pp * qq);
    buf_u[(size_t)SLOT3X3(iap, jap) * plane + c] = gu * (pp * qq);

    buf_v[(size_t)SLOT3X3(0,   0)   * plane + c] = gv * (-pp - qq + pp * qq) + g_qq_raw * envp;
    buf_v[(size_t)SLOT3X3(iap, 0)   * plane + c] = gv * (pp - pp * qq);
    buf_v[(size_t)SLOT3X3(0,   jap) * plane + c] = gv * (qq - pp * qq);
    buf_v[(size_t)SLOT3X3(iap, jap) * plane + c] = gv * (pp * qq);
}
