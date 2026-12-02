// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family advection.
// Derived from the forward kernels in namgpu/kernels/ (dyn_adv1_bndry_t.cu, dyn_adv1_bndry_uv.cu, dyn_adv1_coriolis.cu, dyn_adv1_horiz_t.cu, dyn_adv1_horiz_uv.cu, dyn_adv1_vert_t.cu, dyn_adv1_vert_uv.cu, dyn_adv2_bndry.cu, dyn_adv2_horiz.cu, dyn_adv2_q2_mid.cu, dyn_adv2_vert.cu, dyn_cdwdt_boundary_smooth.cu, dyn_cdwdt_diffusion.cu, dyn_cdwdt_extmode.cu, dyn_cdwdt_filter.cu, dyn_cdwdt_horiz_adv.cu, dyn_cdwdt_local_deriv.cu, dyn_cdwdt_vert_adv.cu, dyn_cdzdt_advect_z.cu, dyn_cdzdt_extmode.cu, dyn_cdzdt_nonhydro.cu, dyn_mono_fix.cu, dyn_mono_global_sum.cu, dyn_mono_q2_back.cu, dyn_vsound.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB dynamics), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// Reverse-Mode Adjoints for CDZDT + CDWDT + VSOUND (11 kernels)
// 21. dyn_cdzdt_nonhydro
// 22. dyn_cdzdt_advect_z
// 23. cdzdt_extmode_col
// 24. cdwdt_setup
// 25. dyn_cdwdt_local_deriv
// 26. cdwdt_diffusion
// 27. cdwdt_vert_adv_col
// 28. cdwdt_horiz_adv
// 29. dwdt_extmode_col
// 30. cdwdt_clamp_bdy
// 31. vsound_col
#include "nmmb_common.cuh"
#include "ad_rev_tape.cuh"
#include "a2_common.cuh"

#define A2_LMAX     128
#define CDWDT_EPSN  (-9.80f)
#define CDWDT_EPSP  ( 9.80f)
#define VS_LMAX     64
#define VS_WGHT     0.35f

// ===========================================================================
// 21. dyn_cdzdt_nonhydro adjoint (exact FP64 reverse sweep per column)
// ===========================================================================
extern "C" __global__ void dyn_cdzdt_nonhydro_adj(
    const int IM, const int JM, const int LM,
    const int hydro, const float dt,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ fis,
    const float* __restrict__ pd,
    const float* __restrict__ pdo,
    const float* __restrict__ psgdt,
    const float* __restrict__ cw,
    const float* __restrict__ q,
    const float* __restrict__ rtop,
    const float* __restrict__ t,
    const float* __restrict__ pint,
    double* __restrict__ buf_dsg2,
    double* __restrict__ buf_pdsg1,
    double* __restrict__ d_fis,
    double* __restrict__ d_pd,
    double* __restrict__ d_pdo,
    double* __restrict__ d_psgdt,
    double* __restrict__ d_cw,
    double* __restrict__ d_q,
    double* __restrict__ d_rtop,
    double* __restrict__ d_t,
    double* __restrict__ d_pint,
    double* __restrict__ d_dwdt,
    double* __restrict__ d_pdwdt,
    double* __restrict__ d_w,
    double* __restrict__ d_z)
{
    COLUMN_IJ(IM, JM)

    const double rg   = 1.0 / (double)NMMB_G;
    const double rdt  = 1.0 / (double)dt;
    const double trog = 2.0 * (double)NMMB_R_D / (double)NMMB_G;

    const size_t c2 = IDX2(i0, j0, IM);
    const double pdv  = (double)pd[c2];
    const double pdov = (double)pdo[c2];

    // Forward replay of z_val and dz for Part B and Part A derivatives
    double z_val[A2_LMAX], dz_arr[A2_LMAX], tta_arr[A2_LMAX];
    double g_w[A2_LMAX], g_z[A2_LMAX];
    double d_dwdt_old[A2_LMAX], d_w_old[A2_LMAX];

    double zlo = (double)fis[c2] * rg;
    for (int l0 = LM - 1; l0 >= 0; --l0) {
        const size_t ix = IDX3(i0, j0, l0, IM, JM);
        const double dp = (double)dsg2[l0] * pdv + (double)pdsg1[l0];
        const double psum = (double)pint[IDX3(i0, j0, l0, IM, JM)]
                          + (double)pint[IDX3(i0, j0, l0 + 1, IM, JM)];
        const double dz = ((double)q[ix] * (double)0.608f + (1.0 - (double)cw[ix]))
                        * (double)t[ix] * trog * dp / psum;
        dz_arr[l0] = dz;
        z_val[l0]  = dz * 0.5 + zlo;
        zlo += dz;
    }

    // Read output cotangents & zero pure outputs
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t ix = IDX3(i0, j0, l0, IM, JM);
        d_dwdt_old[l0] = d_pdwdt[ix];
        d_pdwdt[ix]    = 0.0;
        d_w_old[l0]    = d_dwdt[ix];
        g_w[l0]        = d_w[ix];
        g_z[l0]        = d_z[ix];
        d_z[ix]        = 0.0;
        buf_dsg2[ix]   = 0.0;
        buf_pdsg1[ix]  = 0.0;
    }

    double g_pd = 0.0, g_pdo = 0.0;

    // Reverse Part B
    if (hydro == 0 && i0 >= 1 && i0 <= IM - 2 && j0 >= 1 && j0 <= JM - 2) {
        for (int l0 = 0; l0 <= LM - 2; ++l0) {
            const size_t ix = IDX3(i0, j0, l0, IM, JM);
            tta_arr[l0] = (z_val[l0 + 1] - z_val[l0]) * (double)psgdt[ix] * 0.5;
        }
        // l0 = LM-1
        double g_ttb = 0.0;
        {
            const int lt = LM - 1;
            const size_t ixl = IDX3(i0, j0, lt, IM, JM);
            const double den = (double)dsg2[lt] * pdov + (double)pdsg1[lt];
            const double inv_d = 1.0 / den;
            g_ttb = g_w[lt] * inv_d;
            const double g_den = -g_w[lt] * tta_arr[lt - 1] * inv_d * inv_d;
            buf_dsg2[ixl]  += g_den * pdov;
            buf_pdsg1[ixl] += g_den;
            g_pdo          += g_den * (double)dsg2[lt];
        }
        for (int l0 = LM - 2; l0 >= 0; --l0) {
            const size_t ix = IDX3(i0, j0, l0, IM, JM);
            const double den = (double)dsg2[l0] * pdov + (double)pdsg1[l0];
            const double inv_d = 1.0 / den;
            const double ttb_prev = (l0 > 0) ? tta_arr[l0 - 1] : 0.0;
            const double g_tta = g_ttb + g_w[l0] * inv_d;
            const double g_ttb_prev = g_w[l0] * inv_d;
            const double g_den = -g_w[l0] * (tta_arr[l0] + ttb_prev) * inv_d * inv_d;
            buf_dsg2[ix]  += g_den * pdov;
            buf_pdsg1[ix] += g_den;
            g_pdo         += g_den * (double)dsg2[l0];

            const double psg = (double)psgdt[ix];
            g_z[l0 + 1] += g_tta * psg * 0.5;
            g_z[l0]     -= g_tta * psg * 0.5;
            d_psgdt[ix] += g_tta * (z_val[l0 + 1] - z_val[l0]) * 0.5;

            g_ttb = g_ttb_prev;
        }
    }

    // Reverse Part A (forward was LM-1..0 -> reverse is 0..LM-1)
    double g_zlo = 0.0, g_wlo = 0.0;
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t ix = IDX3(i0, j0, l0, IM, JM);
        double g_dz = 0.5 * g_z[l0] + g_zlo;
        g_zlo = g_z[l0] + g_zlo;
        const double g_dw = 0.5 * g_w[l0] + g_wlo;
        g_wlo = g_w[l0] + g_wlo;

        // dw = (dz - rtop * dpo * rg) * rdt
        const double dpo = (double)dsg2[l0] * pdov + (double)pdsg1[l0];
        g_dz += g_dw * rdt;
        d_rtop[ix] += -g_dw * rdt * dpo * rg;
        const double g_dpo = -g_dw * rdt * (double)rtop[ix] * rg;
        buf_dsg2[ix]  += g_dpo * pdov;
        buf_pdsg1[ix] += g_dpo;
        g_pdo         += g_dpo * (double)dsg2[l0];

        // dz = mq * t * trog * dp / psum
        const double mq = (double)q[ix] * (double)0.608f + (1.0 - (double)cw[ix]);
        const double tv = (double)t[ix];
        const double dp = (double)dsg2[l0] * pdv + (double)pdsg1[l0];
        const double psum = (double)pint[IDX3(i0, j0, l0, IM, JM)]
                          + (double)pint[IDX3(i0, j0, l0 + 1, IM, JM)];
        const double inv_p = 1.0 / psum;
        const double dz = dz_arr[l0];

        const double g_mq = g_dz * tv * trog * dp * inv_p;
        d_q[ix]  += g_mq * (double)0.608f;
        d_cw[ix] += -g_mq;
        d_t[ix]  += g_dz * mq * trog * dp * inv_p;

        const double g_dp = g_dz * mq * tv * trog * inv_p;
        buf_dsg2[ix]  += g_dp * pdv;
        buf_pdsg1[ix] += g_dp;
        g_pd          += g_dp * (double)dsg2[l0];

        const double g_psum = -g_dz * dz * inv_p;
        d_pint[IDX3(i0, j0, l0,     IM, JM)] += g_psum;
        d_pint[IDX3(i0, j0, l0 + 1, IM, JM)] += g_psum;
    }

    d_fis[c2] += g_zlo * rg;
    d_pd[c2]  += g_pd;
    d_pdo[c2] += g_pdo;

    // Write replaced inout adjoints
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t ix = IDX3(i0, j0, l0, IM, JM);
        d_dwdt[ix] = d_dwdt_old[l0];
        d_w[ix]    = d_w_old[l0];
    }
}

// ===========================================================================
// 22. dyn_cdzdt_advect_z adjoint
// ===========================================================================
extern "C" __global__ void dyn_cdzdt_advect_z_adj(
    const float* __restrict__ z,
    const float* __restrict__ pfx,
    const float* __restrict__ pfy,
    const float* __restrict__ pfne,
    const float* __restrict__ pfnw,
    const float* __restrict__ fah,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ pdo,
    double* __restrict__ d_w,
    double* __restrict__ buf_z,      // [9, LM, JM, IM]
    double* __restrict__ buf_pfx,    // [2, LM, JM, IM]
    double* __restrict__ buf_pfy,    // [2, LM, JM, IM]
    double* __restrict__ buf_pfne,   // [2, LM, JM, IM]
    double* __restrict__ buf_pfnw,   // [2, LM, JM, IM]
    double* __restrict__ buf_fah,    // [LM, JM, IM]
    double* __restrict__ buf_dsg2,   // [LM, JM, IM]
    double* __restrict__ buf_pdsg1,  // [LM, JM, IM]
    double* __restrict__ buf_pdo,    // [LM, JM, IM]
    const float dt, const int im, const int jm, const int lm,
    const int global, const int s_bdy, const int n_bdy, const int w_bdy, const int e_bdy)
{
    POINT_IJL
    if (i0 >= im || j0 >= jm || l0 >= lm) return;
    const size_t c = IDX3(i0, j0, l0, im, jm);

    if (!global) {
        const bool on_bdy = (s_bdy && j0 <= 1) || (n_bdy && j0 >= jm - 2)
                         || (w_bdy && i0 <= 1) || (e_bdy && i0 >= im - 2);
        if (on_bdy) {
            d_w[c] = 0.0;
            return;
        }
    }

    if (i0 < 1 || i0 > im - 2 || j0 < 1 || j0 > jm - 2) return;

    const double g_out = d_w[c];
    const size_t lo = (size_t)l0 * jm * im;
    const float* zl    = z    + lo;
    const float* pfxl  = pfx  + lo;
    const float* pfyl  = pfy  + lo;
    const float* pfnel = pfne + lo;
    const float* pfnwl = pfnw + lo;

    const int i1 = i0 + 1, j1 = j0 + 1, im1 = i0 - 1, jm1 = j0 - 1;
    const double z_mm = zl[IDX2(im1, jm1, im)];
    const double z_0m = zl[IDX2(i0,  jm1, im)];
    const double z_pm = zl[IDX2(i1,  jm1, im)];
    const double z_m0 = zl[IDX2(im1, j0,  im)];
    const double z_00 = zl[IDX2(i0,  j0,  im)];
    const double z_p0 = zl[IDX2(i1,  j0,  im)];
    const double z_mp = zl[IDX2(im1, j1,  im)];
    const double z_0p = zl[IDX2(i0,  j1,  im)];
    const double z_pp = zl[IDX2(i1,  j1,  im)];

    const double px00 = pfxl[IDX2(i0, j0, im)];
    const double px10 = pfxl[IDX2(i1, j0, im)];
    const double py00 = pfyl[IDX2(i0, j0, im)];
    const double py01 = pfyl[IDX2(i0, j1, im)];
    const double pn11 = pfnel[IDX2(i1, j1, im)];
    const double pn00 = pfnel[IDX2(i0, j0, im)];
    const double pw01 = pfnwl[IDX2(i0, j1, im)];
    const double pw10 = pfnwl[IDX2(i1, j0, im)];

    const double sum_x = (z_00 - z_m0) * px00 + (z_p0 - z_00) * px10
                       + (z_00 - z_0m) * py00 + (z_0p - z_00) * py01;
    const double sum_n = (z_pp - z_00) * pn11 + (z_00 - z_mm) * pn00
                       + (z_mp - z_00) * pw01 + (z_00 - z_pm) * pw10;
    const double s_flux = sum_x + 0.25 * sum_n;
    const double fahp = -(double)fah[j0] / (double)dt;
    const double pdo_v = (double)pdo[IDX2(i0, j0, im)];
    const double den = (double)dsg2[l0] * pdo_v + (double)pdsg1[l0];
    const double inv_den = 1.0 / den;

    const double g_num = g_out * inv_den;
    const double g_den = -g_out * (s_flux * fahp) * inv_den * inv_den;

    buf_dsg2[c]  = g_den * pdo_v;
    buf_pdsg1[c] = g_den;
    buf_pdo[c]   = g_den * (double)dsg2[l0];
    buf_fah[c]   = g_num * s_flux * (-1.0 / (double)dt);

    const double g_sx = g_num * fahp;
    const double g_sn = 0.25 * g_sx;
    const size_t plane = (size_t)lm * jm * im;

    buf_pfx[c]          = g_sx * (z_00 - z_m0);
    buf_pfx[plane + c]  = g_sx * (z_p0 - z_00);
    buf_pfy[c]          = g_sx * (z_00 - z_0m);
    buf_pfy[plane + c]  = g_sx * (z_0p - z_00);
    buf_pfne[c]         = g_sn * (z_00 - z_mm);
    buf_pfne[plane + c] = g_sn * (z_pp - z_00);
    buf_pfnw[c]         = g_sn * (z_mp - z_00);
    buf_pfnw[plane + c] = g_sn * (z_00 - z_pm);

    buf_z[(size_t)SLOT3X3(-1, -1) * plane + c] = -g_sn * pn00;
    buf_z[(size_t)SLOT3X3( 0, -1) * plane + c] = -g_sx * py00;
    buf_z[(size_t)SLOT3X3( 1, -1) * plane + c] = -g_sn * pw10;
    buf_z[(size_t)SLOT3X3(-1,  0) * plane + c] = -g_sx * px00;
    buf_z[(size_t)SLOT3X3( 0,  0) * plane + c] =
        g_sx * (px00 - px10 + py00 - py01) + g_sn * (-pn11 + pn00 - pw01 + pw10);
    buf_z[(size_t)SLOT3X3( 1,  0) * plane + c] =  g_sx * px10;
    buf_z[(size_t)SLOT3X3(-1,  1) * plane + c] =  g_sn * pw01;
    buf_z[(size_t)SLOT3X3( 0,  1) * plane + c] =  g_sx * py01;
    buf_z[(size_t)SLOT3X3( 1,  1) * plane + c] =  g_sn * pn11;
}

// ===========================================================================
// 23. cdzdt_extmode_col adjoint
// ===========================================================================
extern "C" __global__ void cdzdt_extmode_col_adj(
    const int IM, const int JM, const int LM,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ pdo,
    const float* __restrict__ w,
    double* __restrict__ buf_dsg2,
    double* __restrict__ buf_pdsg1,
    double* __restrict__ d_pdo,
    double* __restrict__ d_w,
    double* __restrict__ d_baro)
{
    COLUMN_IJ(IM, JM)
    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2) return;

    const size_t c2 = IDX2(i0, j0, IM);
    const double p = (double)pdo[c2];

    double S = 0.0;
    double sum_dw = 0.0;
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c3 = IDX3(i0, j0, l0, IM, JM);
        S += ((double)dsg2[l0] * p + (double)pdsg1[l0]) * (double)w[c3];
        sum_dw += d_w[c3];
    }

    const double g_baro = d_baro[c2]; d_baro[c2] = 0.0;
    const double g_b = g_baro - sum_dw;
    const double g_S = g_b / p;
    double g_p = -g_b * S / (p * p);

    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c3 = IDX3(i0, j0, l0, IM, JM);
        const double wv = (double)w[c3];
        const double dp = (double)dsg2[l0] * p + (double)pdsg1[l0];
        d_w[c3] += g_S * dp;
        buf_dsg2[c3]  = g_S * wv * p;
        buf_pdsg1[c3] = g_S * wv;
        g_p += g_S * wv * (double)dsg2[l0];
    }
    d_pdo[c2] += g_p;
}

// ===========================================================================
// 24. cdwdt_setup adjoint
// ===========================================================================
extern "C" __global__ void cdwdt_setup_adj(
    const int IM, const int JM, const int LM,
    const float* __restrict__ dsg2,
    const float* __restrict__ pd,
    double* __restrict__ buf_dsg2,
    double* __restrict__ buf_pdsg1,
    double* __restrict__ d_pd,
    double* __restrict__ d_dwdt,
    double* __restrict__ d_pdwdt,
    double* __restrict__ d_pint)
{
    COLUMN_IJ(IM, JM)
    const size_t c2 = IDX2(i0, j0, IM);
    const double pdv = (double)pd[c2];

    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c3 = IDX3(i0, j0, l0, IM, JM);
        d_dwdt[c3]  = 0.0;
        d_pdwdt[c3] = 0.0;
    }

    double g_p = 0.0;
    double g_pd = 0.0;
    for (int l0 = LM - 1; l0 >= 0; --l0) {
        const size_t cp = IDX3(i0, j0, l0 + 1, IM, JM);
        const size_t c3 = IDX3(i0, j0, l0, IM, JM);
        g_p += d_pint[cp];
        d_pint[cp] = 0.0;
        buf_dsg2[c3]  = g_p * pdv;
        buf_pdsg1[c3] = g_p;
        g_pd += g_p * (double)dsg2[l0];
    }
    d_pint[IDX3(i0, j0, 0, IM, JM)] += g_p;
    d_pd[c2] += g_pd;
}

// ===========================================================================
// 25. dyn_cdwdt_local_deriv adjoint
// ===========================================================================
extern "C" __global__ void dyn_cdwdt_local_deriv_adj(
    const int lm, const int im, const int jm,
    const float rdt,
    double* __restrict__ d_w,
    double* __restrict__ d_dwdt)
{
    POINT_IJL
    if (i0 >= im || j0 >= jm || l0 >= lm) return;
    const size_t ix = IDX3(i0, j0, l0, im, jm);
    const double g = d_dwdt[ix];
    d_dwdt[ix] = 0.0;
    d_w[ix]    +=  g * (double)rdt;
    d_dwdt[ix] += -g * (double)rdt;
}

// ===========================================================================
// 26. cdwdt_diffusion adjoint
// ===========================================================================
extern "C" __global__ void cdwdt_diffusion_adj(
    const int IM, const int JM, const int LM,
    const float dt,
    const float* __restrict__ w,
    const float* __restrict__ def,
    const float* __restrict__ hdacx,
    const float* __restrict__ hdacy,
    const double* __restrict__ d_dwdt,
    double* __restrict__ buf_w,      // [9, LM, JM, IM]
    double* __restrict__ buf_def,    // [9, LM, JM, IM]
    double* __restrict__ buf_hdacx,  // [LM, JM, IM]
    double* __restrict__ buf_hdacy)  // [LM, JM, IM]
{
    POINT_IJL
    if (!(dt > 0.0f)) return;
    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2 || l0 >= LM) return;

    const double rdt = 1.0 / (double)dt;
    const size_t c  = IDX3(i0,     j0,     l0, IM, JM);
    const size_t ce = IDX3(i0 + 1, j0,     l0, IM, JM);
    const size_t cw = IDX3(i0 - 1, j0,     l0, IM, JM);
    const size_t cn = IDX3(i0,     j0 + 1, l0, IM, JM);
    const size_t cs = IDX3(i0,     j0 - 1, l0, IM, JM);
    const size_t h  = IDX2(i0, j0, IM);

    const double wc = w[c], we = w[ce], ww = w[cw], wn = w[cn], ws = w[cs];
    const double dc = def[c], de = def[ce], dw = def[cw], dn = def[cn], ds = def[cs];
    const double hx = hdacx[h], hy = hdacy[h];

    const double wx_e = (we - wc) * (de + dc);
    const double wx_w = (wc - ww) * (dw + dc);
    const double wy_n = (wn - wc) * (dn + dc);
    const double wy_s = (wc - ws) * (ds + dc);

    const double g = -d_dwdt[c] * rdt;
    buf_hdacx[c] = g * (wx_e - wx_w);
    buf_hdacy[c] = g * (wy_n - wy_s);

    const double g_wxe =  g * hx;
    const double g_wxw = -g * hx;
    const double g_wyn =  g * hy;
    const double g_wys = -g * hy;

    const size_t plane = (size_t)LM * JM * IM;
    buf_w[(size_t)SLOT3X3( 1,  0) * plane + c] =  g_wxe * (de + dc);
    buf_w[(size_t)SLOT3X3(-1,  0) * plane + c] = -g_wxw * (dw + dc);
    buf_w[(size_t)SLOT3X3( 0,  1) * plane + c] =  g_wyn * (dn + dc);
    buf_w[(size_t)SLOT3X3( 0, -1) * plane + c] = -g_wys * (ds + dc);
    buf_w[(size_t)SLOT3X3( 0,  0) * plane + c] =
        -g_wxe * (de + dc) + g_wxw * (dw + dc) - g_wyn * (dn + dc) + g_wys * (ds + dc);

    buf_def[(size_t)SLOT3X3( 1,  0) * plane + c] = g_wxe * (we - wc);
    buf_def[(size_t)SLOT3X3(-1,  0) * plane + c] = g_wxw * (wc - ww);
    buf_def[(size_t)SLOT3X3( 0,  1) * plane + c] = g_wyn * (wn - wc);
    buf_def[(size_t)SLOT3X3( 0, -1) * plane + c] = g_wys * (wc - ws);
    buf_def[(size_t)SLOT3X3( 0,  0) * plane + c] =
        g_wxe * (we - wc) + g_wxw * (wc - ww) + g_wyn * (wn - wc) + g_wys * (wc - ws);
}

// ===========================================================================
// 27. cdwdt_vert_adv_col adjoint
// ===========================================================================
extern "C" __global__ void cdwdt_vert_adv_col_adj(
    const int IM, const int JM, const int LM,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ pdo,
    const float* __restrict__ w,
    const float* __restrict__ psgdt,
    const double* __restrict__ d_dwdt,
    double* __restrict__ buf_dsg2,
    double* __restrict__ buf_pdsg1,
    double* __restrict__ d_pdo,
    double* __restrict__ d_w,
    double* __restrict__ d_psgdt)
{
    COLUMN_IJ(IM, JM)
    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2) return;

    const size_t c2 = IDX2(i0, j0, IM);
    const double p = (double)pdo[c2];

    double tta[A2_LMAX], den[A2_LMAX];
    for (int l0 = 0; l0 < LM; ++l0) {
        den[l0] = (double)dsg2[l0] * p + (double)pdsg1[l0];
        if (l0 < LM - 1) {
            const size_t c3 = IDX3(i0, j0, l0, IM, JM);
            tta[l0] = ((double)w[IDX3(i0, j0, l0 + 1, IM, JM)] - (double)w[c3]) * (double)psgdt[c3] * 0.5;
        }
    }

    double g_p = 0.0;
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c3 = IDX3(i0, j0, l0, IM, JM);
        const double num = ((l0 < LM - 1) ? tta[l0] : 0.0) + ((l0 > 0) ? tta[l0 - 1] : 0.0);
        const double inv_d = 1.0 / den[l0];
        const double g_den = -d_dwdt[c3] * num * inv_d * inv_d;
        buf_dsg2[c3]  = g_den * p;
        buf_pdsg1[c3] = g_den;
        g_p          += g_den * (double)dsg2[l0];
    }
    d_pdo[c2] += g_p;

    for (int l0 = 0; l0 < LM - 1; ++l0) {
        const size_t c3  = IDX3(i0, j0, l0,     IM, JM);
        const size_t c3p = IDX3(i0, j0, l0 + 1, IM, JM);
        const double g_tta = d_dwdt[c3] / den[l0] + d_dwdt[c3p] / den[l0 + 1];
        const double psg = (double)psgdt[c3];
        d_w[c3p]    +=  g_tta * psg * 0.5;
        d_w[c3]     += -g_tta * psg * 0.5;
        d_psgdt[c3] +=  g_tta * ((double)w[c3p] - (double)w[c3]) * 0.5;
    }
}

// ===========================================================================
// 28. cdwdt_horiz_adv adjoint
// ===========================================================================
extern "C" __global__ void cdwdt_horiz_adv_adj(
    const int IM, const int JM, const int LM,
    const float dt, const float epsvw,
    const float* __restrict__ fah,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ pdo,
    const float* __restrict__ w,
    const float* __restrict__ pfx,
    const float* __restrict__ pfy,
    const float* __restrict__ pfne,
    const float* __restrict__ pfnw,
    const double* __restrict__ d_dwdt,
    double* __restrict__ buf_fah,
    double* __restrict__ buf_dsg2,
    double* __restrict__ buf_pdsg1,
    double* __restrict__ buf_pdo,
    double* __restrict__ buf_w,      // [9, LM, JM, IM]
    double* __restrict__ buf_pfx,    // [2, LM, JM, IM]
    double* __restrict__ buf_pfy,    // [2, LM, JM, IM]
    double* __restrict__ buf_pfne,   // [2, LM, JM, IM]
    double* __restrict__ buf_pfnw)   // [2, LM, JM, IM]
{
    POINT_IJL
    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2 || l0 >= LM) return;

    const size_t c  = IDX3(i0, j0, l0, IM, JM);
    const size_t lo = (size_t)l0 * JM * IM;
    const float* wl    = w    + lo;
    const float* pfxl  = pfx  + lo;
    const float* pfyl  = pfy  + lo;
    const float* pfnel = pfne + lo;
    const float* pfnwl = pfnw + lo;

    const int i1 = i0 + 1, j1 = j0 + 1, im1 = i0 - 1, jm1 = j0 - 1;
    const double w_mm = wl[IDX2(im1, jm1, IM)];
    const double w_0m = wl[IDX2(i0,  jm1, IM)];
    const double w_pm = wl[IDX2(i1,  jm1, IM)];
    const double w_m0 = wl[IDX2(im1, j0,  IM)];
    const double w_00 = wl[IDX2(i0,  j0,  IM)];
    const double w_p0 = wl[IDX2(i1,  j0,  IM)];
    const double w_mp = wl[IDX2(im1, j1,  IM)];
    const double w_0p = wl[IDX2(i0,  j1,  IM)];
    const double w_pp = wl[IDX2(i1,  j1,  IM)];

    const double px00 = pfxl[IDX2(i0, j0, IM)];
    const double px10 = pfxl[IDX2(i1, j0, IM)];
    const double py00 = pfyl[IDX2(i0, j0, IM)];
    const double py01 = pfyl[IDX2(i0, j1, IM)];
    const double pn11 = pfnel[IDX2(i1, j1, IM)];
    const double pn00 = pfnel[IDX2(i0, j0, IM)];
    const double pw01 = pfnwl[IDX2(i0, j1, IM)];
    const double pw10 = pfnwl[IDX2(i1, j0, IM)];

    const double sum_x = (w_00 - w_m0) * px00 + (w_p0 - w_00) * px10
                       + (w_00 - w_0m) * py00 + (w_0p - w_00) * py01;
    const double sum_d = (w_pp - w_00) * pn11 + (w_00 - w_mm) * pn00
                       + (w_mp - w_00) * pw01 + (w_00 - w_pm) * pw10;
    const double s_flux = sum_x + 0.25 * sum_d;
    const double fahp = -(double)fah[j0] / (double)dt;
    const double pdo_v = (double)pdo[IDX2(i0, j0, IM)];
    const double den = (double)dsg2[l0] * pdo_v + (double)pdsg1[l0];
    const double advec = (s_flux * fahp) / den;

    if (advec > (double)epsvw || advec < -(double)epsvw) return;

    const double g_out = d_dwdt[c];
    const double inv_den = 1.0 / den;
    const double g_num = g_out * inv_den;
    const double g_den = -g_out * advec * inv_den;

    buf_dsg2[c]  = g_den * pdo_v;
    buf_pdsg1[c] = g_den;
    buf_pdo[c]   = g_den * (double)dsg2[l0];
    buf_fah[c]   = g_num * s_flux * (-1.0 / (double)dt);

    const double g_sx = g_num * fahp;
    const double g_sd = 0.25 * g_sx;
    const size_t plane = (size_t)LM * JM * IM;

    buf_pfx[c]          = g_sx * (w_00 - w_m0);
    buf_pfx[plane + c]  = g_sx * (w_p0 - w_00);
    buf_pfy[c]          = g_sx * (w_00 - w_0m);
    buf_pfy[plane + c]  = g_sx * (w_0p - w_00);
    buf_pfne[c]         = g_sd * (w_00 - w_mm);
    buf_pfne[plane + c] = g_sd * (w_pp - w_00);
    buf_pfnw[c]         = g_sd * (w_mp - w_00);
    buf_pfnw[plane + c] = g_sd * (w_00 - w_pm);

    buf_w[(size_t)SLOT3X3(-1, -1) * plane + c] = -g_sd * pn00;
    buf_w[(size_t)SLOT3X3( 0, -1) * plane + c] = -g_sx * py00;
    buf_w[(size_t)SLOT3X3( 1, -1) * plane + c] = -g_sd * pw10;
    buf_w[(size_t)SLOT3X3(-1,  0) * plane + c] = -g_sx * px00;
    buf_w[(size_t)SLOT3X3( 0,  0) * plane + c] =
        g_sx * (px00 - px10 + py00 - py01) + g_sd * (-pn11 + pn00 - pw01 + pw10);
    buf_w[(size_t)SLOT3X3( 1,  0) * plane + c] =  g_sx * px10;
    buf_w[(size_t)SLOT3X3(-1,  1) * plane + c] =  g_sd * pw01;
    buf_w[(size_t)SLOT3X3( 0,  1) * plane + c] =  g_sx * py01;
    buf_w[(size_t)SLOT3X3( 1,  1) * plane + c] =  g_sd * pn11;
}

// ===========================================================================
// 29. dwdt_extmode_col adjoint
// ===========================================================================
extern "C" __global__ void dwdt_extmode_col_adj(
    const int IM, const int JM, const int LM,
    const float fwhy, const float slpd,
    const float* __restrict__ psgml1,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ pdo,
    const float* __restrict__ dwdt,
    double* __restrict__ buf_psgml1,
    double* __restrict__ buf_dsg2,
    double* __restrict__ buf_pdsg1,
    double* __restrict__ d_pdo,
    double* __restrict__ d_dwdt)
{
    COLUMN_IJ(IM, JM)
    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2) return;

    const size_t c2 = IDX2(i0, j0, IM);
    const double p = (double)pdo[c2];
    const double half_pi = (double)3.1415927f * 0.5;

    const float sltp_f = (psgml1[0] + psgml1[1]) * 0.5f;
    const double sltp = ((double)psgml1[0] + (double)psgml1[1]) * 0.5;
    int lsltp = 0;
    for (int l0 = 0; l0 < LM - 1; ++l0) {
        const float arg_f = ((psgml1[l0] + psgml1[l0 + 1]) * 0.5f - sltp_f) / slpd;
        if (arg_f > 1.0f) break;
        lsltp = l0 + 1;
    }

    double why[A2_LMAX], dw_att[A2_LMAX];
    double S = 0.0, sum_ddw = 0.0;
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c3 = IDX3(i0, j0, l0, IM, JM);
        if (l0 < lsltp) {
            const double arg = (((double)psgml1[l0] + (double)psgml1[l0 + 1]) * 0.5 - sltp) / (double)slpd;
            const double cs = cos(arg * half_pi);
            why[l0] = 1.0 - (double)fwhy * cs * cs;
        } else {
            why[l0] = 1.0;
        }
        dw_att[l0] = (double)dwdt[c3] * why[l0];
        S += ((double)dsg2[l0] * p + (double)pdsg1[l0]) * dw_att[l0];
        sum_ddw += d_dwdt[c3];
        buf_psgml1[c3] = 0.0;
    }

    const double g_ttb = -sum_ddw;
    const double g_S = g_ttb / p;
    double g_p = -g_ttb * S / (p * p);

    double g_sltp = 0.0;
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t c3 = IDX3(i0, j0, l0, IM, JM);
        const double dp = (double)dsg2[l0] * p + (double)pdsg1[l0];
        const double g_dw_att = d_dwdt[c3] + g_S * dp;

        buf_dsg2[c3]  = g_S * dw_att[l0] * p;
        buf_pdsg1[c3] = g_S * dw_att[l0];
        g_p += g_S * dw_att[l0] * (double)dsg2[l0];

        d_dwdt[c3] = g_dw_att * why[l0];
        if (l0 < lsltp) {
            const double g_why = g_dw_att * (double)dwdt[c3];
            const double arg = (((double)psgml1[l0] + (double)psgml1[l0 + 1]) * 0.5 - sltp) / (double)slpd;
            const double theta = arg * half_pi;
            // why = 1 - fwhy * cos^2(theta) -> d(why)/d(arg) = fwhy * 2 * cos(theta) * sin(theta) * half_pi
            const double g_arg = g_why * (double)fwhy * 2.0 * cos(theta) * sin(theta) * half_pi;
            const double g_mid = g_arg / (double)slpd;
            buf_psgml1[IDX3(i0, j0, l0,     IM, JM)] += 0.5 * g_mid;
            buf_psgml1[IDX3(i0, j0, l0 + 1, IM, JM)] += 0.5 * g_mid;
            g_sltp -= g_mid;
        }
    }
    buf_psgml1[IDX3(i0, j0, 0, IM, JM)] += 0.5 * g_sltp;
    buf_psgml1[IDX3(i0, j0, 1, IM, JM)] += 0.5 * g_sltp;
    d_pdo[c2] += g_p;
}

// ===========================================================================
// 30. cdwdt_clamp_bdy adjoint
// ===========================================================================
extern "C" __global__ void cdwdt_clamp_bdy_adj(
    const int IM, const int JM, const int LM,
    const float rg, const float wp,
    const int s_bdy, const int n_bdy, const int w_bdy, const int e_bdy,
    const float* __restrict__ dwdt_orig,
    double* __restrict__ d_dwdt,
    double* __restrict__ d_pdwdt)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const size_t c = IDX3(i0, j0, l0, IM, JM);

    const double g = d_dwdt[c];
    d_dwdt[c] = 0.0;

    const int on_bdy = (s_bdy && j0 < 2) || (n_bdy && j0 >= JM - 2)
                    || (w_bdy && i0 < 2) || (e_bdy && i0 >= IM - 2);
    if (on_bdy) return;

    d_pdwdt[c] += g * (double)wp;
    const float x = dwdt_orig[c];
    double w_clamp = 0.0;
    if (x > CDWDT_EPSN && x < CDWDT_EPSP) w_clamp = 1.0;
    else if (x == CDWDT_EPSN || x == CDWDT_EPSP) w_clamp = 0.5;
    d_dwdt[c] += g * w_clamp * (double)rg * (1.0 - (double)wp);
}

// ===========================================================================
// 31. vsound_col adjoint (per-column RevVar tape)
// ===========================================================================
extern "C" __global__ void vsound_col_adj(
    const int IM, const int JM, const int LM,
    const float dt, const float pt,
    const int s_bdy, const int n_bdy,
    const int w_bdy, const int e_bdy,
    const int global_flag,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ pd,
    const float* __restrict__ cw,
    const float* __restrict__ q,
    const float* __restrict__ rtop,
    const float* __restrict__ baro,
    const float* __restrict__ dwdt,
    const float* __restrict__ t,
    const float* __restrict__ w,
    const float* __restrict__ pint,
    double* __restrict__ buf_dsg2,
    double* __restrict__ buf_pdsg1,
    double* __restrict__ d_pd,
    double* __restrict__ d_cw,
    double* __restrict__ d_q,
    double* __restrict__ d_rtop,
    double* __restrict__ d_baro,
    double* __restrict__ d_dwdt,
    double* __restrict__ d_t,
    double* __restrict__ d_w,
    double* __restrict__ d_w_tot,
    double* __restrict__ d_pint,
    AdTapeNode* tape_nodes,
    double* tape_adjs,
    const int cap_per_thread,
    int* overflow_flag,
    int tid_base, int tid_count)
{
    // This launch's range of threads (namgpu.ad._buffers.tape_chunks): the tape is held for these only.
    if (_ad_flat_tid() < tid_base || _ad_flat_tid() >= tid_base + tid_count) return;
    COLUMN_IJ(IM, JM)

    const bool interior = (i0 >= 1 && i0 <= IM - 2 && j0 >= 1 && j0 <= JM - 2);
    const bool on_bdy_strip = (!global_flag) && (
        ((s_bdy != 0) && (j0 <= 1)) ||
        ((n_bdy != 0) && (j0 >= JM - 2)) ||
        ((w_bdy != 0) && (i0 <= 1)) ||
        ((e_bdy != 0) && (i0 >= IM - 2)));

    if (!interior) {
        if (on_bdy_strip) {
            for (int l = 1; l <= LM; ++l) {
                d_dwdt[IDX3(i0, j0, l - 1, IM, JM)] = 0.0;
            }
        }
        return;
    }

    const int tid = _ad_flat_tid() - tid_base;
    AdThreadTape tape;
    tape.init(tape_nodes + (size_t)tid * cap_per_thread,
              tape_adjs  + (size_t)tid * cap_per_thread,
              cap_per_thread);
    ad_bind_tape(&tape);

    const double r = (double)NMMB_R_D;
    const double g = (double)NMMB_G;
    const double cp = (double)NMMB_CP;
    const double cappa = r / cp;
    const double gdt = g * (double)dt;
    const double gdt2 = gdt * gdt;
    const double ffc = -r * 0.25 / gdt2;
    const double rcph = 0.5 / cp;
    const double wght = (double)VS_WGHT;

    const size_t c2 = IDX2(i0, j0, IM);
    RevVar v_p    = RevVar::input(pd[c2]);
    RevVar v_baro = RevVar::input(baro[c2]);

    RevVar v_dsg2[VS_LMAX + 2], v_pdsg1[VS_LMAX + 2];
    RevVar v_cw[VS_LMAX + 2], v_q[VS_LMAX + 2], v_rtop[VS_LMAX + 2];
    RevVar v_dwdt_in[VS_LMAX + 2], v_t_in[VS_LMAX + 2], v_w_in[VS_LMAX + 2];
    RevVar v_pint_in[VS_LMAX + 2];

    for (int l = 1; l <= LM; ++l) {
        const size_t c3 = IDX3(i0, j0, l - 1, IM, JM);
        v_dsg2[l]    = RevVar::input(dsg2[l - 1]);
        v_pdsg1[l]   = RevVar::input(pdsg1[l - 1]);
        v_cw[l]      = RevVar::input(cw[c3]);
        v_q[l]       = RevVar::input(q[c3]);
        v_rtop[l]    = RevVar::input(rtop[c3]);
        v_dwdt_in[l] = RevVar::input(dwdt[c3]);
        v_t_in[l]    = RevVar::input(t[c3]);
        v_w_in[l]    = RevVar::input(w[c3]);
    }
    for (int l = 2; l <= LM + 1; ++l) {
        v_pint_in[l] = RevVar::input(pint[IDX3(i0, j0, l - 1, IM, JM)]);
    }

    RevVar pone[VS_LMAX + 2], pstr[VS_LMAX + 2], pnp1[VS_LMAX + 2], dfrh[VS_LMAX + 2];
    RevVar chi[VS_LMAX + 2], coff[VS_LMAX + 2], rdpp[VS_LMAX + 2];
    RevVar b1[VS_LMAX + 2], b2[VS_LMAX + 2], b3[VS_LMAX + 2], c0[VS_LMAX + 2];

    // [A]
    pone[1] = RevVar((double)pt);
    pstr[1] = RevVar((double)pt);
    pnp1[1] = RevVar((double)pt);

    // [B] l = 2 .. LM+1
    for (int l = 2; l <= LM + 1; ++l) {
        RevVar dppl  = v_dsg2[l - 1] * v_p + v_pdsg1[l - 1];
        rdpp[l - 1]  = 1.0 / dppl;
        RevVar dpstr = v_dwdt_in[l - 1] * dppl;
        pstr[l]      = pstr[l - 1] + dpstr;
        RevVar pp1   = pnp1[l - 1] + dpstr;
        pone[l]      = v_pint_in[l];
        RevVar dp    = (pp1 - pone[l]) * wght;
        pnp1[l]      = pone[l] + dp;
        RevVar tfc   = v_q[l - 1] * (double)0.608f - v_cw[l - 1] + 1.0;
        RevVar fcc   = (1.0 - cappa * tfc) * tfc * ffc;
        RevVar avg   = (pnp1[l - 1] + pnp1[l]) * 0.5;
        RevVar cofl  = v_t_in[l - 1] * dppl * fcc / (avg * avg);
        coff[l - 1]  = cofl;
        dfrh[l]      = (pstr[l - 1] + pstr[l] - pone[l - 1] - pone[l]) * cofl;
    }

    // [C] l = 2 .. LM
    for (int l = 2; l <= LM; ++l) {
        RevVar rdpdn = rdpp[l];
        RevVar rdpup = rdpp[l - 1];
        b1[l] = coff[l - 1] + rdpup;
        b2[l] = coff[l - 1] + coff[l] - rdpup - rdpdn;
        b3[l] = coff[l] + rdpdn;
        c0[l] = -dfrh[l] - dfrh[l + 1];
    }

    // [D]
    b2[LM] = b2[LM] + b3[LM];
    for (int l = 3; l <= LM; ++l) {
        RevVar tmp = -b1[l] / b2[l - 1];
        b2[l] = b3[l - 1] * tmp + b2[l];
        c0[l] = c0[l - 1] * tmp + c0[l];
    }

    // [E]
    chi[1]      = RevVar(0.0);
    chi[LM]     = c0[LM] / b2[LM];
    chi[LM + 1] = chi[LM];
    for (int l = LM - 1; l >= 2; --l) {
        chi[l] = (-b3[l] * chi[l + 1] + c0[l]) / b2[l];
    }

    // [F]
    for (int l = 1; l <= LM + 1; ++l) {
        pnp1[l] = chi[l] + pstr[l];
    }

    // [G]
    RevVar v_t_out[VS_LMAX + 2], v_w_out[VS_LMAX + 2], v_wtot_out[VS_LMAX + 2], v_dwdt_out[VS_LMAX + 2];
    RevVar dptu(0.0);
    for (int l = 1; l <= LM; ++l) {
        RevVar dptl   = pnp1[l + 1] - pone[l + 1];
        v_t_out[l]    = (dptu + dptl) * v_rtop[l] * rcph + v_t_in[l];
        RevVar delp   = (pnp1[l + 1] - pnp1[l]) * rdpp[l];
        v_w_out[l]    = (delp - v_dwdt_in[l]) * gdt + v_w_in[l];
        v_wtot_out[l] = v_w_out[l] + v_baro;
        v_dwdt_out[l] = delp;
        dptu = dptl;
    }

    tape.zero_adjs();
    // Seed [F] pint
    for (int l = 1; l <= LM + 1; ++l) {
        const size_t cp_idx = IDX3(i0, j0, l - 1, IM, JM);
        const double gp = d_pint[cp_idx];
        d_pint[cp_idx] = 0.0;
        tape.seed(pnp1[l].idx, gp);
    }
    // Seed [G] + [H]
    for (int l = 1; l <= LM; ++l) {
        const size_t c3 = IDX3(i0, j0, l - 1, IM, JM);
        const double gt  = d_t[c3];     d_t[c3]     = 0.0;
        const double gw  = d_w[c3];     d_w[c3]     = 0.0;
        const double gwt = d_w_tot[c3]; d_w_tot[c3] = 0.0;
        const double gdw = d_dwdt[c3];  d_dwdt[c3]  = 0.0;
        tape.seed(v_t_out[l].idx,    gt);
        tape.seed(v_w_out[l].idx,    gw);
        tape.seed(v_wtot_out[l].idx, gwt);
        if (!on_bdy_strip) {
            tape.seed(v_dwdt_out[l].idx, gdw);
        }
    }

    tape.backward();

    d_pd[c2]   += tape.grad(v_p.idx);
    d_baro[c2] += tape.grad(v_baro.idx);
    for (int l = 1; l <= LM; ++l) {
        const size_t c3 = IDX3(i0, j0, l - 1, IM, JM);
        buf_dsg2[c3]  = tape.grad(v_dsg2[l].idx);
        buf_pdsg1[c3] = tape.grad(v_pdsg1[l].idx);
        d_cw[c3]     += tape.grad(v_cw[l].idx);
        d_q[c3]      += tape.grad(v_q[l].idx);
        d_rtop[c3]   += tape.grad(v_rtop[l].idx);
        d_dwdt[c3]   += tape.grad(v_dwdt_in[l].idx);
        d_t[c3]      += tape.grad(v_t_in[l].idx);
        d_w[c3]      += tape.grad(v_w_in[l].idx);
    }
    for (int l = 2; l <= LM + 1; ++l) {
        d_pint[IDX3(i0, j0, l - 1, IM, JM)] += tape.grad(v_pint_in[l].idx);
    }

    if (tape.overflow) atomicOr(overflow_flag, 1);
}
