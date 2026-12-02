// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family microphysics.
// Derived from the forward kernels in namgpu/kernels/ (phys_fer_driver.cu, phys_fer_fer_hires.cu).
// Forward lineage: NOAA/NCEP NAM (Ferrier-Aligo microphysics and its NMMB driver), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// CUDA reverse-mode adjoints for phys_fer_driver.cu:
//   - phys_fer_driver_prep   (1D vertical-table pass + 2D column pass; no atomicAdd)
//   - phys_fer_driver_post   (3D B1 interior; handles both use_radar=0 and use_radar=1)
//   - phys_fer_driver_precip (2D B1 interior)
#include "nmmb_common.cuh"

#define PFD_R_G (1.0f / NMMB_G)

// ---------------------------------------------------------------------------
// 1a. phys_fer_driver_prep_adj_1d: deterministic accumulation into 1D vertical
//     arrays dsg2[LM], sgml2[LM], pdsg1[LM], psgml1[LM].
//     MUST be launched BEFORE phys_fer_driver_prep_adj_2d zeroes output adjoints.
// ---------------------------------------------------------------------------
extern "C" __global__ void phys_fer_driver_prep_adj_1d(
    const int IM, const int JM, const int LM,
    const float* __restrict__ pd,
    const float* __restrict__ t,
    const float* __restrict__ q,
    const float* __restrict__ dsg2,
    const float* __restrict__ sgml2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ psgml1,
    const double* __restrict__ adj_dz8w,
    const double* __restrict__ adj_rho_phy,
    const double* __restrict__ adj_p_phy,
    const double* __restrict__ adj_pi_phy,
    const double* __restrict__ adj_th_phy,
    double* __restrict__ adj_dsg2,
    double* __restrict__ adj_sgml2,
    double* __restrict__ adj_pdsg1,
    double* __restrict__ adj_psgml1)
{
    const int l0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (l0 >= LM) return;

    const double R_G    = (double)PFD_R_G;
    const double R_D    = (double)NMMB_R_D;
    const double P608   = (double)NMMB_P608;
    const double CAPPA  = (double)NMMB_CAPPA;
    const double dsg2_l  = (double)dsg2[l0];
    const double sgml2_l = (double)sgml2[l0];
    const double pdsg1_l = (double)pdsg1[l0];
    const double psgml1_l = (double)psgml1[l0];

    double s_dsg2 = 0.0, s_pdsg1 = 0.0, s_sgml2 = 0.0, s_psgml1 = 0.0;

    for (int j0 = 0; j0 < JM; ++j0) {
        for (int i0 = 0; i0 < IM; ++i0) {
            const size_t h = IDX2(i0, j0, IM);
            const size_t p = IDX3(i0, j0, l0, IM, JM);

            const double pdsl  = (double)pd[h];
            const double dpl   = dsg2_l * pdsl + pdsg1_l;
            const double phmid = sgml2_l * pdsl + psgml1_l;
            const double tl    = (double)t[p];
            const float  qf    = q[p];
            const double ql    = (qf > NMMB_EPSQ) ? (double)qf : (double)NMMB_EPSQ;
            const double qfac  = P608 * ql + 1.0;
            const double denom = R_D * tl * qfac;
            const double rr    = phmid / denom;
            const double pi    = pow(phmid * 1.0e-5, CAPPA);

            const double g_dz  = adj_dz8w    ? adj_dz8w[p]    : 0.0;
            const double g_rho = adj_rho_phy ? adj_rho_phy[p] : 0.0;
            const double g_p   = adj_p_phy   ? adj_p_phy[p]   : 0.0;
            const double g_pi  = adj_pi_phy  ? adj_pi_phy[p]  : 0.0;
            const double g_th  = adj_th_phy  ? adj_th_phy[p]  : 0.0;

            const double g_dpl    = g_dz * R_G / rr;
            const double g_rr     = g_rho - g_dz * (dpl * R_G / (rr * rr));
            const double g_pi_tot = g_pi - g_th * (tl / (pi * pi));
            const double g_phmid  = g_p + g_pi_tot * (CAPPA * pi / phmid) + g_rr / denom;

            s_dsg2   += g_dpl * pdsl;
            s_pdsg1  += g_dpl;
            s_sgml2  += g_phmid * pdsl;
            s_psgml1 += g_phmid;
        }
    }

    if (adj_dsg2)   adj_dsg2[l0]   += s_dsg2;
    if (adj_pdsg1)  adj_pdsg1[l0]  += s_pdsg1;
    if (adj_sgml2)  adj_sgml2[l0]  += s_sgml2;
    if (adj_psgml1) adj_psgml1[l0] += s_psgml1;
}

// ---------------------------------------------------------------------------
// 1b. phys_fer_driver_prep_adj_2d: one thread per (i0, j0) column.
//     Accumulates adj_pd[h] deterministically across l0=0..LM-1, updates
//     adj_t[p], adj_q[p], zeroes pure outputs adj_dz8w..adj_th_phy and
//     adj_rainnc/adj_rainncv, preserves adj_avrain[h].
// ---------------------------------------------------------------------------
extern "C" __global__ void phys_fer_driver_prep_adj_2d(
    const int IM, const int JM, const int LM,
    const float* __restrict__ pd,
    const float* __restrict__ t,
    const float* __restrict__ q,
    const float* __restrict__ dsg2,
    const float* __restrict__ sgml2,
    const float* __restrict__ pdsg1,
    const float* __restrict__ psgml1,
    double* __restrict__ adj_pd,
    double* __restrict__ adj_t,
    double* __restrict__ adj_q,
    double* __restrict__ adj_dz8w,
    double* __restrict__ adj_rho_phy,
    double* __restrict__ adj_p_phy,
    double* __restrict__ adj_pi_phy,
    double* __restrict__ adj_th_phy,
    double* __restrict__ adj_rainnc,
    double* __restrict__ adj_rainncv)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 >= IM || j0 >= JM) return;

    const size_t h = IDX2(i0, j0, IM);
    const double R_G   = (double)PFD_R_G;
    const double R_D   = (double)NMMB_R_D;
    const double P608  = (double)NMMB_P608;
    const double CAPPA = (double)NMMB_CAPPA;
    const double pdsl  = (double)pd[h];

    double s_pd = 0.0;

    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t p = IDX3(i0, j0, l0, IM, JM);
        const double dsg2_l  = (double)dsg2[l0];
        const double sgml2_l = (double)sgml2[l0];
        const double dpl     = dsg2_l * pdsl + (double)pdsg1[l0];
        const double phmid   = sgml2_l * pdsl + (double)psgml1[l0];
        const double tl      = (double)t[p];
        const float  qf      = q[p];
        const bool   q_act   = (qf > NMMB_EPSQ);
        const double ql      = q_act ? (double)qf : (double)NMMB_EPSQ;
        const double qfac    = P608 * ql + 1.0;
        const double denom   = R_D * tl * qfac;
        const double rr      = phmid / denom;
        const double pi      = pow(phmid * 1.0e-5, CAPPA);

        const double g_dz  = adj_dz8w    ? adj_dz8w[p]    : 0.0;
        const double g_rho = adj_rho_phy ? adj_rho_phy[p] : 0.0;
        const double g_p   = adj_p_phy   ? adj_p_phy[p]   : 0.0;
        const double g_pi  = adj_pi_phy  ? adj_pi_phy[p]  : 0.0;
        const double g_th  = adj_th_phy  ? adj_th_phy[p]  : 0.0;

        const double g_dpl    = g_dz * R_G / rr;
        const double g_rr     = g_rho - g_dz * (dpl * R_G / (rr * rr));
        const double g_tl_th  = g_th / pi;
        const double g_pi_tot = g_pi - g_th * (tl / (pi * pi));
        const double g_phmid  = g_p + g_pi_tot * (CAPPA * pi / phmid) + g_rr / denom;
        const double g_tl     = g_tl_th - g_rr * (rr / tl);
        const double g_q      = q_act ? (-g_rr * rr * P608 / qfac) : 0.0;

        s_pd += g_dpl * dsg2_l + g_phmid * sgml2_l;
        if (adj_t) adj_t[p] += g_tl;
        if (adj_q) adj_q[p] += g_q;

        // Zero pure outputs
        if (adj_dz8w)    adj_dz8w[p]    = 0.0;
        if (adj_rho_phy) adj_rho_phy[p] = 0.0;
        if (adj_p_phy)   adj_p_phy[p]   = 0.0;
        if (adj_pi_phy)  adj_pi_phy[p]  = 0.0;
        if (adj_th_phy)  adj_th_phy[p]  = 0.0;
    }

    if (adj_pd)      adj_pd[h] += s_pd;
    if (adj_rainnc)  adj_rainnc[h]  = 0.0;
    if (adj_rainncv) adj_rainncv[h] = 0.0;
    // adj_avrain[h] is unchanged since avrain_new = avrain_old + 1.0f
}

// ---------------------------------------------------------------------------
// 2. phys_fer_driver_post_adj: B1 interior only, 1-to-1 per (i0, j0, l0).
// ---------------------------------------------------------------------------
extern "C" __global__ void phys_fer_driver_post_adj(
    const int IM, const int JM, const int LM,
    const float* __restrict__ th_phy,
    const float* __restrict__ pi_phy,
    const float* __restrict__ dfi_tten,
    const float* __restrict__ t,
    double* __restrict__ adj_th_phy,
    double* __restrict__ adj_pi_phy,
    double* __restrict__ adj_dfi_tten,
    double* __restrict__ adj_t,
    const double* __restrict__ adj_train,
    const float rdtphs,
    const int use_radar)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2) return;

    const size_t p = IDX3(i0, j0, l0, IM, JM);
    const double rdt = (double)rdtphs;
    const double g_t_new = adj_t     ? adj_t[p]     : 0.0;
    const double g_train = adj_train ? adj_train[p] : 0.0;

    // From train_new = train_old + (tnew - t_old) * rdtphs:
    double g_tnew  =  g_train * rdt;
    double g_t_old = -g_train * rdt;

    if (use_radar) {
        const float tnew_f  = th_phy[p] * pi_phy[p];
        const float mp_tten = (tnew_f - t[p]) * rdtphs;
        const float dfi     = dfi_tten[p];
        if (dfi > mp_tten && dfi < 0.01f && mp_tten < 0.0018f) {
            // t_new = t_old + dfi / rdtphs
            g_t_old += g_t_new;
            if (adj_dfi_tten) adj_dfi_tten[p] += g_t_new / rdt;
        } else {
            // t_new = t_old + ((tnew - t_old) * rdtphs) / rdtphs = tnew
            g_tnew += g_t_new;
        }
    } else {
        // t_new = tnew
        g_tnew += g_t_new;
    }

    if (adj_th_phy) adj_th_phy[p] += g_tnew * (double)pi_phy[p];
    if (adj_pi_phy) adj_pi_phy[p] += g_tnew * (double)th_phy[p];
    if (adj_t)      adj_t[p]       = g_t_old;  // REPLACE in-place
    // adj_train[p] unchanged (train_new = train_old + ...)
}

// ---------------------------------------------------------------------------
// 3. phys_fer_driver_precip_adj: B1 interior only, 1-to-1 per (i0, j0).
// ---------------------------------------------------------------------------
extern "C" __global__ void phys_fer_driver_precip_adj(
    const int IM, const int JM,
    double* __restrict__ adj_rainncv,
    const double* __restrict__ adj_prec,
    const double* __restrict__ adj_acprec,
    const double* __restrict__ adj_acprec_tot)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 >= IM || j0 >= JM) return;
    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2) return;

    const size_t h = IDX2(i0, j0, IM);
    const double g_pcp = (adj_prec       ? adj_prec[h]       : 0.0)
                       + (adj_acprec     ? adj_acprec[h]     : 0.0)
                       + (adj_acprec_tot ? adj_acprec_tot[h] : 0.0);
    if (adj_rainncv) adj_rainncv[h] += g_pcp * (double)1.0e-3f;
    // adj_prec, adj_acprec, adj_acprec_tot unchanged (additive in-place)
}
