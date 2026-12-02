// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family boundary_layer.
// Derived from the forward kernels in namgpu/kernels/ (phys_sfclayrev.cu, phys_turbl_driver.cu, phys_ysu_column.cu, phys_ysu_glue.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB turbulence driver), a US Government work; YSU and the revised MM5 surface layer of WRF v4.6.1, under the WRF public-domain statement; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// exact reverse-mode adjoint kernels for phys_turbl_driver.cu
// Bitwise deterministic (zero atomicAdd), FP64 cotangents, exact written-index semantics.
#include "nmmb_common.cuh"

#define TURBL_RHOWATER 1000.0f

__device__ __forceinline__ double sym_gt_weight(double a, double b) {
    if (a > b) return 1.0;
    if (a < b) return 0.0;
    return 0.5;
}

// ---------------------------------------------------------------------------------------------
// 1a. turbl_prep_column_1d_adj: deterministic reduction into 1D vertical arrays
//     (SG2, PSG1, SGML2, PSGML1, EPSQ2). Runs BEFORE turbl_prep_column_col_adj zeroes outputs!
//     Launch with 1 thread per k0 in [0, lm].
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_prep_column_1d_adj(
    const float* __restrict__ SM,
    const float* __restrict__ SST,
    const float* __restrict__ THS,
    const float* __restrict__ SICE,
    const float* __restrict__ Q2,
    const float* __restrict__ PD,
    const float* __restrict__ T,
    const float* __restrict__ Q,
    const float* __restrict__ SG2,
    const float* __restrict__ PSG1,
    const float* __restrict__ SGML2,
    const float* __restrict__ PSGML1,
    const float* __restrict__ EPSQ2,
    const double* __restrict__ adj_THS,
    const double* __restrict__ adj_TSFC,
    const double* __restrict__ adj_Q2,
    const double* __restrict__ adj_DZ,
    const double* __restrict__ adj_Z,
    const double* __restrict__ adj_EXNSFC,
    const double* __restrict__ adj_TH2X,
    const double* __restrict__ adj_PHINT,
    const double* __restrict__ adj_PHMID,
    const double* __restrict__ adj_RR,
    const double* __restrict__ adj_EXNER,
    const double* __restrict__ adj_TH,
    const double* __restrict__ adj_DELP,
    double* __restrict__ adj_SG2,
    double* __restrict__ adj_PSG1,
    double* __restrict__ adj_SGML2,
    double* __restrict__ adj_PSGML1,
    double* __restrict__ adj_EPSQ2,
    const int ntsd0,
    const int im,
    const int jm,
    const int lm)
{
    const int k0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (k0 > lm) return;

    const double G = (double)NMMB_G;
    const double R_D = (double)NMMB_R_D;
    const double CAPPA = (double)(float)(NMMB_CAPPA);
    const double P608 = (double)(float)(NMMB_P608);
    const double EPSQ = (double)NMMB_EPSQ;

    double sum_sg2 = 0.0;
    double sum_psg1 = 0.0;
    double sum_sgml2 = 0.0;
    double sum_psgml1 = 0.0;
    double sum_epsq2 = 0.0;

    const double sg2_k = (double)SG2[k0];
    const double psg1_k = (double)PSG1[k0];
    const double sg2_kp1 = (k0 < lm) ? (double)SG2[k0 + 1] : 0.0;
    const double psg1_kp1 = (k0 < lm) ? (double)PSG1[k0 + 1] : 0.0;
    const double sgml2_k = (k0 < lm) ? (double)SGML2[k0] : 0.0;
    const double psgml1_k = (k0 < lm) ? (double)PSGML1[k0] : 0.0;
    const double epsq2_k = (k0 < lm) ? (double)EPSQ2[k0] : 0.0;

    const double sgml2_km1 = (k0 > 0) ? (double)SGML2[k0 - 1] : 0.0;
    const double psgml1_km1 = (k0 > 0) ? (double)PSGML1[k0 - 1] : 0.0;

    for (int j0 = 0; j0 < jm; ++j0) {
        for (int i0 = 0; i0 < im; ++i0) {
            const size_t c2 = IDX2(i0, j0, im);
            const double pdsl = (double)PD[c2];

            double g_Z_up_to_km1 = 0.0;
            for (int m = 0; m < k0; ++m) {
                g_Z_up_to_km1 += adj_Z[IDX3(i0, j0, m, im, jm)];
            }

            double g_phint_k = adj_PHINT[IDX3(i0, j0, k0, im, jm)];
            if (k0 > 0) {
                const size_t c3_prev = IDX3(i0, j0, k0 - 1, im, jm);
                const double plyr_prev = sgml2_km1 * pdsl + psgml1_km1;
                const double q_prev = (double)Q[c3_prev];
                const double ql_prev = (q_prev > EPSQ) ? q_prev : EPSQ;
                const double tl_prev = (double)T[c3_prev];
                const double g_dz_prev = adj_DZ[c3_prev] + g_Z_up_to_km1;
                const double g_dphi_prev = adj_DELP[c3_prev]
                    + g_dz_prev * (tl_prev * (P608 * ql_prev + 1.0) * R_D / (plyr_prev * G));
                g_phint_k += g_dphi_prev;
            }

            if (k0 < lm) {
                const size_t c3 = IDX3(i0, j0, k0, im, jm);
                const double g_Z_up_to_k = g_Z_up_to_km1 + adj_Z[c3];
                const double plyr = sgml2_k * pdsl + psgml1_k;
                const double q_raw = (double)Q[c3];
                const double ql = (q_raw > EPSQ) ? q_raw : EPSQ;
                const double tl = (double)T[c3];
                const double phint_k = sg2_k * pdsl + psg1_k;
                const double phint_kp1 = sg2_kp1 * pdsl + psg1_kp1;
                const double dphi = phint_kp1 - phint_k;
                const double dz_k = tl * (P608 * ql + 1.0) * R_D * dphi / (plyr * G);

                const double g_dz_k = adj_DZ[c3] + g_Z_up_to_k;
                const double g_dphi_k = adj_DELP[c3]
                    + g_dz_k * (tl * (P608 * ql + 1.0) * R_D / (plyr * G));
                g_phint_k -= g_dphi_k;

                const double rxner = pow(1.0e5 / plyr, CAPPA);
                const double g_rxner = -adj_EXNER[c3] / (rxner * rxner) + adj_TH[c3] * tl;
                double g_plyr = adj_RR[c3] / (R_D * tl)
                    + g_rxner * (-CAPPA * rxner / plyr)
                    + adj_PHMID[c3]
                    - g_dz_k * (dz_k / plyr);
                if (k0 == lm - 1) {
                    g_plyr += adj_TH2X[c2] * tl * (-CAPPA * rxner / plyr);
                }
                sum_sgml2 += g_plyr * pdsl;
                sum_psgml1 += g_plyr;

                const double w_e = sym_gt_weight(epsq2_k, (double)Q2[c3]);
                sum_epsq2 += w_e * adj_Q2[c3];
            } else {
                const double psfc = sg2_k * pdsl + psg1_k;
                const double exnsfc = pow(1.0e5 / psfc, CAPPA);
                double sm_eff = (double)SM[c2];
                if (ntsd0 && sm_eff > 0.5 && (double)SICE[c2] > 0.5) sm_eff = 0.0;
                const double sst = (double)SST[c2];
                const double ths_in = (double)THS[c2];
                const double ths_new = (sst * exnsfc) * sm_eff + ths_in * (1.0 - sm_eff);
                const double g_ths_new = adj_THS[c2] + adj_TSFC[c2] / exnsfc;
                const double g_exnsfc = adj_EXNSFC[c2]
                    - adj_TSFC[c2] * ths_new / (exnsfc * exnsfc)
                    + g_ths_new * sst * sm_eff;
                g_phint_k += g_exnsfc * (-CAPPA * exnsfc / psfc);
            }

            sum_sg2 += g_phint_k * pdsl;
            sum_psg1 += g_phint_k;
        }
    }

    adj_SG2[k0] += sum_sg2;
    adj_PSG1[k0] += sum_psg1;
    if (k0 < lm) {
        adj_SGML2[k0] += sum_sgml2;
        adj_PSGML1[k0] += sum_psgml1;
        adj_EPSQ2[k0] += sum_epsq2;
    }
}

// ---------------------------------------------------------------------------------------------
// 1b. turbl_prep_column_col_adj: per-column adjoint
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_prep_column_col_adj(
    const float* __restrict__ SM,
    const float* __restrict__ SST,
    const float* __restrict__ THS,
    const float* __restrict__ TSFC,
    const float* __restrict__ VEGFRC,
    const float* __restrict__ SNO,
    const float* __restrict__ SI,
    const float* __restrict__ Z0,
    const float* __restrict__ SICE,
    const float* __restrict__ Q2,
    const float* __restrict__ FIS,
    const float* __restrict__ PD,
    const float* __restrict__ T,
    const float* __restrict__ Q,
    const float* __restrict__ PREC,
    const float* __restrict__ DDATA,
    const float* __restrict__ CZEN,
    const float* __restrict__ CZMEAN,
    const float* __restrict__ SIGT4,
    const float* __restrict__ RLWIN,
    const float* __restrict__ RSWIN,
    const float* __restrict__ RSWOUT,
    const float* __restrict__ F_RIMEF,
    const float* __restrict__ SG2,
    const float* __restrict__ PSG1,
    const float* __restrict__ SGML2,
    const float* __restrict__ PSGML1,
    const float* __restrict__ EPSQ2,
    double* __restrict__ adj_SM,
    double* __restrict__ adj_SST,
    double* __restrict__ adj_THS,
    double* __restrict__ adj_TSFC,
    double* __restrict__ adj_VGFRCK,
    double* __restrict__ adj_VEGFRC,
    double* __restrict__ adj_SNO,
    double* __restrict__ adj_SI,
    double* __restrict__ adj_SNOW,
    double* __restrict__ adj_SNOWH,
    double* __restrict__ adj_XLAND,
    double* __restrict__ adj_T2,
    double* __restrict__ adj_Z0,
    double* __restrict__ adj_Z0BASE,
    double* __restrict__ adj_Q2,
    double* __restrict__ adj_EXCH_H,
    double* __restrict__ adj_DZ,
    double* __restrict__ adj_Z,
    double* __restrict__ adj_FIS,
    double* __restrict__ adj_PD,
    double* __restrict__ adj_T,
    double* __restrict__ adj_Q,
    double* __restrict__ adj_PREC,
    double* __restrict__ adj_DDATA,
    double* __restrict__ adj_CZEN,
    double* __restrict__ adj_CZMEAN,
    double* __restrict__ adj_SIGT4,
    double* __restrict__ adj_RLWIN,
    double* __restrict__ adj_RSWIN,
    double* __restrict__ adj_RSWOUT,
    double* __restrict__ adj_F_RIMEF,
    double* __restrict__ adj_RAIN,
    double* __restrict__ adj_RAINBL,
    double* __restrict__ adj_FACTRS,
    double* __restrict__ adj_RLW_DN_SFC,
    double* __restrict__ adj_RSW_NET_SFC,
    double* __restrict__ adj_RSW_DN_SFC,
    double* __restrict__ adj_SFCZ,
    double* __restrict__ adj_EXNSFC,
    double* __restrict__ adj_TH2X,
    double* __restrict__ adj_Q2X,
    double* __restrict__ adj_RIMEF,
    double* __restrict__ adj_PHINT,
    double* __restrict__ adj_PHMID,
    double* __restrict__ adj_RR,
    double* __restrict__ adj_EXNER,
    double* __restrict__ adj_TH,
    double* __restrict__ adj_DELP,
    double* __restrict__ adj_RTHBLTEN,
    double* __restrict__ adj_RQBLTEN,
    double* __restrict__ adj_RQCBLTEN,
    double* __restrict__ adj_RQIBLTEN,
    const float sno_factr,
    const int pcpflg,
    const int ntsd0,
    const int im,
    const int jm,
    const int lm)
{
    COLUMN_IJ(im, jm)
    const size_t c2 = IDX2(i0, j0, im);

    const double G = (double)NMMB_G;
    const double g_inv = (double)(1.0f / NMMB_G);
    const double R_D = (double)NMMB_R_D;
    const double CAPPA = (double)(float)(NMMB_CAPPA);
    const double P608 = (double)(float)(NMMB_P608);
    const double EPSQ = (double)NMMB_EPSQ;
    const double STBOLT = (double)NMMB_STBOLT;
    const double RHOW = (double)TURBL_RHOWATER;

    const double pdsl = (double)PD[c2];
    const double psfc = (double)SG2[lm] * pdsl + (double)PSG1[lm];
    const double exnsfc = pow(1.0e5 / psfc, CAPPA);

    const double sm_in = (double)SM[c2];
    const int bandaid = (ntsd0 && sm_in > 0.5 && (double)SICE[c2] > 0.5) ? 1 : 0;
    const double sm_eff = bandaid ? 0.0 : sm_in;
    const double sst = (double)SST[c2];
    const double ths_in = (double)THS[c2];
    const double ths_new = (sst * exnsfc) * sm_eff + ths_in * (1.0 - sm_eff);

    double g_Z_cur = 0.0;
    double g_dphi_prev = 0.0;
    double g_pdsl = 0.0;

    for (int k0 = 0; k0 < lm; ++k0) {
        const size_t c3 = IDX3(i0, j0, k0, im, jm);
        const double sg2_k = (double)SG2[k0];
        const double psg1_k = (double)PSG1[k0];
        const double sg2_kp1 = (double)SG2[k0 + 1];
        const double psg1_kp1 = (double)PSG1[k0 + 1];
        const double sgml2_k = (double)SGML2[k0];
        const double psgml1_k = (double)PSGML1[k0];

        const double phint_k = sg2_k * pdsl + psg1_k;
        const double phint_kp1 = sg2_kp1 * pdsl + psg1_kp1;
        const double dphi = phint_kp1 - phint_k;
        const double plyr = sgml2_k * pdsl + psgml1_k;
        const double q_raw = (double)Q[c3];
        const double ql = (q_raw > EPSQ) ? q_raw : EPSQ;
        const double tl = (double)T[c3];
        const double rxner = pow(1.0e5 / plyr, CAPPA);
        const double rr_k = plyr / (R_D * tl);
        const double dz_k = tl * (P608 * ql + 1.0) * R_D * dphi / (plyr * G);

        g_Z_cur += adj_Z[c3];
        const double g_dz_k = adj_DZ[c3] + g_Z_cur;
        const double g_dphi_k = adj_DELP[c3]
            + g_dz_k * (tl * (P608 * ql + 1.0) * R_D / (plyr * G));

        const double g_phint_k = adj_PHINT[c3] - g_dphi_k + g_dphi_prev;
        g_pdsl += g_phint_k * sg2_k;
        g_dphi_prev = g_dphi_k;

        const double g_rxner = -adj_EXNER[c3] / (rxner * rxner) + adj_TH[c3] * tl;
        double g_plyr = adj_RR[c3] / (R_D * tl)
            + g_rxner * (-CAPPA * rxner / plyr)
            + adj_PHMID[c3]
            - g_dz_k * (dz_k / plyr);

        double g_tl = -adj_RR[c3] * (rr_k / tl)
            + adj_TH[c3] * rxner
            + g_dz_k * (dz_k / tl);

        const double g_ql = g_dz_k * (tl * P608 * R_D * dphi / (plyr * G));
        double g_q = g_ql * sym_gt_weight(q_raw, EPSQ);

        if (k0 == lm - 1) {
            const double g_th2x = adj_TH2X[c2];
            g_tl += g_th2x * rxner;
            g_plyr += g_th2x * tl * (-CAPPA * rxner / plyr);
            g_q += adj_Q2X[c2];

            const double fr_raw = (double)F_RIMEF[c3];
            adj_F_RIMEF[c3] += adj_RIMEF[c2] * sym_gt_weight(fr_raw, 1.0);

            const double sigt4 = (double)SIGT4[c2];
            const double rlwin = (double)RLWIN[c2];
            const double g_rlw_dn = adj_RLW_DN_SFC[c2];
            if (sigt4 > 0.0) {
                const double t3 = tl * tl * tl;
                const double factrl = STBOLT * t3 * tl / sigt4;
                const double g_factrl = g_rlw_dn * rlwin;
                adj_RLWIN[c2] += g_rlw_dn * factrl;
                g_tl += g_factrl * (4.0 * STBOLT * t3 / sigt4);
                adj_SIGT4[c2] += -g_factrl * (factrl / sigt4);
            }
        }

        g_pdsl += g_plyr * sgml2_k;
        adj_T[c3] += g_tl;
        adj_Q[c3] += g_q;

        adj_Q2[c3] = adj_Q2[c3] * sym_gt_weight((double)Q2[c3], (double)EPSQ2[k0]);

        adj_EXCH_H[c3] = 0.0;
        adj_DZ[c3] = 0.0;
        adj_Z[c3] = 0.0;
        adj_PHINT[c3] = 0.0;
        adj_PHMID[c3] = 0.0;
        adj_RR[c3] = 0.0;
        adj_EXNER[c3] = 0.0;
        adj_TH[c3] = 0.0;
        adj_DELP[c3] = 0.0;
        adj_RTHBLTEN[c3] = 0.0;
        adj_RQBLTEN[c3] = 0.0;
        adj_RQCBLTEN[c3] = 0.0;
        adj_RQIBLTEN[c3] = 0.0;
    }

    const size_t c3_lm = IDX3(i0, j0, lm, im, jm);
    const double g_sfcz = adj_SFCZ[c2] + adj_Z[c3_lm] + g_Z_cur;
    adj_FIS[c2] += g_sfcz * g_inv;

    const double g_ths_out = adj_THS[c2];
    const double g_tsfc_out = adj_TSFC[c2];
    const double g_ths_new = g_ths_out + g_tsfc_out / exnsfc;
    const double g_exnsfc = adj_EXNSFC[c2]
        - g_tsfc_out * ths_new / (exnsfc * exnsfc)
        + g_ths_new * sst * sm_eff;

    const double g_psfc = adj_PHINT[c3_lm] + g_dphi_prev + g_exnsfc * (-CAPPA * exnsfc / psfc);
    g_pdsl += g_psfc * (double)SG2[lm];
    adj_PD[c2] += g_pdsl;

    adj_SST[c2] += g_ths_new * exnsfc * sm_eff;
    const double g_sm_eff = (bandaid ? 0.0 : adj_SM[c2]) + g_ths_new * (sst * exnsfc - ths_in);
    adj_SM[c2] = adj_XLAND[c2] + (bandaid ? 0.0 : g_sm_eff);
    adj_THS[c2] = g_ths_new * (1.0 - sm_eff);
    adj_TSFC[c2] = adj_T2[c2];

    adj_VEGFRC[c2] += 100.0 * adj_VGFRCK[c2];
    adj_SNO[c2] += adj_SNOW[c2];
    adj_SI[c2] += adj_SNOWH[c2] * (double)sno_factr;
    if (ntsd0) {
        adj_Z0[c2] += adj_Z0BASE[c2];
        adj_Z0BASE[c2] = 0.0;
    }

    if (pcpflg && DDATA[c2] < 100.0f) {
        adj_DDATA[c2] += adj_RAIN[c2] * RHOW;
    } else {
        adj_PREC[c2] += adj_RAIN[c2] * RHOW;
    }

    const double czmean = (double)CZMEAN[c2];
    const double factrs = (czmean > 0.0) ? ((double)CZEN[c2] / czmean) : 0.0;
    const double g_rsw_net = adj_RSW_NET_SFC[c2];
    const double g_rsw_dn = adj_RSW_DN_SFC[c2];
    const double g_factrs = adj_FACTRS[c2]
        + g_rsw_net * ((double)RSWIN[c2] - (double)RSWOUT[c2])
        + g_rsw_dn * (double)RSWIN[c2];
    adj_RSWIN[c2] += (g_rsw_net + g_rsw_dn) * factrs;
    adj_RSWOUT[c2] += -g_rsw_net * factrs;
    if (czmean > 0.0) {
        adj_CZEN[c2] += g_factrs / czmean;
        adj_CZMEAN[c2] += -g_factrs * ((double)CZEN[c2] / (czmean * czmean));
    }

    adj_Z[c3_lm] = 0.0;
    adj_PHINT[c3_lm] = 0.0;
    adj_VGFRCK[c2] = 0.0;
    adj_SNOW[c2] = 0.0;
    adj_SNOWH[c2] = 0.0;
    adj_XLAND[c2] = 0.0;
    adj_T2[c2] = 0.0;
    adj_RAIN[c2] = 0.0;
    adj_RAINBL[c2] = 0.0;
    adj_FACTRS[c2] = 0.0;
    adj_RLW_DN_SFC[c2] = 0.0;
    adj_RSW_NET_SFC[c2] = 0.0;
    adj_RSW_DN_SFC[c2] = 0.0;
    adj_SFCZ[c2] = 0.0;
    adj_EXNSFC[c2] = 0.0;
    adj_TH2X[c2] = 0.0;
    adj_Q2X[c2] = 0.0;
    adj_RIMEF[c2] = 0.0;
}

// ---------------------------------------------------------------------------------------------
// 2. turbl_uv_phy_adj_gather: gather-style adjoint for H->V wind averaging (no atomicAdd!)
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_uv_phy_adj_gather(
    const double* __restrict__ adj_U_PHY,
    const double* __restrict__ adj_V_PHY,
    double* __restrict__ adj_U,
    double* __restrict__ adj_V,
    const int im,
    const int jm,
    const int lm)
{
    COLUMN_IJ(im, jm)
    for (int k0 = 0; k0 < lm; ++k0) {
        double su = 0.0, sv = 0.0;
        for (int dj = 0; dj <= 1; ++dj) {
            const int tj = j0 + dj;
            if (tj < 1 || tj > jm - 2) continue;
            for (int di = 0; di <= 1; ++di) {
                const int ti = i0 + di;
                if (ti < 1 || ti > im - 2) continue;
                const size_t t3 = IDX3(ti, tj, k0, im, jm);
                su += adj_U_PHY[t3];
                sv += adj_V_PHY[t3];
            }
        }
        const size_t c3 = IDX3(i0, j0, k0, im, jm);
        adj_U[c3] += 0.25 * su;
        adj_V[c3] += 0.25 * sv;
    }
}

// ---------------------------------------------------------------------------------------------
// 3. turbl_sfc_pre_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_sfc_pre_adj(
    const int one_from_mavail,
    const float* __restrict__ Q,
    const float* __restrict__ Z,
    const float* __restrict__ PBLH,
    const float* __restrict__ RAINBL,
    const float* __restrict__ RAIN,
    double* __restrict__ adj_ONE,
    double* __restrict__ adj_MAVAIL,
    double* __restrict__ adj_RMOL,
    double* __restrict__ adj_SFCEVPX,
    double* __restrict__ adj_TWBS,
    double* __restrict__ adj_QWBS,
    double* __restrict__ adj_THLOW,
    double* __restrict__ adj_TLOW,
    double* __restrict__ adj_QLOW,
    double* __restrict__ adj_CWMLOW,
    double* __restrict__ adj_CW,
    double* __restrict__ adj_T,
    double* __restrict__ adj_Q,
    double* __restrict__ adj_TH,
    double* __restrict__ adj_Z,
    double* __restrict__ adj_PBLH,
    double* __restrict__ adj_QGH,
    double* __restrict__ adj_CHS,
    double* __restrict__ adj_CPM,
    double* __restrict__ adj_CHS2,
    double* __restrict__ adj_RAINBL,
    double* __restrict__ adj_RAIN,
    const int im,
    const int jm,
    const int lm)
{
    COLUMN_IJ(im, jm)
    const size_t c2 = IDX2(i0, j0, im);
    const int b1 = (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2);
    const size_t cl = IDX3(i0, j0, lm - 1, im, jm);
    const double EPSQ = (double)NMMB_EPSQ;

    if (one_from_mavail) {
        adj_MAVAIL[c2] += adj_ONE[c2];
    }
    adj_ONE[c2] = 0.0;
    adj_RMOL[c2] = 0.0;
    adj_SFCEVPX[c2] = 0.0;
    adj_TWBS[c2] = 0.0;
    adj_QWBS[c2] = 0.0;

    adj_TH[cl] += adj_THLOW[c2];
    adj_THLOW[c2] = 0.0;
    adj_T[cl] += adj_TLOW[c2];
    adj_TLOW[c2] = 0.0;

    const double q_raw = (double)Q[cl];
    const double w_q = sym_gt_weight(q_raw, EPSQ);
    adj_Q[cl] += adj_QLOW[c2] * w_q;
    adj_QLOW[c2] = 0.0;

    adj_CW[cl] += adj_CWMLOW[c2];
    adj_CWMLOW[c2] = 0.0;

    const double p_in = (double)PBLH[c2];
    const double p1 = (p_in > 0.0) ? p_in : 0.0;
    const double z_cl = (double)Z[cl];
    const double g_pblh_out = adj_PBLH[c2];
    const double w_min_p1 = sym_gt_weight(z_cl, p1);
    const double w_min_z = 1.0 - w_min_p1;
    adj_Z[cl] += g_pblh_out * w_min_z;
    const double g_p1 = g_pblh_out * w_min_p1;
    adj_PBLH[c2] = g_p1 * sym_gt_weight(p_in, 0.0);

    if (b1) {
        adj_QGH[c2] = 0.0;
        adj_CHS[c2] = 0.0;
        adj_CPM[c2] = 0.0;
        adj_CHS2[c2] = 0.0;
        const double s = (double)RAINBL[c2] + (double)RAIN[c2];
        const double g_rb = adj_RAINBL[c2] * sym_gt_weight(s, 0.0);
        adj_RAIN[c2] += g_rb;
        adj_RAINBL[c2] = g_rb;
    }
}

// ---------------------------------------------------------------------------------------------
// 4. turbl_sfc_save_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_sfc_save_adj(
    double* __restrict__ adj_PHINT,
    double* __restrict__ adj_PSFC_OUT,
    const int im,
    const int jm,
    const int lm)
{
    COLUMN_IJ(im, jm)
    const int b1 = (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2);
    if (!b1) return;
    const size_t c2 = IDX2(i0, j0, im);
    adj_PHINT[IDX3(i0, j0, lm, im, jm)] += adj_PSFC_OUT[c2];
    adj_PSFC_OUT[c2] = 0.0;
}

// ---------------------------------------------------------------------------------------------
// 5. turbl_noah_post_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_noah_post_adj(
    double* __restrict__ adj_QWBS,
    double* __restrict__ adj_CHS,
    double* __restrict__ adj_STC,
    const double* __restrict__ adj_SFCEVPX,
    double* __restrict__ adj_SFCEXC,
    double* __restrict__ adj_SOILTB,
    const float dtbl,
    const int nsoil,
    const int im,
    const int jm)
{
    COLUMN_IJ(im, jm)
    const int b1 = (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2);
    if (!b1) return;
    const size_t c2 = IDX2(i0, j0, im);
    adj_QWBS[c2] += adj_SFCEVPX[c2] * (double)dtbl;
    adj_CHS[c2] += adj_SFCEXC[c2];
    adj_SFCEXC[c2] = 0.0;
    adj_STC[((size_t)(nsoil - 1) * jm + j0) * im + i0] += adj_SOILTB[c2];
    adj_SOILTB[c2] = 0.0;
}

// ---------------------------------------------------------------------------------------------
// 6. turbl_rainbl_reset_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_rainbl_reset_adj(
    double* __restrict__ adj_RAINBL,
    const int im,
    const int jm)
{
    COLUMN_IJ(im, jm)
    const int b1 = (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2);
    if (b1) adj_RAINBL[IDX2(i0, j0, im)] = 0.0;
}

// ---------------------------------------------------------------------------------------------
// 7. turbl_akhs_out_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_akhs_out_adj(
    const float* __restrict__ DZ,
    const float* __restrict__ AKHS,
    const float* __restrict__ AKMS,
    double* __restrict__ adj_DZ,
    double* __restrict__ adj_AKHS,
    double* __restrict__ adj_AKMS,
    double* __restrict__ adj_AKHS_OUT,
    double* __restrict__ adj_AKMS_OUT,
    const int im,
    const int jm,
    const int lm)
{
    COLUMN_IJ(im, jm)
    const size_t c2 = IDX2(i0, j0, im);
    const size_t c3 = IDX3(i0, j0, lm - 1, im, jm);
    const double dzhalf = 0.5 * (double)DZ[c3];
    const double g_ah = adj_AKHS_OUT[c2];
    const double g_am = adj_AKMS_OUT[c2];
    adj_AKHS[c2] += g_ah * dzhalf;
    adj_AKMS[c2] += g_am * dzhalf;
    adj_DZ[c3] += 0.5 * (g_ah * (double)AKHS[c2] + g_am * (double)AKMS[c2]);
    adj_AKHS_OUT[c2] = 0.0;
    adj_AKMS_OUT[c2] = 0.0;
}

// ---------------------------------------------------------------------------------------------
// 8. turbl_edge_fill_adj (handles ALL 4 sides: 0 W, 1 E, 2 S, 3 N; race-free, no atomicAdd)
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_edge_fill_adj(
    double* __restrict__ adj_TH10,
    double* __restrict__ adj_Q10,
    double* __restrict__ adj_U10,
    double* __restrict__ adj_V10,
    double* __restrict__ adj_TSHLTR,
    double* __restrict__ adj_QSHLTR,
    const int side,
    const int im,
    const int jm)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    int di, dj, si, sj;
    if (side == 0 || side == 1) {
        if (t >= jm) return;
        dj = t; sj = t;
        di = (side == 0) ? 0 : im - 1;
        si = (side == 0) ? 1 : im - 2;
    } else {
        if (t >= im) return;
        di = t; si = t;
        dj = (side == 2) ? 0 : jm - 1;
        sj = (side == 2) ? 1 : jm - 2;
    }
    const size_t dst = IDX2(di, dj, im);
    const size_t src = IDX2(si, sj, im);
    adj_TH10[src] += adj_TH10[dst];     adj_TH10[dst] = 0.0;
    adj_Q10[src] += adj_Q10[dst];       adj_Q10[dst] = 0.0;
    adj_U10[src] += adj_U10[dst];       adj_U10[dst] = 0.0;
    adj_V10[src] += adj_V10[dst];       adj_V10[dst] = 0.0;
    adj_TSHLTR[src] += adj_TSHLTR[dst]; adj_TSHLTR[dst] = 0.0;
    adj_QSHLTR[src] += adj_QSHLTR[dst]; adj_QSHLTR[dst] = 0.0;
}

// ---------------------------------------------------------------------------------------------
// 10. turbl_sno_update_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_sno_update_adj(
    double* __restrict__ adj_SNOW,
    double* __restrict__ adj_SNOWH,
    double* __restrict__ adj_SNO,
    double* __restrict__ adj_SI,
    const float sno_factr2,
    const int im,
    const int jm)
{
    COLUMN_IJ(im, jm)
    const int b1 = (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2);
    if (!b1) return;
    const size_t c2 = IDX2(i0, j0, im);
    adj_SNOW[c2] += adj_SNO[c2];
    adj_SNO[c2] = 0.0;
    adj_SNOWH[c2] += adj_SI[c2] * (double)sno_factr2;
    adj_SI[c2] = 0.0;
}

// ---------------------------------------------------------------------------------------------
// 11. turbl_rad_accum_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_rad_accum_adj(
    const float* __restrict__ EPSR,
    const float* __restrict__ TSFC,
    const float* __restrict__ EXNSFC,
    const float* __restrict__ RSWIN,
    const float* __restrict__ RSWOUT,
    const float* __restrict__ RSWTOA,
    const float* __restrict__ FACTRS,
    double* __restrict__ adj_EPSR,
    double* __restrict__ adj_TSFC,
    double* __restrict__ adj_EXNSFC,
    double* __restrict__ adj_RSWIN,
    double* __restrict__ adj_RSWOUT,
    double* __restrict__ adj_RSWTOA,
    double* __restrict__ adj_RLWTOA,
    double* __restrict__ adj_FACTRS,
    double* __restrict__ adj_RLW_DN_SFC,
    double* __restrict__ adj_RADOT,
    const double* __restrict__ adj_ASWIN,
    const double* __restrict__ adj_ASWOUT,
    const double* __restrict__ adj_ASWTOA,
    const double* __restrict__ adj_ALWIN,
    const double* __restrict__ adj_ALWOUT,
    const double* __restrict__ adj_ALWTOA,
    double* __restrict__ adj_THS,
    double* __restrict__ adj_PREC,
    const int im,
    const int jm)
{
    COLUMN_IJ(im, jm)
    const int b1 = (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2);
    if (!b1) return;
    const size_t c2 = IDX2(i0, j0, im);

    const double STBOLT = (double)NMMB_STBOLT;
    const double tsfc = (double)TSFC[c2];
    const double tsfc2 = tsfc * tsfc;
    const double tsfc3 = tsfc2 * tsfc;
    const double tsfc4 = tsfc2 * tsfc2;
    const double epsr = (double)EPSR[c2];
    const double factrs = (double)FACTRS[c2];

    const double g_radot = adj_RADOT[c2] - adj_ALWOUT[c2];
    const double g_ths = adj_THS[c2];

    adj_EPSR[c2] += g_radot * STBOLT * tsfc4;
    adj_TSFC[c2] += g_radot * epsr * STBOLT * 4.0 * tsfc3 + g_ths * (double)EXNSFC[c2];
    adj_EXNSFC[c2] += g_ths * tsfc;

    const double g_aswin = adj_ASWIN[c2];
    const double g_aswout = adj_ASWOUT[c2];
    const double g_aswtoa = adj_ASWTOA[c2];
    adj_RSWIN[c2] += g_aswin * factrs;
    adj_RSWOUT[c2] += -g_aswout * factrs;
    adj_RSWTOA[c2] += g_aswtoa * factrs;
    adj_FACTRS[c2] += g_aswin * (double)RSWIN[c2]
                    - g_aswout * (double)RSWOUT[c2]
                    + g_aswtoa * (double)RSWTOA[c2];

    adj_RLW_DN_SFC[c2] += adj_ALWIN[c2];
    adj_RLWTOA[c2] += adj_ALWTOA[c2];

    adj_RADOT[c2] = 0.0;
    adj_THS[c2] = 0.0;
    adj_PREC[c2] = 0.0;
}

// ---------------------------------------------------------------------------------------------
// 12. turbl_dudt_add_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_dudt_add_adj(
    double* __restrict__ adj_DUDT_GWD,
    double* __restrict__ adj_DVDT_GWD,
    const double* __restrict__ adj_DUDT,
    const double* __restrict__ adj_DVDT,
    const int im,
    const int jm,
    const int lm)
{
    COLUMN_IJ(im, jm)
    for (int k0 = 0; k0 < lm; ++k0) {
        const size_t c3 = IDX3(i0, j0, k0, im, jm);
        adj_DUDT_GWD[c3] += adj_DUDT[c3];
        adj_DVDT_GWD[c3] += adj_DVDT[c3];
    }
}

// ---------------------------------------------------------------------------------------------
// 13. turbl_tq_update_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_tq_update_adj(
    const float* __restrict__ QC,
    const float* __restrict__ QI,
    const float* __restrict__ QR,
    const float* __restrict__ QS,
    const float* __restrict__ QG,
    const float* __restrict__ EXNER,
    const float* __restrict__ RTHBLTEN,
    const float* __restrict__ RQCBLTEN,
    const float* __restrict__ RQIBLTEN,
    const double* __restrict__ adj_T,
    const double* __restrict__ adj_Q,
    double* __restrict__ adj_QC,
    double* __restrict__ adj_QI,
    double* __restrict__ adj_QR,
    double* __restrict__ adj_QS,
    double* __restrict__ adj_QG,
    double* __restrict__ adj_CWM,
    double* __restrict__ adj_F_ICE,
    double* __restrict__ adj_F_RAIN,
    double* __restrict__ adj_EXNER,
    double* __restrict__ adj_RTHBLTEN,
    double* __restrict__ adj_RQBLTEN,
    double* __restrict__ adj_RQCBLTEN,
    double* __restrict__ adj_RQIBLTEN,
    const float dtphs,
    const int f_qr,
    const int f_qi,
    const int f_qs,
    const int f_qg,
    const int fer_mic,
    const int im,
    const int jm,
    const int lm)
{
    COLUMN_IJ(im, jm)
    const int b1 = (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2);
    if (!b1) return;
    const double dt = (double)dtphs;
    const double EPSQ = (double)NMMB_EPSQ;

    for (int k0 = 0; k0 < lm; ++k0) {
        const size_t c3 = IDX3(i0, j0, k0, im, jm);
        adj_RTHBLTEN[c3] += adj_T[c3] * dt * (double)EXNER[c3];
        adj_EXNER[c3] += adj_T[c3] * dt * (double)RTHBLTEN[c3];
        adj_RQBLTEN[c3] += adj_Q[c3] * dt;

        const double qc_raw = (double)QC[c3] + (double)RQCBLTEN[c3] * dt;
        const double qcw = (qc_raw > 0.0) ? qc_raw : 0.0;
        const double qrain = f_qr ? (double)QR[c3] : 0.0;
        double qi_raw = 0.0, qci = 0.0;
        if (f_qi) {
            qi_raw = (double)QI[c3] + (double)RQIBLTEN[c3] * dt;
            qci = (qi_raw > 0.0) ? qi_raw : 0.0;
        }
        const double qsnow = f_qs ? (double)QS[c3] : 0.0;
        const double qgraup = (f_qg && !fer_mic) ? (double)QG[c3] : 0.0;
        const double cwm = qcw + qrain + qci + qsnow + qgraup;

        double g_cwm = adj_CWM[c3];
        double g_qcw = adj_QC[c3];
        double g_qrain = 0.0;
        double g_qci = f_qi ? adj_QI[c3] : 0.0;
        double g_qsnow = 0.0;
        double g_qgraup = 0.0;

        const double g_frain = adj_F_RAIN[c3];
        if (qrain > EPSQ) {
            const double denom = qcw + qrain;
            const double fr = qrain / denom;
            g_qrain += g_frain * (1.0 - fr) / denom;
            g_qcw += g_frain * (-fr / denom);
        }

        const double g_fice = adj_F_ICE[c3];
        if (cwm > EPSQ) {
            const double fi = (qci + qsnow + qgraup) / cwm;
            const double gi = g_fice / cwm;
            g_qci += gi;
            g_qsnow += gi;
            g_qgraup += gi;
            g_cwm += -g_fice * fi / cwm;
        }

        g_qcw += g_cwm;
        g_qrain += g_cwm;
        g_qci += g_cwm;
        g_qsnow += g_cwm;
        g_qgraup += g_cwm;

        if (f_qg && !fer_mic) adj_QG[c3] += g_qgraup;
        if (f_qs) adj_QS[c3] += g_qsnow;
        if (f_qi) {
            const double g_qi_raw = g_qci * sym_gt_weight(qi_raw, 0.0);
            adj_RQIBLTEN[c3] += g_qi_raw * dt;
            adj_QI[c3] = g_qi_raw;
        }
        if (f_qr) adj_QR[c3] += g_qrain;

        const double g_qc_raw = g_qcw * sym_gt_weight(qc_raw, 0.0);
        adj_RQCBLTEN[c3] += g_qc_raw * dt;
        adj_QC[c3] = g_qc_raw;

        adj_CWM[c3] = 0.0;
        adj_F_ICE[c3] = 0.0;
        adj_F_RAIN[c3] = 0.0;
    }
}

// ---------------------------------------------------------------------------------------------
// 14. turbl_flux_accum_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void turbl_flux_accum_adj(
    const float* __restrict__ QWBS,
    const float* __restrict__ CHKLOWQ,
    const float* __restrict__ SM,
    double* __restrict__ adj_TWBS,
    double* __restrict__ adj_QWBS,
    double* __restrict__ adj_CHKLOWQ,
    double* __restrict__ adj_SM,
    double* __restrict__ adj_GRNFLX,
    const double* __restrict__ adj_SFCSHX,
    const double* __restrict__ adj_SFCLHX,
    const double* __restrict__ adj_SFCEVP,
    double* __restrict__ adj_POTEVP,
    double* __restrict__ adj_POTFLX,
    const double* __restrict__ adj_SUBSHX,
    const float dtphs,
    const int im,
    const int jm)
{
    COLUMN_IJ(im, jm)
    const int b1 = (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2);
    if (!b1) return;
    const size_t c2 = IDX2(i0, j0, im);

    const double xlv = (double)NMMB_ELWV;
    const double rhow = (double)TURBL_RHOWATER;
    const double dt = (double)dtphs;
    const double xlvrw = dt / (xlv * rhow);
    const double factor = -xlv * rhow / dt;

    const double qw_in = (double)QWBS[c2];
    const double chk = (double)CHKLOWQ[c2];
    const double sm = (double)SM[c2];
    const double qw1 = -qw_in * xlv * chk;

    adj_GRNFLX[c2] += adj_SUBSHX[c2];

    const double g_potevp = adj_POTEVP[c2] + adj_POTFLX[c2] * factor;
    adj_POTEVP[c2] = g_potevp;
    adj_POTFLX[c2] = 0.0;

    adj_SM[c2] += -g_potevp * qw1 * xlvrw;

    const double g_qw1 = adj_QWBS[c2]
        + adj_SFCLHX[c2]
        - adj_SFCEVP[c2] * xlvrw
        - g_potevp * sm * xlvrw;
    adj_CHKLOWQ[c2] += g_qw1 * (-qw_in * xlv);
    adj_QWBS[c2] = g_qw1 * (-xlv * chk);

    const double g_tw1 = adj_TWBS[c2] + adj_SFCSHX[c2];
    adj_TWBS[c2] = -g_tw1;
}
