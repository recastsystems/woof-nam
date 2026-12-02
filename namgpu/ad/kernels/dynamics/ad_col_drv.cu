// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family dynamics.
// Derived from the forward kernels in namgpu/kernels/ (bnd_bocoh_blend.cu, bnd_bocoh_update.cu, bnd_bocov_blend.cu, bnd_bocov_update.cu, drv_h_to_v_tend.cu, drv_rdtemp.cu, drv_timing_receipt.cu, drv_tqadjust.cu, drv_update_water.cu, dyn_ddamp_extmode.cu, dyn_dht.cu, dyn_hdiff_apply.cu, dyn_hdiff_coef.cu, dyn_pdtsdt.cu, dyn_pgforce_divcor.cu, dyn_pgforce_geopot.cu, dyn_pgforce_pgf.cu, dyn_pgforce_uvupdate.cu, dyn_updates.cu, dyn_updatet.cu, dyn_updateuv.cu, dyn_vtoa.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB dynamics and boundary code), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// FP64-accumulating reverse-mode CUDA adjoint kernels for:
//   - pdtsdt_col
//   - dyn_updates
//   - dyn_vtoa
//   - dyn_updatet
//   - drv_update_water
//   - rdtemp_apply
//   - h_to_v_tend_3d
//   - drv_tqadjust (uses per-thread RevVar Wengert tape from ad_rev_tape.cuh)
// no FP atomicAdd -> bitwise repeatable.

#include "nmmb_common.cuh"
#include "ad_rev_tape.cuh"

// =============================================================================
// 23. pdtsdt_col adjoint
// =============================================================================
extern "C" __global__ void pdtsdt_col_adj_col(
    const int IM, const int JM, const int LM, const float dt,
    const float* __restrict__ sg2,
    const double* __restrict__ g_pd_in,
    const double* __restrict__ g_pdo_in,
    const double* __restrict__ g_psdt_in,
    const double* __restrict__ g_psgdt_in,
    const double* __restrict__ g_div_in,
    double* __restrict__ adj_pd,
    double* __restrict__ adj_pdo,
    double* __restrict__ adj_psdt,
    double* __restrict__ adj_psgdt,
    double* __restrict__ adj_div,
    double* __restrict__ adj_tdiv)
{
    COLUMN_IJ(IM, JM)
    const size_t c2 = IDX2(i0, j0, IM);

    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2) {
        adj_pd[c2]   = g_pd_in[c2] + g_pdo_in[c2];
        adj_pdo[c2]  = 0.0;
        adj_psdt[c2] = 0.0;
        return;
    }

    // Reverse [D]: psgdt(l0) = tdiv(LM-1)*sg2(l0+1) - tdiv(l0), l0 = 0..LM-2
    double g_tdiv_top = 0.0;
    for (int l0 = 0; l0 < LM - 1; ++l0) {
        const size_t c3 = IDX3(i0, j0, l0, IM, JM);
        const double gp = g_psgdt_in[c3];
        adj_psgdt[c3] = 0.0;
        g_tdiv_top += gp * (double)sg2[l0 + 1];
        adj_tdiv[c3] += -gp;
    }
    adj_tdiv[IDX3(i0, j0, LM - 1, IM, JM)] += g_tdiv_top;

    // Reverse [C]: ps = -div_cum(LM-1); psdt = ps; pd_new = ps*dt + pd_old
    const double g_ps = g_psdt_in[c2] + g_pd_in[c2] * (double)dt;
    adj_psdt[c2] = 0.0;

    // Reverse [A]: suffix sum on div
    double carry = -g_ps;
    for (int l0 = LM - 1; l0 >= 0; --l0) {
        const size_t c3 = IDX3(i0, j0, l0, IM, JM);
        carry += g_div_in[c3];
        adj_div[c3] = carry;
    }

    // Reverse [B]: pdo = pd_old
    adj_pd[c2]  = g_pd_in[c2] + g_pdo_in[c2];
    adj_pdo[c2] = 0.0;
}

extern "C" __global__ void pdtsdt_col_adj_sg2(
    const int IM, const int JM, const int LM,
    const float* __restrict__ tdiv,
    const double* __restrict__ g_psgdt_in,
    double* __restrict__ adj_sg2)
{
    const int l0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (l0 >= LM - 1) return;
    double s = 0.0;
    for (int j0 = 1; j0 <= JM - 2; ++j0) {
        for (int i0 = 1; i0 <= IM - 2; ++i0) {
            const double gp = g_psgdt_in[IDX3(i0, j0, l0, IM, JM)];
            const double ttop = (double)tdiv[IDX3(i0, j0, LM - 1, IM, JM)];
            s += gp * ttop;
        }
    }
    adj_sg2[l0 + 1] += s;
}

// =============================================================================
// 24. dyn_updates adjoint
// =============================================================================
extern "C" __global__ void dyn_updates_adj(
    const int lm, const int im, const int jm, const int ntr,
    const int kss, const int kse,
    const double* __restrict__ g_s_in,
    double* __restrict__ adj_tcs)
{
    POINT_IJL
    if (i0 < 1 || i0 > im - 2 || j0 < 1 || j0 > jm - 2 || l0 >= lm) return;
    for (int k0 = kss - 1; k0 <= kse - 1; ++k0) {
        if (k0 < 0 || k0 >= ntr) continue;
        const size_t ix = IDX4(i0, j0, l0, k0, im, jm, lm);
        adj_tcs[ix] = g_s_in[ix];
    }
}

// =============================================================================
// 25. dyn_vtoa adjoint
// =============================================================================
extern "C" __global__ void dyn_vtoa_adj_col(
    const int lm, const int im, const int jm,
    const float dt, const float ef4t,
    const float* __restrict__ sg2,
    const float* __restrict__ psdt,
    const float* __restrict__ dwdt,
    const float* __restrict__ rtop,
    const float* __restrict__ tdiv,
    const double* __restrict__ g_omgalf_in,
    const double* __restrict__ g_pint_in,
    const double* __restrict__ g_tct_in,
    double* __restrict__ adj_psdt,
    double* __restrict__ adj_dwdt,
    double* __restrict__ adj_rtop,
    double* __restrict__ adj_pint,
    double* __restrict__ adj_tdiv,
    double* __restrict__ buf_gsg) // [LM, JM, IM]
{
    COLUMN_IJ(im, jm)
    if (i0 < 1 || i0 > im - 2 || j0 < 1 || j0 > jm - 2) {
        for (int l0 = 0; l0 < lm; ++l0) buf_gsg[IDX3(i0, j0, l0, im, jm)] = 0.0;
        return;
    }

    const size_t c2 = IDX2(i0, j0, im);
    const double psdt_v = (double)psdt[c2];
    const double dt_d   = (double)dt;
    const double ef4t_d = (double)ef4t;

    double carry = 0.0;
    double g_prev_tpm = 0.0;
    double g_psdt_acc = 0.0;

    for (int l0 = lm - 1; l0 >= 0; --l0) {
        const size_t c3 = IDX3(i0, j0, l0, im, jm);
        const size_t cp = IDX3(i0, j0, l0 + 1, im, jm);

        const double g_pnew = g_pint_in[cp] + carry;
        carry = -g_pnew;
        adj_pint[cp] = g_pnew + g_prev_tpm;
        g_prev_tpm = (l0 > 0) ? g_pnew : 0.0;

        const double dw = (double)dwdt[c3];
        const double rt = (double)rtop[c3];
        const double sgs = (double)sg2[l0] + (double)sg2[l0 + 1];

        g_psdt_acc += g_pnew * sgs * dw * dt_d;
        const double g_dwdt_p = g_pnew * psdt_v * sgs * dt_d;
        buf_gsg[c3] = g_pnew * psdt_v * dw * dt_d;

        const double g_toa = g_omgalf_in[c3] + g_tct_in[c3];
        const double td_sum = (l0 == 0)
            ? (double)tdiv[c3]
            : ((double)tdiv[IDX3(i0, j0, l0 - 1, im, jm)] + (double)tdiv[c3]);

        const double g_td_sum = -g_toa * rt * dw * ef4t_d;
        adj_tdiv[c3] += g_td_sum;
        if (l0 > 0) adj_tdiv[IDX3(i0, j0, l0 - 1, im, jm)] += g_td_sum;

        adj_rtop[c3] += -g_toa * td_sum * dw * ef4t_d;
        adj_dwdt[c3] += g_dwdt_p - g_toa * td_sum * rt * ef4t_d;
    }
    adj_pint[IDX3(i0, j0, 0, im, jm)] = 0.0;
    adj_psdt[c2] += g_psdt_acc;
}

extern "C" __global__ void dyn_vtoa_adj_sg2(
    const int lm, const int im, const int jm,
    const double* __restrict__ buf_gsg,
    double* __restrict__ adj_sg2)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k > lm) return;
    // sg2[k] is used by l0 = k (if k < lm) and l0 = k - 1 (if k > 0)
    double s = 0.0;
    for (int j0 = 1; j0 <= jm - 2; ++j0) {
        for (int i0 = 1; i0 <= im - 2; ++i0) {
            if (k < lm) s += buf_gsg[IDX3(i0, j0, k,     im, jm)];
            if (k > 0)  s += buf_gsg[IDX3(i0, j0, k - 1, im, jm)];
        }
    }
    adj_sg2[k] += s;
}

// =============================================================================
// 26. dyn_updatet adjoint
// =============================================================================
extern "C" __global__ void dyn_updatet_adj(
    const int lm, const int im, const int jm,
    const double* __restrict__ g_t_in,
    double* __restrict__ adj_tct)
{
    POINT_IJL
    if (i0 < 1 || i0 > im - 2 || j0 < 1 || j0 > jm - 2 || l0 >= lm) return;
    const size_t ix = IDX3(i0, j0, l0, im, jm);
    adj_tct[ix] = g_t_in[ix];
}

// =============================================================================
// 27. drv_update_water adjoint (all 4 microphysics modes, exact FP64 analytical)
// =============================================================================
#define UW_MODE_NONE     0
#define UW_MODE_FER      1
#define UW_MODE_GFS      2
#define UW_MODE_WSM6     3
#define UW_MODE_THOMPSON 4

extern "C" __global__ void drv_update_water_adj(
    const int im, const int jm, const int lm,
    const int mode, const int cld_init, const int spec_adv,
    const float* __restrict__ cwm_a,
    const float* __restrict__ f_ice_a,
    const float* __restrict__ f_rain_a,
    const float* __restrict__ f_rimef_a,
    const float* __restrict__ t_a,
    const float* __restrict__ qc_a,
    const float* __restrict__ qr_a,
    const float* __restrict__ qs_a,
    const float* __restrict__ qi_a,
    const float* __restrict__ qg_a,
    const double* __restrict__ g_cwm_in,
    const double* __restrict__ g_fi_in,
    const double* __restrict__ g_fr_in,
    const double* __restrict__ g_frim_in,
    const double* __restrict__ g_qc_in,
    const double* __restrict__ g_qr_in,
    const double* __restrict__ g_qs_in,
    const double* __restrict__ g_qi_in,
    const double* __restrict__ g_qg_in,
    double* __restrict__ adj_cwm,
    double* __restrict__ adj_fi,
    double* __restrict__ adj_fr,
    double* __restrict__ adj_frim,
    double* __restrict__ adj_qc,
    double* __restrict__ adj_qr,
    double* __restrict__ adj_qs,
    double* __restrict__ adj_qi,
    double* __restrict__ adj_qg,
    const int nbnd, const int joff, const int jmg)
{
    POINT_IJL
    if (i0 >= im || j0 >= jm || l0 >= lm) return;
    const size_t p = IDX3(i0, j0, l0, im, jm);

    const bool init = cld_init != 0;
    const bool spec = spec_adv != 0;
    const int jg = j0 + joff;
    const bool strip = spec && nbnd > 0 && (i0 < nbnd || i0 >= im - nbnd || jg < nbnd || jg >= jmg - nbnd);

    const float CWM_f = cwm_a[p], FI_f = f_ice_a[p], FR_f = f_rain_a[p], TT_f = t_a[p];
    const float QC_f = qc_a[p], QR_f = qr_a[p], QS_f = qs_a[p], QI_f = qi_a[p], QG_f = qg_a[p];
    const double CWM = (double)CWM_f, FI = (double)FI_f, FR = (double)FR_f;
    const double QC = (double)QC_f, QR = (double)QR_f, QS = (double)QS_f, QI = (double)QI_f, QG = (double)QG_f;

    switch (mode) {
    case UW_MODE_FER:
        if (!spec || init || strip) {
            const double gqc = g_qc_in[p], gqr = g_qr_in[p], gqs = g_qs_in[p];
            adj_qc[p] = 0.0;
            adj_qr[p] = 0.0;
            adj_qs[p] = 0.0;
            if (CWM_f > NMMB_EPSQ) {
                const double liqw = (1.0 - FI) * CWM;
                const double g_liqw = gqc * (1.0 - FR) + gqr * FR;
                adj_fr[p]  += (gqr - gqc) * liqw;
                adj_fi[p]  += (gqs - g_liqw) * CWM;
                adj_cwm[p] += g_liqw * (1.0 - FI) + gqs * FI;
            }
        } else {
            const double gcwm = g_cwm_in[p], gfi = g_fi_in[p], gfr = g_fr_in[p];
            adj_cwm[p] = 0.0;
            adj_fi[p]  = 0.0;
            adj_fr[p]  = 0.0;
            const float cwm_n_f = QC_f + QR_f + QS_f;
            const double cwm_n = QC + QR + QS;
            double d_qc = gcwm, d_qr = gcwm, d_qs = gcwm;
            if (QS_f > NMMB_EPSQ) {
                const double inv = 1.0 / cwm_n;
                const double d_cwm_fi = -gfi * QS * inv * inv;
                d_qs += gfi * inv + d_cwm_fi;
                d_qc += d_cwm_fi;
                d_qr += d_cwm_fi;
            }
            if (QR_f > NMMB_EPSQ) {
                const double s = QC + QR;
                const double inv = 1.0 / s;
                d_qr += gfr * QC * inv * inv;
                d_qc += -gfr * QR * inv * inv;
            }
            adj_qc[p] += d_qc;
            adj_qr[p] += d_qr;
            adj_qs[p] += d_qs;
            (void)cwm_n_f;
        }
        break;

    case UW_MODE_GFS:
        if (!spec || init) {
            const double gqc = g_qc_in[p], gqi = g_qi_in[p];
            adj_qc[p] = 0.0;
            adj_qi[p] = 0.0;
            double fi_used = FI;
            if (init) {
                adj_fr[p]   = 0.0;
                adj_frim[p] = 0.0;
                adj_fi[p]   = 0.0;
                fi_used = (CWM_f > NMMB_EPSQ && TT_f < 233.15f) ? 1.0 : 0.0;
            }
            if (CWM_f > NMMB_EPSQ) {
                adj_cwm[p] += gqc * (1.0 - fi_used) + gqi * fi_used;
                if (!init) adj_fi[p] += (gqi - gqc) * CWM;
            }
        } else {
            const double gcwm = g_cwm_in[p], gfi = g_fi_in[p];
            adj_cwm[p] = 0.0;
            adj_fi[p]  = 0.0;
            const float cwm_n_f = QC_f + QI_f;
            const double cwm_n = QC + QI;
            double d_qc = gcwm, d_qi = gcwm;
            if (cwm_n_f > NMMB_EPSQ) {
                const double inv = 1.0 / cwm_n;
                d_qi += gfi * QC * inv * inv;
                d_qc += -gfi * QI * inv * inv;
            }
            adj_qc[p] += d_qc;
            adj_qi[p] += d_qi;
        }
        break;

    case UW_MODE_WSM6:
        if (init) {
            const double gqc = g_qc_in[p], gqr = g_qr_in[p], gqi = g_qi_in[p];
            adj_qs[p] = 0.0; adj_qg[p] = 0.0;
            adj_qc[p] = 0.0; adj_qr[p] = 0.0; adj_qi[p] = 0.0;
            if (CWM_f > NMMB_EPSQ) {
                const double liqw = (1.0 - FI) * CWM;
                const double g_liqw = gqc * (1.0 - FR) + gqr * FR;
                adj_fr[p]  += (gqr - gqc) * liqw;
                adj_fi[p]  += (gqi - g_liqw) * CWM;
                adj_cwm[p] += g_liqw * (1.0 - FI) + gqi * FI;
            }
        } else {
            // Stage 1: optionally rescale species if !spec
            float qc1_f = QC_f, qr1_f = QR_f, qi1_f = QI_f, qs1_f = QS_f, qg1_f = QG_f;
            double qc1 = QC, qr1 = QR, qi1 = QI, qs1 = QS, qg1 = QG;
            const float oldcwm_f = QC_f + QR_f + QI_f + QS_f + QG_f;
            const double oldcwm = QC + QR + QI + QS + QG;
            if (!spec) {
                if (oldcwm_f > NMMB_EPSQ) {
                    const float fr_f = CWM_f / oldcwm_f;
                    qc1_f = fr_f * QC_f; qr1_f = fr_f * QR_f; qi1_f = fr_f * QI_f;
                    qs1_f = fr_f * QS_f; qg1_f = fr_f * QG_f;
                    const double fr = CWM / oldcwm;
                    qc1 = fr * QC; qr1 = fr * QR; qi1 = fr * QI; qs1 = fr * QS; qg1 = fr * QG;
                } else {
                    qc1_f = qr1_f = qi1_f = qs1_f = qg1_f = 0.0f;
                    qc1 = qr1 = qi1 = qs1 = qg1 = 0.0;
                    if (TT_f < 233.15f) { qi1_f = CWM_f; qi1 = CWM; }
                    else                { qc1_f = CWM_f; qc1 = CWM; }
                }
            }
            // Reverse Stage 2: CWM, F_ICE, F_RAIN, F_RIMEF from (qc1, qr1, qi1, qs1, qg1)
            const double gcwm = g_cwm_in[p], gfi = g_fi_in[p], gfr = g_fr_in[p], gfrim = g_frim_in[p];
            adj_cwm[p] = 0.0; adj_fi[p] = 0.0; adj_fr[p] = 0.0; adj_frim[p] = 0.0;
            const float cwm2_f = qc1_f + qr1_f + qi1_f + qs1_f + qg1_f;
            const double cwm2 = qc1 + qr1 + qi1 + qs1 + qg1;
            double g_qc1 = (spec ? g_qc_in[p] : g_qc_in[p]) + gcwm;
            double g_qr1 = g_qr_in[p] + gcwm;
            double g_qi1 = g_qi_in[p] + gcwm;
            double g_qs1 = g_qs_in[p] + gcwm;
            double g_qg1 = g_qg_in[p] + gcwm;
            if (cwm2_f > NMMB_EPSQ) {
                const double liqw = qi1 + qs1 + qg1;
                const double inv = 1.0 / cwm2;
                const double d_cwm2 = -gfi * liqw * inv * inv;
                g_qc1 += d_cwm2; g_qr1 += d_cwm2;
                g_qi1 += gfi * inv + d_cwm2;
                g_qs1 += gfi * inv + d_cwm2;
                g_qg1 += gfi * inv + d_cwm2;
            }
            if (qr1_f > NMMB_EPSQ) {
                const double s = qc1 + qr1;
                const double inv = 1.0 / s;
                g_qr1 += gfr * qc1 * inv * inv;
                g_qc1 += -gfr * qr1 * inv * inv;
            }
            if (qg1_f > NMMB_EPSQ) {
                const double s = qs1 + qg1;
                const double inv = 1.0 / s;
                const double num = 5.0 * qg1 + qs1;
                g_qg1 += gfrim * (5.0 * s - num) * inv * inv;
                g_qs1 += gfrim * (s - num) * inv * inv;
            }
            if (spec) {
                adj_qc[p] = g_qc1; adj_qr[p] = g_qr1; adj_qi[p] = g_qi1;
                adj_qs[p] = g_qs1; adj_qg[p] = g_qg1;
            } else {
                if (oldcwm_f > NMMB_EPSQ) {
                    const double fr = CWM / oldcwm;
                    const double g_fr = g_qc1 * QC + g_qr1 * QR + g_qi1 * QI + g_qs1 * QS + g_qg1 * QG;
                    adj_cwm[p] += g_fr / oldcwm;
                    const double g_old = -g_fr * fr / oldcwm;
                    adj_qc[p] = g_qc1 * fr + g_old;
                    adj_qr[p] = g_qr1 * fr + g_old;
                    adj_qi[p] = g_qi1 * fr + g_old;
                    adj_qs[p] = g_qs1 * fr + g_old;
                    adj_qg[p] = g_qg1 * fr + g_old;
                } else {
                    adj_qc[p] = 0.0; adj_qr[p] = 0.0; adj_qi[p] = 0.0; adj_qs[p] = 0.0; adj_qg[p] = 0.0;
                    if (TT_f < 233.15f) adj_cwm[p] += g_qi1;
                    else                adj_cwm[p] += g_qc1;
                }
            }
        }
        break;

    case UW_MODE_THOMPSON:
        if (init) {
            const double gqc = g_qc_in[p], gqr = g_qr_in[p], gqi = g_qi_in[p];
            adj_qs[p] = 0.0; adj_qg[p] = 0.0;
            adj_qc[p] = 0.0; adj_qr[p] = 0.0; adj_qi[p] = 0.0;
            if (CWM_f > NMMB_EPSQ) {
                const double liqw = (1.0 - FI) * CWM;
                const double g_liqw = gqc * (1.0 - FR) + gqr * FR;
                adj_fr[p]  += (gqr - gqc) * liqw;
                adj_fi[p]  += (gqi - g_liqw) * CWM;
                adj_cwm[p] += g_liqw * (1.0 - FI) + gqi * FI;
            }
        } else if (spec) {
            const double gcwm = g_cwm_in[p], gfi = g_fi_in[p], gfr = g_fr_in[p], gfrim = g_frim_in[p];
            adj_cwm[p] = 0.0; adj_fi[p] = 0.0; adj_fr[p] = 0.0; adj_frim[p] = 0.0;
            const float cwm_n_f = QC_f + QR_f + QI_f + QS_f + QG_f;
            if (cwm_n_f > NMMB_EPSQ) {
                const double cwm_n = QC + QR + QI + QS + QG;
                double d_qc = gcwm, d_qr = gcwm, d_qi = gcwm, d_qs = gcwm, d_qg = gcwm;
                const float liqw_raw_f = cwm_n_f - QI_f - QS_f - QG_f;
                const float liqw_f = fmaxf(0.f, liqw_raw_f);
                const float fi_raw_f = 1.0f - liqw_f / cwm_n_f;
                if (fi_raw_f > 0.0f) {
                    const double liqw = (liqw_raw_f > 0.0f) ? (cwm_n - QI - QS - QG) : 0.0;
                    const double g_liqw = -gfi / cwm_n;
                    const double g_cwm_fi = gfi * liqw / (cwm_n * cwm_n);
                    d_qc += g_cwm_fi; d_qr += g_cwm_fi; d_qi += g_cwm_fi; d_qs += g_cwm_fi; d_qg += g_cwm_fi;
                    if (liqw_raw_f > 0.0f) {
                        d_qc += g_liqw; d_qr += g_liqw;
                    }
                }
                if (QR_f > NMMB_EPSQ) {
                    const double s = QC + QR;
                    const double inv = 1.0 / s;
                    d_qr += gfr * QC * inv * inv;
                    d_qc += -gfr * QR * inv * inv;
                }
                if (QG_f > NMMB_EPSQ) {
                    const double s = QS + QG;
                    const double inv = 1.0 / s;
                    const double num = 5.0 * QG + QS;
                    d_qg += gfrim * (5.0 * s - num) * inv * inv;
                    d_qs += gfrim * (s - num) * inv * inv;
                }
                adj_qc[p] += d_qc; adj_qr[p] += d_qr; adj_qi[p] += d_qi;
                adj_qs[p] += d_qs; adj_qg[p] += d_qg;
            }
        }
        break;

    default:
        break;
    }
}

// =============================================================================
// 28. rdtemp_apply adjoint
// =============================================================================
#define RD_PI      3.1415926f
#define RD_PI2     (2.0f * RD_PI)
#define RD_DEG2RD  (3.1415926f / 180.0f)
#define RD_OBLIQ   (23.440f * RD_DEG2RD)
#define RD_ZEROJD  2451545.0f
#define RD_GSTC1   24110.54841f
#define RD_GSTC2   8640184.812866f
#define RD_GSTC3   9.3104E-2f
#define RD_GSTC4   -6.2E-6f

__device__ __forceinline__ void ad_rd_month_days(int year, int leap_seen, int* month) {
    const int base[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    for (int k = 0; k < 12; k++) month[k] = base[k];
    if (year % 4 == 0 || leap_seen) month[1] = 29;
}

__device__ __forceinline__ void ad_rd_cal_mon_day(int julday, int julyr, int leap_seen,
                                                  int* jmonth, int* jday) {
    int month[12];
    ad_rd_month_days(julyr, leap_seen, month);
    int itmpday = julday;
    *jmonth = 12; *jday = itmpday;
    for (int i = 0; i < 12; i++) {
        if (itmpday > month[i]) itmpday -= month[i];
        else { *jday = itmpday; *jmonth = i + 1; break; }
    }
}

__device__ __forceinline__ void ad_rd_zenith_header(float times, int ihrst,
                                                    int idat_m, int idat_d, int idat_y,
                                                    int leap_seen,
                                                    float* dec_o, float* hrang_o) {
    int month[12];
    ad_rd_month_days(idat_y, leap_seen, month);
    float day = 0.0f;
    if (idat_m > 1) {
        for (int knt = 1; knt <= idat_m - 1; knt++) day = day + (float)month[knt - 1];
    }
    day = day + (float)(idat_d - 1) + ((float)ihrst + times / 3600.0f) / 24.0f;
    const float dayi = (float)((int)day + 1);
    const float hour = (day - dayi + 1.0f) * 24.0f;
    const float yfctr = 2000.0f - (float)idat_y;
    const int idifyr = idat_y - 2000;
    const float addday = (idifyr < 0) ? (float)(idifyr / 4) : (float)((idifyr + 3) / 4);
    const float startyr = RD_ZEROJD + (float)idifyr * 365.0f + addday - 0.5f;
    const float datjul = startyr + day;
    const float difjd = datjul - RD_ZEROJD;
    const float slonm = (280.460f + 0.9856474f * difjd) * RD_DEG2RD + yfctr * RD_PI2;
    const float anom = (357.528f + 0.9856003f * difjd) * RD_DEG2RD;
    float slon = slonm + (1.915f * sinf(anom) + 0.020f * sinf(2.0f * anom)) * RD_DEG2RD;
    if (slon > RD_PI2) slon = slon - RD_PI2;
    const float dec = asinf(sinf(slon) * sinf(RD_OBLIQ));
    float ra = acosf(cosf(slon) / cosf(dec));
    if (slon > RD_PI) ra = RD_PI2 - ra;
    const float datj0 = startyr + dayi - 1.0f;
    const float tu = (datj0 - 2451545.0f) / 36525.0f;
    const float stim0 = RD_GSTC1 + tu * (RD_GSTC2 + RD_GSTC3 * tu + RD_GSTC4 * tu * tu);
    float sidtim = stim0 / 3600.0f + yfctr * 24.0f + 1.00273791f * hour;
    sidtim = sidtim * 15.0f * RD_DEG2RD;
    if (sidtim < 0.0f) sidtim = sidtim + RD_PI2;
    if (sidtim > RD_PI2) sidtim = sidtim - RD_PI2;
    *dec_o = dec;
    *hrang_o = sidtim - ra;
}

extern "C" __global__ void rdtemp_apply_adj(
    const int ntsd, const float dt,
    const int julday, const int julyr, const int ihrst, const int leap_seen,
    const float* __restrict__ glat, const float* __restrict__ glon,
    const float* __restrict__ czmean,
    const float* __restrict__ rswtt,
    const double* __restrict__ g_czen_in,
    const double* __restrict__ g_t_in,
    double* __restrict__ adj_glat, double* __restrict__ adj_glon,
    double* __restrict__ adj_czen, double* __restrict__ adj_czmean,
    double* __restrict__ adj_rswtt, double* __restrict__ adj_rlwtt,
    const int im, const int jm, const int lm,
    const int* __restrict__ lim, const int JOFF)
{
    COLUMN_IJ(im, jm)
    const bool in_tile = (i0 >= lim[DL_ITS] - 1) && (i0 <= lim[DL_ITE] - 1) &&
                         (j0 + JOFF >= lim[DL_JTS] - 1) && (j0 + JOFF <= lim[DL_JTE] - 1);
    if (!in_tile) return;

    int jmonth, jday;
    ad_rd_cal_mon_day(julday, julyr, leap_seen, &jmonth, &jday);
    const float times = (float)ntsd * dt;
    float dec_f, hrang_f;
    ad_rd_zenith_header(times, ihrst, jmonth, jday, julyr, leap_seen, &dec_f, &hrang_f);

    const size_t ij = IDX2(i0, j0, im);
    const float xlat_f = glat[ij];
    const float xlon_f = glon[ij];
    const float hrlcl_f = hrang_f + xlon_f + RD_PI2;
    const float sinalt_raw_f = sinf(dec_f) * sinf(xlat_f) + cosf(dec_f) * cosf(hrlcl_f) * cosf(xlat_f);
    const bool pos_sun = (sinalt_raw_f >= 0.0f);

    const double dec = (double)dec_f;
    const double xlat = (double)xlat_f;
    const double hrlcl = (double)hrang_f + (double)xlon_f + (double)RD_PI2;
    const double sinalt = pos_sun ? (sin(dec) * sin(xlat) + cos(dec) * cos(hrlcl) * cos(xlat)) : 0.0;
    const float czm_f = czmean[ij];
    const double czm = (double)czm_f;
    const double factr = (czm_f > 0.0f) ? (sinalt / czm) : 0.0;

    double g_factr = 0.0;
    const bool in_b1 = (i0 >= lim[DL_ITS_B1] - 1) && (i0 <= lim[DL_ITE_B1] - 1) &&
                       (j0 + JOFF >= lim[DL_JTS_B1] - 1) && (j0 + JOFF <= lim[DL_JTE_B1] - 1);
    if (in_b1) {
        const double dt_d = (double)dt;
        for (int l0 = 0; l0 < lm; ++l0) {
            const size_t idx = IDX3(i0, j0, l0, im, jm);
            const double gt = g_t_in[idx];
            adj_rswtt[idx] += gt * factr * dt_d;
            adj_rlwtt[idx] += gt * dt_d;
            g_factr += gt * (double)rswtt[idx] * dt_d;
        }
    }

    double g_sinalt = g_czen_in[ij];
    adj_czen[ij] = 0.0;

    if (czm_f > 0.0f) {
        g_sinalt += g_factr / czm;
        adj_czmean[ij] += -g_factr * sinalt / (czm * czm);
    }

    if (pos_sun) {
        adj_glat[ij] += g_sinalt * (sin(dec) * cos(xlat) - cos(dec) * cos(hrlcl) * sin(xlat));
        adj_glon[ij] += g_sinalt * (-cos(dec) * sin(hrlcl) * cos(xlat));
    }
}

// =============================================================================
// 29. h_to_v_tend_3d adjoint (gather-based, no atomicAdd)
// =============================================================================
extern "C" __global__ void h_to_v_tend_3d_adj(
    const int im, const int jm, const int lm, const float delta_t,
    const double* __restrict__ g_array_v,
    double* __restrict__ adj_tend)
{
    POINT_IJL
    if (i0 >= im || j0 >= jm || l0 >= lm) return;
    double s = 0.0;
    for (int da = 0; da <= 1; ++da) {
        for (int db = 0; db <= 1; ++db) {
            const int a = i0 - da, b = j0 - db;
            if (a >= 1 && a <= im - 2 && b >= 1 && b <= jm - 2) {
                s += g_array_v[IDX3(a, b, l0, im, jm)];
            }
        }
    }
    adj_tend[IDX3(i0, j0, l0, im, jm)] += 0.25 * (double)delta_t * s;
}

// =============================================================================
// 30. drv_tqadjust adjoint (per-thread RevVar Wengert tape + deterministic 1D sum)
// =============================================================================
#define TQ_LMAX      64
#define TQ_A2        17.2693882f
#define TQ_A4        35.86f
#define TQ_CP        1004.6f
#define TQ_EPSQ      1.0e-12f
#define TQ_R         287.04f
#define TQ_R_V       461.6f
#define TQ_PSAT      610.78f
#define TQ_TIW       273.15f
#define TQ_XLV       2.5e6f
#define TQ_CAPPA     (TQ_R / TQ_CP)
#define TQ_EP_2      (TQ_R / TQ_R_V)
#define TQ_SUPSAT    0.001f
#define TQ_SUBSAT    (-TQ_SUPSAT)
#define TQ_DTHTHRESH (-0.01f)
#define TQ_TTP       (TQ_TIW + 0.01f)
#define TQ_XLV1      (TQ_XLV / TQ_CP)
#define TQ_XLV2      (TQ_XLV1 * TQ_XLV / TQ_R_V)

__device__ inline RevVar ad_tq_esw(const RevVar& TK, const RevVar& PP) {
    return fminf(RevVar((double)TQ_PSAT) * expf(RevVar((double)TQ_A2) * (TK - (double)TQ_TTP) / (TK - (double)TQ_A4)),
                 RevVar((double)0.99f) * PP);
}

__device__ inline int ad_tq_ss_block(
    const RevVar& TK0, const RevVar& QV0, const RevVar& QCW0,
    const RevVar& PP, float RHgrd,
    RevVar* TKo, RevVar* QVo, RevVar* QCWo)
{
    RevVar TK = TK0, QV = QV0, QCW = QCW0;
    const double rh_ep2 = (double)RHgrd * (double)TQ_EP_2;
    RevVar ESW = ad_tq_esw(TK, PP);
    RevVar QSW = RevVar(rh_ep2) * ESW / (PP - ESW);
    RevVar DQsat = QV - QSW;
    RevVar SSat = DQsat / QSW;
    if (!(SSat.v > (double)TQ_SUPSAT || (QCW.v > (double)TQ_EPSQ && SSat.v < (double)TQ_SUBSAT))) return 0;
    int iter;
    for (iter = 1; iter <= 10; ++iter) {
        RevVar COND = DQsat / (RevVar(1.0) + RevVar((double)TQ_XLV2) * QSW / (TK * TK));
        COND = fmaxf(COND, -QCW);
        TK = TK + RevVar((double)TQ_XLV1) * COND;
        QV = QV - COND;
        QCW = QCW + COND;
        ESW = ad_tq_esw(TK, PP);
        QSW = RevVar(rh_ep2) * ESW / (PP - ESW);
        DQsat = QV - QSW;
        SSat = DQsat / QSW;
        if (SSat.v >= (double)TQ_SUBSAT && SSat.v <= (double)TQ_SUPSAT) break;
        if (SSat.v < (double)TQ_SUBSAT && QCW.v <= (double)TQ_EPSQ) break;
    }
    if (iter <= 10) {
        *TKo = TK; *QVo = QV; *QCWo = QCW;
        return 1;
    }
    return 2;
}

struct TqFrameRev {
    RevVar vT[TQ_LMAX + 2], vQ[TQ_LMAX + 2], vQC[TQ_LMAX + 2];
    RevVar vCW[TQ_LMAX + 2], vFI[TQ_LMAX + 2], vFR[TQ_LMAX + 2];
    RevVar vDSG2[TQ_LMAX + 2], vPDSG1[TQ_LMAX + 2], vPSGML1[TQ_LMAX + 2], vSGML2[TQ_LMAX + 2];
    RevVar Tcol[TQ_LMAX + 2], Pcol[TQ_LMAX + 2], QVcol[TQ_LMAX + 2], QCcol[TQ_LMAX + 2];
    RevVar EXNcol[TQ_LMAX + 2], THcol[TQ_LMAX + 2], DPcol[TQ_LMAX + 2], DTHcol[TQ_LMAX + 2];
    RevVar Fcol[TQ_LMAX + 2];
};

extern "C" __global__ void drv_tqadjust_adj_col(
    const float* __restrict__ T_in, const float* __restrict__ Q_in, const float* __restrict__ QC_in,
    const float* __restrict__ CW_in, const float* __restrict__ F_ICE_in, const float* __restrict__ F_RAIN_in,
    const float* __restrict__ PD_in, const float* __restrict__ DSG2_in,
    const float* __restrict__ PDSG1_in, const float* __restrict__ PSGML1_in,
    const float* __restrict__ SGML2_in,
    const double* __restrict__ g_T_in, const double* __restrict__ g_Q_in, const double* __restrict__ g_QC_in,
    const double* __restrict__ g_CW_in, const double* __restrict__ g_FI_in, const double* __restrict__ g_FR_in,
    double* __restrict__ adj_T, double* __restrict__ adj_Q, double* __restrict__ adj_QC,
    double* __restrict__ adj_CW, double* __restrict__ adj_FI, double* __restrict__ adj_FR,
    double* __restrict__ adj_PD,
    double* __restrict__ buf_1d, // [4, LM, JM, IM]: 0=DSG2, 1=PDSG1, 2=PSGML1, 3=SGML2
    AdTapeNode* __restrict__ tape_nodes,
    double* __restrict__ tape_adjs,
    int* __restrict__ overflow_flag,
    const int cap_per_thread,
    const int SPEC_ADV, const float RHgrd,
    const int IM, const int JM, const int LM,
    TqFrameRev* __restrict__ frame_scratch,
    int tid_base, int tid_count)
{
    // This launch's range of threads (namgpu.ad._buffers.tape_chunks): the tape is held for these only.
    if (_ad_flat_tid() < tid_base || _ad_flat_tid() >= tid_base + tid_count) return;
    COLUMN_IJ(IM, JM)
    const int tid = _ad_flat_tid() - tid_base;
    AdThreadTape tape;
    tape.init(tape_nodes + (size_t)tid * cap_per_thread,
              tape_adjs  + (size_t)tid * cap_per_thread,
              cap_per_thread);
    ad_bind_tape(&tape);

    const size_t c2 = IDX2(i0, j0, IM);
    const size_t vol = (size_t)LM * JM * IM;

    // Leaves
    RevVar vPD = RevVar::input(PD_in[c2]);
    TqFrameRev& _fr = frame_scratch[tid];
    RevVar* vT = _fr.vT; RevVar* vQ = _fr.vQ; RevVar* vQC = _fr.vQC;
    RevVar* vCW = _fr.vCW; RevVar* vFI = _fr.vFI; RevVar* vFR = _fr.vFR;
    RevVar* vDSG2 = _fr.vDSG2; RevVar* vPDSG1 = _fr.vPDSG1; RevVar* vPSGML1 = _fr.vPSGML1; RevVar* vSGML2 = _fr.vSGML2;
    RevVar* Tcol = _fr.Tcol; RevVar* Pcol = _fr.Pcol; RevVar* QVcol = _fr.QVcol; RevVar* QCcol = _fr.QCcol;
    RevVar* EXNcol = _fr.EXNcol; RevVar* THcol = _fr.THcol; RevVar* DPcol = _fr.DPcol; RevVar* DTHcol = _fr.DTHcol;
    RevVar* Fcol = _fr.Fcol;

    const int LM2 = LM - 2;
    const int ITmax = LM / 5;
    int LRFilt = 0;
    int SSFilt = 0;

    for (int K = 1; K <= LM; ++K) {
        const size_t idx = IDX3(i0, j0, K - 1, IM, JM);
        vT[K]  = RevVar::input(T_in[idx]);
        vQ[K]  = RevVar::input(Q_in[idx]);
        if (SPEC_ADV) {
            vQC[K] = RevVar::input(QC_in[idx]);
            QCcol[K] = vQC[K];
        } else {
            vCW[K] = RevVar::input(CW_in[idx]);
            vFI[K] = RevVar::input(F_ICE_in[idx]);
            vFR[K] = RevVar::input(F_RAIN_in[idx]);
            QCcol[K] = vCW[K] * (RevVar(1.0) - vFI[K]) * (RevVar(1.0) - vFR[K]);
        }
        vDSG2[K]   = RevVar::input(DSG2_in[K - 1]);
        vPDSG1[K]  = RevVar::input(PDSG1_in[K - 1]);
        vPSGML1[K] = RevVar::input(PSGML1_in[K - 1]);
        vSGML2[K]  = RevVar::input(SGML2_in[K - 1]);

        Tcol[K]   = vT[K];
        Pcol[K]   = vSGML2[K] * vPD + vPSGML1[K];
        QVcol[K]  = vQ[K] / (RevVar(1.0) - vQ[K]);
        EXNcol[K] = powf(RevVar(1.0e5) / Pcol[K], (double)TQ_CAPPA);
    }

    // SSadj1
    for (int K = 1; K <= LM; ++K) {
        RevVar tk, qv, qcw;
        const int r = ad_tq_ss_block(Tcol[K], QVcol[K], QCcol[K], Pcol[K], RHgrd, &tk, &qv, &qcw);
        if (r != 0) SSFilt = 1;
        if (r == 1) { Tcol[K] = tk; QVcol[K] = qv; QCcol[K] = qcw; }
    }

    for (int K = 1; K <= LM; ++K) THcol[K] = Tcol[K] * EXNcol[K];

    DTHcol[1] = RevVar(1.0);
    for (int K = 2; K <= LM; ++K) DTHcol[K] = THcol[K - 1] - THcol[K];

    int KMIX = 0;
    for (int K = LM2; K >= 2; --K) {
        if (DTHcol[K].v > 0.0) { KMIX = K; break; }
    }

    if (KMIX > 2) {
        int KTOP = 0;
        for (int K = 3; K <= KMIX; ++K) {
            if (DTHcol[K].v < (double)TQ_DTHTHRESH) { KTOP = K - 1; break; }
        }
        if (KTOP > 0) {
            int KBOT = 0;
            for (int K = KMIX; K >= 2; --K) {
                if (DTHcol[K].v < (double)TQ_DTHTHRESH) { KBOT = K; break; }
            }
            int ITRmax = 0;
            if (KBOT > 0) { LRFilt = 1; ITRmax = ITmax; }

            for (int K = 1; K <= LM; ++K) {
                DPcol[K] = vDSG2[K] * vPD + vPDSG1[K];
                Fcol[K] = THcol[K];
            }

            for (int ITER = 1; ITER <= ITRmax; ++ITER) {
                for (int K = KTOP; K <= KBOT; ++K) {
                    if (DTHcol[K].v < (double)TQ_DTHTHRESH) {
                        if (DTHcol[K + 1].v < (double)TQ_DTHTHRESH) {
                            Fcol[K] = (THcol[K - 1] * DPcol[K - 1] + THcol[K] * DPcol[K] + THcol[K + 1] * DPcol[K + 1])
                                      / (DPcol[K - 1] + DPcol[K] + DPcol[K + 1]);
                        } else {
                            Fcol[K] = (THcol[K - 1] * DPcol[K - 1] + THcol[K] * DPcol[K])
                                      / (DPcol[K - 1] + DPcol[K]);
                        }
                    } else if (DTHcol[K + 1].v < (double)TQ_DTHTHRESH) {
                        Fcol[K] = (THcol[K] * DPcol[K] + THcol[K + 1] * DPcol[K + 1])
                                  / (DPcol[K] + DPcol[K + 1]);
                    }
                }
                for (int K = KTOP; K <= KBOT; ++K) THcol[K] = Fcol[K];
                for (int K = KTOP; K <= KBOT; ++K) DTHcol[K] = THcol[K - 1] - THcol[K];

                KTOP = 0;
                for (int K = 3; K <= KMIX; ++K) {
                    if (DTHcol[K].v < (double)TQ_DTHTHRESH) { KTOP = K - 1; break; }
                }
                if (KTOP <= 0) break;
                KBOT = 0;
                for (int K = KMIX; K >= 2; --K) {
                    if (DTHcol[K].v < (double)TQ_DTHTHRESH) { KBOT = K; break; }
                }
            }
            for (int K = 1; K <= LM; ++K) Tcol[K] = THcol[K] / EXNcol[K];
        }
    }

    // SSadj2
    for (int K = 1; K <= LM; ++K) {
        RevVar tk, qv, qcw;
        const int r = ad_tq_ss_block(Tcol[K], QVcol[K], QCcol[K], Pcol[K], RHgrd, &tk, &qv, &qcw);
        if (r != 0) SSFilt = 1;
        if (r == 1) { Tcol[K] = tk; QVcol[K] = qv; QCcol[K] = qcw; }
    }

    // Outputs (default to input leaves if not overwritten)
    RevVar outT[TQ_LMAX + 2], outQ[TQ_LMAX + 2], outQC[TQ_LMAX + 2];
    RevVar outCW[TQ_LMAX + 2], outFI[TQ_LMAX + 2], outFR[TQ_LMAX + 2];
    for (int K = 1; K <= LM; ++K) {
        outT[K] = vT[K];
        outQ[K] = vQ[K];
        if (SPEC_ADV) {
            outQC[K] = vQC[K];
        } else {
            outCW[K] = vCW[K];
            outFI[K] = vFI[K];
            outFR[K] = vFR[K];
        }
    }

    if (LRFilt || SSFilt) {
        for (int K = 1; K <= LM; ++K) outT[K] = Tcol[K];
    }
    if (SSFilt) {
        for (int K = 1; K <= LM; ++K) {
            outQ[K] = QVcol[K] / (RevVar(1.0) + QVcol[K]);
        }
        if (SPEC_ADV) {
            for (int K = 1; K <= LM; ++K) outQC[K] = QCcol[K];
        } else {
            for (int K = 1; K <= LM; ++K) {
                RevVar Qrain = vCW[K] * (RevVar(1.0) - vFI[K]) * vFR[K];
                RevVar Qliq  = QCcol[K] + Qrain;
                RevVar Qice  = vCW[K] * vFI[K];
                outCW[K] = Qliq + Qice;
                if (outCW[K].v > (double)TQ_EPSQ) outFI[K] = Qice / outCW[K];
                if (Qliq.v > (double)TQ_EPSQ)     outFR[K] = Qrain / Qliq;
            }
        }
    }

    // Reverse sweep
    tape.zero_adjs();
    for (int K = 1; K <= LM; ++K) {
        const size_t idx = IDX3(i0, j0, K - 1, IM, JM);
        tape.seed(outT[K].idx, g_T_in[idx]);
        tape.seed(outQ[K].idx, g_Q_in[idx]);
        if (SPEC_ADV) {
            tape.seed(outQC[K].idx, g_QC_in[idx]);
        } else {
            tape.seed(outCW[K].idx, g_CW_in[idx]);
            tape.seed(outFI[K].idx, g_FI_in[idx]);
            tape.seed(outFR[K].idx, g_FR_in[idx]);
        }
    }
    tape.backward();

    // Write back in-place adjoints (REPLACE) and accumulate PD / 1D buffers
    for (int K = 1; K <= LM; ++K) {
        const size_t idx = IDX3(i0, j0, K - 1, IM, JM);
        adj_T[idx] = tape.grad(vT[K].idx);
        adj_Q[idx] = tape.grad(vQ[K].idx);
        if (SPEC_ADV) {
            adj_QC[idx] = tape.grad(vQC[K].idx);
        } else {
            adj_CW[idx] = tape.grad(vCW[K].idx);
            adj_FI[idx] = tape.grad(vFI[K].idx);
            adj_FR[idx] = tape.grad(vFR[K].idx);
        }
        buf_1d[0 * vol + idx] = tape.grad(vDSG2[K].idx);
        buf_1d[1 * vol + idx] = tape.grad(vPDSG1[K].idx);
        buf_1d[2 * vol + idx] = tape.grad(vPSGML1[K].idx);
        buf_1d[3 * vol + idx] = tape.grad(vSGML2[K].idx);
    }
    adj_PD[c2] += tape.grad(vPD.idx);

    if (tape.overflow) atomicOr(overflow_flag, 1);
}

extern "C" __global__ void drv_tqadjust_adj_1d(
    const int IM, const int JM, const int LM,
    const double* __restrict__ buf_1d,
    double* __restrict__ adj_DSG2,
    double* __restrict__ adj_PDSG1,
    double* __restrict__ adj_PSGML1,
    double* __restrict__ adj_SGML2)
{
    const int l0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (l0 >= LM) return;
    const size_t vol = (size_t)LM * JM * IM;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (int j0 = 0; j0 < JM; ++j0) {
        for (int i0 = 0; i0 < IM; ++i0) {
            const size_t idx = IDX3(i0, j0, l0, IM, JM);
            s0 += buf_1d[0 * vol + idx];
            s1 += buf_1d[1 * vol + idx];
            s2 += buf_1d[2 * vol + idx];
            s3 += buf_1d[3 * vol + idx];
        }
    }
    adj_DSG2[l0]   += s0;
    adj_PDSG1[l0]  += s1;
    adj_PSGML1[l0] += s2;
    adj_SGML2[l0]  += s3;
}
