// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family boundary_layer.
// Derived from the forward kernels in namgpu/kernels/ (phys_sfclayrev.cu, phys_turbl_driver.cu, phys_ysu_column.cu, phys_ysu_glue.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB turbulence driver), a US Government work; YSU and the revised MM5 surface layer of WRF v4.6.1, under the WRF public-domain statement; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// exact reverse-mode adjoint kernels for phys_ysu_glue.cu
// Bitwise deterministic (zero atomicAdd), FP64 cotangents, exact written-index semantics.
#include "nmmb_common.cuh"

__device__ __forceinline__ double sym_gt_weight(double a, double b) {
    if (a > b) return 1.0;
    if (a < b) return 0.0;
    return 0.5;
}

// ---------------------------------------------------------------------------------------------
// 16. sfclayrev_in_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void sfclayrev_in_adj(
    const float* __restrict__ Q,
    double* __restrict__ adj_Q,
    double* __restrict__ adj_QV1,
    double* __restrict__ adj_LAKE,
    const int im, const int jm, const int lm)
{
    COLUMN_IJ(im, jm)
    const size_t c2 = IDX2(i0, j0, im);
    const size_t c3 = IDX3(i0, j0, lm - 1, im, jm);
    const double denom = 1.0 - (double)Q[c3];
    adj_Q[c3] += adj_QV1[c2] / (denom * denom);
    adj_QV1[c2] = 0.0;
    adj_LAKE[c2] = 0.0;
}

// ---------------------------------------------------------------------------------------------
// 17a. sfclayrev_znt_tbl_adj: deterministic reduction into Z0TBL[0..nlus-1] (no atomicAdd)
//      Runs BEFORE sfclayrev_znt_col_adj zeroes adj_ZNT.
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void sfclayrev_znt_tbl_adj(
    const int* __restrict__ IVGTYP,
    const float* __restrict__ XLAND,
    const double* __restrict__ adj_ZNT,
    double* __restrict__ adj_Z0TBL,
    const int nlus, const int im, const int jm)
{
    const int vt = blockIdx.x * blockDim.x + threadIdx.x;
    if (vt >= nlus) return;
    double acc = 0.0;
    const int n = im * jm;
    for (int c2 = 0; c2 < n; ++c2) {
        if (XLAND[c2] < 1.5f) {
            const int v = min(max(IVGTYP[c2], 1), nlus) - 1;
            if (v == vt) acc += adj_ZNT[c2];
        }
    }
    adj_Z0TBL[vt] += acc;
}

// ---------------------------------------------------------------------------------------------
// 17b. sfclayrev_znt_col_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void sfclayrev_znt_col_adj(
    const float* __restrict__ XLAND,
    double* __restrict__ adj_Z0,
    double* __restrict__ adj_ZNT,
    const int im, const int jm)
{
    COLUMN_IJ(im, jm)
    const size_t c2 = IDX2(i0, j0, im);
    if (XLAND[c2] >= 1.5f) {
        adj_Z0[c2] += adj_ZNT[c2];
    }
    adj_ZNT[c2] = 0.0;
}

// ---------------------------------------------------------------------------------------------
// 18. sfclayrev_znt_back_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void sfclayrev_znt_back_adj(
    const float* __restrict__ XLAND,
    double* __restrict__ adj_ZNT,
    double* __restrict__ adj_Z0,
    const int im, const int jm)
{
    COLUMN_IJ(im, jm)
    const size_t c2 = IDX2(i0, j0, im);
    if (XLAND[c2] >= 1.5f) {
        adj_ZNT[c2] += adj_Z0[c2];
        adj_Z0[c2] = 0.0;
    }
}

// ---------------------------------------------------------------------------------------------
// 19. sfclayrev_out_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void sfclayrev_out_adj(
    const float* __restrict__ UST,
    const float* __restrict__ WSPD,
    double* __restrict__ adj_SL_HFX,
    double* __restrict__ adj_SL_QFX,
    double* __restrict__ adj_CHS,
    double* __restrict__ adj_UST,
    double* __restrict__ adj_WSPD,
    double* __restrict__ adj_TWBS,
    double* __restrict__ adj_QWBS,
    double* __restrict__ adj_AKHS,
    double* __restrict__ adj_AKMS,
    const int im, const int jm)
{
    COLUMN_IJ(im, jm)
    if (!(i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2)) return;
    const size_t c2 = IDX2(i0, j0, im);

    adj_SL_HFX[c2] += adj_TWBS[c2]; adj_TWBS[c2] = 0.0;
    adj_SL_QFX[c2] += adj_QWBS[c2]; adj_QWBS[c2] = 0.0;
    adj_CHS[c2]    += adj_AKHS[c2]; adj_AKHS[c2] = 0.0;

    const double u = (double)UST[c2];
    const double wspd_raw = (double)WSPD[c2];
    const double w = (wspd_raw > 0.1) ? wspd_raw : 0.1;
    const double g_akms = adj_AKMS[c2];
    adj_UST[c2] += g_akms * (2.0 * u / w);
    adj_WSPD[c2] += g_akms * (-u * u / (w * w)) * sym_gt_weight(wspd_raw, 0.1);
    adj_AKMS[c2] = 0.0;
}

// ---------------------------------------------------------------------------------------------
// 20. sfclayrev_diag_adj
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void sfclayrev_diag_adj(
    const float* __restrict__ TH2X,
    const float* __restrict__ Q2X,
    const float* __restrict__ TH,
    const float* __restrict__ Q,
    const float* __restrict__ DZ,
    double* __restrict__ adj_TH2X,
    double* __restrict__ adj_Q2X,
    double* __restrict__ adj_PHINT,
    double* __restrict__ adj_TH,
    double* __restrict__ adj_Q,
    double* __restrict__ adj_DZ,
    double* __restrict__ adj_TWBS,
    double* __restrict__ adj_QWBS,
    double* __restrict__ adj_TSHLTR,
    double* __restrict__ adj_QSHLTR,
    double* __restrict__ adj_PSHLTR,
    double* __restrict__ adj_TH10,
    double* __restrict__ adj_Q10,
    double* __restrict__ adj_SL_HFX,
    double* __restrict__ adj_SL_QFX,
    const int im, const int jm, const int lm)
{
    COLUMN_IJ(im, jm)
    const int b1 = (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2);
    const size_t c2 = IDX2(i0, j0, im);

    adj_TWBS[c2] += adj_SL_HFX[c2]; adj_SL_HFX[c2] = 0.0;
    adj_QWBS[c2] += adj_SL_QFX[c2]; adj_SL_QFX[c2] = 0.0;
    if (!b1) return;

    const size_t k1 = IDX3(i0, j0, lm - 1, im, jm);
    const double qlow = (double)Q[k1];
    const double r2 = (double)Q2X[c2];
    const double q2 = (r2 > 0.0) ? (r2 / (1.0 + r2)) : qlow;
    const double th2 = (double)TH2X[c2];
    const double za = 0.5 * (double)DZ[k1];

    double w = 1.0;
    double dw_dza = 0.0;
    if (za > 2.0) {
        const double raw = 8.0 / (za - 2.0);
        if (raw <= 0.0) {
            w = 0.0;
        } else if (raw >= 1.0) {
            w = 1.0;
            if (raw == 1.0) dw_dza = 0.5 * (-8.0 / ((za - 2.0) * (za - 2.0)));
        } else {
            w = raw;
            dw_dza = -8.0 / ((za - 2.0) * (za - 2.0));
        }
    }

    const double g_th10 = adj_TH10[c2];
    const double g_q10 = adj_Q10[c2];
    const double g_th2 = adj_TSHLTR[c2] + g_th10 * (1.0 - w);
    const double g_q2 = adj_QSHLTR[c2] + g_q10 * (1.0 - w);
    double g_qlow = g_q10 * w;
    const double g_w = g_th10 * ((double)TH[k1] - th2) + g_q10 * (qlow - q2);

    adj_TH[k1] += g_th10 * w;
    if (dw_dza != 0.0) {
        adj_DZ[k1] += 0.5 * g_w * dw_dza;
    }
    adj_PHINT[IDX3(i0, j0, lm, im, jm)] += adj_PSHLTR[c2];
    adj_TH2X[c2] += g_th2;
    if (r2 > 0.0) {
        const double d = 1.0 + r2;
        adj_Q2X[c2] += g_q2 / (d * d);
    } else {
        g_qlow += g_q2;
    }
    adj_Q[k1] += g_qlow;

    adj_TSHLTR[c2] = 0.0;
    adj_QSHLTR[c2] = 0.0;
    adj_PSHLTR[c2] = 0.0;
    adj_TH10[c2] = 0.0;
    adj_Q10[c2] = 0.0;
}
