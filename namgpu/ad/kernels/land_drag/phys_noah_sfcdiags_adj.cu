// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family land_drag.
// Derived from the forward kernels in namgpu/kernels/ (phys_gwd_driver.cu, phys_noah_driver.cu, phys_noah_sfcdiags.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB Noah land surface and gravity-wave drag drivers), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// exact reverse-mode adjoint of phys_noah_sfcdiags.cu
#ifndef __CUDACC_RTC__
#include <math.h>
#endif
#include "nmmb_common.cuh"

extern "C" __global__ void phys_noah_sfcdiags_adj(
    // Forward inputs (FP32)
    const float* __restrict__ HFX,
    const float* __restrict__ QFX,
    const float* __restrict__ TSK,
    const float* __restrict__ QSFC,
    const float* __restrict__ CHS2,
    const float* __restrict__ CQS2,
    const float* __restrict__ PSFC,
    // Adjoints (FP64)
    double* __restrict__ adj_HFX,
    double* __restrict__ adj_QFX,
    double* __restrict__ adj_TSK,
    double* __restrict__ adj_QSFC,
    double* __restrict__ adj_CHS2,
    double* __restrict__ adj_CQS2,
    double* __restrict__ adj_PSFC,
    double* __restrict__ adj_T2,
    double* __restrict__ adj_TH2,
    double* __restrict__ adj_Q2,
    // Forward scalars
    const float cp,
    const float r_d,
    const float rovcp,
    const int its, const int ite,
    const int jts, const int jte,
    const int im, const int jm)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 < its - 1 || i0 > ite - 1) return;
    if (j0 < jts - 1 || j0 > jte - 1) return;
    if (i0 >= im || j0 >= jm) return;

    const size_t p = IDX2(i0, j0, im);

    // Read output cotangents and no pure outputs at written index p
    const double g_t2_in  = adj_T2[p];
    const double g_th2_in = adj_TH2[p];
    const double g_q2_in  = adj_Q2[p];
    adj_T2[p]  = 0.0;
    adj_TH2[p] = 0.0;
    adj_Q2[p]  = 0.0;

    if (g_t2_in == 0.0 && g_th2_in == 0.0 && g_q2_in == 0.0) return;

    const double psfc    = (double)PSFC[p];
    const double tsk     = (double)TSK[p];
    const double d_cp    = (double)cp;
    const double d_rd    = (double)r_d;
    const double d_rovcp = (double)rovcp;
    const double rho     = psfc / (d_rd * tsk);

    const float chs2_f = CHS2[p];
    const float cqs2_f = CQS2[p];
    const double chs2  = (double)chs2_f;
    const double cqs2  = (double)cqs2_f;
    const double hfx   = (double)HFX[p];
    const double qfx   = (double)QFX[p];

    const double t2v = (chs2_f < 1.0e-5f) ? tsk : (tsk - hfx / (rho * d_cp * chs2));

    double g_hfx = 0.0, g_qfx = 0.0, g_tsk = 0.0, g_qsfc = 0.0;
    double g_chs2 = 0.0, g_cqs2 = 0.0, g_psfc = 0.0, g_rho = 0.0;

    // 1. Reverse TH2 = t2v * pow(1e5 / psfc, rovcp)
    const double pfac  = pow(1.0e5 / psfc, d_rovcp);
    const double g_t2v = g_t2_in + g_th2_in * pfac;
    g_psfc += g_th2_in * t2v * (-d_rovcp / psfc) * pfac;

    // 2. Reverse T2
    if (chs2_f < 1.0e-5f) {
        g_tsk += g_t2v;
    } else {
        g_tsk += g_t2v;
        const double denom = rho * d_cp * chs2;
        const double term  = hfx / denom;
        g_hfx  += -g_t2v / denom;
        g_rho  +=  g_t2v * term / rho;
        g_chs2 +=  g_t2v * term / chs2;
    }

    // 3. Reverse Q2
    if (cqs2_f < 1.0e-5f) {
        g_qsfc += g_q2_in;
    } else {
        g_qsfc += g_q2_in;
        const double denom = rho * cqs2;
        const double term  = qfx / denom;
        g_qfx  += -g_q2_in / denom;
        g_rho  +=  g_q2_in * term / rho;
        g_cqs2 +=  g_q2_in * term / cqs2;
    }

    // 4. Reverse rho = psfc / (r_d * tsk)
    g_psfc +=  g_rho / (d_rd * tsk);
    g_tsk  += -g_rho * rho / tsk;

    adj_HFX[p]  += g_hfx;
    adj_QFX[p]  += g_qfx;
    adj_TSK[p]  += g_tsk;
    adj_QSFC[p] += g_qsfc;
    adj_CHS2[p] += g_chs2;
    adj_CQS2[p] += g_cqs2;
    adj_PSFC[p] += g_psfc;
}
