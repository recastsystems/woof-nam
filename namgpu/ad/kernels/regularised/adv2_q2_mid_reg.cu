// woof-nam (namgpu.ad): optional regularised tangent-linear and adjoint of ADV2 tracer sqrt setup (experimental, off by default).
// Derived from the forward kernel namgpu/kernels/dyn_adv2_q2_mid.cu and from the hand-written adjoint
// namgpu/ad/kernels/advection/adj_adv2_mono.cu, which it equals when sqrt_floor == 0.
// Forward lineage: NOAA/NCEP NAM (NMMB dynamics), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// One source, two builds: the adjoint by default, the tangent-linear with -DAD_TL_MODE.
// sqrt_floor <= 0 leaves the derivative floor off; the session then uses the plain adjoint, not this file.
// When sqrt_floor > 0, the derivative of s1 = sqrt(s) uses 0.5 / sqrt(max(s, sqrt_floor)), keeping the exact
// derivative wherever s >= sqrt_floor while bounding the 1 / (2 * sqrt(s)) singularity at near-zero cloud edges.
#include "reg_ad_shim.cuh"
#include "nmmb_common.cuh"

#define ADV2_EPSQ 1.0e-20f
#define A2_LMAX   128

extern "C" __global__ void adv2_q2_mid_col_reg(
    const int IM, const int JM, const int LM,
    const int kss, const int kse, const int indx_q2,
    const float* __restrict__ epsq2,
    const float* __restrict__ s,
    double* __restrict__ aux_epsq2,  // AD: scratch [LM, JM, IM]; TL: input tangent d_epsq2 [LM] (may be null)
    double* __restrict__ d_s,
    double* __restrict__ d_s1,
    double* __restrict__ d_pd,
    double* __restrict__ d_pdo,
    double* __restrict__ d_pdop,
    const double sqrt_floor)
{
    COLUMN_IJ(IM, JM)

    float s_in[A2_LMAX], s_p1[A2_LMAX], s_p2[A2_LMAX];

#ifdef AD_TL_MODE
    double t_s1_tmp[A2_LMAX], t_s2[A2_LMAX];

    for (int ks = kss; ks <= kse; ++ks) {
        const int n0 = ks - 1;
        // (1) s_p1 = fmaxf(s_in, ADV2_EPSQ)
        for (int l0 = 0; l0 < LM; ++l0) {
            const size_t c = IDX4(i0, j0, l0, n0, IM, JM, LM);
            s_in[l0] = s[c];
            s_p1[l0] = fmaxf(s_in[l0], ADV2_EPSQ);
            s_p2[l0] = s_p1[l0];
            const double w = (s_in[l0] > ADV2_EPSQ) ? 1.0 : ((s_in[l0] < ADV2_EPSQ) ? 0.0 : 0.5);
            t_s1_tmp[l0] = (d_s ? d_s[c] : 0.0) * w;
        }
        // (2) Q2 interface -> midlayer
        if (ks == indx_q2) {
            for (int L0 = LM - 1; L0 >= 1; --L0) {
                const float avg = (s_p1[L0] + s_p1[L0 - 1]) * 0.5f;
                const float fl  = (epsq2[L0] + epsq2[L0 - 1]) * 0.5f;
                s_p2[L0] = fmaxf(avg, fl);
                const double w_avg = (avg > fl) ? 1.0 : ((avg < fl) ? 0.0 : 0.5);
                const double w_fl  = 1.0 - w_avg;
                const double te0 = aux_epsq2 ? aux_epsq2[L0] : 0.0;
                const double te1 = aux_epsq2 ? aux_epsq2[L0 - 1] : 0.0;
                t_s2[L0] = w_avg * 0.5 * (t_s1_tmp[L0] + t_s1_tmp[L0 - 1]) + w_fl * 0.5 * (te0 + te1);
            }
            {
                const float avg = (s_p1[0] + epsq2[0]) * 0.5f;
                const float fl  = epsq2[0];
                s_p2[0] = fmaxf(avg, fl);
                const double w_avg = (avg > fl) ? 1.0 : ((avg < fl) ? 0.0 : 0.5);
                const double w_fl  = 1.0 - w_avg;
                const double te0 = aux_epsq2 ? aux_epsq2[0] : 0.0;
                t_s2[0] = w_avg * 0.5 * (t_s1_tmp[0] + te0) + w_fl * te0;
            }
        } else {
            for (int l0 = 0; l0 < LM; ++l0) t_s2[l0] = t_s1_tmp[l0];
        }
        // (3) s_out = s_p2, s1 = sqrt(s_p2) with floored derivative 0.5 / sqrt(max(s_p2, sqrt_floor))
        for (int l0 = 0; l0 < LM; ++l0) {
            const size_t c = IDX4(i0, j0, l0, n0, IM, JM, LM);
            if (d_s) d_s[c] = t_s2[l0];
            if (d_s1) {
                const double sq = sqrt(fmax((double)s_p2[l0], sqrt_floor));
                d_s1[c] = (sq > 0.0) ? t_s2[l0] * (0.5 / sq) : 0.0;
            }
        }
    }

    // (4) pdop = (pd + pdo) * 0.5
    if (d_pdop) {
        const size_t c2 = IDX2(i0, j0, IM);
        const double tpd  = d_pd  ? d_pd[c2]  : 0.0;
        const double tpdo = d_pdo ? d_pdo[c2] : 0.0;
        d_pdop[c2] = 0.5 * (tpd + tpdo);
    }
#else
    // (4) pdop = (pd + pdo) * 0.5
    if (d_pdop) {
        const size_t c2 = IDX2(i0, j0, IM);
        const double g_pdop = d_pdop[c2];
        d_pdop[c2] = 0.0;
        if (d_pd)  d_pd[c2]  += 0.5 * g_pdop;
        if (d_pdo) d_pdo[c2] += 0.5 * g_pdop;
    }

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

        // Reverse (3): s1 = sqrt(s_p2) with floored derivative 0.5 / sqrt(max(s_p2, sqrt_floor))
        for (int l0 = 0; l0 < LM; ++l0) {
            const size_t c = IDX4(i0, j0, l0, n0, IM, JM, LM);
            const double gs1 = d_s1 ? d_s1[c] : 0.0;
            if (d_s1) d_s1[c] = 0.0;
            const double gs_out = d_s ? d_s[c] : 0.0;
            const double sq = sqrt(fmax((double)s_p2[l0], sqrt_floor));
            g_s2[l0] = gs_out + ((sq > 0.0) ? gs1 * (0.5 / sq) : 0.0);
            g_s1_tmp[l0] = 0.0;
        }

        // Reverse (2): Q2 interface->midlayer
        if (ks == indx_q2) {
            {
                const float avg = (s_p1[0] + epsq2[0]) * 0.5f;
                const float fl  = epsq2[0];
                const double w_avg = (avg > fl) ? 1.0 : ((avg < fl) ? 0.0 : 0.5);
                const double w_fl  = 1.0 - w_avg;
                g_s1_tmp[0] += g_s2[0] * w_avg * 0.5;
                if (aux_epsq2) aux_epsq2[IDX3(i0, j0, 0, IM, JM)] += g_s2[0] * (w_avg * 0.5 + w_fl);
            }
            for (int L0 = 1; L0 < LM; ++L0) {
                const float avg = (s_p1[L0] + s_p1[L0 - 1]) * 0.5f;
                const float fl  = (epsq2[L0] + epsq2[L0 - 1]) * 0.5f;
                const double w_avg = (avg > fl) ? 1.0 : ((avg < fl) ? 0.0 : 0.5);
                const double w_fl  = 1.0 - w_avg;
                g_s1_tmp[L0]     += g_s2[L0] * w_avg * 0.5;
                g_s1_tmp[L0 - 1] += g_s2[L0] * w_avg * 0.5;
                if (aux_epsq2) {
                    aux_epsq2[IDX3(i0, j0, L0,     IM, JM)] += g_s2[L0] * w_fl * 0.5;
                    aux_epsq2[IDX3(i0, j0, L0 - 1, IM, JM)] += g_s2[L0] * w_fl * 0.5;
                }
            }
        } else {
            for (int l0 = 0; l0 < LM; ++l0) g_s1_tmp[l0] = g_s2[l0];
        }

        // Reverse (1): s_p1 = fmaxf(s_in, ADV2_EPSQ)
        if (d_s) {
            for (int l0 = 0; l0 < LM; ++l0) {
                const size_t c = IDX4(i0, j0, l0, n0, IM, JM, LM);
                const double w = (s_in[l0] > ADV2_EPSQ) ? 1.0 : ((s_in[l0] < ADV2_EPSQ) ? 0.0 : 0.5);
                d_s[c] = g_s1_tmp[l0] * w;
            }
        }
    }
#endif
}
