// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// RRTMG radiation: Copyright (c) 2002-2020, Atmospheric and Environmental Research, Inc. (AER).
// BSD-3-Clause; see NOTICE. NCEP's modifications (NMMB RRTM package, NAM nam.v4.2.11) are US
// Government work (NOAA/NCEP/EMC). The WOOF-NAM port of this file is Apache-2.0.
// Short-wave spcvrtc over (column, spectral band) in ONE launch: experimental, NAMGPU_FAST_KERNELS=1 only.
// phys_rrtm_sw_spcvrtc.py compiles this after the tree's single-g-point source (kernels/phys_rrtm_sw_spcvrtc.cu,
// its kernel renamed swc_one_gpoint), as rrtm_sw_spcvrtc_band.cuh is compiled.
//
// rrtm_sw_spcvrtc_bands   one thread per (column, band b = blockIdx.y): the band's g-points in the released order
//                         through the released single-g-point routine (first_g = last_g = 0). Every output the
//                         routine accumulates is per band (fxupc, fxdnc, fxup0, fxdn0 at the band's index) except the
//                         four surface components sfbmc, sfdfc, sfbm0, sfdf0, which every g-point adds into; for those
//                         each g-point gets its own zeroed [2, JM, IM] slice (gs* + (jg - 1) * 2 * N).
// rrtm_sw_spcvrtc_finish  one thread per column: the four surface components summed over g-points 1..112 in order
//                         from zero (the released sequence of additions: a g-point that added nothing adds +0, which
//                         leaves a sum that starts at +0 unchanged), then the released last-g-point section.
// The caller zeroes fxupc .. fxdn0 and the gs* slices first (the released first g-point zeroes the same words).
#define SWB_NBANDS 14
__constant__ int SWB_NG[SWB_NBANDS]  = {6, 12, 8, 8, 10, 10, 2, 10, 8, 6, 6, 8, 6, 12};   // bands 16..29
__constant__ int SWB_IBD[SWB_NBANDS] = {1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 2, 2, 2, 1};      // idxsfc(16..29)

extern "C" __global__ void rrtm_sw_spcvrtc_bands(
    const float* ssolar, const float* cosz, const float* sntz, const float* albbm,
    const float* albdf, const float* cldfrc, const float* cf1, const float* cf0,
    const float* taug, const float* taur, const float* tauae, const float* ssaae,
    const float* asyae, const float* taucw, const float* ssacw, const float* asycw,
    const float* exp_tbl, float* fxupc, float* fxdnc, float* fxup0, float* fxdn0,
    float* ftoadc, float* ftoauc, float* ftoau0, float* fsfcuc, float* fsfcu0,
    float* fsfcdc, float* fsfcd0, float* gsfbmc, float* gsfdfc, float* gsfbm0,
    float* gsfdf0, float* suvbfc, float* suvbf0, const float* sfluxzen,
    int nlay, int nlp1, int jm, int im, int iswmode)
{
    const int b = blockIdx.y;
    if (b >= SWB_NBANDS) return;
    int jg0 = 1;
    for (int q = 0; q < b; ++q) jg0 += SWB_NG[q];
    const size_t stride = (size_t) nlay * jm * im;        // one g-point (or one band) plane set
    const size_t s2 = (size_t) 2 * jm * im;               // one g-point's surface-component slice
    const size_t ob = stride * b;                         // band b of the [14, nlay, jm, im] optics
    for (int g = 0; g < SWB_NG[b]; ++g) {
        const int jg = jg0 + g;
        const size_t og = stride * (jg - 1);
        const size_t os = s2 * (jg - 1);
        swc_one_gpoint(
            ssolar, cosz, sntz, albbm, albdf, cldfrc, cf1, cf0, taug + og, taur + og,
            tauae + ob, ssaae + ob, asyae + ob, taucw + ob, ssacw + ob, asycw + ob, exp_tbl,
            fxupc, fxdnc, fxup0, fxdn0, ftoadc, ftoauc, ftoau0, fsfcuc, fsfcu0,
            fsfcdc, fsfcd0, gsfbmc + os, gsfdfc + os, gsfbm0 + os, gsfdf0 + os, suvbfc, suvbf0, sfluxzen,
            jg, b + 1, SWB_IBD[b], 0, 0, nlay, nlp1, jm, im, iswmode);
    }
}

extern "C" __global__ void rrtm_sw_spcvrtc_finish(
    const float* cf1, const float* cf0,
    float* fxupc, float* fxdnc, const float* fxup0, const float* fxdn0,
    float* ftoadc, float* ftoauc, float* ftoau0, float* fsfcuc, float* fsfcu0,
    float* fsfcdc, float* fsfcd0, float* sfbmc, float* sfdfc, float* sfbm0,
    float* sfdf0, float* suvbfc, float* suvbf0,
    const float* gsfbmc, const float* gsfdfc, const float* gsfbm0, const float* gsfdf0,
    int ngpt, int nlay, int nlp1, int JM, int IM)
{
    COLUMN_IJ(IM, JM)
    if (nlay > SWC_NLAY_MAX) return;
    const int c2 = IDX2(i0, j0, IM);
    const size_t N = (size_t) JM * IM;
    const float cf1v = cf1[c2];
    const float cf0v = cf0[c2];

    // the four surface components, g-points in order from zero (released: zeroed at g 1, then += per g-point)
    for (int n = 0; n < 2; ++n) {
        const size_t q = IDX3(i0, j0, n, IM, JM);
        float a = 0.0f, bb = 0.0f, c = 0.0f, d = 0.0f;
        for (int g = 0; g < ngpt; ++g) {
            const size_t p = (size_t) g * 2 * N + q;
            a = a + gsfbmc[p];
            bb = bb + gsfdfc[p];
            c = c + gsfbm0[p];
            d = d + gsfdf0[p];
        }
        sfbmc[q] = a;
        sfdfc[q] = bb;
        sfbm0[q] = c;
        sfdf0[q] = d;
    }

    // ---- released last g-point section (phys_rrtm_sw_spcvrtc.cu "if (last_g)"), statement for statement
    {
        float s_adc = 0.0f, s_au0 = 0.0f, s_su0 = 0.0f, s_sd0 = 0.0f;
        for (int ib = 0; ib < SWC_NBDSW; ++ib) {
            s_adc = s_adc + fxdn0[IDX4(i0, j0, nlp1 - 1, ib, IM, JM, nlp1)];
            s_au0 = s_au0 + fxup0[IDX4(i0, j0, nlp1 - 1, ib, IM, JM, nlp1)];
            s_su0 = s_su0 + fxup0[IDX4(i0, j0, 0, ib, IM, JM, nlp1)];
            s_sd0 = s_sd0 + fxdn0[IDX4(i0, j0, 0, ib, IM, JM, nlp1)];
        }
        ftoadc[c2] = s_adc;
        ftoau0[c2] = s_au0;
        fsfcu0[c2] = s_su0;
        fsfcd0[c2] = s_sd0;

        suvbf0[c2] = fxdn0[IDX4(i0, j0, 0, SWC_IBUV0, IM, JM, nlp1)];
        suvbfc[c2] = suvbf0[c2];

        if (cf1v <= SWC_EPS) {
            for (int ib = 0; ib < SWC_NBDSW; ++ib) {
                for (int k = 0; k < nlp1; ++k) {
                    const size_t q = IDX4(i0, j0, k, ib, IM, JM, nlp1);
                    fxupc[q] = fxup0[q];
                    fxdnc[q] = fxdn0[q];
                }
            }
            ftoauc[c2] = ftoau0[c2];
            fsfcuc[c2] = fsfcu0[c2];
            fsfcdc[c2] = fsfcd0[c2];
            sfbmc[IDX3(i0, j0, 0, IM, JM)] = sfbm0[IDX3(i0, j0, 0, IM, JM)];
            sfdfc[IDX3(i0, j0, 0, IM, JM)] = sfdf0[IDX3(i0, j0, 0, IM, JM)];
            sfbmc[IDX3(i0, j0, 1, IM, JM)] = sfbm0[IDX3(i0, j0, 1, IM, JM)];
            sfdfc[IDX3(i0, j0, 1, IM, JM)] = sfdf0[IDX3(i0, j0, 1, IM, JM)];
        } else {
            for (int ib = 0; ib < SWC_NBDSW; ++ib) {
                for (int k = 0; k < nlp1; ++k) {
                    const size_t q = IDX4(i0, j0, k, ib, IM, JM, nlp1);
                    fxupc[q] = cf1v * fxupc[q] + cf0v * fxup0[q];
                    fxdnc[q] = cf1v * fxdnc[q] + cf0v * fxdn0[q];
                }
            }
            float t_au = 0.0f, t_su = 0.0f, t_sd = 0.0f;
            for (int ib = 0; ib < SWC_NBDSW; ++ib) {
                t_au = t_au + fxupc[IDX4(i0, j0, nlp1 - 1, ib, IM, JM, nlp1)];
                t_su = t_su + fxupc[IDX4(i0, j0, 0, ib, IM, JM, nlp1)];
                t_sd = t_sd + fxdnc[IDX4(i0, j0, 0, ib, IM, JM, nlp1)];
            }
            ftoauc[c2] = t_au;
            fsfcuc[c2] = t_su;
            fsfcdc[c2] = t_sd;
            suvbfc[c2] = fxdnc[IDX4(i0, j0, 0, SWC_IBUV0, IM, JM, nlp1)];
            {
                const size_t q1 = IDX3(i0, j0, 0, IM, JM);
                const size_t q2 = IDX3(i0, j0, 1, IM, JM);
                sfbmc[q1] = cf1v * sfbmc[q1] + cf0v * sfbm0[q1];
                sfbmc[q2] = cf1v * sfbmc[q2] + cf0v * sfbm0[q2];
                sfdfc[q1] = cf1v * sfdfc[q1] + cf0v * sfdf0[q1];
                sfdfc[q2] = cf1v * sfdfc[q2] + cf0v * sfdf0[q2];
            }
        }
    }
}
