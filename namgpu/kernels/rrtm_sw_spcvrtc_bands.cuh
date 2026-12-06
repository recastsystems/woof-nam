#ifdef NAMGPU_FAST_MATH
// rrtm_sw_spcvrtc_bands.cuh, binary32 variant (NAMGPU_FAST_MATH=1, experimental, off by default):
// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// RRTMG radiation: Copyright (c) 2002-2020, Atmospheric and Environmental Research, Inc. (AER).
// BSD-3-Clause; see NOTICE. NCEP's modifications (NMMB RRTM package, NAM nam.v4.2.11) are US
// Government work (NOAA/NCEP/EMC). The WOOF-NAM port of this file is Apache-2.0.
//
#define SWB_NBANDS 14
__constant__ int SWB_NG[SWB_NBANDS]  = {6, 12, 8, 8, 10, 10, 2, 10, 8, 6, 6, 8, 6, 12};   // bands 16..29
__constant__ int SWB_IBD[SWB_NBANDS] = {1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 2, 2, 2, 1};      // idxsfc(16..29)


__device__ __forceinline__ float swb_swflux_accum(
    const float* zrefb, const float* zrefd, const float* ztrab, const float* ztrad,
    const float* zldbt, const float* ztdbt,
    const int nlay, const int nlp1,
    const float zsolar, const bool first_g,
    float* __restrict__ fxup, float* __restrict__ fxdn,
    const size_t b_out_off, const size_t N)
{
    float zrupb[SWC_LP], zrupd[SWC_LP];
    zrupb[1] = zrefb[1];
    zrupd[1] = zrefd[1];
    for (int k = 1; k <= nlay; ++k) {
        const int kp = k + 1;
#ifdef NAMGPU_KERNEL_GUARDS
        const float zden0 = 1.0f - zrupd[k] * zrefd[kp];
        const float zden1 = __fdividef(1.0f, zden0 > SWC_EPS1 ? zden0 : SWC_EPS1);
#else  // NAMGPU_KERNEL_GUARDS
        const float zden1 = __fdividef(1.0f, 1.0f - zrupd[k] * zrefd[kp]);
#endif  // NAMGPU_KERNEL_GUARDS
        zrupb[kp] = zrefb[kp] + (ztrad[kp] * ((ztrab[kp] - zldbt[kp]) * zrupd[k] + zldbt[kp] * zrupb[k])) * zden1;
#ifdef NAMGPU_KERNEL_GUARDS
        float ru = zrefd[kp] + ztrad[kp] * ztrad[kp] * zrupd[k] * zden1;
        if (ru > SWC_ONEMINUS) ru = SWC_ONEMINUS;
        zrupd[kp] = ru;
#else  // NAMGPU_KERNEL_GUARDS
        zrupd[kp] = zrefd[kp] + ztrad[kp] * ztrad[kp] * zrupd[k] * zden1;
#endif  // NAMGPU_KERNEL_GUARDS
    }

    // Stream top-down without ztdn[65]/zrdnd[65]/zfu[65]/zfd[65].
    // k = nlp1: tdn = 1, rdnd = 0
    {
        const size_t q = b_out_off + (size_t)nlay * N;
        const float fu = ztdbt[nlp1] * zrupb[nlp1] + (1.0f - ztdbt[nlp1]) * zrupd[nlp1];
        const float fd = 1.0f;
        if (first_g) { fxup[q] = zsolar * fu; fxdn[q] = zsolar * fd; }
        else         { fxup[q] += zsolar * fu; fxdn[q] += zsolar * fd; }
    }
    float tdn = ztrab[nlp1];
    float rdnd = zrefd[nlp1];
    float fd1 = 0.0f;
    for (int k = nlay; k >= 1; --k) {
#ifdef NAMGPU_KERNEL_GUARDS
        const float zd0 = 1.0f - rdnd * zrupd[k];
        const float zd1 = __fdividef(1.0f, zd0 > SWC_EPS1 ? zd0 : SWC_EPS1);
#else  // NAMGPU_KERNEL_GUARDS
        const float zd1 = __fdividef(1.0f, 1.0f - rdnd * zrupd[k]);
#endif  // NAMGPU_KERNEL_GUARDS
        const float tb = ztdbt[k];
        const float fu = (tb * zrupb[k] + (tdn - tb) * zrupd[k]) * zd1;
        const float fd = tb + (tdn - tb + tb * zrupb[k] * rdnd) * zd1;
        const size_t q = b_out_off + (size_t)(k - 1) * N;
        if (first_g) { fxup[q] = zsolar * fu; fxdn[q] = zsolar * fd; }
        else         { fxup[q] += zsolar * fu; fxdn[q] += zsolar * fd; }
        if (k == 1) {
            fd1 = fd;
        } else {
#ifdef NAMGPU_KERNEL_GUARDS
            const float zden0 = 1.0f - zrefd[k] * rdnd;
            const float zden1 = __fdividef(1.0f, zden0 > SWC_EPS1 ? zden0 : SWC_EPS1);
#else  // NAMGPU_KERNEL_GUARDS
            const float zden1 = __fdividef(1.0f, 1.0f - zrefd[k] * rdnd);
#endif  // NAMGPU_KERNEL_GUARDS
            const float tdn_n = tb * ztrab[k] + (ztrad[k] * ((tdn - tb) + tb * zrefb[k] * rdnd)) * zden1;
#ifdef NAMGPU_KERNEL_GUARDS
            float rd_n = zrefd[k] + ztrad[k] * ztrad[k] * rdnd * zden1;
            if (rd_n > SWC_ONEMINUS) rd_n = SWC_ONEMINUS;
#else  // NAMGPU_KERNEL_GUARDS
            const float rd_n = zrefd[k] + ztrad[k] * ztrad[k] * rdnd * zden1;
#endif  // NAMGPU_KERNEL_GUARDS
            tdn = tdn_n;
            rdnd = rd_n;
        }
    }
    return fd1;
}

extern "C" __global__ void __launch_bounds__(128, 2) rrtm_sw_spcvrtc_bands(
    const float* __restrict__ ssolar, const float* __restrict__ cosz, const float* __restrict__ sntz,
    const float* __restrict__ albbm, const float* __restrict__ albdf, const float* __restrict__ cldfrc,
    const float* __restrict__ cf1, const float* __restrict__ cf0,
    const float* __restrict__ taug, const float* __restrict__ taur,
    const float* __restrict__ tauae, const float* __restrict__ ssaae, const float* __restrict__ asyae,
    const float* __restrict__ taucw, const float* __restrict__ ssacw, const float* __restrict__ asycw,
    const float* __restrict__ exp_tbl,
    float* __restrict__ fxupc, float* __restrict__ fxdnc, float* __restrict__ fxup0, float* __restrict__ fxdn0,
    float* __restrict__ ftoadc, float* __restrict__ ftoauc, float* __restrict__ ftoau0,
    float* __restrict__ fsfcuc, float* __restrict__ fsfcu0, float* __restrict__ fsfcdc, float* __restrict__ fsfcd0,
    float* __restrict__ gsfbmc, float* __restrict__ gsfdfc, float* __restrict__ gsfbm0, float* __restrict__ gsfdf0,
    float* __restrict__ suvbfc, float* __restrict__ suvbf0, const float* __restrict__ sfluxzen,
    int nlay, int nlp1, int jm, int im, int iswmode)
{
    const int b = blockIdx.y;
    if (b >= SWB_NBANDS) return;
    COLUMN_IJ(im, jm)
    if (nlay > SWC_NLAY_MAX) return;

    const int c2 = IDX2(i0, j0, im);
    const size_t N = (size_t)jm * (size_t)im;
    const size_t stride = (size_t)nlay * N;
    const size_t ob = stride * (size_t)b;
    const int ibd_g = SWB_IBD[b];
    const float cz = cosz[c2];
    const float snt = sntz[c2];
    const float cf1v = cf1[c2];
    const float ssol = ssolar[c2];

    const size_t b_out_off = ((size_t)b * (size_t)nlp1) * N + (size_t)c2;
    const size_t s_off0 = ((size_t)(b * 2 + 0)) * N + (size_t)c2;
    const size_t s_off1 = ((size_t)(b * 2 + 1)) * N + (size_t)c2;

    if (cz < SWC_DAY_COSZ) {
        for (int k = 0; k < nlp1; ++k) {
            const size_t q = b_out_off + (size_t)k * N;
            fxup0[q] = 0.0f; fxdn0[q] = 0.0f; fxupc[q] = 0.0f; fxdnc[q] = 0.0f;
        }
        gsfbm0[s_off0] = 0.0f; gsfbm0[s_off1] = 0.0f;
        gsfdf0[s_off0] = 0.0f; gsfdf0[s_off1] = 0.0f;
        gsfbmc[s_off0] = 0.0f; gsfbmc[s_off1] = 0.0f;
        gsfdfc[s_off0] = 0.0f; gsfdfc[s_off1] = 0.0f;
        return;
    }

    int jg0 = 1;
    for (int q = 0; q < b; ++q) jg0 += SWB_NG[q];
    const int ng = SWB_NG[b];

    float alb_b, alb_d;
    if (ibd_g != 0) {
        alb_b = albbm[(size_t)(ibd_g - 1) * N + (size_t)c2];
        alb_d = albdf[(size_t)(ibd_g - 1) * N + (size_t)c2];
    } else {
        alb_b = 0.5f * (albbm[c2] + albbm[N + (size_t)c2]);
        alb_d = 0.5f * (albdf[c2] + albdf[N + (size_t)c2]);
    }

    float bm0_0 = 0.0f, bm0_1 = 0.0f, df0_0 = 0.0f, df0_1 = 0.0f;
    float bmc_0 = 0.0f, bmc_1 = 0.0f, dfc_0 = 0.0f, dfc_1 = 0.0f;

    float zrefb[SWC_LP], zrefd[SWC_LP], ztrab[SWC_LP], ztrad[SWC_LP];
    float zldbt[SWC_LP], ztdbt[SWC_LP], zldbt0[SWC_LP];
    float ztaus[SWC_LP], zssas[SWC_LP], zasys[SWC_LP];

    const float* tauae_b = tauae + ob;
    const float* ssaae_b = ssaae + ob;
    const float* asyae_b = asyae + ob;
    const float* taucw_b = taucw + ob;
    const float* ssacw_b = ssacw + ob;
    const float* asycw_b = asycw + ob;

    for (int g = 0; g < ng; ++g) {
        const int jg = jg0 + g;
        const size_t og = stride * (size_t)(jg - 1);
        const float* taug_g = taug + og;
        const float* taur_g = taur + og;
        const float zsolar = ssol * sfluxzen[(size_t)(jg - 1) * N + (size_t)c2];

        float ztdbt0 = 1.0f;
        ztdbt[nlp1] = 1.0f;
        zldbt[1] = 0.0f;
        zrefb[1] = alb_b;
        zrefd[1] = alb_d;
        ztrab[1] = 0.0f;
        ztrad[1] = 0.0f;

        for (int k = nlay; k >= 1; --k) {
            const int kp = k + 1;
            const size_t q = (size_t)(k - 1) * N + (size_t)c2;
            const float tr = taur_g[q];
            const float tg = taug_g[q];
            const float ta = tauae_b[q];
            const float sa = ssaae_b[q];
            const float ya = asyae_b[q];

            const float ztau0 = fmaxf(SWC_FTINY, tr + tg + ta);
            const float zssa0 = tr + ta * sa;
            const float zasy0 = ya * sa * ta;
            const float zssaw = fminf(SWC_ONEMINUS, __fdividef(zssa0, ztau0));
#ifdef NAMGPU_KERNEL_GUARDS
            const float zasyw = fmaxf(-SWC_ONEMINUS, fminf(SWC_ONEMINUS, __fdividef(zasy0, fmaxf(SWC_FTINY, zssa0))));
#else  // NAMGPU_KERNEL_GUARDS
            const float zasyw = __fdividef(zasy0, fmaxf(SWC_FTINY, zssa0));
#endif  // NAMGPU_KERNEL_GUARDS
            ztaus[k] = ztau0;
            zssas[k] = zssa0;
            zasys[k] = zasy0;

            const float za1s = zasyw * zasyw;
            const float za2s = zssaw * za1s;
            const float ztau1 = (1.0f - za2s) * ztau0;
            const float zssa1 = __fdividef(zssaw - za2s, 1.0f - za2s);
            const float zasy1 = __fdividef(zasyw, 1.0f + zasyw);
            const float zasy3 = 0.75f * zasy1;

            float zgam1, zgam2, zgam3;
            swc_gam(iswmode, zssa1, zasy1, zasy3, cz, zgam1, zgam2, zgam3);
            const float zgam4 = 1.0f - zgam3;

            const float zexp3 = swc_layer_rt_fast(ztau1, zssaw, zssa1, zgam1, zgam2, zgam3, zgam4, cz, snt, exp_tbl,
                         zrefb[kp], zrefd[kp], ztrab[kp], ztrad[kp]);
            ztdbt[k] = zexp3 * ztdbt[kp];
            zldbt[kp] = zexp3;

            const float zexp4 = swc_expm(ztau0 * snt, exp_tbl, true);
            zldbt0[k] = zexp4;
            ztdbt0 = zexp4 * ztdbt0;
        }

        const float fd1_0 = swb_swflux_accum(
            zrefb, zrefd, ztrab, ztrad, zldbt, ztdbt, nlay, nlp1,
            zsolar, (g == 0), fxup0, fxdn0, b_out_off, N);
        {
            const float zb1 = zsolar * ztdbt0;
            const float zb2 = zsolar * (fd1_0 - ztdbt0);
            if (ibd_g == 1)      { bm0_0 += zb1; df0_0 += zb2; }
            else if (ibd_g == 2) { bm0_1 += zb1; df0_1 += zb2; }
            else                 { bm0_0 += 0.5f * zb1; df0_0 += 0.5f * zb2; bm0_1 += 0.5f * zb1; df0_1 += 0.5f * zb2; }
        }

        if (cf1v > SWC_EPS) {
            ztdbt0 = 1.0f;
            ztdbt[nlp1] = 1.0f;
            zldbt[1] = 0.0f;

            for (int k = nlay; k >= 1; --k) {
                const int kp = k + 1;
                const size_t q = (size_t)(k - 1) * N + (size_t)c2;
                const float zc1 = cldfrc[q];
                if (zc1 > SWC_FTINY) {
                    const float ztau0 = ztaus[k] + taucw_b[q];
                    const float zssa0 = zssas[k] + ssacw_b[q];
                    const float zasy0 = zasys[k] + asycw_b[q];
                    const float zssaw = fminf(SWC_ONEMINUS, __fdividef(zssa0, ztau0));
#ifdef NAMGPU_KERNEL_GUARDS
                    const float zasyw = fmaxf(-SWC_ONEMINUS, fminf(SWC_ONEMINUS, __fdividef(zasy0, fmaxf(SWC_FTINY, zssa0))));
#else  // NAMGPU_KERNEL_GUARDS
                    const float zasyw = __fdividef(zasy0, fmaxf(SWC_FTINY, zssa0));
#endif  // NAMGPU_KERNEL_GUARDS
                    const float za1s = zasyw * zasyw;
                    const float za2s = zssaw * za1s;
                    const float ztau1 = (1.0f - za2s) * ztau0;
                    const float zssa1 = __fdividef(zssaw - za2s, 1.0f - za2s);
                    const float zasy1 = __fdividef(zasyw, 1.0f + zasyw);
                    const float zasy3 = 0.75f * zasy1;

                    float zgam1, zgam2, zgam3;
                    swc_gam(iswmode, zssa1, zasy1, zasy3, cz, zgam1, zgam2, zgam3);
                    const float zgam4 = 1.0f - zgam3;

                    float zrb, zrd, ztb, ztd;
                    const float zexp3_c = swc_layer_rt_fast(ztau1, zssaw, zssa1, zgam1, zgam2, zgam3, zgam4, cz, snt, exp_tbl,
                                 zrb, zrd, ztb, ztd);

                    zrefb[kp] = (1.0f - zc1) * zrefb[kp] + zc1 * zrb;
                    zrefd[kp] = (1.0f - zc1) * zrefd[kp] + zc1 * zrd;
                    ztrab[kp] = (1.0f - zc1) * ztrab[kp] + zc1 * ztb;
                    ztrad[kp] = (1.0f - zc1) * ztrad[kp] + zc1 * ztd;

                    const float zexp3 = zexp3_c;
                    zldbt[kp] = (1.0f - zc1) * zldbt[kp] + zc1 * zexp3;
                    ztdbt[k] = zldbt[kp] * ztdbt[kp];

                    const float zexp4 = swc_expm(ztau0 * snt, exp_tbl, true);
                    ztdbt0 = ((1.0f - zc1) * zldbt0[k] + zc1 * zexp4) * ztdbt0;
                } else {
                    ztdbt[k] = zldbt[kp] * ztdbt[kp];
                    ztdbt0 = zldbt0[k] * ztdbt0;
                }
            }

            const float fd1_c = swb_swflux_accum(
                zrefb, zrefd, ztrab, ztrad, zldbt, ztdbt, nlay, nlp1,
                zsolar, (g == 0), fxupc, fxdnc, b_out_off, N);
            const float zb1 = zsolar * ztdbt0;
            const float zb2 = zsolar * (fd1_c - ztdbt0);
            if (ibd_g == 1)      { bmc_0 += zb1; dfc_0 += zb2; }
            else if (ibd_g == 2) { bmc_1 += zb1; dfc_1 += zb2; }
            else                 { bmc_0 += 0.5f * zb1; dfc_0 += 0.5f * zb2; bmc_1 += 0.5f * zb1; dfc_1 += 0.5f * zb2; }
        } else if (g == 0) {
            for (int k = 0; k < nlp1; ++k) {
                const size_t q = b_out_off + (size_t)k * N;
                fxupc[q] = 0.0f;
                fxdnc[q] = 0.0f;
            }
        }
    }

    gsfbm0[s_off0] = bm0_0; gsfbm0[s_off1] = bm0_1;
    gsfdf0[s_off0] = df0_0; gsfdf0[s_off1] = df0_1;
    gsfbmc[s_off0] = bmc_0; gsfbmc[s_off1] = bmc_1;
    gsfdfc[s_off0] = dfc_0; gsfdfc[s_off1] = dfc_1;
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

#else  // NAMGPU_FAST_MATH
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
#endif  // NAMGPU_FAST_MATH
