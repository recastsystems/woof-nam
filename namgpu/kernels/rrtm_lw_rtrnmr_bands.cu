// rrtm_lw_rtrnmr_bands.cu -- rtrnmr (surface-first slot map) split over (column, band): experimental, off by default.
// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// RRTMG radiation: Copyright (c) 2002-2020, Atmospheric and Environmental Research, Inc. (AER).
// BSD-3-Clause; see NOTICE. NCEP's modifications (NMMB RRTM package, NAM nam.v4.2.11) are US
// Government work (NOAA/NCEP/EMC). The WOOF-NAM port of this file is Apache-2.0.
//
// NOTICE: NAM source file phys/radlw_main_nmmb.f (NCEP/EMC, NCEP's modifications US Government work; RRTMG code AER,
// BSD-3-Clause, see NOTICE). Same routine as phys_rrtm_lw_rtrnmr.cu (radlw_main_nmmb.f:2489-3054, subroutine rtrnmr);
// its header there is the notice.
//
// Used only with NAMGPU_FAST_KERNELS=1 (namgpu.kernels.fast_kernels()), from lw_core.seam, never while namgpu.ad
// records a step. The released kernel phys_rrtm_lw_rtrnmr_sf runs one thread per column over all 16 bands and 140
// g-points in turn. Here:
//   rrtm_lw_rtrnmr_bands_sf  one thread per (column, band): the column's overlap factors (the same statements), then
//                            the band's g-points in the released order with the released statements, and the band's
//                            four accumulators toturad/totdrad/clrurad/clrdrad (0..nlay) stored to part.
//   rrtm_lw_rtrnmr_sum_sf    one thread per column: the band totals added in band order 0..15 from zero, exactly
//                            the released totals loop, then flxfac, the flux outputs, htr and (lhlw0) htrcl.
// Why the words are the same: every per-band accumulator is the same sequence of float operations, and the column
// totals are the same sum over bands in the same order. The released kernel carries the scalars totradd, clrradd,
// rad (downward) and totradu, clrradu, rad (upward) across g-points and bands; they are read only in a layer with
// clfr >= eps, and every such layer is reached after a reset in the same pass (lstd/lstu, cf > eps at a cloud-block
// start), UNLESS some layer has cf == eps exactly (cloudy branch, no reset). A column with such a layer is
// "serial": its band-0 thread runs all 16 bands in order with the carried scalars, as the released kernel does, and
// the other 15 threads of that column return. So the outputs are the released words for every column.
// lhlwb (per-band heating htrb) is not handled here: the caller keeps the released kernel when lhlwb is set.

#include "nmmb_common.cuh"

#define LW_NBANDS 16
#define LW_NGPT   140
#define LW_NTBL   10000
#define LW_MAXL   64

__constant__ int RB_NS[LW_NBANDS] = {0, 10, 22, 38, 52, 68, 76, 88, 96, 108, 114, 122, 130, 134, 136, 138};
__constant__ int RB_NG[LW_NBANDS] = {10, 12, 16, 14, 16, 8, 12, 8, 12, 6, 8, 8, 4, 2, 2, 2};

// surface-first slot map (as phys_rrtm_lw_rtrnmr_sf)
#define LAY(l0)  (l0)
#define IFC(m)   (m)
#define CFX(m)   (m)
#define PKX(ib, s) ((size_t)(s) * LW_NBANDS + (ib))

struct RbCarry {
    float radtotd, radclrd, totradd, clrradd, rad, radtotu, radclru, totradu, clrradu;
};

// One band's g loop (released statements, phys_rrtm_lw_rtrnmr_body.cuh "for (int ig ...)"), then its four
// accumulators to part[((ib * 4 + q) * nlp1 + k) * N + col].
__device__ __forceinline__ void rb_band(
    const int ib, const size_t N, const size_t col, const int nlay,
    const float* __restrict__ exp_tbl, const float* __restrict__ tfn_tbl, const float* __restrict__ tau_tbl,
    const float* __restrict__ semiss, const float* __restrict__ taucld, const float* __restrict__ tautot,
    const float* __restrict__ pklay, const float* __restrict__ pklev, const float* __restrict__ fracs,
    const float* __restrict__ secdif, const float* cf, const int* lstd, const int* lstu,
    const float* facclr1d, const float* faccld1d, const float* facclr2d, const float* faccld2d,
    const float* faccmb1d, const float* faccmb2d,
    const float* facclr1u, const float* faccld1u, const float* facclr2u, const float* faccld2u,
    const float* faccmb1u, const float* faccmb2u,
    RbCarry& c, float* __restrict__ part)
{
    const float eps    = 1.0e-6f;
    const float bpade  = 1.0f / 0.278f;
    const float tblint = (float)LW_NTBL;
    const float rec_6  = 0.166667f;
    const float f_zero = 0.0f;
    const float f_one  = 1.0f;
    const float c06    = 0.06f;
    const int   nlp1   = nlay + 1;

    float toturad[LW_MAXL + 2], totdrad[LW_MAXL + 2], clrurad[LW_MAXL + 2], clrdrad[LW_MAXL + 2];
    float totsrcu[LW_MAXL + 2], trntot[LW_MAXL + 2], gassrcu[LW_MAXL + 2], trngas[LW_MAXL + 2];

    float radtotd = c.radtotd, radclrd = c.radclrd, totradd = c.totradd, clrradd = c.clrradd, rad = c.rad;
    float radtotu = c.radtotu, radclru = c.radclru, totradu = c.totradu, clrradu = c.clrradu;

    for (int k = 0; k <= nlay; ++k) {
        toturad[k] = f_zero; totdrad[k] = f_zero; clrurad[k] = f_zero; clrdrad[k] = f_zero;
    }
    const float semi = semiss[(size_t)ib * N + col];
    const float sdif = secdif[(size_t)ib * N + col];

    for (int ig = RB_NS[ib]; ig < RB_NS[ib] + RB_NG[ib]; ++ig) {
        radtotd = f_zero;
        radclrd = f_zero;

        for (int k = nlay; k >= 1; --k) {
            float odepth = fmaxf(f_zero, sdif * tautot[((size_t)ig * nlay + LAY(k - 1)) * N + col]);
            float atrgas, trng, gasfac;
            if (odepth <= c06) {
                atrgas = odepth - 0.5f * odepth * odepth;
                trng = f_one - atrgas;
                gasfac = rec_6 * odepth;
            } else {
                float tblind = odepth / (bpade + odepth);
                int itgas = (int)(tblint * tblind + 0.5f);
                trng = exp_tbl[itgas];
                atrgas = f_one - trng;
                gasfac = tfn_tbl[itgas];
                odepth = tau_tbl[itgas];
            }
            const float plfrac = fracs[((size_t)ig * nlay + LAY(k - 1)) * N + col];
            const float blay   = pklay[PKX(ib, IFC(k)) * N + col];
            const float dplnku = pklev[PKX(ib, IFC(k)) * N + col] - blay;
            const float dplnkd = pklev[PKX(ib, IFC(k - 1)) * N + col] - blay;
            const float bbdgas = plfrac * (blay + dplnkd * gasfac);
            const float bbugas = plfrac * (blay + dplnku * gasfac);
            const float gassrcd = bbdgas * atrgas;
            gassrcu[k] = bbugas * atrgas;
            trngas[k] = trng;
            const float clfr = cf[k];

            if (lstd[k]) {
                totradd = clfr * radtotd;
                clrradd = radtotd - totradd;
                rad = f_zero;
            }
            if (clfr >= eps) {
                const float odcld = sdif * taucld[((size_t)ib * nlay + LAY(k - 1)) * N + col];
                const float odtot = odepth + odcld;
                float totfac, atrtot, trnt;
                if (odtot < c06) {
                    totfac = rec_6 * odtot;
                    atrtot = odtot - 0.5f * odtot * odtot;
                    trnt = f_one - atrtot;
                } else {
                    float tblind = odtot / (bpade + odtot);
                    int ittot = (int)(tblint * tblind + 0.5f);
                    totfac = tfn_tbl[ittot];
                    trnt = exp_tbl[ittot];
                    atrtot = f_one - trnt;
                }
                const float bbdtot = plfrac * (blay + dplnkd * totfac);
                const float bbutot = plfrac * (blay + dplnku * totfac);
                const float totsrcd = bbdtot * atrtot;
                totsrcu[k] = bbutot * atrtot;
                trntot[k] = trnt;
                totradd = totradd * trnt + clfr * totsrcd;
                clrradd = clrradd * trng + (f_one - clfr) * gassrcd;
                radtotd = totradd + clrradd;
                totdrad[k - 1] = totdrad[k - 1] + radtotd;
                radclrd = radclrd * trng + gassrcd;
                clrdrad[k - 1] = clrdrad[k - 1] + radclrd;
                const float radmod = rad * (facclr1d[k - 1] * trng + faccld1d[k - 1] * trnt)
                                   - faccmb1d[k - 1] * gassrcd + faccmb2d[k - 1] * totsrcd;
                rad = -radmod + facclr2d[k - 1] * (clrradd + radmod)
                    - faccld2d[k - 1] * (totradd - radmod);
                totradd = totradd + rad;
                clrradd = clrradd - rad;
            } else {
                radtotd = radtotd * trng + gassrcd;
                totdrad[k - 1] = totdrad[k - 1] + radtotd;
                radclrd = radclrd * trng + gassrcd;
                clrdrad[k - 1] = clrdrad[k - 1] + radclrd;
            }
        }

        const float reflct = f_one - semi;
        const float rad0 = semi * fracs[((size_t)ig * nlay + LAY(0)) * N + col]
                         * pklay[PKX(ib, IFC(0)) * N + col];
        radtotu = rad0 + reflct * radtotd;
        toturad[0] = toturad[0] + radtotu;
        radclru = rad0 + reflct * radclrd;
        clrurad[0] = clrurad[0] + radclru;

        for (int k = 1; k <= nlay; ++k) {
            const float clfr = cf[k];
            const float trng = trngas[k];
            const float gasu = gassrcu[k];
            if (lstu[k]) {
                totradu = clfr * radtotu;
                clrradu = radtotu - totradu;
                rad = f_zero;
            }
            if (clfr >= eps) {
                const float trnt = trntot[k];
                const float totu = totsrcu[k];
                totradu = totradu * trnt + clfr * totu;
                clrradu = clrradu * trng + (f_one - clfr) * gasu;
                radtotu = totradu + clrradu;
                toturad[k] = toturad[k] + radtotu;
                radclru = radclru * trng + gasu;
                clrurad[k] = clrurad[k] + radclru;
                const float radmod = rad * (facclr1u[k + 1] * trng + faccld1u[k + 1] * trnt)
                                   - faccmb1u[k + 1] * gasu + faccmb2u[k + 1] * totu;
                rad = -radmod + facclr2u[k + 1] * (clrradu + radmod)
                    - faccld2u[k + 1] * (totradu - radmod);
                totradu = totradu + rad;
                clrradu = clrradu - rad;
            } else {
                radtotu = radtotu * trng + gasu;
                toturad[k] = toturad[k] + radtotu;
                radclru = radclru * trng + gasu;
                clrurad[k] = clrurad[k] + radclru;
            }
        }
    }

    c.radtotd = radtotd; c.radclrd = radclrd; c.totradd = totradd; c.clrradd = clrradd; c.rad = rad;
    c.radtotu = radtotu; c.radclru = radclru; c.totradu = totradu; c.clrradu = clrradu;

    for (int k = 0; k <= nlay; ++k) {
        part[((size_t)(ib * 4 + 0) * nlp1 + k) * N + col] = toturad[k];
        part[((size_t)(ib * 4 + 1) * nlp1 + k) * N + col] = totdrad[k];
        part[((size_t)(ib * 4 + 2) * nlp1 + k) * N + col] = clrurad[k];
        part[((size_t)(ib * 4 + 3) * nlp1 + k) * N + col] = clrdrad[k];
    }
}

extern "C" __global__ void rrtm_lw_rtrnmr_bands_sf(
    const int im, const int jm, const int nlay,
    const float* __restrict__ exp_tbl, const float* __restrict__ tfn_tbl, const float* __restrict__ tau_tbl,
    const float* __restrict__ semiss,   /* [NBANDS, JM, IM]            */
    const float* __restrict__ cldfrc,   /* [NLAY+2, JM, IM]            */
    const float* __restrict__ taucld,   /* [NBANDS, NLAY, JM, IM]      */
    const float* __restrict__ tautot,   /* [NGPTLW, NLAY, JM, IM]      */
    const float* __restrict__ pklay,    /* [NLAY+1, NBANDS, JM, IM]    */
    const float* __restrict__ pklev,    /* [NLAY+1, NBANDS, JM, IM]    */
    const float* __restrict__ fracs,    /* [NGPTLW, NLAY, JM, IM]      */
    const float* __restrict__ secdif,   /* [NBANDS, JM, IM]            */
    float* __restrict__ part)           /* [NBANDS, 4, NLAY+1, JM, IM] */
{
    const size_t N = (size_t)jm * (size_t)im;
    const size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int ib = blockIdx.y;
    if (col >= N || ib >= LW_NBANDS) return;

    const float eps    = 1.0e-6f;
    const float f_zero = 0.0f;
    const float f_one  = 1.0f;
    const int   nlp1   = nlay + 1;

    float cf[LW_MAXL + 3];
    for (int m = 0; m <= nlp1; ++m) cf[m] = cldfrc[(size_t)CFX(m) * N + col];

    // a layer with cf == eps takes the cloudy branch without a cloud-block reset: carried scalars are read
    int serial = 0;
    for (int k = 1; k <= nlay; ++k) {
        if (cf[k] >= eps && !(cf[k] > eps)) serial = 1;
    }
    if (serial && ib != 0) return;

    // ---- overlap factors, upward (released statements) ----
    float faccld1u[LW_MAXL + 3], faccld2u[LW_MAXL + 3], facclr1u[LW_MAXL + 3];
    float facclr2u[LW_MAXL + 3], faccmb1u[LW_MAXL + 3], faccmb2u[LW_MAXL + 3];
    int   lstu[LW_MAXL + 3];
    for (int k = 0; k <= nlp1; ++k) {
        faccld1u[k] = f_zero; faccld2u[k] = f_zero; facclr1u[k] = f_zero;
        facclr2u[k] = f_zero; faccmb1u[k] = f_zero; faccmb2u[k] = f_zero;
    }
    lstu[1] = (cf[1] > eps) ? 1 : 0;
    float rat1 = f_zero;
    float rat2 = f_zero;
    for (int k = 1; k <= nlay - 1; ++k) {
        lstu[k + 1] = (cf[k + 1] > eps && cf[k] <= eps) ? 1 : 0;
        if (cf[k] > eps) {
            if (cf[k + 1] >= cf[k]) {
                if (lstu[k]) {
                    if (cf[k] < f_one) {
                        facclr2u[k + 1] = (cf[k + 1] - cf[k]) / (f_one - cf[k]);
                    }
                    facclr2u[k] = f_zero;
                    faccld2u[k] = f_zero;
                } else {
                    float fmax = fmaxf(cf[k], cf[k - 1]);
                    if (cf[k + 1] > fmax) {
                        facclr1u[k + 1] = rat2;
                        facclr2u[k + 1] = (cf[k + 1] - fmax) / (f_one - fmax);
                    } else if (cf[k + 1] < fmax) {
                        facclr1u[k + 1] = (cf[k + 1] - cf[k]) / (cf[k - 1] - cf[k]);
                    } else {
                        facclr1u[k + 1] = rat2;
                    }
                }
                if (facclr1u[k + 1] > f_zero || facclr2u[k + 1] > f_zero) {
                    rat1 = f_one; rat2 = f_zero;
                } else {
                    rat1 = f_zero; rat2 = f_zero;
                }
            } else {
                if (lstu[k]) {
                    faccld2u[k + 1] = (cf[k] - cf[k + 1]) / cf[k];
                    facclr2u[k] = f_zero;
                    faccld2u[k] = f_zero;
                } else {
                    float fmin = fminf(cf[k], cf[k - 1]);
                    if (cf[k + 1] <= fmin) {
                        faccld1u[k + 1] = rat1;
                        faccld2u[k + 1] = (fmin - cf[k + 1]) / fmin;
                    } else {
                        faccld1u[k + 1] = (cf[k] - cf[k + 1]) / (cf[k] - fmin);
                    }
                }
                if (faccld1u[k + 1] > f_zero || faccld2u[k + 1] > f_zero) {
                    rat1 = f_zero; rat2 = f_one;
                } else {
                    rat1 = f_zero; rat2 = f_zero;
                }
            }
            faccmb1u[k + 1] = facclr1u[k + 1] * faccld2u[k] * cf[k - 1];
            faccmb2u[k + 1] = faccld1u[k + 1] * facclr2u[k] * (f_one - cf[k - 1]);
        }
    }

    // ---- overlap factors, downward (released statements) ----
    float faccld1d[LW_MAXL + 3], faccld2d[LW_MAXL + 3], facclr1d[LW_MAXL + 3];
    float facclr2d[LW_MAXL + 3], faccmb1d[LW_MAXL + 3], faccmb2d[LW_MAXL + 3];
    int   lstd[LW_MAXL + 3];
    for (int k = 0; k <= nlay; ++k) {
        faccld1d[k] = f_zero; faccld2d[k] = f_zero; facclr1d[k] = f_zero;
        facclr2d[k] = f_zero; faccmb1d[k] = f_zero; faccmb2d[k] = f_zero;
    }
    lstd[nlay] = (cf[nlay] > eps) ? 1 : 0;
    rat1 = f_zero;
    rat2 = f_zero;
    for (int k = nlay; k >= 2; --k) {
        lstd[k - 1] = (cf[k - 1] > eps && cf[k] <= eps) ? 1 : 0;
        if (cf[k] > eps) {
            if (cf[k - 1] >= cf[k]) {
                if (lstd[k]) {
                    if (cf[k] < f_one) {
                        facclr2d[k - 1] = (cf[k - 1] - cf[k]) / (f_one - cf[k]);
                    }
                    facclr2d[k] = f_zero;
                    faccld2d[k] = f_zero;
                } else {
                    float fmax = fmaxf(cf[k], cf[k + 1]);
                    if (cf[k - 1] > fmax) {
                        facclr1d[k - 1] = rat2;
                        facclr2d[k - 1] = (cf[k - 1] - fmax) / (f_one - fmax);
                    } else if (cf[k - 1] < fmax) {
                        facclr1d[k - 1] = (cf[k - 1] - cf[k]) / (cf[k + 1] - cf[k]);
                    } else {
                        facclr1d[k - 1] = rat2;
                    }
                }
                if (facclr1d[k - 1] > f_zero || facclr2d[k - 1] > f_zero) {
                    rat1 = f_one; rat2 = f_zero;
                } else {
                    rat1 = f_zero; rat2 = f_zero;
                }
            } else {
                if (lstd[k]) {
                    faccld2d[k - 1] = (cf[k] - cf[k - 1]) / cf[k];
                    facclr2d[k] = f_zero;
                    faccld2d[k] = f_zero;
                } else {
                    float fmin = fminf(cf[k], cf[k + 1]);
                    if (cf[k - 1] <= fmin) {
                        faccld1d[k - 1] = rat1;
                        faccld2d[k - 1] = (fmin - cf[k - 1]) / fmin;
                    } else {
                        faccld1d[k - 1] = (cf[k] - cf[k - 1]) / (cf[k] - fmin);
                    }
                }
                if (faccld1d[k - 1] > f_zero || faccld2d[k - 1] > f_zero) {
                    rat1 = f_zero; rat2 = f_one;
                } else {
                    rat1 = f_zero; rat2 = f_zero;
                }
            }
            faccmb1d[k - 1] = facclr1d[k - 1] * faccld2d[k] * cf[k + 1];
            faccmb2d[k - 1] = faccld1d[k - 1] * facclr2d[k] * (f_one - cf[k + 1]);
        }
    }

    RbCarry c = {f_zero, f_zero, f_zero, f_zero, f_zero, f_zero, f_zero, f_zero, f_zero};
    const int b0 = serial ? 0 : ib;
    const int b1 = serial ? LW_NBANDS : ib + 1;
    for (int b = b0; b < b1; ++b) {
        rb_band(b, N, col, nlay, exp_tbl, tfn_tbl, tau_tbl, semiss, taucld, tautot, pklay, pklev, fracs, secdif,
                cf, lstd, lstu, facclr1d, faccld1d, facclr2d, faccld2d, faccmb1d, faccmb2d,
                facclr1u, faccld1u, facclr2u, faccld2u, faccmb1u, faccmb2u, c, part);
    }
}

extern "C" __global__ void rrtm_lw_rtrnmr_sum_sf(
    const int im, const int jm, const int nlay, const int lhlw0,
    const float heatfac, const float fluxfac,
    const float* __restrict__ delp,     /* [NLAY, JM, IM]              */
    const float* __restrict__ part,     /* [NBANDS, 4, NLAY+1, JM, IM] */
    float* __restrict__ totuflux, float* __restrict__ totdflux, float* __restrict__ htr,
    float* __restrict__ totuclfl, float* __restrict__ totdclfl, float* __restrict__ htrcl)
{
    const size_t N = (size_t)jm * (size_t)im;
    const size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    const float wtdiff = 0.5f;
    const float f_zero = 0.0f;
    const int   nlp1   = nlay + 1;

    float tuf[LW_MAXL + 2], tdf[LW_MAXL + 2], tuc[LW_MAXL + 2], tdc[LW_MAXL + 2];
    float rfdelp[LW_MAXL + 2], fnet[LW_MAXL + 2], fnetc[LW_MAXL + 2];
    for (int k = 0; k <= nlay; ++k) {
        tuf[k] = f_zero; tdf[k] = f_zero; tuc[k] = f_zero; tdc[k] = f_zero;
    }
    for (int k = 1; k <= nlay; ++k) {
        rfdelp[k] = heatfac / delp[(size_t)LAY(k - 1) * N + col];
    }
    const float flxfac = wtdiff * fluxfac;

    for (int ib = 0; ib < LW_NBANDS; ++ib) {
        for (int k = 0; k <= nlay; ++k) {
            tuf[k] = tuf[k] + part[((size_t)(ib * 4 + 0) * nlp1 + k) * N + col];
            tdf[k] = tdf[k] + part[((size_t)(ib * 4 + 1) * nlp1 + k) * N + col];
            tuc[k] = tuc[k] + part[((size_t)(ib * 4 + 2) * nlp1 + k) * N + col];
            tdc[k] = tdc[k] + part[((size_t)(ib * 4 + 3) * nlp1 + k) * N + col];
        }
    }

    for (int k = 0; k <= nlay; ++k) {
        tuf[k] = tuf[k] * flxfac;
        tdf[k] = tdf[k] * flxfac;
        tuc[k] = tuc[k] * flxfac;
        tdc[k] = tdc[k] * flxfac;
        totuflux[(size_t)IFC(k) * N + col] = tuf[k];
        totdflux[(size_t)IFC(k) * N + col] = tdf[k];
        totuclfl[(size_t)IFC(k) * N + col] = tuc[k];
        totdclfl[(size_t)IFC(k) * N + col] = tdc[k];
    }

    fnet[0] = tuf[0] - tdf[0];
    for (int k = 1; k <= nlay; ++k) {
        fnet[k] = tuf[k] - tdf[k];
        htr[(size_t)LAY(k - 1) * N + col] = (fnet[k - 1] - fnet[k]) * rfdelp[k];
    }

    if (lhlw0) {
        fnetc[0] = tuc[0] - tdc[0];
        for (int k = 1; k <= nlay; ++k) {
            fnetc[k] = tuc[k] - tdc[k];
            htrcl[(size_t)LAY(k - 1) * N + col] = (fnetc[k - 1] - fnetc[k]) * rfdelp[k];
        }
    }
}
