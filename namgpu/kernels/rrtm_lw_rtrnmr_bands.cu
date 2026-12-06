#ifdef NAMGPU_FAST_MATH
// rrtm_lw_rtrnmr_bands.cu, binary32 variant (NAMGPU_FAST_MATH=1, experimental, off by default):
// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// RRTMG radiation: Copyright (c) 2002-2020, Atmospheric and Environmental Research, Inc. (AER).
// BSD-3-Clause; see NOTICE. NCEP's modifications (NMMB RRTM package, NAM nam.v4.2.11) are US
// Government work (NOAA/NCEP/EMC). The WOOF-NAM port of this file is Apache-2.0.
//
#include "nmmb_common.cuh"

#define LW_NBANDS 16
#define LW_NGPT   140
#define LW_NTBL   10000
#define LW_MAXL   64

__constant__ int RB_NS[LW_NBANDS] = {0, 10, 22, 38, 52, 68, 76, 88, 96, 108, 114, 122, 130, 134, 136, 138};
__constant__ int RB_NG[LW_NBANDS] = {10, 12, 16, 14, 16, 8, 12, 8, 12, 6, 8, 8, 4, 2, 2, 2};

#define LAY(l0)    (l0)
#define IFC(m)     (m)
#define CFX(m)     (m)
#define PKX(ib, s) ((size_t)(s) * LW_NBANDS + (ib))

// fac_buf layout: [12, nlay + 2, N]
// 0..5: facclr1d, faccld1d, facclr2d, faccld2d, faccmb1d, faccmb2d
// 6..11: facclr1u, faccld1u, facclr2u, faccld2u, faccmb1u, faccmb2u
#define FAC_AT(fidx, k, N, nlp2, col) (((size_t)(fidx) * (size_t)(nlp2) + (size_t)(k)) * (N) + (col))

__device__ __forceinline__ void lw_analytic_trans(float od, float& trn, float& atr, float& fac)
{
    if (od <= 0.06f) {
        atr = od - 0.5f * od * od;
        trn = 1.0f - atr;
        fac = 0.166667f * od;
    } else if (od >= 87.0f) {
        trn = 1.0e-20f;
        atr = 1.0f - trn;
        fac = 1.0f;
    } else {
        trn = __expf(-od);
        atr = 1.0f - trn;
        fac = 1.0f - 2.0f * (__fdividef(1.0f, od) - __fdividef(trn, atr));
    }
}

extern "C" __global__ void rrtm_lw_overlap_prep(
    const int im, const int jm, const int nlay,
    const float* __restrict__ cldfrc,
    unsigned char* __restrict__ col_flags,
    unsigned long long* __restrict__ lstd_masks,
    unsigned long long* __restrict__ lstu_masks,
    float* __restrict__ fac_buf)
{
    const size_t N = (size_t)jm * (size_t)im;
    const size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;

    const float eps = 1.0e-6f;
    const float f_zero = 0.0f;
    const float f_one = 1.0f;
    const int nlp1 = nlay + 1;
    const int nlp2 = nlay + 2;

    float cf[LW_MAXL + 3];
    int cloudy = 0;
    int serial = 0;
    for (int m = 0; m <= nlp1; ++m) {
        const float v = cldfrc[(size_t)CFX(m) * N + col];
        cf[m] = v;
        if (m >= 1 && m <= nlay && v >= eps) {
            cloudy = 1;
            if (!(v > eps)) serial = 1;
        }
    }
    col_flags[col] = (unsigned char)((cloudy ? 1 : 0) | (serial ? 2 : 0));
    if (!cloudy) {
        lstd_masks[col] = 0ULL;
        lstu_masks[col] = 0ULL;
        return;
    }

    // Upward overlap factors
    float faccld1u[LW_MAXL + 3], faccld2u[LW_MAXL + 3], facclr1u[LW_MAXL + 3];
    float facclr2u[LW_MAXL + 3], faccmb1u[LW_MAXL + 3], faccmb2u[LW_MAXL + 3];
    for (int k = 0; k <= nlp1; ++k) {
        faccld1u[k] = f_zero; faccld2u[k] = f_zero; facclr1u[k] = f_zero;
        facclr2u[k] = f_zero; faccmb1u[k] = f_zero; faccmb2u[k] = f_zero;
    }
    unsigned long long u_mask = (cf[1] > eps) ? 1ULL : 0ULL;
    float rat1 = f_zero, rat2 = f_zero;
    for (int k = 1; k <= nlay - 1; ++k) {
        if (cf[k + 1] > eps && cf[k] <= eps) u_mask |= (1ULL << k);
        if (cf[k] > eps) {
            const int lstuk = (int)((u_mask >> (k - 1)) & 1ULL);
            if (cf[k + 1] >= cf[k]) {
                if (lstuk) {
                    if (cf[k] < f_one) facclr2u[k + 1] = (cf[k + 1] - cf[k]) / (f_one - cf[k]);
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
                if (facclr1u[k + 1] > f_zero || facclr2u[k + 1] > f_zero) { rat1 = f_one; rat2 = f_zero; }
                else { rat1 = f_zero; rat2 = f_zero; }
            } else {
                if (lstuk) {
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
                if (faccld1u[k + 1] > f_zero || faccld2u[k + 1] > f_zero) { rat1 = f_zero; rat2 = f_one; }
                else { rat1 = f_zero; rat2 = f_zero; }
            }
            faccmb1u[k + 1] = facclr1u[k + 1] * faccld2u[k] * cf[k - 1];
            faccmb2u[k + 1] = faccld1u[k + 1] * facclr2u[k] * (f_one - cf[k - 1]);
        }
    }
    lstu_masks[col] = u_mask;
    for (int k = 0; k <= nlp1; ++k) {
        fac_buf[FAC_AT(6,  k, N, nlp2, col)] = facclr1u[k];
        fac_buf[FAC_AT(7,  k, N, nlp2, col)] = faccld1u[k];
        fac_buf[FAC_AT(8,  k, N, nlp2, col)] = facclr2u[k];
        fac_buf[FAC_AT(9,  k, N, nlp2, col)] = faccld2u[k];
        fac_buf[FAC_AT(10, k, N, nlp2, col)] = faccmb1u[k];
        fac_buf[FAC_AT(11, k, N, nlp2, col)] = faccmb2u[k];
    }

    // Downward overlap factors (reuse same 6 local arrays)
    for (int k = 0; k <= nlay; ++k) {
        faccld1u[k] = f_zero; faccld2u[k] = f_zero; facclr1u[k] = f_zero;
        facclr2u[k] = f_zero; faccmb1u[k] = f_zero; faccmb2u[k] = f_zero;
    }
    unsigned long long d_mask = (cf[nlay] > eps) ? (1ULL << (nlay - 1)) : 0ULL;
    rat1 = f_zero; rat2 = f_zero;
    for (int k = nlay; k >= 2; --k) {
        if (cf[k - 1] > eps && cf[k] <= eps) d_mask |= (1ULL << (k - 2));
        if (cf[k] > eps) {
            const int lstdk = (int)((d_mask >> (k - 1)) & 1ULL);
            if (cf[k - 1] >= cf[k]) {
                if (lstdk) {
                    if (cf[k] < f_one) facclr2u[k - 1] = (cf[k - 1] - cf[k]) / (f_one - cf[k]);
                    facclr2u[k] = f_zero;
                    faccld2u[k] = f_zero;
                } else {
                    float fmax = fmaxf(cf[k], cf[k + 1]);
                    if (cf[k - 1] > fmax) {
                        facclr1u[k - 1] = rat2;
                        facclr2u[k - 1] = (cf[k - 1] - fmax) / (f_one - fmax);
                    } else if (cf[k - 1] < fmax) {
                        facclr1u[k - 1] = (cf[k - 1] - cf[k]) / (cf[k + 1] - cf[k]);
                    } else {
                        facclr1u[k - 1] = rat2;
                    }
                }
                if (facclr1u[k - 1] > f_zero || facclr2u[k - 1] > f_zero) { rat1 = f_one; rat2 = f_zero; }
                else { rat1 = f_zero; rat2 = f_zero; }
            } else {
                if (lstdk) {
                    faccld2u[k - 1] = (cf[k] - cf[k - 1]) / cf[k];
                    facclr2u[k] = f_zero;
                    faccld2u[k] = f_zero;
                } else {
                    float fmin = fminf(cf[k], cf[k + 1]);
                    if (cf[k - 1] <= fmin) {
                        faccld1u[k - 1] = rat1;
                        faccld2u[k - 1] = (fmin - cf[k - 1]) / fmin;
                    } else {
                        faccld1u[k - 1] = (cf[k] - cf[k - 1]) / (cf[k] - fmin);
                    }
                }
                if (faccld1u[k - 1] > f_zero || faccld2u[k - 1] > f_zero) { rat1 = f_zero; rat2 = f_one; }
                else { rat1 = f_zero; rat2 = f_zero; }
            }
            faccmb1u[k - 1] = facclr1u[k - 1] * faccld2u[k] * cf[k + 1];
            faccmb2u[k - 1] = faccld1u[k - 1] * facclr2u[k] * (f_one - cf[k + 1]);
        }
    }
    lstd_masks[col] = d_mask;
    for (int k = 0; k <= nlay; ++k) {
        fac_buf[FAC_AT(0, k, N, nlp2, col)] = facclr1u[k];
        fac_buf[FAC_AT(1, k, N, nlp2, col)] = faccld1u[k];
        fac_buf[FAC_AT(2, k, N, nlp2, col)] = facclr2u[k];
        fac_buf[FAC_AT(3, k, N, nlp2, col)] = faccld2u[k];
        fac_buf[FAC_AT(4, k, N, nlp2, col)] = faccmb1u[k];
        fac_buf[FAC_AT(5, k, N, nlp2, col)] = faccmb2u[k];
    }
}

struct RbCarry {
    float radtotd, radclrd, totradd, clrradd, rad, radtotu, radclru, totradu, clrradu;
};

__device__ __forceinline__ void rb_band_clear(
    const int ib, const size_t N, const size_t col, const int nlay,
    const float* __restrict__ semiss, const float* __restrict__ tautot,
    const float* __restrict__ pklay, const float* __restrict__ pklev,
    const float* __restrict__ fracs, const float* __restrict__ secdif,
    float* __restrict__ part)
{
    const int nlp1 = nlay + 1;
    float clrurad[LW_MAXL + 2], clrdrad[LW_MAXL + 2];
    float gassrcu[LW_MAXL + 2], trngas[LW_MAXL + 2];
    for (int k = 0; k <= nlay; ++k) { clrurad[k] = 0.0f; clrdrad[k] = 0.0f; }

    const float semi = semiss[(size_t)ib * N + col];
    const float reflct = 1.0f - semi;
    const float sdif = secdif[(size_t)ib * N + col];
    const float pk0 = pklay[PKX(ib, IFC(0)) * N + col];

    for (int ig = RB_NS[ib]; ig < RB_NS[ib] + RB_NG[ib]; ++ig) {
        float radclrd = 0.0f;
        const size_t ig_base = (size_t)ig * (size_t)nlay;
        float pk_up = __ldg(&pklev[PKX(ib, IFC(nlay)) * N + col]);
        for (int k = nlay; k >= 1; --k) {
            const size_t idx_kl = (ig_base + (size_t)LAY(k - 1)) * N + col;
            const float odepth = fmaxf(0.0f, sdif * __ldg(&tautot[idx_kl]));
            float trng, atrgas, gasfac;
            lw_analytic_trans(odepth, trng, atrgas, gasfac);
            const float plfrac = __ldg(&fracs[idx_kl]);
            const float blay   = __ldg(&pklay[PKX(ib, IFC(k)) * N + col]);
            const float pk_dn  = __ldg(&pklev[PKX(ib, IFC(k - 1)) * N + col]);
            const float dplnku = pk_up - blay;
            const float dplnkd = pk_dn - blay;
            pk_up = pk_dn;
            const float gassrcd = (plfrac * (blay + dplnkd * gasfac)) * atrgas;
            gassrcu[k] = (plfrac * (blay + dplnku * gasfac)) * atrgas;
            trngas[k] = trng;
            radclrd = radclrd * trng + gassrcd;
            clrdrad[k - 1] += radclrd;
        }
        float radclru = semi * fracs[(ig_base + (size_t)LAY(0)) * N + col] * pk0 + reflct * radclrd;
        clrurad[0] += radclru;
        for (int k = 1; k <= nlay; ++k) {
            radclru = radclru * trngas[k] + gassrcu[k];
            clrurad[k] += radclru;
        }
    }

    for (int k = 0; k <= nlay; ++k) {
        const float u = clrurad[k];
        const float d = clrdrad[k];
        part[((size_t)(ib * 4 + 0) * nlp1 + k) * N + col] = u;
        part[((size_t)(ib * 4 + 1) * nlp1 + k) * N + col] = d;
        part[((size_t)(ib * 4 + 2) * nlp1 + k) * N + col] = u;
        part[((size_t)(ib * 4 + 3) * nlp1 + k) * N + col] = d;
    }
}

__device__ __forceinline__ void rb_band_cloudy(
    const int ib, const size_t N, const size_t col, const int nlay,
    const float* __restrict__ semiss, const float* __restrict__ cldfrc,
    const float* __restrict__ taucld, const float* __restrict__ tautot,
    const float* __restrict__ pklay, const float* __restrict__ pklev,
    const float* __restrict__ fracs, const float* __restrict__ secdif,
    const unsigned long long lstd_mask, const unsigned long long lstu_mask,
    const float* __restrict__ fac_buf, RbCarry& c, float* __restrict__ part)
{
    const float eps = 1.0e-6f;
    const int nlp1 = nlay + 1;
    const int nlp2 = nlay + 2;

    float toturad[LW_MAXL + 2], totdrad[LW_MAXL + 2], clrurad[LW_MAXL + 2], clrdrad[LW_MAXL + 2];
    float totsrcu[LW_MAXL + 2], trntot[LW_MAXL + 2], gassrcu[LW_MAXL + 2], trngas[LW_MAXL + 2];

    float radtotd = c.radtotd, radclrd = c.radclrd, totradd = c.totradd, clrradd = c.clrradd, rad = c.rad;
    float radtotu = c.radtotu, radclru = c.radclru, totradu = c.totradu, clrradu = c.clrradu;

    for (int k = 0; k <= nlay; ++k) {
        toturad[k] = 0.0f; totdrad[k] = 0.0f; clrurad[k] = 0.0f; clrdrad[k] = 0.0f;
    }
    const float semi = semiss[(size_t)ib * N + col];
    const float reflct = 1.0f - semi;
    const float sdif = secdif[(size_t)ib * N + col];
    const float pk0 = pklay[PKX(ib, IFC(0)) * N + col];

    for (int ig = RB_NS[ib]; ig < RB_NS[ib] + RB_NG[ib]; ++ig) {
        radtotd = 0.0f;
        radclrd = 0.0f;
        const size_t ig_base = (size_t)ig * (size_t)nlay;
        float pk_up = __ldg(&pklev[PKX(ib, IFC(nlay)) * N + col]);

        for (int k = nlay; k >= 1; --k) {
            const size_t idx_kl = (ig_base + (size_t)LAY(k - 1)) * N + col;
            const float odepth = fmaxf(0.0f, sdif * __ldg(&tautot[idx_kl]));
            float trng, atrgas, gasfac;
            lw_analytic_trans(odepth, trng, atrgas, gasfac);
            const float plfrac = __ldg(&fracs[idx_kl]);
            const float blay   = __ldg(&pklay[PKX(ib, IFC(k)) * N + col]);
            const float pk_dn  = __ldg(&pklev[PKX(ib, IFC(k - 1)) * N + col]);
            const float dplnku = pk_up - blay;
            const float dplnkd = pk_dn - blay;
            pk_up = pk_dn;
            const float gassrcd = (plfrac * (blay + dplnkd * gasfac)) * atrgas;
            gassrcu[k] = (plfrac * (blay + dplnku * gasfac)) * atrgas;
            trngas[k] = trng;
            const float clfr = cldfrc[(size_t)CFX(k) * N + col];

            if ((lstd_mask >> (k - 1)) & 1ULL) {
                totradd = clfr * radtotd;
                clrradd = radtotd - totradd;
                rad = 0.0f;
            }
            if (clfr >= eps) {
                const float odcld = sdif * taucld[((size_t)ib * (size_t)nlay + (size_t)LAY(k - 1)) * N + col];
                const float odtot = odepth + odcld;
                float trnt, atrtot, totfac;
                lw_analytic_trans(odtot, trnt, atrtot, totfac);
                const float totsrcd = (plfrac * (blay + dplnkd * totfac)) * atrtot;
                totsrcu[k] = (plfrac * (blay + dplnku * totfac)) * atrtot;
                trntot[k] = trnt;
                totradd = totradd * trnt + clfr * totsrcd;
                clrradd = clrradd * trng + (1.0f - clfr) * gassrcd;
                radtotd = totradd + clrradd;
                totdrad[k - 1] += radtotd;
                radclrd = radclrd * trng + gassrcd;
                clrdrad[k - 1] += radclrd;
                const float f_clr1d = fac_buf[FAC_AT(0, k - 1, N, nlp2, col)];
                const float f_cld1d = fac_buf[FAC_AT(1, k - 1, N, nlp2, col)];
                const float f_clr2d = fac_buf[FAC_AT(2, k - 1, N, nlp2, col)];
                const float f_cld2d = fac_buf[FAC_AT(3, k - 1, N, nlp2, col)];
                const float f_cmb1d = fac_buf[FAC_AT(4, k - 1, N, nlp2, col)];
                const float f_cmb2d = fac_buf[FAC_AT(5, k - 1, N, nlp2, col)];
                const float radmod = rad * (f_clr1d * trng + f_cld1d * trnt)
                                   - f_cmb1d * gassrcd + f_cmb2d * totsrcd;
                rad = -radmod + f_clr2d * (clrradd + radmod) - f_cld2d * (totradd - radmod);
                totradd += rad;
                clrradd -= rad;
            } else {
                radtotd = radtotd * trng + gassrcd;
                totdrad[k - 1] += radtotd;
                radclrd = radclrd * trng + gassrcd;
                clrdrad[k - 1] += radclrd;
            }
        }

        const float rad0 = semi * fracs[(ig_base + (size_t)LAY(0)) * N + col] * pk0;
        radtotu = rad0 + reflct * radtotd;
        toturad[0] += radtotu;
        radclru = rad0 + reflct * radclrd;
        clrurad[0] += radclru;

        for (int k = 1; k <= nlay; ++k) {
            const float clfr = cldfrc[(size_t)CFX(k) * N + col];
            const float trng = trngas[k];
            const float gasu = gassrcu[k];
            if ((lstu_mask >> (k - 1)) & 1ULL) {
                totradu = clfr * radtotu;
                clrradu = radtotu - totradu;
                rad = 0.0f;
            }
            if (clfr >= eps) {
                const float trnt = trntot[k];
                const float totu = totsrcu[k];
                totradu = totradu * trnt + clfr * totu;
                clrradu = clrradu * trng + (1.0f - clfr) * gasu;
                radtotu = totradu + clrradu;
                toturad[k] += radtotu;
                radclru = radclru * trng + gasu;
                clrurad[k] += radclru;
                const float f_clr1u = fac_buf[FAC_AT(6,  k + 1, N, nlp2, col)];
                const float f_cld1u = fac_buf[FAC_AT(7,  k + 1, N, nlp2, col)];
                const float f_clr2u = fac_buf[FAC_AT(8,  k + 1, N, nlp2, col)];
                const float f_cld2u = fac_buf[FAC_AT(9,  k + 1, N, nlp2, col)];
                const float f_cmb1u = fac_buf[FAC_AT(10, k + 1, N, nlp2, col)];
                const float f_cmb2u = fac_buf[FAC_AT(11, k + 1, N, nlp2, col)];
                const float radmod = rad * (f_clr1u * trng + f_cld1u * trnt)
                                   - f_cmb1u * gasu + f_cmb2u * totu;
                rad = -radmod + f_clr2u * (clrradu + radmod) - f_cld2u * (totradu - radmod);
                totradu += rad;
                clrradu -= rad;
            } else {
                radtotu = radtotu * trng + gasu;
                toturad[k] += radtotu;
                radclru = radclru * trng + gasu;
                clrurad[k] += radclru;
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

extern "C" __global__ void __launch_bounds__(128, 2) rrtm_lw_rtrnmr_bands_sf_fast(
    const int im, const int jm, const int nlay,
    const float* __restrict__ semiss,
    const float* __restrict__ cldfrc,
    const float* __restrict__ taucld,
    const float* __restrict__ tautot,
    const float* __restrict__ pklay,
    const float* __restrict__ pklev,
    const float* __restrict__ fracs,
    const float* __restrict__ secdif,
    const unsigned char* __restrict__ col_flags,
    const unsigned long long* __restrict__ lstd_masks,
    const unsigned long long* __restrict__ lstu_masks,
    const float* __restrict__ fac_buf,
    float* __restrict__ part)
{
    const size_t N = (size_t)jm * (size_t)im;
    const size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int ib = blockIdx.y;
    if (ib >= LW_NBANDS) return;
    const bool valid = (col < N);
    const unsigned char flg = valid ? col_flags[col] : (unsigned char)0;
    const int all_clear = __all_sync(0xffffffffu, !(flg & 1));
    if (!valid) return;
    if (all_clear) {
        rb_band_clear(ib, N, col, nlay, semiss, tautot, pklay, pklev, fracs, secdif, part);
        return;
    }
    const int serial = (flg & 2) ? 1 : 0;
    if (serial && ib != 0) return;

    const unsigned long long dm = lstd_masks[col];
    const unsigned long long um = lstu_masks[col];
    RbCarry c = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int b0 = serial ? 0 : ib;
    const int b1 = serial ? LW_NBANDS : ib + 1;
    for (int b = b0; b < b1; ++b) {
        rb_band_cloudy(b, N, col, nlay, semiss, cldfrc, taucld, tautot, pklay, pklev,
                       fracs, secdif, dm, um, fac_buf, c, part);
    }
}

// Register-streamed sum kernel: ZERO local memory stack (was 1584 B).
extern "C" __global__ void rrtm_lw_rtrnmr_sum_sf(
    const int im, const int jm, const int nlay, const int lhlw0,
    const float heatfac, const float fluxfac,
    const float* __restrict__ delp,
    const float* __restrict__ part,
    float* __restrict__ totuflux, float* __restrict__ totdflux, float* __restrict__ htr,
    float* __restrict__ totuclfl, float* __restrict__ totdclfl, float* __restrict__ htrcl)
{
    const size_t N = (size_t)jm * (size_t)im;
    const size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    const int nlp1 = nlay + 1;
    const float flxfac = 0.5f * fluxfac;

    float prev_fnet = 0.0f, prev_fnetc = 0.0f;
    for (int k = 0; k <= nlay; ++k) {
        float tuf = 0.0f, tdf = 0.0f, tuc = 0.0f, tdc = 0.0f;
        #pragma unroll 4
        for (int ib = 0; ib < LW_NBANDS; ++ib) {
            tuf += part[((size_t)(ib * 4 + 0) * nlp1 + k) * N + col];
            tdf += part[((size_t)(ib * 4 + 1) * nlp1 + k) * N + col];
            tuc += part[((size_t)(ib * 4 + 2) * nlp1 + k) * N + col];
            tdc += part[((size_t)(ib * 4 + 3) * nlp1 + k) * N + col];
        }
        tuf *= flxfac; tdf *= flxfac; tuc *= flxfac; tdc *= flxfac;
        totuflux[(size_t)IFC(k) * N + col] = tuf;
        totdflux[(size_t)IFC(k) * N + col] = tdf;
        totuclfl[(size_t)IFC(k) * N + col] = tuc;
        totdclfl[(size_t)IFC(k) * N + col] = tdc;
        const float fnet = tuf - tdf;
        const float fnetc = tuc - tdc;
        if (k >= 1) {
            const float rfdelp = heatfac / delp[(size_t)LAY(k - 1) * N + col];
            htr[(size_t)LAY(k - 1) * N + col] = (prev_fnet - fnet) * rfdelp;
            if (lhlw0) {
                htrcl[(size_t)LAY(k - 1) * N + col] = (prev_fnetc - fnetc) * rfdelp;
            }
        }
        prev_fnet = fnet;
        prev_fnetc = fnetc;
    }
}

#else  // NAMGPU_FAST_MATH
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
#endif  // NAMGPU_FAST_MATH
