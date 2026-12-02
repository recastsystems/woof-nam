// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family land_drag.
// Derived from the forward kernels in namgpu/kernels/ (phys_gwd_driver.cu, phys_noah_driver.cu, phys_noah_sfcdiags.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB Noah land surface and gravity-wave drag drivers), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// exact reverse-mode adjoint of phys_gwd_driver.cu
// + phys_gwd_col.cuh + phys_gwd_col_blocking.cu + phys_gwd_col_wave.cu
// Uses per-thread FP64 Wengert tape (RevVar) from ad_rev_tape.cuh.

#include "nmmb_common.cuh"
#include "ad_rev_tape.cuh"

#ifndef GWD_LM_MAX
#define GWD_LM_MAX 60
#endif
#ifndef GWD_COL_LMAX
#define GWD_COL_LMAX 64
#endif

// ---- Constants from phys_gwd_driver.cu ----
#define GWDD_G       ((double)9.806f)
#define GWDD_GHALF   ((double)(0.5f * 9.806f))
#define GWDD_THRESH  ((double)1.e-6f)

// ---- Constants from phys_gwd_col_blocking.cu ----
#define GWD_PI          3.1415926535897931
#define GWD_G           9.806
#define GWD_CP          1004.6
#define GWD_RD          287.04
#define GWD_RV          461.6
#define GWD_FV          (GWD_RV / GWD_RD - 1.0)
#define GWD_RDI         (1.0 / GWD_RD)
#define GWD_GOCP        (GWD_G / GWD_CP)
#define GWD_ROG         (1.0 / GWD_G)
#define GWD_ROG2        (GWD_ROG * GWD_ROG)
#define GWD_DW2MIN      1.0
#define GWD_RIMIN       (-100.0)
#define GWD_BNV2MIN     1.0e-5
#define GWD_HZERO       0.0
#define GWD_HNCRIT      8000.0
#define GWD_HMINMT      50.0
#define GWD_HPMIN       1.0
#define GWD_MINWND      0.1
#define GWD_RAD_TO_DEG  (180.0 / GWD_PI)
#define GWD_DEG_TO_RAD  (GWD_PI / 180.0)
#define GWD_MDIR        8
#define GWD_FDIR        (8.0 / (GWD_PI + GWD_PI))
#define GWD_LMAX        64

#define D3(p, k)  (p)[IDX3(i0, j0, (k) - 1, IM, JM)]
#define D2(p)     (p)[IDX2(i0, j0, IM)]

#define GWD_VTJ(k)  (D3(T1, k) * (1.0 + GWD_FV * D3(Q1, k)))
#define GWD_VTK(k)  (GWD_VTJ(k) / D3(PRSLK, k))
#define GWD_RO(k)   (GWD_RDI * D3(PRSL, k) / GWD_VTJ(k))

// ---- Constants from phys_gwd_col_wave.cu ----
#define GW_G       9.806
#define GW_ROGN    (-1000.0 * (1.0 / 9.806))
#define GW_RIC     0.25
#define GW_EFMIN   0.0
#define GW_EFMAX   10.0
#define GW_HPMAX   2400.0
#define GW_FRMAX   100.0
#define GW_CEOFRC  (0.8 / 1.0)
#define GW_CG      0.5
#define GW_GMAX    1.0
#define GW_VELEPS  1.0
#define GW_HZERO   0.0
#define GW_HONE    1.0
#define GW_HE_2    0.01
#define GW_HE_1    0.1

#define GW_FL(arr, k, p, np)   arr[((size_t)((k) - 1)) * (np) + (p)]
#define GW_CL(arr, k, c, npt)  arr[((size_t)((k) - 1)) * (npt) + (c)]

__constant__ int GWD_NWDIR[8] = {6, 7, 5, 8, 2, 3, 1, 4};

__device__ __forceinline__ RevVar gwd_ang_rev(const RevVar& thet, const RevVar& u, const RevVar& v)
{
    const RevVar phiang = atan2(v, u) * GWD_RAD_TO_DEG;
    RevVar ang = thet - phiang;
    if (ang > 90.0)  ang -= 180.0;
    if (ang < -90.0) ang += 180.0;
    return ang * GWD_DEG_TO_RAD;
}

__device__ __forceinline__ RevVar gwd_uds_rev(const RevVar& u, const RevVar& v)
{
    return fmax(sqrt(u * u + v * v), GWD_MINWND);
}

__device__ bool gwd_col_blocking_rev(const int i0, const int j0,
    const RevVar* U1, const RevVar* V1, const RevVar* T1, const RevVar* Q1,
    const RevVar* DEL, const RevVar* PRSL, const RevVar* PRSLK, const RevVar* PHIL,
    const RevVar* PRSI, const RevVar* PHII, const RevVar* OA4, const RevVar* CLX4,
    const RevVar* HPRIME, const RevVar* THETA, const RevVar* SIGMA, const RevVar* GAMMA,
    const RevVar* ELVMAX, const int* KPBL,
    RevVar* DUsfc, RevVar* DVsfc, RevVar* ELEVMX, int* IDXZB, int* KREF,
    RevVar* OA, RevVar* CLX, RevVar* UBAR, RevVar* VBAR, RevVar* ROLL,
    RevVar* BNV2BAR, RevVar* DELKS, RevVar* DELKS1, RevVar* ZBK, RevVar* WK,
    RevVar* DB, RevVar* BNV2, RevVar* RI_N, RevVar* RO, RevVar* TAUP,
    double CDMB, double SIGFAC, double DPMIN,
    int IM, int JM, int LM)
{
    const double cdmb   = CDMB;
    const double sigfac = SIGFAC;
    const double dpmin  = DPMIN;
    const int    KMM1   = LM - 1;
    const int    KMLL   = LM - 1;
    const int    KMPBL  = LM / 2;
    const size_t c2     = IDX2(i0, j0, IM);

    D2(DUsfc) = 0.0;
    D2(DVsfc) = 0.0;
    D2(ELEVMX) = ELVMAX[c2];
    for (int k = 1; k <= LM; ++k) {
        D3(DB, k) = 0.0;
        D3(BNV2, k) = 0.0;
        D3(RI_N, k) = 0.0;
        D3(RO, k) = 0.0;
    }
    for (int k = 1; k <= LM + 1; ++k) D3(TAUP, k) = 0.0;
    D3(BNV2, LM) = RevVar(nan(""));
    D3(RI_N, LM) = RevVar(nan(""));
    D2(IDXZB) = 0;
    D2(KREF) = 0;
    D2(OA) = 0.0;
    D2(CLX) = 0.0;
    D2(UBAR) = 0.0;
    D2(VBAR) = 0.0;
    D2(ROLL) = 0.0;
    D2(BNV2BAR) = 0.0;
    D2(DELKS) = 0.0;
    D2(DELKS1) = 0.0;
    D2(ZBK) = 0.0;
    D2(WK) = 0.0;

    const RevVar hp     = HPRIME[c2];
    const RevVar elvmax = ELVMAX[c2];
    if (!(elvmax > GWD_HMINMT && hp > GWD_HPMIN)) return false;

    const RevVar gam  = GAMMA[c2];
    const RevVar sig  = SIGMA[c2];
    const RevVar thet = THETA[c2];

    int iwklm  = 2;
    int kreflm = 0;
    int idxzb  = 0;
    const RevVar elevmx = fmin(elvmax + sigfac * hp, GWD_HNCRIT);
    RevVar wk_b = 0.0;

    RevVar bnv2lm[GWD_LMAX];
    for (int k = 0; k < GWD_LMAX; ++k) bnv2lm[k] = 0.0;

    for (int k = 1; k <= KMLL; ++k) {
        const RevVar pkp1log = D3(PHIL, k + 1) * GWD_ROG;
        const RevVar pklog   = D3(PHIL, k) * GWD_ROG;
        if (elevmx <= pkp1log && elevmx >= pklog) {
            wk_b = GWD_G * elevmx / (D3(PHIL, k + 1) - D3(PHIL, k));
            iwklm = max(iwklm, k + 1);
        }
    }

    for (int k = 1; k <= KMLL - 1; ++k) {
        const RevVar rdz = GWD_G / (D3(PHIL, k + 1) - D3(PHIL, k));
        const RevVar vk1 = GWD_VTK(k + 1);
        const RevVar vk  = GWD_VTK(k);
        const RevVar b   = (GWD_G + GWD_G) * rdz * (vk1 - vk) / (vk1 + vk);
        bnv2lm[k - 1] = fmax(b, GWD_BNV2MIN);
    }

    for (int kt = KMLL; kt >= 1; --kt) {
        if (kt < iwklm && kreflm == 0) kreflm = kt;
    }

    const RevVar delks_b  = 1.0 / (D3(PRSI, 1) - D3(PRSI, iwklm));
    const RevVar delks1_b = 1.0 / (D3(PRSL, 1) - D3(PRSL, iwklm));
    RevVar ubar_b = 0.0, vbar_b = 0.0, pe = 0.0, ek = 0.0;
    RevVar bnv2bar_b = (D3(PRSL, 1) - D3(PRSL, 2)) * delks1_b * bnv2lm[0];

    for (int k = 1; k <= kreflm; ++k) {
        RevVar rdelks = D3(DEL, k) * delks_b;
        ubar_b += rdelks * D3(U1, k);
        vbar_b += rdelks * D3(V1, k);
        rdelks = (D3(PRSL, k) - D3(PRSL, k + 1)) * delks1_b;
        bnv2bar_b += bnv2lm[k - 1] * rdelks;
    }

    for (int k = iwklm; k >= 1; --k) {
        const RevVar u = D3(U1, k);
        const RevVar v = D3(V1, k);
        const RevVar ang_k = gwd_ang_rev(thet, u, v);
        const RevVar uds_k = gwd_uds_rev(u, v);
        if (idxzb == 0) {
            pe += bnv2lm[k - 1] * (GWD_G * elevmx - D3(PHIL, k))
                  * (D3(PHII, k + 1) - D3(PHII, k)) * GWD_ROG2;
            const RevVar up = uds_k * cos(ang_k);
            ek = 0.5 * up * up;
            if (pe >= ek) idxzb = k;
        }
    }

    const RevVar zbk_b = elevmx - sqrt(ubar_b * ubar_b + vbar_b * vbar_b) / bnv2bar_b;

    if (idxzb > 0) {
        for (int k = idxzb; k >= 1; --k) {
            if (D3(PHIL, idxzb) > D3(PHIL, k)) {
                const RevVar zlen = sqrt((D3(PHIL, idxzb) - D3(PHIL, k))
                                         / (D3(PHIL, k) + GWD_G * hp));
                const RevVar ang_k  = gwd_ang_rev(thet, D3(U1, k), D3(V1, k));
                const RevVar uds_k  = gwd_uds_rev(D3(U1, k), D3(V1, k));
                const RevVar cosang = cos(ang_k);
                const RevVar sinang = sin(ang_k);
                const RevVar R = (cosang * cosang + gam * sinang * sinang)
                               / (gam * cosang * cosang + sinang * sinang);
                const RevVar dbtmp = 0.25 * cdmb
                                   * fmax(2.0 - 1.0 / R, GWD_HZERO) * sig
                                   * fmax(fmax(GWD_HZERO, cosang), gam * sinang)
                                   * zlen / hp;
                D3(DB, k) = fmax(GWD_HZERO, dbtmp * uds_k);
            }
        }
    }

    D2(ELEVMX) = elevmx;
    D2(IDXZB) = idxzb;
    D2(ZBK) = zbk_b;
    D2(WK) = wk_b;

    for (int k = 1; k <= LM; ++k) {
        D3(RO, k) = GWD_RO(k);
    }

    for (int k = 1; k <= KMM1; ++k) {
        const RevVar ti   = 2.0 / (D3(T1, k) + D3(T1, k + 1));
        const RevVar rdz  = GWD_G / (D3(PHIL, k + 1) - D3(PHIL, k));
        const RevVar tem1 = D3(U1, k) - D3(U1, k + 1);
        const RevVar tem2 = D3(V1, k) - D3(V1, k + 1);
        const RevVar dw2  = tem1 * tem1 + tem2 * tem2;
        const RevVar shr2 = fmax(dw2, GWD_DW2MIN) * rdz * rdz;
        const RevVar bvf2 = GWD_G * (GWD_GOCP + rdz * (GWD_VTJ(k + 1) - GWD_VTJ(k))) * ti;
        D3(RI_N, k) = fmax(bvf2 / shr2, GWD_RIMIN);
        const RevVar b = (GWD_G + GWD_G) * rdz * (GWD_VTK(k + 1) - GWD_VTK(k))
                       / (GWD_VTK(k + 1) + GWD_VTK(k));
        D3(BNV2, k) = fmax(b, GWD_BNV2MIN);
    }

    int iwk = 2;
    for (int k = 3; k <= KMPBL; ++k) {
        const RevVar tem = D3(PRSI, 1) - D3(PRSI, k);
        if (tem < dpmin) iwk = k;
    }
    const int kref = max(iwk, KPBL[c2] + 1);
    D2(KREF) = kref;

    const RevVar delks  = 1.0 / (D3(PRSI, 1) - D3(PRSI, kref));
    const RevVar delks1 = 1.0 / (D3(PRSL, 1) - D3(PRSL, kref));
    RevVar ubar = 0.0, vbar = 0.0, roll = 0.0;
    RevVar bnv2bar = (D3(PRSL, 1) - D3(PRSL, 2)) * delks1 * D3(BNV2, 1);

    for (int k = 1; k < kref; ++k) {
        RevVar rdelks = D3(DEL, k) * delks;
        ubar += rdelks * D3(U1, k);
        vbar += rdelks * D3(V1, k);
        roll += rdelks * D3(RO, k);
        rdelks = (D3(PRSL, k) - D3(PRSL, k + 1)) * delks1;
        bnv2bar += D3(BNV2, k) * rdelks;
    }

    const RevVar wdir = atan2(ubar, vbar) + GWD_PI;
    const int idir = (int)round(GWD_FDIR * wdir.v) % GWD_MDIR + 1;
    const int nwd  = GWD_NWDIR[idir - 1];
    const int m4   = (nwd - 1) % 4;
    const int sgn  = 1 - 2 * ((nwd - 1) / 4);
    D2(OA)  = (double)sgn * D3(OA4, m4 + 1);
    D2(CLX) = D3(CLX4, m4 + 1);

    D2(UBAR) = ubar;
    D2(VBAR) = vbar;
    D2(ROLL) = roll;
    D2(BNV2BAR) = bnv2bar;
    D2(DELKS) = delks;
    D2(DELKS1) = delks1;

    (void)pe;
    (void)ek;
    return true;
}

__device__ void gwd_col_wave_rev(
    const int c, const int p, const int npt, const int np, const int lm,
    const double dtphs, const RevVar cleff, const double factop, const double rlolev,
    RevVar* dusfc, RevVar* dvsfc, const RevVar* hprime, const RevVar* oc,
    const RevVar* u1, const RevVar* v1, const RevVar* del, const RevVar* prsi,
    RevVar* a, RevVar* b,
    const RevVar* ubar, const RevVar* vbar, const RevVar* roll, const RevVar* bnv2bar,
    const RevVar* oa, const RevVar* clx, const int* kref, const int* idxzb,
    const RevVar* ro, const RevVar* bnv2, const RevVar* ri_n, const RevVar* db,
    RevVar* taup, RevVar* taud, RevVar* velco)
{
    const int km = lm;
    const int kmm1 = lm - 1;
    const int lcap = km;
    const int lcapp1 = lcap + 1;

    const RevVar ubar_c = ubar[p];
    const RevVar vbar_c = vbar[p];
    const RevVar ulow = fmax(sqrt(ubar_c * ubar_c + vbar_c * vbar_c), GW_HONE);
    const RevVar uloi = 1.0 / ulow;
    RevVar dtfac = 1.0;
    bool icrilv = false;
    RevVar xn = 0.0;
    RevVar yn = 0.0;
    RevVar taub = 0.0;
    const int kr = kref[p];
    const RevVar oa_c = oa[p];
    const RevVar clx_c = clx[p];
    const RevVar roll_c = roll[p];
    const RevVar bnv2bar_c = bnv2bar[p];
    const RevVar oc_p = oc[p];
    const RevVar hprime_p = hprime[p];

    for (int k = 1; k <= kmm1; ++k) {
        GW_CL(velco, k, c, npt) = 0.5 * uloi *
            ((GW_FL(u1, k, p, np) + GW_FL(u1, k + 1, p, np)) * ubar_c +
             (GW_FL(v1, k, p, np) + GW_FL(v1, k + 1, p, np)) * vbar_c);
    }

    int kint = km;
    for (int k = 1; k <= kmm1; ++k) {
        if (k > kr) {
            if (GW_CL(velco, k, c, npt) < GW_VELEPS && kint == km) {
                kint = k + 1;
            }
        }
    }
    kint = kr;

    RevVar xlinv = 0.0;
    RevVar scor = 0.0;
    {
        const RevVar bnv = sqrt(bnv2bar_c);
        RevVar fr = bnv * uloi * fmin(hprime_p, GW_HPMAX);
        fr = fmin(fr, GW_FRMAX);
        xn = ubar_c * uloi;
        yn = vbar_c * uloi;

        RevVar efact = pow(oa_c + 2.0, GW_CEOFRC * fr);
        efact = fmin(fmax(efact, GW_EFMIN), GW_EFMAX);

        const RevVar coefm = pow(1.0 + clx_c, oa_c + 1.0);
        xlinv = coefm * cleff;

        const RevVar tem0 = fr * fr * oc_p;
        const RevVar gfobnv = GW_GMAX * tem0 / ((tem0 + GW_CG) * bnv);

        taub = xlinv * roll_c * ulow * ulow * ulow * gfobnv * efact;

        const int kk = max(1, kr - 1);
        const RevVar vk = GW_CL(velco, kk, c, npt);
        const RevVar tvel = fmax(vk * vk, GW_HE_1);
        scor = GW_FL(bnv2, kk, p, np) / tvel;
    }

    for (int k = 1; k <= lm + 1; ++k) {
        GW_CL(taup, k, c, npt) = 0.0;
    }
    for (int k = 1; k <= km; ++k) {
        if (k <= kr) {
            GW_CL(taup, k, c, npt) = taub;
        }
    }

    for (int k = 1; k <= kmm1; ++k) {
        const int kp1 = k + 1;
        if (k >= kr) {
            icrilv = icrilv || (GW_FL(ri_n, k, p, np) < GW_RIC) ||
                     (GW_CL(velco, k, c, npt) <= 0.0);
        }
        if (k >= kr) {
            if (!icrilv && GW_CL(taup, k, c, npt) > 0.0) {
                const RevVar temv = 1.0 / fmax(GW_CL(velco, k, c, npt), GW_HE_2);
                RevVar rscor;
                if (oa_c > 0.0 && kp1 < kint) {
                    const RevVar scork = GW_FL(bnv2, k, p, np) * temv * temv;
                    rscor = fmin(GW_HONE, scork / scor);
                    scor = scork;
                } else {
                    rscor = 1.0;
                }

                const RevVar brvf = sqrt(GW_FL(bnv2, k, p, np));
                const RevVar tem1 = xlinv * (GW_FL(ro, kp1, p, np) + GW_FL(ro, k, p, np)) *
                                    brvf * 0.5 * fmax(GW_CL(velco, k, c, npt), GW_HE_2);
                RevVar hd = sqrt(GW_CL(taup, k, c, npt) / tem1);
                const RevVar fro = brvf * hd * temv;

                const RevVar tem2 = sqrt(GW_FL(ri_n, k, p, np));
                const RevVar tem = 1.0 + tem2 * fro;
                const RevVar rim = GW_FL(ri_n, k, p, np) * (1.0 - fro) / (tem * tem);

                if (rim <= GW_RIC && (oa_c <= 0.0 || kp1 >= kint)) {
                    const RevVar temc = 2.0 + 1.0 / tem2;
                    hd = GW_CL(velco, k, c, npt) * (2.0 * sqrt(temc) - temc) / brvf;
                    GW_CL(taup, kp1, c, npt) = tem1 * hd * hd;
                } else {
                    GW_CL(taup, kp1, c, npt) = GW_CL(taup, k, c, npt) * rscor;
                }
                GW_CL(taup, kp1, c, npt) = fmin(GW_CL(taup, kp1, c, npt),
                                                GW_CL(taup, k, c, npt));
            }
        }
    }

    if (lcap <= km) {
        for (int klcap = lcapp1; klcap <= km + 1; ++klcap) {
            const RevVar sira = GW_FL(prsi, klcap, p, np) / GW_FL(prsi, lcap, p, np);
            GW_CL(taup, klcap, c, npt) = sira * GW_CL(taup, lcap, c, npt);
        }
    }

    for (int k = 1; k <= km; ++k) {
        GW_CL(taud, k, c, npt) = GW_G * (GW_CL(taup, k + 1, c, npt) - GW_CL(taup, k, c, npt)) /
                                 GW_FL(del, k, p, np);
    }

    for (int klcap = lcap; klcap <= km; ++klcap) {
        GW_CL(taud, klcap, c, npt) = GW_CL(taud, klcap, c, npt) * factop;
    }

    for (int k = 1; k <= kmm1; ++k) {
        if (k > kr && GW_FL(prsi, k, p, np) >= rlolev) {
            if (GW_CL(taud, k, c, npt) != 0.0) {
                const RevVar tem = dtphs * GW_CL(taud, k, c, npt);
                dtfac = fmin(dtfac, fabs(GW_CL(velco, k, c, npt) / tem));
            }
        }
    }

    const int idxzb_c = idxzb[p];
    for (int k = 1; k <= km; ++k) {
        const RevVar taud_k = GW_CL(taud, k, c, npt) * dtfac;
        GW_CL(taud, k, c, npt) = taud_k;
        const RevVar dtaux = taud_k * xn;
        const RevVar dtauy = taud_k * yn;
        const RevVar dk = GW_FL(del, k, p, np);
        if (k < idxzb_c && idxzb_c != 0) {
            const RevVar dbk = GW_FL(db, k, p, np);
            RevVar dbim = dbk / (1.0 + dbk * dtphs);
            dbim = fmax(dbim, GW_HZERO);
            GW_FL(a, k, p, np) = -dbim * GW_FL(v1, k, p, np) + GW_FL(a, k, p, np);
            GW_FL(b, k, p, np) = -dbim * GW_FL(u1, k, p, np) + GW_FL(b, k, p, np);
            dusfc[p] = dusfc[p] - dbim * GW_FL(v1, k, p, np) * dk;
            dvsfc[p] = dvsfc[p] - dbim * GW_FL(u1, k, p, np) * dk;
        } else {
            GW_FL(a, k, p, np) = dtauy + GW_FL(a, k, p, np);
            GW_FL(b, k, p, np) = dtaux + GW_FL(b, k, p, np);
            dusfc[p] = dusfc[p] + dtaux * dk;
            dvsfc[p] = dvsfc[p] + dtauy * dk;
        }
    }

    dusfc[p] = GW_ROGN * dusfc[p];
    dvsfc[p] = GW_ROGN * dvsfc[p];
}

__device__ void gwd_col_rev(
    RevVar* A, RevVar* B, RevVar* DUsfc, RevVar* DVsfc,
    const RevVar* U1, const RevVar* V1, const RevVar* T1, const RevVar* Q1,
    const RevVar* PRSI, const RevVar* DEL, const RevVar* PRSL,
    const RevVar* PRSLK, const RevVar* PHII, const RevVar* PHIL,
    const RevVar* HPRIME, const RevVar* OC, const RevVar* OA4,
    const RevVar* CLX4, const RevVar* THETA, const RevVar* SIGMA,
    const RevVar* GAMMA, const RevVar* ELVMAX,
    float cdmb, RevVar cleff, float sigfac, float factop, float rlolev,
    float dpmin, const int* KPBL, int imx, int im, int lm, double deltim)
{
    (void)imx; (void)im;
    RevVar ELEVMX, UBAR, VBAR, ROLL, BNV2BAR, DELKS, DELKS1, ZBK, WK, OA, CLX;
    int IDXZB, KREF;
    RevVar DB[GWD_COL_LMAX], BNV2[GWD_COL_LMAX], RI_N[GWD_COL_LMAX], RO[GWD_COL_LMAX];
    RevVar TAUP[GWD_COL_LMAX + 1], TAUPW[GWD_COL_LMAX + 1], TAUD[GWD_COL_LMAX + 1];
    RevVar VELCO[GWD_COL_LMAX + 1];

    const bool qualifies = gwd_col_blocking_rev(0, 0,
        U1, V1, T1, Q1, DEL, PRSL, PRSLK, PHIL, PRSI, PHII, OA4, CLX4, HPRIME, THETA, SIGMA, GAMMA,
        ELVMAX, KPBL, DUsfc, DVsfc, &ELEVMX, &IDXZB, &KREF, &OA, &CLX, &UBAR, &VBAR, &ROLL,
        &BNV2BAR, &DELKS, &DELKS1, &ZBK, &WK, DB, BNV2, RI_N, RO, TAUP,
        (double)cdmb, (double)sigfac, (double)dpmin, 1, 1, lm);
    if (!qualifies) return;

    gwd_col_wave_rev(0, 0, 1, 1, lm, deltim, cleff, (double)factop, (double)rlolev,
        DUsfc, DVsfc, HPRIME, OC, U1, V1, DEL, PRSI, A, B, &UBAR, &VBAR, &ROLL, &BNV2BAR, &OA, &CLX,
        &KREF, &IDXZB, RO, BNV2, RI_N, DB, TAUPW, TAUD, VELCO);
}

extern "C" __global__ void phys_gwd_driver_adj(
    // Forward inputs (FP32 / int32)
    const float* __restrict__ U, const float* __restrict__ V,
    const float* __restrict__ T, const float* __restrict__ Q,
    const float* __restrict__ DP, const float* __restrict__ PINT,
    const float* __restrict__ PMID, const float* __restrict__ EXNR,
    const float* __restrict__ Z, const int* __restrict__ KPBL,
    const float* __restrict__ HSTDV, const float* __restrict__ HCNVX,
    const float* __restrict__ HASYW, const float* __restrict__ HASYS,
    const float* __restrict__ HASYSW, const float* __restrict__ HASYNW,
    const float* __restrict__ HLENW, const float* __restrict__ HLENS,
    const float* __restrict__ HLENSW, const float* __restrict__ HLENNW,
    const float* __restrict__ HANGL, const float* __restrict__ HANIS,
    const float* __restrict__ HSLOP, const float* __restrict__ HZMAX,
    const float* __restrict__ CROT, const float* __restrict__ SROT,
    const float* __restrict__ cleff_dev,
    // Adjoints (FP64)
    double* __restrict__ adj_DUDT, double* __restrict__ adj_DVDT,
    double* __restrict__ adj_U, double* __restrict__ adj_V,
    double* __restrict__ adj_T, double* __restrict__ adj_Q,
    double* __restrict__ adj_DP, double* __restrict__ adj_PINT,
    double* __restrict__ adj_PMID, double* __restrict__ adj_EXNR,
    double* __restrict__ adj_Z,
    double* __restrict__ adj_HSTDV, double* __restrict__ adj_HCNVX,
    double* __restrict__ adj_HASYW, double* __restrict__ adj_HASYS,
    double* __restrict__ adj_HASYSW, double* __restrict__ adj_HASYNW,
    double* __restrict__ adj_HLENW, double* __restrict__ adj_HLENS,
    double* __restrict__ adj_HLENSW, double* __restrict__ adj_HLENNW,
    double* __restrict__ adj_HANGL, double* __restrict__ adj_HANIS,
    double* __restrict__ adj_HSLOP, double* __restrict__ adj_HZMAX,
    double* __restrict__ adj_CROT, double* __restrict__ adj_SROT,
    double* __restrict__ adj_UGWDsfc, double* __restrict__ adj_VGWDsfc,
    double* __restrict__ cleff_grad_buf,
    // Forward scalars
    float dtphs, float cdmb, float sigfac, float factop, float rlolev, float dpmin,
    int imx, int im, int jm, int lm, int its, int ite, int jts, int jte,
    // Tape buffers
    AdTapeNode* __restrict__ tape_nodes,
    double* __restrict__ tape_adjs,
    int32_t tape_cap,
    int32_t* __restrict__ tape_overflow,
    int32_t* __restrict__ tape_maxlen,
    int tid_base, int tid_count)
{
    // This launch's range of threads (namgpu.ad._buffers.tape_chunks): the tape is held for these only.
    if (_ad_flat_tid() < tid_base || _ad_flat_tid() >= tid_base + tid_count) return;
    const int nti = ite - its + 1;
    const int ntj = jte - jts + 1;
    const int col_ = blockIdx.x * blockDim.x + threadIdx.x;
    if (col_ >= nti * ntj) return;
    const int i0 = its + col_ % nti;
    const int j0 = jts + col_ / nti;
    const size_t ij = IDX2(i0, j0, im);

    cleff_grad_buf[col_] = 0.0;

    // Read pure-output cotangents and unconditionally no pure outputs on tile
    double g_dudt[GWD_LM_MAX], g_dvdt[GWD_LM_MAX];
    bool any_nonzero = false;
    for (int k0 = 0; k0 < lm; ++k0) {
        const int fl0 = lm - 1 - k0;
        const size_t idx = IDX3(i0, j0, fl0, im, jm);
        const double gu = adj_DUDT[idx];
        const double gv = adj_DVDT[idx];
        g_dudt[k0] = gu;
        g_dvdt[k0] = gv;
        adj_DUDT[idx] = 0.0;
        adj_DVDT[idx] = 0.0;
        if (gu != 0.0 || gv != 0.0) any_nonzero = true;
    }
    const double g_ugwdsfc = adj_UGWDsfc[ij];
    const double g_vgwdsfc = adj_VGWDsfc[ij];
    adj_UGWDsfc[ij] = 0.0;
    adj_VGWDsfc[ij] = 0.0;
    if (g_ugwdsfc != 0.0 || g_vgwdsfc != 0.0) any_nonzero = true;

    if (!any_nonzero) return;

    const int kpbl = KPBL[ij];
    if (kpbl <= 1 || kpbl > lm) return;

    const float TERRtest = HZMAX[ij] + sigfac * HSTDV[ij];
    const float TERRmin  = Z[IDX3(i0, j0, lm - 1, im, jm)] - Z[IDX3(i0, j0, lm, im, jm)];
    if (TERRtest < TERRmin) return;

    const int tid = _ad_flat_tid() - tid_base;
    AdThreadTape tape;
    tape.init(tape_nodes + (size_t)tid * (size_t)tape_cap,
              tape_adjs + (size_t)tid * (size_t)tape_cap,
              tape_cap);
    ad_bind_tape(&tape);

    const double DELTIM  = (double)dtphs;
    const float  rdtphs  = 1.0f / dtphs;
    const double RDELTIM = (double)rdtphs;
    const double G       = GWDD_G;
    const double GHALF   = GWDD_GHALF;
    const double THRESH  = GWDD_THRESH;
    const double C_MB    = (double)0.001f;

    const RevVar v_cleff = RevVar::input(cleff_dev[0]);
    const RevVar v_crot  = RevVar::input(CROT[ij]);
    const RevVar v_srot  = RevVar::input(SROT[ij]);

    RevVar u_in[GWD_LM_MAX], v_in[GWD_LM_MAX], t_in[GWD_LM_MAX], q_in[GWD_LM_MAX];
    RevVar dp_in[GWD_LM_MAX], pmid_in[GWD_LM_MAX], exnr_in[GWD_LM_MAX];
    RevVar pint_in[GWD_LM_MAX + 1], z_in[GWD_LM_MAX + 1];

    for (int l0 = 0; l0 < lm; ++l0) {
        const size_t idx = IDX3(i0, j0, l0, im, jm);
        u_in[l0]    = RevVar::input(U[idx]);
        v_in[l0]    = RevVar::input(V[idx]);
        t_in[l0]    = RevVar::input(T[idx]);
        q_in[l0]    = RevVar::input(Q[idx]);
        dp_in[l0]   = RevVar::input(DP[idx]);
        pmid_in[l0] = RevVar::input(PMID[idx]);
        exnr_in[l0] = RevVar::input(EXNR[idx]);
    }
    for (int l0 = 0; l0 <= lm; ++l0) {
        const size_t idx = IDX3(i0, j0, l0, im, jm);
        pint_in[l0] = RevVar::input(PINT[idx]);
        z_in[l0]    = RevVar::input(Z[idx]);
    }

    RevVar DUDTcol[GWD_LM_MAX], DVDTcol[GWD_LM_MAX];
    RevVar Ucol[GWD_LM_MAX], Vcol[GWD_LM_MAX], Tcol[GWD_LM_MAX], Qcol[GWD_LM_MAX];
    RevVar DPcol[GWD_LM_MAX], Pcol[GWD_LM_MAX], EXNcol[GWD_LM_MAX], PHIcol[GWD_LM_MAX];
    RevVar PINTcol[GWD_LM_MAX + 1], PHILIcol[GWD_LM_MAX + 1];
    RevVar DUsfc[1], DVsfc[1];
    RevVar HPRIME[1], OC[1], OA4[4], CLX4[4], THETA[1], SIGMA[1], GAMMA[1], ELVMAX[1];
    int LPBL[1];

    for (int k0 = 0; k0 < lm; ++k0) {
        const int fl0 = lm - 1 - k0;
        DUDTcol[k0] = 0.0;
        DVDTcol[k0] = 0.0;
        Ucol[k0] = u_in[fl0] * v_crot + v_in[fl0] * v_srot;
        Vcol[k0] = v_in[fl0] * v_crot - u_in[fl0] * v_srot;
        Tcol[k0] = t_in[fl0];
        Qcol[k0] = q_in[fl0];

        DPcol[k0]   = C_MB * dp_in[fl0];
        PINTcol[k0] = C_MB * pint_in[fl0 + 1];
        Pcol[k0]    = C_MB * pmid_in[fl0];
        EXNcol[k0]  = exnr_in[fl0];

        PHILIcol[k0] = G * (z_in[fl0 + 1] - z_in[lm]);
        PHIcol[k0]   = GHALF * (z_in[fl0 + 1] + z_in[fl0]) - G * z_in[lm];
    }
    PINTcol[lm]  = C_MB * pint_in[0];
    PHILIcol[lm] = G * (z_in[0] - z_in[lm]);

    HPRIME[0] = RevVar::input(HSTDV[ij]);
    OC[0]     = RevVar::input(HCNVX[ij]);
    OA4[0]    = RevVar::input(HASYW[ij]);
    OA4[1]    = RevVar::input(HASYS[ij]);
    OA4[2]    = RevVar::input(HASYSW[ij]);
    OA4[3]    = RevVar::input(HASYNW[ij]);
    CLX4[0]   = RevVar::input(HLENW[ij]);
    CLX4[1]   = RevVar::input(HLENS[ij]);
    CLX4[2]   = RevVar::input(HLENSW[ij]);
    CLX4[3]   = RevVar::input(HLENNW[ij]);
    THETA[0]  = RevVar::input(HANGL[ij]);
    SIGMA[0]  = RevVar::input(HSLOP[ij]);
    GAMMA[0]  = RevVar::input(HANIS[ij]);
    ELVMAX[0] = RevVar::input(HZMAX[ij]);
    LPBL[0]   = lm + 1 - kpbl;

    DUsfc[0] = 0.0;
    DVsfc[0] = 0.0;

    gwd_col_rev(DVDTcol, DUDTcol, DUsfc, DVsfc,
                Ucol, Vcol, Tcol, Qcol, PINTcol, DPcol, Pcol, EXNcol, PHILIcol, PHIcol,
                HPRIME, OC, OA4, CLX4, THETA, SIGMA, GAMMA, ELVMAX,
                cdmb, v_cleff, sigfac, factop, rlolev, dpmin,
                LPBL, imx, 1, lm, DELTIM);

    RevVar dudt_out[GWD_LM_MAX], dvdt_out[GWD_LM_MAX];
    bool wrote_level[GWD_LM_MAX];
    for (int k0 = 0; k0 < lm; ++k0) {
        const int fl0 = lm - 1 - k0;
        const RevVar TEST = fabs(DUDTcol[k0]) + fabs(DVDTcol[k0]);
        if (TEST > THRESH) {
            wrote_level[k0] = true;
            const RevVar Ugeo = Ucol[k0] + DUDTcol[k0] * DELTIM;
            const RevVar Vgeo = Vcol[k0] + DVDTcol[k0] * DELTIM;
            const RevVar Umod = Ugeo * v_crot - Vgeo * v_srot;
            const RevVar Vmod = Ugeo * v_srot + Vgeo * v_crot;
            dudt_out[k0] = RDELTIM * (Umod - u_in[fl0]);
            dvdt_out[k0] = RDELTIM * (Vmod - v_in[fl0]);
        } else {
            wrote_level[k0] = false;
        }
    }

    const RevVar ugwd_out = DUsfc[0] * v_crot - DVsfc[0] * v_srot;
    const RevVar vgwd_out = DUsfc[0] * v_srot + DVsfc[0] * v_crot;

    if (tape.overflow) atomicOr(tape_overflow, 1);
    if (tape_maxlen) atomicMax(tape_maxlen, tape.len);

    tape.zero_adjs();
    for (int k0 = 0; k0 < lm; ++k0) {
        if (wrote_level[k0]) {
            tape.seed(dudt_out[k0].idx, g_dudt[k0]);
            tape.seed(dvdt_out[k0].idx, g_dvdt[k0]);
        }
    }
    tape.seed(ugwd_out.idx, g_ugwdsfc);
    tape.seed(vgwd_out.idx, g_vgwdsfc);
    tape.backward();

    for (int l0 = 0; l0 < lm; ++l0) {
        const size_t idx = IDX3(i0, j0, l0, im, jm);
        adj_U[idx]    += tape.grad(u_in[l0].idx);
        adj_V[idx]    += tape.grad(v_in[l0].idx);
        adj_T[idx]    += tape.grad(t_in[l0].idx);
        adj_Q[idx]    += tape.grad(q_in[l0].idx);
        adj_DP[idx]   += tape.grad(dp_in[l0].idx);
        adj_PMID[idx] += tape.grad(pmid_in[l0].idx);
        adj_EXNR[idx] += tape.grad(exnr_in[l0].idx);
    }
    for (int l0 = 0; l0 <= lm; ++l0) {
        const size_t idx = IDX3(i0, j0, l0, im, jm);
        adj_PINT[idx] += tape.grad(pint_in[l0].idx);
        adj_Z[idx]    += tape.grad(z_in[l0].idx);
    }

    adj_HSTDV[ij]  += tape.grad(HPRIME[0].idx);
    adj_HCNVX[ij]  += tape.grad(OC[0].idx);
    adj_HASYW[ij]  += tape.grad(OA4[0].idx);
    adj_HASYS[ij]  += tape.grad(OA4[1].idx);
    adj_HASYSW[ij] += tape.grad(OA4[2].idx);
    adj_HASYNW[ij] += tape.grad(OA4[3].idx);
    adj_HLENW[ij]  += tape.grad(CLX4[0].idx);
    adj_HLENS[ij]  += tape.grad(CLX4[1].idx);
    adj_HLENSW[ij] += tape.grad(CLX4[2].idx);
    adj_HLENNW[ij] += tape.grad(CLX4[3].idx);
    adj_HANGL[ij]  += tape.grad(THETA[0].idx);
    adj_HSLOP[ij]  += tape.grad(SIGMA[0].idx);
    adj_HANIS[ij]  += tape.grad(GAMMA[0].idx);
    adj_HZMAX[ij]  += tape.grad(ELVMAX[0].idx);
    adj_CROT[ij]   += tape.grad(v_crot.idx);
    adj_SROT[ij]   += tape.grad(v_srot.idx);
    cleff_grad_buf[col_] = tape.grad(v_cleff.idx);
}

extern "C" __global__ void phys_gwd_reduce_cleff(
    const double* __restrict__ cleff_grad_buf,
    double* __restrict__ adj_cleff_dev,
    int n_cols)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double s = 0.0;
        for (int i = 0; i < n_cols; ++i) s += cleff_grad_buf[i];
        adj_cleff_dev[0] += s;
    }
}
