// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family land_drag.
// Derived from the forward kernels in namgpu/kernels/ (phys_gwd_driver.cu, phys_noah_driver.cu, phys_noah_sfcdiags.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB Noah land surface and gravity-wave drag drivers), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// exact reverse-mode adjoint of phys_noah_driver.cu
// + phys_noah_sflx.cuh + phys_noah_nopac.cu + phys_noah_snopac.cuh
// Uses per-thread FP64 Wengert tape (RevVar) from ad_rev_tape.cuh.

#include "nmmb_common.cuh"
#include "ad_rev_tape.cuh"

#define NS 4
#define NOPAC_SIGMA 5.67E-8f
#define NOPAC_T0    273.15f

#define NAM_SNOPAC_NSOIL     4
#define NAM_SNOPAC_ESDMIN    1.0e-6f
#define NAM_SNOPAC_LSUBC     2.501000e+6f
#define NAM_SNOPAC_LSUBS     2.83e+6f
#define NAM_SNOPAC_TFREEZ    273.15f
#define NAM_SNOPAC_EMISSI_S  0.95f
#define NAM_SNOPAC_SIGMA     5.67E-8f
#define NAM_SNOPAC_CPH2O     4.218E+3f
#define NAM_SNOPAC_CPICE     2.106E+3f
#define NAM_SNOPAC_LSUBF     3.335E+5f

#define NOAH_A2        17.67f
#define NOAH_A3        273.15f
#define NOAH_A4        29.65f
#define NOAH_A23M4     (NOAH_A2 * (NOAH_A3 - NOAH_A4))
#define NOAH_ROW       1.0e3f
#define NOAH_XLF       3.50e5f
#define NOAH_XLV       2.5e6f
#define NOAH_RHOWATER  1.0e3f
#define NOAH_R_D       287.04f
#define NOAH_CP        1004.6f
#define NOAH_CAPA      (NOAH_R_D / NOAH_CP)
#define NOAH_NSOIL_MAX 4

// ---------------------------------------------------------------- WDFCND
__device__ static void nam_wdfcnd_rev(RevVar smc, RevVar smcmax, RevVar bexp, RevVar dksat,
                                      RevVar dwsat, RevVar sicemax, RevVar& wdf, RevVar& wcnd)
{
    RevVar factr1 = 0.2f / smcmax;
    RevVar factr2 = smc / smcmax;
    RevVar expon = bexp + 2.0f;
    wdf = dwsat * powf(factr2, expon);
    if (sicemax > 0.0f) {
        RevVar vkwgt = 1.0f / (1.0f + powf(500.0f * sicemax, 3.0f));
        wdf = vkwgt * wdf + (1.0f - vkwgt) * dwsat * powf(factr1, expon);
    }
    expon = (2.0f * bexp) + 3.0f;
    wcnd = dksat * powf(factr2, expon);
}

// ---------------------------------------------------------------- TDFCND
__device__ static RevVar nam_tdfcnd_rev(RevVar smc, RevVar qz, RevVar smcmax, RevVar sh2o)
{
    const float thkice = 2.2f, thkw = 0.57f, thko = 2.0f, thkqtz = 7.7f;
    RevVar satratio = smc / smcmax;
    RevVar thks = powf(thkqtz, qz) * powf(thko, 1.0f - qz);
    RevVar xunfroz = sh2o / smc;
    RevVar xu = xunfroz * smcmax;
    RevVar thksat = powf(thks, 1.0f - smcmax) * powf(thkice, smcmax - xu) * powf(thkw, xu);
    RevVar gammd = (1.0f - smcmax) * 2700.0f;
    RevVar thkdry = (0.135f * gammd + 64.7f) / (2700.0f - 0.947f * gammd);
    RevVar ake;
    if ((sh2o + 0.0005f) < smc) {
        ake = satratio;
    } else {
        if (satratio > 0.1f) ake = log10f(satratio) + 1.0f;
        else ake = 0.0f;
    }
    return ake * (thksat - thkdry) + thkdry;
}

// ---------------------------------------------------------------- FRH2O
__device__ static RevVar nam_frh2o_rev(RevVar tkelv, RevVar smc, RevVar sh2o, RevVar smcmax,
                                       RevVar bexp, RevVar psis)
{
    const float ck = 8.0f, blim = 5.5f, error = 0.005f, hlice = 3.335E5f, gs = 9.81f;
    RevVar bx = bexp;
    if (bexp > blim) bx = blim;
    int nlog = 0, kcount = 0;
    if (tkelv > (NOPAC_T0 - 1.0E-3f)) return smc;
    RevVar swl = smc - sh2o;
    if (swl > (smc - 0.02f)) swl = smc - 0.02f;
    if (swl < 0.0f) swl = 0.0f;
    while (nlog < 10 && kcount == 0) {
        nlog = nlog + 1;
        RevVar df = logf((psis * gs / hlice) * powf(1.0f + ck * swl, 2.0f)
                         * powf(smcmax / (smc - swl), bx))
                    - logf(-(tkelv - NOPAC_T0) / tkelv);
        RevVar denom = 2.0f * ck / (1.0f + ck * swl) + bx / (smc - swl);
        RevVar swlk = swl - df / denom;
        if (swlk > (smc - 0.02f)) swlk = smc - 0.02f;
        if (swlk < 0.0f) swlk = 0.0f;
        RevVar dswl = fabsf(swlk - swl);
        swl = swlk;
        if (dswl <= error) kcount = kcount + 1;
    }
    RevVar freev = smc - swl;
    if (kcount == 0) {
        RevVar fk = powf((hlice / (gs * (-psis))) * ((tkelv - NOPAC_T0) / tkelv), -1.0f / bx) * smcmax;
        if (fk < 0.02f) fk = 0.02f;
        freev = fminf(fk, smc);
    }
    return freev;
}

// ---------------------------------------------------------------- TBND
__device__ static RevVar nam_tbnd_rev(RevVar tu, RevVar tb, const RevVar* zsoil, RevVar zbot, int k, int nsoil)
{
    RevVar zup = (k == 1) ? RevVar(0.0f) : zsoil[k - 2];
    RevVar zb = (k == nsoil) ? (2.0f * zbot - zsoil[k - 1]) : zsoil[k];
    return tu + (tb - tu) * (zup - zsoil[k - 1]) / (zup - zb);
}

// ---------------------------------------------------------------- TMPAVG
__device__ static RevVar nam_tmpavg_rev(RevVar tup, RevVar tm, RevVar tdn, const RevVar* zsoil, int k)
{
    const float t0 = 2.7315E2f;
    RevVar dz = (k == 1) ? (-zsoil[0]) : (zsoil[k - 2] - zsoil[k - 1]);
    RevVar dzh = dz * 0.5f;
    RevVar tavg;
    if (tup < t0) {
        if (tm < t0) {
            if (tdn < t0) {
                tavg = (tup + 2.0f * tm + tdn) / 4.0f;
            } else {
                RevVar x0 = (t0 - tm) * dzh / (tdn - tm);
                tavg = 0.5f * (tup * dzh + tm * (dzh + x0) + t0 * (2.0f * dzh - x0)) / dz;
            }
        } else {
            if (tdn < t0) {
                RevVar xup = (t0 - tup) * dzh / (tm - tup);
                RevVar xdn = dzh - (t0 - tm) * dzh / (tdn - tm);
                tavg = 0.5f * (tup * xup + t0 * (2.0f * dz - xup - xdn) + tdn * xdn) / dz;
            } else {
                RevVar xup = (t0 - tup) * dzh / (tm - tup);
                tavg = 0.5f * (tup * xup + t0 * (2.0f * dz - xup)) / dz;
            }
        }
    } else {
        if (tm < t0) {
            if (tdn < t0) {
                RevVar xup = dzh - (t0 - tup) * dzh / (tm - tup);
                tavg = 0.5f * (t0 * (dz - xup) + tm * (dzh + xup) + tdn * dzh) / dz;
            } else {
                RevVar xup = dzh - (t0 - tup) * dzh / (tm - tup);
                RevVar xdn = (t0 - tm) * dzh / (tdn - tm);
                tavg = 0.5f * (t0 * (2.0f * dz - xup - xdn) + tm * (xup + xdn)) / dz;
            }
        } else {
            if (tdn < t0) {
                RevVar xdn = dzh - (t0 - tm) * dzh / (tdn - tm);
                tavg = (t0 * (dz - xdn) + 0.5f * (t0 + tdn) * xdn) / dz;
            } else {
                tavg = (tup + 2.0f * tm + tdn) / 4.0f;
            }
        }
    }
    return tavg;
}

// ---------------------------------------------------------------- SNKSRC
__device__ static void nam_snksrc_rev(RevVar& tsnsr, RevVar tavg, RevVar smc, RevVar& sh2o,
                                      const RevVar* zsoil, RevVar smcmax, RevVar psisat,
                                      RevVar bexp, float dt, int k, RevVar qtot)
{
    const float dh2o = 1.0000E3f, hlice = 3.3350E5f;
    RevVar dz = (k == 1) ? (-zsoil[0]) : (zsoil[k - 2] - zsoil[k - 1]);
    RevVar freev = nam_frh2o_rev(tavg, smc, sh2o, smcmax, bexp, psisat);
    RevVar xh2o = sh2o + qtot * dt / (dh2o * hlice * dz);
    if (xh2o < sh2o && xh2o < freev) {
        if (freev > sh2o) xh2o = sh2o;
        else xh2o = freev;
    }
    if (xh2o > sh2o && xh2o > freev) {
        if (freev < sh2o) xh2o = sh2o;
        else xh2o = freev;
    }
    if (xh2o < 0.0f) xh2o = 0.0f;
    if (xh2o > smc) xh2o = smc;
    tsnsr = -dh2o * hlice * dz * (xh2o - sh2o) / dt;
    sh2o = xh2o;
}

// ---------------------------------------------------------------- ROSR12
__device__ static void nam_rosr12_rev(RevVar* p, const RevVar* a, const RevVar* b, RevVar* c,
                                      const RevVar* d, RevVar* delta, int n)
{
    c[n - 1] = 0.0f;
    p[0] = -c[0] / b[0];
    delta[0] = d[0] / b[0];
    for (int k = 1; k < n; ++k) {
        RevVar rden = 1.0f / (b[k] + a[k] * p[k - 1]);
        p[k] = -c[k] * rden;
        delta[k] = (d[k] - a[k] * delta[k - 1]) * rden;
    }
    p[n - 1] = delta[n - 1];
    for (int kk = n - 2; kk >= 0; --kk) {
        p[kk] = p[kk] * p[kk + 1] + delta[kk];
    }
}

// ---------------------------------------------------------------- SRT
__device__ static void nam_srt_rev(RevVar* rhstt, RevVar edir, const RevVar* et, const RevVar* sh2o,
                                   const RevVar* sh2oa, int nsoil, RevVar pcpdrp, const RevVar* zsoil,
                                   RevVar dwsat, RevVar dksat, RevVar smcmax, RevVar bexp,
                                   RevVar& runoff1, RevVar& runoff2, float dt, RevVar smcwlt,
                                   RevVar slope, RevVar kdt, RevVar frzx, const RevVar* sice,
                                   RevVar* ai, RevVar* bi, RevVar* ci)
{
    const int cvfrz = 3;
    RevVar sicemax = 0.0f;
    for (int ks = 0; ks < nsoil; ++ks)
        if (sice[ks] > sicemax) sicemax = sice[ks];
    RevVar pddum = pcpdrp;
    RevVar wdf, wcnd;
    RevVar dmax[NS];
    runoff1 = 0.0f;
    if (pcpdrp != 0.0f) {
        float dt1 = dt / 86400.0f;
        RevVar smcav = smcmax - smcwlt;
        dmax[0] = -zsoil[0] * smcav;
        RevVar dice = -zsoil[0] * sice[0];
        dmax[0] = dmax[0] * (1.0f - (sh2oa[0] + sice[0] - smcwlt) / smcav);
        RevVar dd = dmax[0];
        for (int ks = 1; ks < nsoil; ++ks) {
            dice = dice + (zsoil[ks - 1] - zsoil[ks]) * sice[ks];
            dmax[ks] = (zsoil[ks - 1] - zsoil[ks]) * smcav;
            dmax[ks] = dmax[ks] * (1.0f - (sh2oa[ks] + sice[ks] - smcwlt) / smcav);
            dd = dd + dmax[ks];
        }
        RevVar val = (1.0f - expf(-kdt * dt1));
        RevVar ddt = dd * val;
        RevVar px = pcpdrp * dt;
        if (px < 0.0f) px = 0.0f;
        RevVar infmax = (px * (ddt / (px + ddt))) / dt;
        RevVar fcr = 1.0f;
        if (dice > 1.0E-2f) {
            RevVar acrt = (float)cvfrz * frzx / dice;
            RevVar sum = 1.0f;
            sum = sum + (acrt * acrt) / 2.0f;
            sum = sum + acrt / 1.0f;
            fcr = 1.0f - expf(-acrt) * sum;
        }
        infmax = infmax * fcr;
        RevVar mxsmc = sh2oa[0];
        nam_wdfcnd_rev(mxsmc, smcmax, bexp, dksat, dwsat, sicemax, wdf, wcnd);
        infmax = fmaxf(infmax, wcnd);
        infmax = fminf(infmax, px);
        if (pcpdrp > infmax) {
            runoff1 = pcpdrp - infmax;
            pddum = infmax;
        }
    }
    RevVar mxsmc = sh2oa[0];
    nam_wdfcnd_rev(mxsmc, smcmax, bexp, dksat, dwsat, sicemax, wdf, wcnd);
    RevVar ddz = 1.0f / (-0.5f * zsoil[1]);
    ai[0] = 0.0f;
    bi[0] = wdf * ddz / (-zsoil[0]);
    ci[0] = -bi[0];
    RevVar dsmdz = (sh2o[0] - sh2o[1]) / (-0.5f * zsoil[1]);
    rhstt[0] = (wdf * dsmdz + wcnd - pddum + edir + et[0]) / zsoil[0];
    RevVar ddz2 = 0.0f;
    for (int k = 2; k <= nsoil; ++k) {
        RevVar denom2 = (zsoil[k - 2] - zsoil[k - 1]);
        RevVar slopx, wdf2, wcnd2, dsmdz2, denom = 0.0f;
        if (k != nsoil) {
            slopx = 1.0f;
            RevVar mxsmc2 = sh2oa[k - 1];
            nam_wdfcnd_rev(mxsmc2, smcmax, bexp, dksat, dwsat, sicemax, wdf2, wcnd2);
            denom = (zsoil[k - 2] - zsoil[k]);
            dsmdz2 = (sh2o[k - 1] - sh2o[k]) / (denom * 0.5f);
            ddz2 = 2.0f / denom;
            ci[k - 1] = -wdf2 * ddz2 / denom2;
        } else {
            slopx = slope;
            nam_wdfcnd_rev(sh2oa[nsoil - 1], smcmax, bexp, dksat, dwsat, sicemax, wdf2, wcnd2);
            dsmdz2 = 0.0f;
            ci[k - 1] = 0.0f;
        }
        RevVar numer = (wdf2 * dsmdz2) + slopx * wcnd2 - (wdf * dsmdz) - wcnd + et[k - 1];
        rhstt[k - 1] = numer / (-denom2);
        ai[k - 1] = -wdf * ddz / denom2;
        bi[k - 1] = -(ai[k - 1] + ci[k - 1]);
        if (k == nsoil) runoff2 = slopx * wcnd2;
        if (k != nsoil) {
            wdf = wdf2;
            wcnd = wcnd2;
            dsmdz = dsmdz2;
            ddz = ddz2;
        }
    }
}

// ---------------------------------------------------------------- SSTEP
__device__ static void nam_sstep_rev(RevVar* sh2oout, const RevVar* sh2oin, RevVar& cmc, RevVar* rhstt,
                                     RevVar rhsct, float dt, int nsoil, RevVar smcmax, RevVar cmcmax,
                                     RevVar smcwlt, RevVar& runoff3, const RevVar* zsoil, RevVar* smc,
                                     const RevVar* sice, RevVar* ai, RevVar* bi, RevVar* ci)
{
    RevVar rhsttin[NS], ciin[NS];
    for (int k = 0; k < nsoil; ++k) {
        rhstt[k] = rhstt[k] * dt;
        ai[k] = ai[k] * dt;
        bi[k] = 1.0f + bi[k] * dt;
        ci[k] = ci[k] * dt;
    }
    for (int k = 0; k < nsoil; ++k) rhsttin[k] = rhstt[k];
    for (int k = 0; k < nsoil; ++k) ciin[k] = ci[k];
    nam_rosr12_rev(ci, ai, bi, ciin, rhsttin, rhstt, nsoil);
    RevVar wplus = 0.0f;
    runoff3 = 0.0f;
    RevVar ddz = -zsoil[0];
    for (int k = 0; k < nsoil; ++k) {
        if (k != 0) ddz = zsoil[k - 1] - zsoil[k];
        sh2oout[k] = sh2oin[k] + ci[k] + wplus / ddz;
        RevVar stot = sh2oout[k] + sice[k];
        if (stot > smcmax) {
            if (k == 0) ddz = -zsoil[0];
            else ddz = -zsoil[k] + zsoil[k - 1];
            wplus = (stot - smcmax) * ddz;
        } else {
            wplus = 0.0f;
        }
        smc[k] = fmaxf(fminf(stot, smcmax), 0.02f);
        smc[k] = fmaxf(smc[k], smcwlt);
        sh2oout[k] = fmaxf((smc[k] - sice[k]), 0.0f);
    }
    runoff3 = wplus;
    cmc = cmc + dt * rhsct;
    if (cmc < 1.0E-20f) cmc = 0.0f;
    cmc = fminf(cmc, cmcmax);
}

// ---------------------------------------------------------------- SMFLX
__device__ static void nopac_smflx_rev(RevVar* smc, int nsoil, RevVar& cmc, float dt, RevVar prcp1,
                                       const RevVar* zsoil, RevVar* sh2o, RevVar slope, RevVar kdt,
                                       RevVar frzfactor, RevVar smcmax, RevVar bexp, RevVar smcwlt,
                                       RevVar dksat, RevVar dwsat, RevVar shdfac, RevVar cmcmax,
                                       RevVar& runoff1, RevVar& runoff2, RevVar& runoff3,
                                       RevVar edir, RevVar ec, const RevVar* et, RevVar& drip)
{
    RevVar dummy = 0.0f;
    RevVar rhsct = shdfac * prcp1 - ec;
    drip = 0.0f;
    RevVar trhsct = dt * rhsct;
    RevVar excess = cmc + trhsct;
    if (excess > cmcmax) drip = excess - cmcmax;
    RevVar pcpdrp = (1.0f - shdfac) * prcp1 + drip / dt;
    RevVar sice[NS], sh2oa[NS], sh2ofg[NS], rhstt[NS], ai[NS], bi[NS], ci[NS];
    for (int k = 0; k < nsoil; ++k) sice[k] = smc[k] - sh2o[k];
    if ((pcpdrp * dt) > (0.001f * 1000.0f * (-zsoil[0]) * smcmax)) {
        nam_srt_rev(rhstt, edir, et, sh2o, sh2o, nsoil, pcpdrp, zsoil, dwsat, dksat, smcmax, bexp,
                    runoff1, runoff2, dt, smcwlt, slope, kdt, frzfactor, sice, ai, bi, ci);
        nam_sstep_rev(sh2ofg, sh2o, dummy, rhstt, rhsct, dt, nsoil, smcmax, cmcmax, smcwlt,
                      runoff3, zsoil, smc, sice, ai, bi, ci);
        for (int k = 0; k < nsoil; ++k) sh2oa[k] = (sh2o[k] + sh2ofg[k]) * 0.5f;
        nam_srt_rev(rhstt, edir, et, sh2o, sh2oa, nsoil, pcpdrp, zsoil, dwsat, dksat, smcmax, bexp,
                    runoff1, runoff2, dt, smcwlt, slope, kdt, frzfactor, sice, ai, bi, ci);
        nam_sstep_rev(sh2o, sh2o, cmc, rhstt, rhsct, dt, nsoil, smcmax, cmcmax, smcwlt,
                      runoff3, zsoil, smc, sice, ai, bi, ci);
    } else {
        nam_srt_rev(rhstt, edir, et, sh2o, sh2o, nsoil, pcpdrp, zsoil, dwsat, dksat, smcmax, bexp,
                    runoff1, runoff2, dt, smcwlt, slope, kdt, frzfactor, sice, ai, bi, ci);
        nam_sstep_rev(sh2o, sh2o, cmc, rhstt, rhsct, dt, nsoil, smcmax, cmcmax, smcwlt,
                      runoff3, zsoil, smc, sice, ai, bi, ci);
    }
}

// ---------------------------------------------------------------- DEVAP
__device__ static RevVar nam_devap_rev(RevVar etp1, RevVar sh2o1, RevVar shdfac, RevVar smcmax,
                                       RevVar smcdry, RevVar fxexp)
{
    RevVar sratio = (sh2o1 - smcdry) / (smcmax - smcdry);
    RevVar fx;
    if (sratio > 0.0f) {
        fx = powf(sratio, fxexp);
        fx = fmaxf(fminf(fx, 1.0f), 0.0f);
    } else {
        fx = 0.0f;
    }
    return fx * (1.0f - shdfac) * etp1;
}

// ---------------------------------------------------------------- TRANSP
__device__ static void nam_transp_rev(RevVar* et, int nsoil, RevVar etp1, const RevVar* smc, RevVar cmc,
                                      RevVar shdfac, RevVar smcwlt, RevVar cmcmax, RevVar pc,
                                      RevVar cfactr, RevVar smcref, int nroot, const RevVar* rtdis)
{
    for (int k = 0; k < nsoil; ++k) et[k] = 0.0f;
    RevVar etp1a;
    if (cmc != 0.0f) etp1a = shdfac * pc * etp1 * (1.0f - powf(cmc / cmcmax, cfactr));
    else etp1a = shdfac * pc * etp1;
    RevVar gx[NS];
    RevVar sgx = 0.0f;
    for (int i = 0; i < nroot; ++i) {
        gx[i] = (smc[i] - smcwlt) / (smcref - smcwlt);
        gx[i] = fmaxf(fminf(gx[i], 1.0f), 0.0f);
        sgx = sgx + gx[i];
    }
    sgx = sgx / (float)nroot;
    RevVar denom = 0.0f;
    for (int i = 0; i < nroot; ++i) {
        RevVar rtx = rtdis[i] + gx[i] - sgx;
        gx[i] = gx[i] * fmaxf(rtx, 0.0f);
        denom = denom + gx[i];
    }
    if (denom <= 0.0f) denom = 1.0f;
    for (int i = 0; i < nroot; ++i) et[i] = etp1a * gx[i] / denom;
}

// ---------------------------------------------------------------- EVAPO
__device__ static void nopac_evapo_rev(RevVar& eta1, const RevVar* sh2o, RevVar cmc, RevVar etp1, float dt,
                                       RevVar smcmax, RevVar bexp, RevVar pc, RevVar smcwlt, RevVar smcref,
                                       RevVar shdfac, RevVar cmcmax, RevVar smcdry, RevVar cfactr,
                                       RevVar fxexp, int nroot, const RevVar* rtdis, RevVar& edir,
                                       RevVar& ec, RevVar* et, RevVar& ett, int nsoil)
{
    (void)bexp;
    edir = 0.0f;
    ec = 0.0f;
    for (int k = 0; k < nsoil; ++k) et[k] = 0.0f;
    ett = 0.0f;
    if (etp1 > 0.0f) {
        if (shdfac < 1.0f)
            edir = nam_devap_rev(etp1, sh2o[0], shdfac, smcmax, smcdry, fxexp);
        if (shdfac > 0.0f) {
            nam_transp_rev(et, nsoil, etp1, sh2o, cmc, shdfac, smcwlt, cmcmax, pc, cfactr, smcref,
                           nroot, rtdis);
            for (int k = 0; k < nsoil; ++k) ett = ett + et[k];
            if (cmc > 0.0f) ec = shdfac * powf(cmc / cmcmax, cfactr) * etp1;
            else ec = 0.0f;
            RevVar cmc2ms = cmc / dt;
            ec = fminf(cmc2ms, ec);
        }
    }
    eta1 = edir + ett + ec;
}

// ---------------------------------------------------------------- HSTEP
__device__ static void nam_hstep_rev(RevVar* stcout, const RevVar* stcin, RevVar* rhsts, float dt,
                                     int nsoil, RevVar* ai, RevVar* bi, RevVar* ci)
{
    for (int k = 0; k < nsoil; ++k) {
        rhsts[k] = rhsts[k] * dt;
        ai[k] = ai[k] * dt;
        bi[k] = 1.0f + bi[k] * dt;
        ci[k] = ci[k] * dt;
    }
    RevVar rhstsin[NS], ciin[NS];
    for (int k = 0; k < nsoil; ++k) rhstsin[k] = rhsts[k];
    for (int k = 0; k < nsoil; ++k) ciin[k] = ci[k];
    nam_rosr12_rev(ci, ai, bi, ciin, rhstsin, rhsts, nsoil);
    for (int k = 0; k < nsoil; ++k) stcout[k] = stcin[k] + ci[k];
}

// ---------------------------------------------------------------- HRTICE
__device__ static void nam_hrtice_rev(RevVar* rhsts, const RevVar* stc, int nsoil, const RevVar* zsoil,
                                      RevVar yy, RevVar zz1, RevVar df1, RevVar* ai, RevVar* bi, RevVar* ci)
{
    const float hcpct = 1.72396E+6f;
    const float tbot = 271.16f;
    RevVar zbot = zsoil[nsoil - 1];
    RevVar ddz = 1.0f / (-0.5f * zsoil[1]);
    ai[0] = 0.0f;
    ci[0] = (df1 * ddz) / (zsoil[0] * hcpct);
    bi[0] = -ci[0] + df1 / (0.5f * zsoil[0] * zsoil[0] * hcpct * zz1);
    RevVar dtsdz = (stc[0] - stc[1]) / (-0.5f * zsoil[1]);
    RevVar ssoil = df1 * (stc[0] - yy) / (0.5f * zsoil[0] * zz1);
    rhsts[0] = (df1 * dtsdz - ssoil) / (zsoil[0] * hcpct);
    RevVar ddz2 = 0.0f;
    for (int k = 2; k <= nsoil; ++k) {
        RevVar dtsdz2;
        if (k != nsoil) {
            RevVar denom = 0.5f * (zsoil[k - 2] - zsoil[k]);
            dtsdz2 = (stc[k - 1] - stc[k]) / denom;
            ddz2 = 2.0f / (zsoil[k - 2] - zsoil[k]);
            ci[k - 1] = -df1 * ddz2 / ((zsoil[k - 2] - zsoil[k - 1]) * hcpct);
        } else {
            dtsdz2 = (stc[k - 1] - tbot) / (0.5f * (zsoil[k - 2] + zsoil[k - 1]) - zbot);
            ci[k - 1] = 0.0f;
        }
        RevVar denom = (zsoil[k - 1] - zsoil[k - 2]) * hcpct;
        rhsts[k - 1] = (df1 * dtsdz2 - df1 * dtsdz) / denom;
        ai[k - 1] = -df1 * ddz / ((zsoil[k - 2] - zsoil[k - 1]) * hcpct);
        bi[k - 1] = -(ai[k - 1] + ci[k - 1]);
        dtsdz = dtsdz2;
        ddz = ddz2;
    }
}

// ---------------------------------------------------------------- HRT
__device__ static void nam_hrt_rev(RevVar* rhsts, const RevVar* stc, const RevVar* smc, RevVar smcmax,
                                   int nsoil, const RevVar* zsoil, RevVar yy, RevVar zz1, RevVar tbot,
                                   RevVar zbot, RevVar psisat, RevVar* sh2o, float dt, RevVar bexp,
                                   RevVar df1, RevVar quartz, RevVar csoil, RevVar* ai, RevVar* bi,
                                   RevVar* ci, int vegtyp, int ivegsrc)
{
    const float cair = 1004.0f, cice = 2.106E6f, ch2o = 4.2E6f;
    int iw = 1;
    if (ivegsrc == 1) iw = 13;
    RevVar csoil_loc = (vegtyp == iw) ? RevVar(3.0E6f) : csoil;
    RevVar hcpct = sh2o[0] * ch2o + (1.0f - smcmax) * csoil_loc + (smcmax - smc[0]) * cair
                   + (smc[0] - sh2o[0]) * cice;
    RevVar ddz = 1.0f / (-0.5f * zsoil[1]);
    ai[0] = 0.0f;
    ci[0] = (df1 * ddz) / (zsoil[0] * hcpct);
    bi[0] = -ci[0] + df1 / (0.5f * zsoil[0] * zsoil[0] * hcpct * zz1);
    RevVar dtsdz = (stc[0] - stc[1]) / (-0.5f * zsoil[1]);
    RevVar ssoil = df1 * (stc[0] - yy) / (0.5f * zsoil[0] * zz1);
    RevVar denom = zsoil[0] * hcpct;
    rhsts[0] = (df1 * dtsdz - ssoil) / denom;
    RevVar qtot = -1.0f * rhsts[0] * denom;
    RevVar sice = smc[0] - sh2o[0];
    RevVar tsnsr, tavg;
    RevVar tsurf = (yy + (zz1 - 1.0f) * stc[0]) / zz1;
    RevVar tbk = nam_tbnd_rev(stc[0], stc[1], zsoil, zbot, 1, nsoil);
    RevVar tbk1 = 0.0f;
    if ((sice > 0.0f) || (stc[0] < NOPAC_T0) || (tsurf < NOPAC_T0) || (tbk < NOPAC_T0)) {
        tavg = nam_tmpavg_rev(tsurf, stc[0], tbk, zsoil, 1);
        nam_snksrc_rev(tsnsr, tavg, smc[0], sh2o[0], zsoil, smcmax, psisat, bexp, dt, 1, qtot);
        rhsts[0] = rhsts[0] - tsnsr / denom;
    }
    RevVar ddz2 = 0.0f;
    RevVar df1k = df1;
    for (int k = 2; k <= nsoil; ++k) {
        RevVar hc = sh2o[k - 1] * ch2o + (1.0f - smcmax) * csoil_loc + (smcmax - smc[k - 1]) * cair
                    + (smc[k - 1] - sh2o[k - 1]) * cice;
        RevVar df1n, dtsdz2, dn;
        if (k != nsoil) {
            df1n = nam_tdfcnd_rev(smc[k - 1], quartz, smcmax, sh2o[k - 1]);
            if (vegtyp == iw) df1n = 3.24f;
            dn = 0.5f * (zsoil[k - 2] - zsoil[k]);
            dtsdz2 = (stc[k - 1] - stc[k]) / dn;
            ddz2 = 2.0f / (zsoil[k - 2] - zsoil[k]);
            ci[k - 1] = -df1n * ddz2 / ((zsoil[k - 2] - zsoil[k - 1]) * hc);
            tbk1 = nam_tbnd_rev(stc[k - 1], stc[k], zsoil, zbot, k, nsoil);
        } else {
            df1n = nam_tdfcnd_rev(smc[k - 1], quartz, smcmax, sh2o[k - 1]);
            if (vegtyp == iw) df1n = 3.24f;
            dn = 0.5f * (zsoil[k - 2] + zsoil[k - 1]) - zbot;
            dtsdz2 = (stc[k - 1] - tbot) / dn;
            ci[k - 1] = 0.0f;
            tbk1 = nam_tbnd_rev(stc[k - 1], tbot, zsoil, zbot, k, nsoil);
        }
        denom = (zsoil[k - 1] - zsoil[k - 2]) * hc;
        rhsts[k - 1] = (df1n * dtsdz2 - df1k * dtsdz) / denom;
        qtot = -1.0f * denom * rhsts[k - 1];
        sice = smc[k - 1] - sh2o[k - 1];
        tavg = nam_tmpavg_rev(tbk, stc[k - 1], tbk1, zsoil, k);
        if ((sice > 0.0f) || (stc[k - 1] < NOPAC_T0) || (tbk < NOPAC_T0) || (tbk1 < NOPAC_T0)) {
            nam_snksrc_rev(tsnsr, tavg, smc[k - 1], sh2o[k - 1], zsoil, smcmax, psisat, bexp, dt, k,
                           qtot);
            rhsts[k - 1] = rhsts[k - 1] - tsnsr / denom;
        }
        ai[k - 1] = -df1k * ddz / ((zsoil[k - 2] - zsoil[k - 1]) * hc);
        bi[k - 1] = -(ai[k - 1] + ci[k - 1]);
        tbk = tbk1;
        df1k = df1n;
        dtsdz = dtsdz2;
        ddz = ddz2;
    }
}

// ---------------------------------------------------------------- SHFLX
__device__ static void nopac_shflx_rev(RevVar& ssoil, RevVar* stc, const RevVar* smc, RevVar smcmax,
                                       int nsoil, RevVar& t1, float dt, RevVar yy, RevVar zz1,
                                       const RevVar* zsoil, RevVar tbot, RevVar zbot, RevVar psisat,
                                       RevVar* sh2o, RevVar bexp, RevVar df1, int ice, RevVar quartz,
                                       RevVar csoil, int vegtyp, int ivegsrc)
{
    RevVar ai[NS], bi[NS], ci[NS], rhsts[NS], stcf[NS];
    if (ice == 1) {
        nam_hrtice_rev(rhsts, stc, nsoil, zsoil, yy, zz1, df1, ai, bi, ci);
        nam_hstep_rev(stcf, stc, rhsts, dt, nsoil, ai, bi, ci);
    } else {
        nam_hrt_rev(rhsts, stc, smc, smcmax, nsoil, zsoil, yy, zz1, tbot, zbot, psisat, sh2o, dt,
                    bexp, df1, quartz, csoil, ai, bi, ci, vegtyp, ivegsrc);
        nam_hstep_rev(stcf, stc, rhsts, dt, nsoil, ai, bi, ci);
    }
    for (int k = 0; k < nsoil; ++k) stc[k] = stcf[k];
    t1 = (yy + (zz1 - 1.0f) * stc[0]) / zz1;
    ssoil = df1 * (stc[0] - t1) / (0.5f * zsoil[0]);
}

// ---------------------------------------------------------------- SNOWPACK
__device__ static void nam_snowpack_rev(RevVar& esd, float dtsec, RevVar& snowh, RevVar& sndens,
                                        RevVar& tsnow, RevVar tsoil)
{
    const RevVar esdc = esd * 100.0f;
    const float dthr = dtsec / 3600.0f;
    const RevVar tsnowc = tsnow - 273.15f;
    const RevVar tsoilc = tsoil - 273.15f;
    const RevVar tavgc = 0.5f * (tsnowc + tsoilc);
    const RevVar esdcx = (esdc > 1.0e-2f) ? esdc : RevVar(1.0e-2f);
    const RevVar sd = sndens;
    const RevVar bfac = dthr * 0.01f * expf(0.08f * tavgc - 21.0f * sd);
    RevVar pexp = 0.0f;
    for (int j = 4; j >= 1; --j) pexp = (1.0f + pexp) * bfac * esdcx / (float)(j + 1);
    pexp = pexp + 1.0f;
    RevVar dsx = sd * pexp;
    if (dsx > 0.9f) dsx = 0.9f;
    if (dsx < 0.05f) dsx = 0.05f;
    RevVar sdn = dsx;
    if (tsnowc >= 0.0f) {
        const float dw = 0.13f * dthr / 24.0f;
        sdn = sdn * (1.0f - dw) + dw;
        if (sdn >= 0.9f) sdn = 0.9f;
    }
    sndens = sdn;
    snowh = (esdc / sdn) * 0.01f;
}

// ---------------------------------------------------------------- SNOPAC
struct NamSnopacColRev {
    RevVar etp, prcp, prcpf;
    int snowng;
    RevVar smcmax, smcwlt, smcref, smcdry, cmcmax;
    float dt;
    RevVar sbeta, df1, q2, sfctmp, t24, th2, fdown, f1;
    RevVar bexp, pc, rch, rr, cfactr;
    RevVar slope, kdt, frzfact, psisat, dwsat, dksat, tbot, zbot, shdfac;
    int nroot, vegtyp, ice, ivegsrc;
    RevVar quartz, fxexp, csoil, emissi;
    RevVar smc[NAM_SNOPAC_NSOIL];
    RevVar sh2o[NAM_SNOPAC_NSOIL];
    RevVar stc[NAM_SNOPAC_NSOIL];
    RevVar zsoil[NAM_SNOPAC_NSOIL];
    RevVar rtdis[NAM_SNOPAC_NSOIL];
    RevVar et[NAM_SNOPAC_NSOIL];
    RevVar cmc, t1, sncovr, esd, sndens, snowh, beta, flx2, ribb;
    RevVar dew, edir, ec, ett, etns, esnow, flx1, flx3, ssoil, snomlt, drip;
    RevVar runoff1, runoff2, runoff3;
};

__device__ __forceinline__ void nam_snopac_rev(NamSnopacColRev& s)
{
    const int nsoil = NAM_SNOPAC_NSOIL;
    RevVar edir1 = 0.0f, ec1 = 0.0f, ett1 = 0.0f, etns1 = 0.0f;
    RevVar et1[NAM_SNOPAC_NSOIL];
    RevVar ex = 0.0f, etanrg = 0.0f, etp1 = 0.0f;
    RevVar ssoil1 = 0.0f, t11 = 0.0f, zz1 = 1.0f, yy = 0.0f;

    s.flx3 = 0.0f;
    s.drip = 0.0f;
    s.runoff1 = 0.0f;
    s.runoff2 = 0.0f;
    s.runoff3 = 0.0f;
    s.dew = 0.0f;
    s.edir = 0.0f;
    s.ec = 0.0f;
    const float emissi_s = NAM_SNOPAC_EMISSI_S;
    for (int k = 0; k < nsoil; ++k) { s.et[k] = 0.0f; et1[k] = 0.0f; }
    s.ett = 0.0f;
    s.etns = 0.0f;
    s.esnow = 0.0f;
    RevVar esnow2 = 0.0f;

    RevVar prcp1 = s.prcpf * 0.001f;
    s.beta = 1.0f;

    if (s.etp <= 0.0f) {
        if (s.etp == 0.0f) s.beta = 0.0f;
        etp1 = s.etp * 0.001f;
        s.dew = -etp1;
        esnow2 = etp1 * s.dt;
        etanrg = s.etp * ((1.0f - s.sncovr) * NAM_SNOPAC_LSUBC + s.sncovr * NAM_SNOPAC_LSUBS);
    } else {
        etp1 = s.etp * 0.001f;
        if (s.ice != 1) {
            if (s.sncovr < 1.0f) {
                nopac_evapo_rev(etns1, s.sh2o, s.cmc, etp1, s.dt,
                                s.smcmax, s.bexp, s.pc, s.smcwlt, s.smcref,
                                s.shdfac, s.cmcmax, s.smcdry, s.cfactr, s.fxexp,
                                s.nroot, s.rtdis, edir1, ec1, et1, ett1, nsoil);
                edir1 = edir1 * (1.0f - s.sncovr);
                ec1 = ec1 * (1.0f - s.sncovr);
                for (int k = 0; k < nsoil; ++k) et1[k] = et1[k] * (1.0f - s.sncovr);
                ett1 = ett1 * (1.0f - s.sncovr);
                etns1 = etns1 * (1.0f - s.sncovr);
                s.edir = edir1 * 1000.0f;
                s.ec = ec1 * 1000.0f;
                for (int k = 0; k < nsoil; ++k) s.et[k] = et1[k] * 1000.0f;
                s.ett = ett1 * 1000.0f;
                s.etns = etns1 * 1000.0f;
            }
        }
        s.esnow = s.etp * s.sncovr;
        const RevVar esnow1 = s.esnow * 0.001f;
        esnow2 = esnow1 * s.dt;
        etanrg = s.esnow * NAM_SNOPAC_LSUBS + s.etns * NAM_SNOPAC_LSUBC;
    }

    s.flx1 = 0.0f;
    if (s.snowng) {
        s.flx1 = NAM_SNOPAC_CPICE * s.prcp * (s.t1 - s.sfctmp);
    } else {
        if (s.prcp > 0.0f) s.flx1 = NAM_SNOPAC_CPH2O * s.prcp * (s.t1 - s.sfctmp);
    }

    const RevVar dsoil = -(0.5f * s.zsoil[0]);
    const RevVar dtot = s.snowh + dsoil;
    const RevVar denom = 1.0f + s.df1 / (dtot * s.rr * s.rch);
    const RevVar emis_mix = (s.sncovr * emissi_s) + s.emissi * (1.0f - s.sncovr);
    const RevVar t12a = ((s.fdown - s.flx1 - s.flx2 - emis_mix * NAM_SNOPAC_SIGMA * s.t24)
                         / s.rch + s.th2 - s.sfctmp - etanrg / s.rch) / s.rr;
    const RevVar t12b = s.df1 * s.stc[0] / (dtot * s.rr * s.rch);
    const RevVar t12 = (s.sfctmp + t12a + t12b) / denom;

    if (t12 <= NAM_SNOPAC_TFREEZ) {
        s.t1 = t12;
        s.ssoil = s.df1 * (s.t1 - s.stc[0]) / dtot;
        s.esd = fmaxf(0.0f, s.esd - esnow2);
        s.flx3 = 0.0f;
        ex = 0.0f;
        s.snomlt = 0.0f;
    } else {
        const RevVar sncov2 = s.sncovr * s.sncovr;
        s.t1 = NAM_SNOPAC_TFREEZ * sncov2 + t12 * (1.0f - sncov2);
        s.beta = 1.0f;
        s.ssoil = s.df1 * (s.t1 - s.stc[0]) / dtot;
        if (s.esd - esnow2 <= NAM_SNOPAC_ESDMIN) {
            s.esd = 0.0f;
            ex = 0.0f;
            s.snomlt = 0.0f;
        } else {
            s.esd = s.esd - esnow2;
            const RevVar seh = s.rch * (s.t1 - s.th2);
            RevVar t14 = s.t1 * s.t1;
            t14 = t14 * t14;
            s.flx3 = s.fdown - s.flx1 - s.flx2 - emis_mix * NAM_SNOPAC_SIGMA * t14
                     - s.ssoil - seh - etanrg;
            if (s.flx3 <= 0.0f) s.flx3 = 0.0f;
            ex = s.flx3 * 0.001f / NAM_SNOPAC_LSUBF;
            s.snomlt = ex * s.dt;
            if (s.esd - s.snomlt >= NAM_SNOPAC_ESDMIN) {
                s.esd = s.esd - s.snomlt;
            } else {
                ex = s.esd / s.dt;
                s.flx3 = ex * 1000.0f * NAM_SNOPAC_LSUBF;
                s.snomlt = s.esd;
                s.esd = 0.0f;
            }
        }
    }
    prcp1 = prcp1 + ex;

    if (s.ice != 1) {
        nopac_smflx_rev(s.smc, nsoil, s.cmc, s.dt, prcp1, s.zsoil, s.sh2o, s.slope, s.kdt, s.frzfact,
                        s.smcmax, s.bexp, s.smcwlt, s.dksat, s.dwsat, s.shdfac, s.cmcmax,
                        s.runoff1, s.runoff2, s.runoff3, edir1, ec1, et1, s.drip);
    }

    zz1 = 1.0f;
    yy = s.stc[0] - 0.5f * s.ssoil * s.zsoil[0] * zz1 / s.df1;
    t11 = s.t1;
    nopac_shflx_rev(ssoil1, s.stc, s.smc, s.smcmax, nsoil, t11, s.dt, yy, zz1, s.zsoil,
                    s.tbot, s.zbot, s.psisat, s.sh2o, s.bexp, s.df1, s.ice,
                    s.quartz, s.csoil, s.vegtyp, s.ivegsrc);

    if (s.esd > 0.0f) {
        nam_snowpack_rev(s.esd, s.dt, s.snowh, s.sndens, s.t1, yy);
    } else {
        s.esd = 0.0f;
        s.snowh = 0.0f;
        s.sndens = 0.0f;
        s.sncovr = 0.0f;
    }
    (void)etns1; (void)ett1; (void)ssoil1; (void)t11;
}

// ---------------------------------------------------------------- PENMAN
__device__ __forceinline__ void sflx_penman_rev(
    RevVar sfctmp, RevVar sfcprs, RevVar ch, RevVar t2v, RevVar th2, RevVar prcp,
    RevVar fdown, RevVar ssoil, RevVar q2, RevVar q2sat, RevVar dqsdt2,
    int snowng, int frzgra, RevVar emissi_in, RevVar sneqv,
    RevVar& t24, RevVar& etp, RevVar& rch, RevVar& rr, RevVar& epsca, RevVar& flx2)
{
    RevVar emissi;
    float elcp1, lvs;
    if (sneqv == 0.0f) { emissi = emissi_in; elcp1 = 2.4888e+3f; lvs = 2.501000e+6f; }
    else { emissi = 0.95f; elcp1 = 2.4888e+3f * 2.83e+6f / 2.501000e+6f; lvs = 2.83e+6f; }
    flx2 = 0.0f;
    const RevVar delta = elcp1 * dqsdt2;
    t24 = sfctmp * sfctmp * sfctmp * sfctmp;
    rr = emissi * t24 * 6.48e-8f / (sfcprs * ch) + 1.0f;
    const RevVar rho = sfcprs / (287.04f * t2v);
    rch = rho * 1004.6f * ch;
    if (snowng == 0) { if (prcp > 0.0f) rr = rr + 4.218e+3f * prcp / rch; }
    else rr = rr + 2.106e+3f * prcp / rch;
    RevVar fnet = fdown - emissi * 5.67e-8f * t24 - ssoil;
    if (frzgra != 0) { flx2 = -3.335e+5f * prcp; fnet = fnet - flx2; }
    const RevVar rad = fnet / rch + th2 - sfctmp;
    const RevVar a = elcp1 * (q2sat - q2);
    epsca = (a * rr + rad * delta) / (delta + rr);
    etp = epsca * rch / lvs;
}

// ---------------------------------------------------------------- CANRES
__device__ void sflx_canres_rev(RevVar solar, RevVar ch, RevVar sfctmp, RevVar q2, RevVar sfcprs,
                                const RevVar* sh2o, const RevVar* zsoil, int nroot, RevVar smcwlt,
                                RevVar smcref, RevVar rsmin, RevVar& rc, RevVar& pc, RevVar q2sat,
                                RevVar dqsdt2, RevVar topt, RevVar rsmax, RevVar rgl, RevVar hs, RevVar xlai,
                                RevVar& rcs, RevVar& rct, RevVar& rcq, RevVar& rcsoil, RevVar emissi)
{
    rcs = 0.0f; rct = 0.0f; rcq = 0.0f; rcsoil = 0.0f; rc = 0.0f;
    const RevVar ff = 0.55f * 2.0f * solar / (rgl * xlai);
    rcs = (ff + rsmin / rsmax) / (1.0f + ff);
    rcs = fmaxf(rcs, 0.0001f);
    const RevVar dt_opt = topt - sfctmp;
    rct = 1.0f - 0.0016f * (dt_opt * dt_opt);
    rct = fmaxf(rct, 0.0001f);
    rcq = 1.0f / (1.0f + hs * (q2sat - q2));
    rcq = fmaxf(rcq, 0.01f);
    RevVar part[4];
    const int nr = (nroot < 1) ? 1 : (nroot > 4 ? 4 : nroot);
    RevVar gx = (sh2o[0] - smcwlt) / (smcref - smcwlt);
    gx = fmaxf(fminf(gx, 1.0f), 0.0f);
    part[0] = (zsoil[0] / zsoil[nr - 1]) * gx;
    for (int k = 2; k <= nr; ++k) {
        gx = (sh2o[k - 1] - smcwlt) / (smcref - smcwlt);
        gx = fmaxf(fminf(gx, 1.0f), 0.0f);
        part[k - 1] = ((zsoil[k - 1] - zsoil[k - 2]) / zsoil[nr - 1]) * gx;
    }
    for (int k = 1; k <= nr; ++k) rcsoil = rcsoil + part[k - 1];
    rcsoil = fmaxf(rcsoil, 0.0001f);
    rc = rsmin / (xlai * rcs * rct * rcq * rcsoil);
    const RevVar rr = (4.0f * emissi * 5.67E-8f * 287.04f / 1004.6f)
                      * (sfctmp * sfctmp * sfctmp * sfctmp) / (sfcprs * ch) + 1.0f;
    const RevVar delta = (2.501000E6f / 1004.6f) * dqsdt2;
    pc = (rr + delta) / (rr * (1.0f + rc * ch) + delta);
}

// ---------------------------------------------------------------- Per-column active table values
struct NoahTblRev {
    RevVar albtbl, z0tbl, shdtbl, rstbl, rgltbl, hstbl, snuptbl, laitbl;
    int nrotbl;
    RevVar bb, drysmc, f11, maxsmc, refsmc, satpsi, satdk, satdw, wltsmc, qtz;
    RevVar slope_data;
    float sbeta_data, fxexp_data, csoil_data, salp_data, refdk_data, refkdt_data, frzk_data,
          zbot_data, czil_data, topt_data, cmcmax_data, cfactr_data, rsmax_data;
    int bare;
};

__device__ void sflx_redprm_rev(const NoahTblRev& tb, int vt,
    RevVar& cfactr, RevVar& cmcmax, RevVar& rsmax, RevVar& topt, RevVar& refkdt, RevVar& kdt,
    RevVar& sbeta, RevVar& shdfac, RevVar& rsmin, RevVar& rgl, RevVar& hs, RevVar& zbot, RevVar& frzx,
    RevVar& psisat, RevVar& slope, RevVar& snup, RevVar& salp, RevVar& bexp, RevVar& dksat, RevVar& dwsat,
    RevVar& smcmax, RevVar& smcwlt, RevVar& smcref, RevVar& smcdry, RevVar& f1, RevVar& quartz,
    RevVar& fxexp, RevVar* rtdis, const RevVar* sldpth, const RevVar* zsoil, int& nroot, int nsoil,
    RevVar& z0brd, RevVar& czil, RevVar& xlai, RevVar& csoil, RevVar& alb, RevVar& ptu, int local)
{
    csoil = tb.csoil_data;
    bexp = tb.bb; dksat = tb.satdk; dwsat = tb.satdw; f1 = tb.f11;
    psisat = tb.satpsi; quartz = tb.qtz; smcdry = tb.drysmc; smcmax = tb.maxsmc;
    smcref = tb.refsmc; smcwlt = tb.wltsmc;
    zbot = tb.zbot_data; salp = tb.salp_data; sbeta = tb.sbeta_data;
    const float refdk = tb.refdk_data;
    const float frzk = tb.frzk_data;
    fxexp = tb.fxexp_data; refkdt = tb.refkdt_data; ptu = 0.0f;
    kdt = refkdt * dksat / refdk;
    czil = tb.czil_data;
    slope = tb.slope_data;
    const RevVar frzfact = (smcmax / smcref) * (0.412f / 0.468f);
    frzx = frzk * frzfact;
    topt = tb.topt_data; cmcmax = tb.cmcmax_data; cfactr = tb.cfactr_data; rsmax = tb.rsmax_data;
    nroot = tb.nrotbl;
    snup = tb.snuptbl; rsmin = tb.rstbl; rgl = tb.rgltbl; hs = tb.hstbl;
    xlai = tb.laitbl;
    if (local) { alb = tb.albtbl; z0brd = tb.z0tbl; shdfac = tb.shdtbl; }
    if (vt + 1 == tb.bare) shdfac = 0.0f;
    const int nr = min(max(nroot, 1), nsoil);
    for (int k = 0; k < nsoil; ++k) rtdis[k] = (k < nr) ? (-sldpth[k] / zsoil[nr - 1]) : RevVar(0.0f);
}

// ---------------------------------------------------------------- SFLX
__device__ void noah_sflx_rev(
    RevVar FFROZP, int ICE, float DT, int NSOIL, const RevVar* SLDPTH,
    int LOCAL, int IVEGSRC,
    RevVar LWDN, RevVar SOLDN, RevVar SOLNET, RevVar SFCPRS, RevVar PRCP, RevVar SFCTMP, RevVar Q2,
    RevVar TH2, RevVar Q2SAT, RevVar DQSDT2,
    int VEGTYP, int vt, RevVar SHDFAC_in,
    RevVar ALB_in, RevVar SNOALB, RevVar TBOT, RevVar Z0BRD_in, RevVar* Z0, RevVar EMISSI,
    RevVar* CMC, RevVar* T1, RevVar* STC, RevVar* SMC, RevVar* SH2O, RevVar* SNOWH, RevVar* SNEQV,
    RevVar* ALBEDO, RevVar* CH,
    RevVar* ETA, RevVar* SHEAT, RevVar* ETA_KINEMATIC, RevVar* FDOWN,
    RevVar* EC, RevVar* EDIR, RevVar* ET, RevVar* ETT, RevVar* ESNOW, RevVar* DRIP, RevVar* DEW,
    RevVar* BETA, RevVar* ETP, RevVar* SSOIL,
    RevVar* FLX1, RevVar* FLX2, RevVar* FLX3,
    RevVar* SNOMLT, RevVar* SNCOVR, float RIMEF1,
    RevVar* RUNOFF1, RevVar* RUNOFF2, RevVar* RUNOFF3,
    RevVar* RC, RevVar* PC, RevVar* RSMIN, RevVar* XLAI, RevVar* RCS, RevVar* RCT, RevVar* RCQ,
    RevVar* RCSOIL, RevVar* SOILW, RevVar* SOILM, RevVar* Q1,
    RevVar* SMCWLT, RevVar* SMCDRY, RevVar* SMCREF, RevVar* SMCMAX, int* NROOT, RevVar* RIBB,
    const NoahTblRev& tb)
{
    const float TFREEZ = 273.15f, LVH2O = 2.501E+6f, LSUBS = 2.83E+6f, R = 287.04f;
    const float CP = 1004.6f;
    RevVar ZSOIL[4], RTDIS[4];
    RevVar SHDFAC = SHDFAC_in, ALB = ALB_in, Z0BRD = Z0BRD_in;
    RevVar CFACTR, CMCMAX, RSMAX, TOPT, REFKDT, KDT, SBETA, RGL, HS, ZBOT, FRZX, PSISAT, SLOPE,
           SNUP, SALP, BEXP, DKSAT, DWSAT, F1, QUARTZ, FXEXP, CZIL, CSOIL, PTU, rsmin, xlai,
           smcmax, smcwlt, smcref, smcdry;
    int nroot;

    *RUNOFF1 = 0.0f; *RUNOFF2 = 0.0f; *RUNOFF3 = 0.0f; *SNOMLT = 0.0f;
    const int IW = (IVEGSRC == 1) ? 13 : 1;

    if (ICE == 1) {
        for (int kz = 1; kz <= NSOIL; ++kz) ZSOIL[kz - 1] = -3.0f * (float)kz / (float)NSOIL;
    } else {
        ZSOIL[0] = -SLDPTH[0];
        for (int kz = 2; kz <= NSOIL; ++kz) ZSOIL[kz - 1] = -SLDPTH[kz - 1] + ZSOIL[kz - 2];
    }

    sflx_redprm_rev(tb, vt, CFACTR, CMCMAX, RSMAX, TOPT, REFKDT, KDT, SBETA,
                    SHDFAC, rsmin, RGL, HS, ZBOT, FRZX, PSISAT, SLOPE, SNUP, SALP, BEXP, DKSAT, DWSAT,
                    smcmax, smcwlt, smcref, smcdry, F1, QUARTZ, FXEXP, RTDIS, SLDPTH, ZSOIL, nroot,
                    NSOIL, Z0BRD, CZIL, xlai, CSOIL, ALB, PTU, LOCAL);
    (void)REFKDT; (void)CZIL; (void)PTU;

    if (VEGTYP == IW) {
        SHDFAC = 0.05f; rsmin = 400.0f; smcmax = 0.45f; smcref = 0.42f; smcwlt = 0.40f;
        smcdry = 0.40f; BEXP = 17.0f;
        const float SMHIGH = 3.02f, SMLOW = 0.4978f;
        DKSAT = 5.79E-9f / powf((smcref * SMHIGH - smcmax) / (smcmax * (SMHIGH - 1.0f)),
                                2.0f * BEXP + 3.0f);
        PSISAT = 200.0f / powf(smcwlt / (smcmax * (1.0f - SMLOW)), -BEXP);
        DWSAT = BEXP * DKSAT * (PSISAT / smcmax);
        F1 = log10f(PSISAT) + BEXP * log10f(smcmax) + 2.0f;
    }
    smcref = smcref + (SMC[0] - SH2O[0]);

    bool SNOWNG = false, FRZGRA = false;
    if (ICE == 1) { *SNEQV = 0.01f; *SNOWH = 0.05f; }
    RevVar SNDENS, SNCOND;
    if (*SNEQV == 0.0f) { SNDENS = 0.0f; *SNOWH = 0.0f; SNCOND = 1.0f; }
    else { SNDENS = *SNEQV / *SNOWH; SNCOND = 2.0f * 0.11631f * (0.328f * powf(10.0f, 2.25f * SNDENS)); }
    if (PRCP > 0.0f) {
        if (FFROZP > 0.0f) SNOWNG = true;
        if ((*T1 <= TFREEZ) && (FFROZP < 1.0f)) FRZGRA = true;
    }
    RevVar PRCPF;
    if (SNOWNG || FRZGRA) {
        RevVar SN_NEW;
        if (FRZGRA) { SN_NEW = PRCP * DT * 0.001f; *SNEQV = *SNEQV + SN_NEW; PRCPF = 0.0f; }
        else { SN_NEW = PRCP * FFROZP * DT * 0.001f; *SNEQV = *SNEQV + SN_NEW; PRCPF = PRCP * (1.0f - FFROZP); }
        {
            RevVar snowhc = *SNOWH * 100.0f;
            const RevVar newsnc = SN_NEW * 100.0f;
            const RevVar tempc = SFCTMP - 273.15f;
            RevVar dsnew = (tempc <= -15.0f) ? RevVar(0.05f) : (0.05f + 0.0017f * powf(tempc + 15.0f, 1.5f));
            const float rf = RIMEF1;
            if (rf < 2.0f) { /* unchanged */ }
            else if (rf < 5.0f) dsnew = fminf(0.9f, 2.0f * dsnew);
            else if (rf < 20.0f) dsnew = fminf(0.9f, 4.0f * dsnew);
            else dsnew = fminf(0.9f, 10.0f * dsnew);
            const RevVar hnewc = newsnc / dsnew;
            if (snowhc + hnewc < 1.0e-3f) SNDENS = fmaxf(dsnew, SNDENS);
            else SNDENS = (snowhc * SNDENS + hnewc * dsnew) / (snowhc + hnewc);
            snowhc = snowhc + hnewc;
            *SNOWH = snowhc * 0.01f;
        }
        SNCOND = 2.0f * 0.11631f * (0.328f * powf(10.0f, 2.25f * SNDENS));
    } else {
        PRCPF = PRCP;
    }

    if (ICE == 0) {
        if (*SNEQV == 0.0f) {
            *SNCOVR = 0.0f;
            *ALBEDO = ALB;
        } else {
            SNUP = 4.0f * SNUP;
            if (*SNEQV < SNUP) {
                const RevVar rsnow = *SNEQV / SNUP;
                *SNCOVR = 1.0f - (expf(-SALP * rsnow) - rsnow * expf(-SALP));
            } else {
                *SNCOVR = 1.0f;
            }
            *SNCOVR = fminf(*SNCOVR, 0.98f);
            *ALBEDO = ALB + *SNCOVR * (SNOALB - ALB);
            if (*ALBEDO > SNOALB) *ALBEDO = SNOALB;
        }
    } else {
        *SNCOVR = 1.0f;
        *ALBEDO = 0.65f;
    }

    RevVar DF1;
    if (ICE == 1) {
        DF1 = 2.2f;
    } else {
        DF1 = nam_tdfcnd_rev(SMC[0], QUARTZ, smcmax, SH2O[0]);
        if (VEGTYP == IW) DF1 = 3.24f;
        DF1 = DF1 * expf(SBETA * SHDFAC);
    }
    const RevVar DSOIL = -(0.5f * ZSOIL[0]);
    RevVar ssoil;
    if (*SNEQV == 0.0f) {
        ssoil = DF1 * (*T1 - STC[0]) / DSOIL;
    } else {
        const RevVar DTOT = *SNOWH + DSOIL;
        const RevVar FRCSNO = *SNOWH / DTOT;
        const RevVar FRCSOI = DSOIL / DTOT;
        const RevVar DF1A = FRCSNO * SNCOND + FRCSOI * DF1;
        DF1 = DF1A * (*SNCOVR) + DF1 * (1.0f - *SNCOVR);
        ssoil = DF1 * (*T1 - STC[0]) / DTOT;
    }
    *Z0 = Z0BRD;

    *FDOWN = SOLNET + LWDN;
    const RevVar T2V = SFCTMP * (1.0f + 0.61f * Q2);
    RevVar T24, etp, RCH, RR, EPSCA, flx2;
    sflx_penman_rev(SFCTMP, SFCPRS, *CH, T2V, TH2, PRCP, *FDOWN, ssoil, Q2, Q2SAT, DQSDT2,
                    SNOWNG ? 1 : 0, FRZGRA ? 1 : 0, EMISSI, *SNEQV, T24, etp, RCH, RR, EPSCA, flx2);

    RevVar rc = 0.0f, pc = 0.0f, rcs = 0.0f, rct = 0.0f, rcq = 0.0f, rcsoil = 0.0f;
    if (SHDFAC > 0.0f && xlai > 0.0f) {
        sflx_canres_rev(SOLDN, *CH, SFCTMP, Q2, SFCPRS, SH2O, ZSOIL, nroot, smcwlt, smcref, rsmin, rc, pc,
                        Q2SAT, DQSDT2, TOPT, RSMAX, RGL, HS, xlai, rcs, rct, rcq, rcsoil, EMISSI);
    }

    RevVar esnow = 0.0f, eta = 0.0f, eta_kin = 0.0f, edir = 0.0f, ec = 0.0f, ett = 0.0f;
    RevVar beta = *BETA, drip = 0.0f, dew = 0.0f, flx1 = 0.0f, flx3 = 0.0f, etns = 0.0f;
    RevVar et[4];
    for (int k = 0; k < 4; ++k) et[k] = 0.0f;
    if (etp <= 0.0f && *RIBB > 0.90f) etp = fminf(etp * (1.0f - *RIBB), 0.0f);

    if (*SNEQV == 0.0f) {
        RevVar prcp1 = PRCP * 0.001f;
        const RevVar etp1 = etp * 0.001f;
        RevVar edir1 = 0.0f, ec1 = 0.0f, ett1 = 0.0f, eta1 = 0.0f;
        RevVar et1[4];
        for (int k = 0; k < 4; ++k) et1[k] = 0.0f;
        RevVar cmc = *CMC;
        RevVar runoff1 = 0.0f, runoff2 = 0.0f, runoff3 = 0.0f;
        if (etp > 0.0f) {
            nopac_evapo_rev(eta1, SH2O, cmc, etp1, DT, smcmax, BEXP, pc, smcwlt, smcref, SHDFAC, CMCMAX,
                            smcdry, CFACTR, FXEXP, nroot, RTDIS, edir1, ec1, et1, ett1, NSOIL);
            nopac_smflx_rev(SMC, NSOIL, cmc, DT, prcp1, ZSOIL, SH2O, SLOPE, KDT, FRZX, smcmax, BEXP,
                            smcwlt, DKSAT, DWSAT, SHDFAC, CMCMAX, runoff1, runoff2, runoff3, edir1, ec1,
                            et1, drip);
            eta = eta1 * 1000.0f;
        } else {
            dew = -etp1;
            prcp1 = prcp1 + dew;
            nopac_smflx_rev(SMC, NSOIL, cmc, DT, prcp1, ZSOIL, SH2O, SLOPE, KDT, FRZX, smcmax, BEXP,
                            smcwlt, DKSAT, DWSAT, SHDFAC, CMCMAX, runoff1, runoff2, runoff3, edir1, ec1,
                            et1, drip);
        }
        if (etp < 0.000001f) { beta = 1.0f; eta = etp; }
        else if (etp == 0.000001f) beta = 0.0f;
        else beta = eta / etp;
        edir = edir1 * 1000.0f;
        ec = ec1 * 1000.0f;
        for (int k = 0; k < 4; ++k) et[k] = et1[k] * 1000.0f;
        ett = ett1 * 1000.0f;
        RevVar df1n = nam_tdfcnd_rev(SMC[0], QUARTZ, smcmax, SH2O[0]);
        if (VEGTYP == 1) df1n = 3.24f;
        df1n = df1n * expf(SBETA * SHDFAC);
        const RevVar yynum = *FDOWN - EMISSI * NOPAC_SIGMA * T24;
        const RevVar yy = SFCTMP + (yynum / RCH + TH2 - SFCTMP - beta * EPSCA) / RR;
        const RevVar zz1 = df1n / (-0.5f * ZSOIL[0] * RCH * RR) + 1.0f;
        RevVar t1 = *T1;
        nopac_shflx_rev(ssoil, STC, SMC, smcmax, NSOIL, t1, DT, yy, zz1, ZSOIL, TBOT, ZBOT, PSISAT, SH2O,
                        BEXP, df1n, ICE, QUARTZ, CSOIL, VEGTYP, IVEGSRC);
        *T1 = t1;
        *CMC = cmc;
        *RUNOFF1 = runoff1; *RUNOFF2 = runoff2; *RUNOFF3 = runoff3;
        flx1 = 0.0f; flx3 = 0.0f;
        eta_kin = eta;
    } else {
        NamSnopacColRev s;
        s.etp = etp; s.prcp = PRCP; s.prcpf = PRCPF; s.snowng = SNOWNG ? 1 : 0;
        s.smcmax = smcmax; s.smcwlt = smcwlt; s.smcref = smcref; s.smcdry = smcdry; s.cmcmax = CMCMAX;
        s.dt = DT; s.sbeta = SBETA; s.df1 = DF1; s.q2 = Q2; s.sfctmp = SFCTMP; s.t24 = T24;
        s.th2 = TH2; s.fdown = *FDOWN; s.f1 = F1; s.bexp = BEXP; s.pc = pc; s.rch = RCH; s.rr = RR;
        s.cfactr = CFACTR; s.slope = SLOPE; s.kdt = KDT; s.frzfact = FRZX; s.psisat = PSISAT;
        s.dwsat = DWSAT; s.dksat = DKSAT; s.tbot = TBOT; s.zbot = ZBOT; s.shdfac = SHDFAC;
        s.nroot = nroot; s.vegtyp = VEGTYP; s.ice = ICE; s.ivegsrc = IVEGSRC;
        s.quartz = QUARTZ; s.fxexp = FXEXP; s.csoil = CSOIL; s.emissi = EMISSI;
        for (int k = 0; k < 4; ++k) {
            s.smc[k] = SMC[k]; s.sh2o[k] = SH2O[k]; s.stc[k] = STC[k]; s.zsoil[k] = ZSOIL[k];
            s.rtdis[k] = RTDIS[k]; s.et[k] = 0.0f;
        }
        s.cmc = *CMC; s.t1 = *T1; s.sncovr = *SNCOVR; s.esd = *SNEQV; s.sndens = SNDENS;
        s.snowh = *SNOWH; s.beta = beta; s.flx2 = flx2; s.ribb = *RIBB;
        s.ssoil = ssoil;
        nam_snopac_rev(s);
        for (int k = 0; k < 4; ++k) { SMC[k] = s.smc[k]; SH2O[k] = s.sh2o[k]; STC[k] = s.stc[k]; et[k] = s.et[k]; }
        *CMC = s.cmc; *T1 = s.t1; *SNCOVR = s.sncovr; *SNEQV = s.esd; SNDENS = s.sndens;
        *SNOWH = s.snowh; beta = s.beta; flx2 = s.flx2;
        dew = s.dew; edir = s.edir; ec = s.ec; ett = s.ett; etns = s.etns; esnow = s.esnow;
        flx1 = s.flx1; flx3 = s.flx3; ssoil = s.ssoil; *SNOMLT = s.snomlt; drip = s.drip;
        *RUNOFF1 = s.runoff1; *RUNOFF2 = s.runoff2; *RUNOFF3 = s.runoff3;
        eta_kin = esnow + etns;
    }

    *Q1 = Q2 + eta_kin * CP / RCH;
    *SHEAT = -((*CH) * CP * SFCPRS) / (R * T2V) * (TH2 - *T1);

    edir = edir * LVH2O;
    ec = ec * LVH2O;
    for (int k = 0; k < 4; ++k) et[k] = et[k] * LVH2O;
    ett = ett * LVH2O;
    esnow = esnow * LSUBS;
    etp = etp * ((1.0f - *SNCOVR) * LVH2O + (*SNCOVR) * LSUBS);
    if (etp > 0.0f) eta = edir + ec + ett + esnow;
    else eta = etp;
    if (etp == 0.0f) beta = 0.0f;
    else beta = eta / etp;

    ssoil = -1.0f * ssoil;
    *RUNOFF3 = *RUNOFF3 / DT;
    *RUNOFF2 = *RUNOFF2 + *RUNOFF3;

    RevVar soilm, soilw;
    if (ICE == 0) {
        soilm = -1.0f * SMC[0] * ZSOIL[0];
        for (int k = 2; k <= NSOIL; ++k) soilm = soilm + SMC[k - 1] * (ZSOIL[k - 2] - ZSOIL[k - 1]);
        RevVar soilwm = -1.0f * (smcmax - smcwlt) * ZSOIL[0];
        RevVar soilww = -1.0f * (SMC[0] - smcwlt) * ZSOIL[0];
        if (nroot >= 2) {
            for (int k = 2; k <= nroot; ++k) {
                soilwm = soilwm + (smcmax - smcwlt) * (ZSOIL[k - 2] - ZSOIL[k - 1]);
                soilww = soilww + (SMC[k - 1] - smcwlt) * (ZSOIL[k - 2] - ZSOIL[k - 1]);
            }
        }
        if (soilwm < 1.E-6f) { soilw = 0.0f; soilm = 0.0f; }
        else soilw = fmaxf(soilww / soilwm, 0.0f);
    } else {
        soilw = 0.0f; soilm = 0.0f;
    }

    *ETA = eta; *ETA_KINEMATIC = eta_kin; *EC = ec; *EDIR = edir;
    for (int k = 0; k < 4; ++k) ET[k] = et[k];
    *ETT = ett; *ESNOW = esnow; *DRIP = drip; *DEW = dew; *BETA = beta; *ETP = etp; *SSOIL = ssoil;
    *FLX1 = flx1; *FLX2 = flx2; *FLX3 = flx3;
    *RC = rc; *PC = pc; *RSMIN = rsmin; *XLAI = xlai; *RCS = rcs; *RCT = rct; *RCQ = rcq;
    *RCSOIL = rcsoil; *SOILW = soilw; *SOILM = soilm;
    *SMCWLT = smcwlt; *SMCDRY = smcdry; *SMCREF = smcref; *SMCMAX = smcmax; *NROOT = nroot;
}

extern "C" __global__ void phys_noah_driver_adj(
    // Forward inputs (pre-launch FP32 / int32)
    const float* __restrict__ DZ,
    const float* __restrict__ Q,
    const float* __restrict__ PHINT,
    const float* __restrict__ T,
    const float* __restrict__ TSFC,
    const float* __restrict__ QGH,
    const float* __restrict__ RLW_DN_SFC,
    const float* __restrict__ RSW_DN_SFC,
    const int*   __restrict__ IVGTYP,
    const int*   __restrict__ ISLTYP,
    const float* __restrict__ VGFRCK,
    const float* __restrict__ ALBEDO,
    const float* __restrict__ ALBASE,
    const float* __restrict__ Z0BASE,
    const float* __restrict__ TG,
    const float* __restrict__ XLAND,
    const float* __restrict__ SICE,
    const float* __restrict__ EPSR,
    const float* __restrict__ SNOWC,
    const float* __restrict__ QSH,
    const float* __restrict__ RAINBL,
    const float* __restrict__ DZSOIL,
    const float* __restrict__ SMC,
    const float* __restrict__ STC,
    const float* __restrict__ SNOW,
    const float* __restrict__ CMC,
    const float* __restrict__ CHS,
    const float* __restrict__ CQS2,
    const float* __restrict__ SR,
    const float* __restrict__ RIMEF,
    const float* __restrict__ SH2O,
    const float* __restrict__ SNOWH,
    const float* __restrict__ MXSNAL,
    const float* __restrict__ RIB,
    // REDPRM tables (forward FP32 / int32)
    const float* __restrict__ albtbl, const float* __restrict__ z0tbl, const float* __restrict__ shdtbl,
    const float* __restrict__ rstbl, const float* __restrict__ rgltbl, const float* __restrict__ hstbl,
    const float* __restrict__ snuptbl, const float* __restrict__ laitbl, const int* __restrict__ nrotbl,
    const float* __restrict__ bb, const float* __restrict__ drysmc, const float* __restrict__ f11,
    const float* __restrict__ maxsmc, const float* __restrict__ refsmc, const float* __restrict__ satpsi,
    const float* __restrict__ satdk, const float* __restrict__ satdw, const float* __restrict__ wltsmc,
    const float* __restrict__ qtz, const float* __restrict__ slope_data,
    // Adjoints of per-column arrays (FP64)
    double* __restrict__ adj_DZ,
    double* __restrict__ adj_Q,
    double* __restrict__ adj_PHINT,
    double* __restrict__ adj_T,
    double* __restrict__ adj_TSFC,
    double* __restrict__ adj_TWBS,
    double* __restrict__ adj_QWBS,
    double* __restrict__ adj_ELFLX,
    double* __restrict__ adj_GRNFLX,
    double* __restrict__ adj_QGH,
    double* __restrict__ adj_RLW_DN_SFC,
    double* __restrict__ adj_RSW_DN_SFC,
    double* __restrict__ adj_SMSTAV,
    double* __restrict__ adj_SMSTOT,
    double* __restrict__ adj_SSROFF,
    double* __restrict__ adj_BGROFF,
    double* __restrict__ adj_VGFRCK,
    double* __restrict__ adj_ALBEDO,
    double* __restrict__ adj_ALBASE,
    double* __restrict__ adj_Z0BASE,
    double* __restrict__ adj_TG,
    double* __restrict__ adj_EPSR,
    double* __restrict__ adj_SNOWC,
    double* __restrict__ adj_QSH,
    double* __restrict__ adj_RAINBL,
    double* __restrict__ adj_SMC,
    double* __restrict__ adj_STC,
    double* __restrict__ adj_SNOW,
    double* __restrict__ adj_CMC,
    double* __restrict__ adj_CHS,
    double* __restrict__ adj_CHS2,
    double* __restrict__ adj_CQS2,
    double* __restrict__ adj_SR,
    double* __restrict__ adj_CHKLOWQ,
    double* __restrict__ adj_SH2O,
    double* __restrict__ adj_SNOWH,
    double* __restrict__ adj_MXSNAL,
    double* __restrict__ adj_ACSNOM,
    double* __restrict__ adj_ACSNOW,
    double* __restrict__ adj_SNOPCX,
    double* __restrict__ adj_POTEVP,
    double* __restrict__ adj_RIB,
    // Per-thread shared-table gradient buffers (for deterministic reduction)
    double* __restrict__ shared_grads,
    int32_t* __restrict__ shared_idx,
    // Forward scalars
    float dt, int nsoil, int ivegsrc, int ucmcall, int frpcpn,
    int its, int ite, int jts, int jte,
    int im, int jm, int lm,
    float sbeta_data, float fxexp_data, float csoil_data, float salp_data, float refdk_data,
    float refkdt_data, float frzk_data, float zbot_data, float czil_data, float topt_data,
    float cmcmax_data, float cfactr_data, float rsmax_data, int bare, int skip_land,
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
    (void)DZ; (void)adj_DZ;
    const int ni = ite - its + 1;
    const int nj = jte - jts + 1;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (ni <= 0 || nj <= 0 || col >= ni * nj) return;

    shared_idx[col * 3 + 0] = -1;
    shared_idx[col * 3 + 1] = -1;
    shared_idx[col * 3 + 2] = -1;
    for (int m = 0; m < 23; ++m) shared_grads[(size_t)col * 23 + m] = 0.0;

    const int i0 = (its - 1) + col % ni;
    const int j0 = (jts - 1) + col / ni;
    const size_t h = IDX2(i0, j0, im);

    if (skip_land && (XLAND[h] - 1.5f) < 0.f && SICE[h] <= 0.5f
        && !(skip_land == 2 && (IVGTYP[h] == ((ivegsrc == 1) ? 13 : 1) || IVGTYP[h] == 31 || IVGTYP[h] == 32
                                || IVGTYP[h] == 33))) return;

    // ---- Case A: Water point ----
    if ((XLAND[h] - 1.5f) >= 0.f) {
        adj_SMSTAV[h] = 0.0;
        adj_SMSTOT[h] = 0.0;
        for (int ns = 0; ns < nsoil; ++ns) {
            const size_t idx3 = IDX3(i0, j0, ns, im, jm);
            adj_SMC[idx3]  = 0.0;
            adj_SH2O[idx3] = 0.0;
            adj_STC[idx3]  = 0.0;
        }
        adj_CHKLOWQ[h] = 0.0;
        return;
    }

    // ---- Case B: Land point (ice == 0 or ice == 1) ----
    adj_CHKLOWQ[h] = 0.0;
    const int ice = (SICE[h] > 0.5f) ? 1 : 0;

    const double g_cmc    = adj_CMC[h];
    const double g_snow   = adj_SNOW[h];
    const double g_snowh  = adj_SNOWH[h];
    const double g_albedo = adj_ALBEDO[h];
    const double g_tsfc   = adj_TSFC[h];
    const double g_twbs   = adj_TWBS[h];
    const double g_potevp = adj_POTEVP[h];
    const double g_qwbs   = adj_QWBS[h];
    const double g_elflx  = adj_ELFLX[h];
    const double g_grnflx = adj_GRNFLX[h];
    const double g_snowc  = adj_SNOWC[h];
    const double g_chs2   = adj_CHS2[h];
    const double g_cqs2   = adj_CQS2[h];
    const double g_qsh    = adj_QSH[h];
    const double g_smstav = adj_SMSTAV[h];
    const double g_smstot = adj_SMSTOT[h];
    const double g_ssroff = adj_SSROFF[h];
    const double g_bgroff = adj_BGROFF[h];
    const double g_acsnow = adj_ACSNOW[h];
    const double g_acsnom = adj_ACSNOM[h];
    const double g_snopcx = adj_SNOPCX[h];

    double g_smc[NOAH_NSOIL_MAX], g_stc[NOAH_NSOIL_MAX], g_sh2o[NOAH_NSOIL_MAX];
    bool any_nonzero = (g_cmc != 0.0 || g_snow != 0.0 || g_snowh != 0.0 || g_albedo != 0.0 ||
                        g_tsfc != 0.0 || g_twbs != 0.0 || g_potevp != 0.0 || g_qwbs != 0.0 ||
                        g_elflx != 0.0 || g_grnflx != 0.0 || g_snowc != 0.0 || g_chs2 != 0.0 ||
                        g_cqs2 != 0.0 || g_qsh != 0.0 || g_smstav != 0.0 || g_smstot != 0.0 ||
                        g_ssroff != 0.0 || g_bgroff != 0.0 || g_acsnow != 0.0 || g_acsnom != 0.0 ||
                        g_snopcx != 0.0);
    for (int ns = 0; ns < nsoil; ++ns) {
        const size_t idx3 = IDX3(i0, j0, ns, im, jm);
        g_smc[ns]  = adj_SMC[idx3];
        g_stc[ns]  = adj_STC[idx3];
        g_sh2o[ns] = adj_SH2O[idx3];
        if (g_smc[ns] != 0.0 || g_stc[ns] != 0.0 || g_sh2o[ns] != 0.0) any_nonzero = true;
    }

    adj_TWBS[h]   = 0.0;
    adj_QWBS[h]   = 0.0;
    adj_ELFLX[h]  = 0.0;
    adj_GRNFLX[h] = 0.0;
    adj_CHS2[h]   = 0.0;
    adj_QSH[h]    = 0.0;
    adj_SMSTAV[h] = 0.0;
    adj_SMSTOT[h] = 0.0;

    if (!any_nonzero) {
        adj_CMC[h] = 0.0; adj_SNOW[h] = 0.0; adj_SNOWH[h] = 0.0;
        adj_ALBEDO[h] = 0.0; adj_TSFC[h] = 0.0; adj_SNOWC[h] = 0.0;
        adj_CQS2[h] = 0.0;
        for (int ns = 0; ns < nsoil; ++ns) {
            const size_t idx3 = IDX3(i0, j0, ns, im, jm);
            adj_SMC[idx3] = 0.0; adj_STC[idx3] = 0.0; adj_SH2O[idx3] = 0.0;
        }
        return;
    }

    const int tid = _ad_flat_tid() - tid_base;
    AdThreadTape tape;
    tape.init(tape_nodes + (size_t)tid * (size_t)tape_cap,
              tape_adjs + (size_t)tid * (size_t)tape_cap,
              tape_cap);
    ad_bind_tape(&tape);

    const int kl = lm - 1;
    const int ks = lm;
    const float fdtliw = dt / (NOAH_ROW * NOAH_XLF);
    const float fdtw = dt / (NOAH_XLV * NOAH_RHOWATER);
    const int iw = (ivegsrc == 1) ? 13 : 1;

    const size_t idx_ks = IDX3(i0, j0, ks, im, jm);
    const size_t idx_kl = IDX3(i0, j0, kl, im, jm);

    const RevVar v_psfc      = RevVar::input(PHINT[idx_ks]);
    const RevVar v_ph_kl     = RevVar::input(PHINT[idx_kl]);
    const RevVar v_q2k       = RevVar::input(Q[idx_kl]);
    const RevVar v_qgh       = RevVar::input(QGH[h]);
    const RevVar v_sfctmp    = RevVar::input(T[idx_kl]);
    const RevVar v_emissi    = RevVar::input(EPSR[h]);
    const RevVar v_rlw       = RevVar::input(RLW_DN_SFC[h]);
    const RevVar v_rsw       = RevVar::input(RSW_DN_SFC[h]);
    const RevVar v_albedo_in = RevVar::input(ALBEDO[h]);
    const RevVar v_rainbl    = RevVar::input(RAINBL[h]);
    const RevVar v_vgfrck    = RevVar::input(VGFRCK[h]);
    const RevVar v_tsfc_in   = RevVar::input(TSFC[h]);
    const RevVar v_chs_in    = RevVar::input(CHS[h]);
    const RevVar v_mxsnal    = RevVar::input(MXSNAL[h]);
    const RevVar v_snow_in   = RevVar::input(SNOW[h]);
    const RevVar v_snowh_in  = RevVar::input(SNOWH[h]);
    const RevVar v_sr        = RevVar::input(SR[h]);
    const RevVar v_snowc_in  = RevVar::input(SNOWC[h]);
    const RevVar v_tg        = RevVar::input(TG[h]);
    const RevVar v_cmc_in    = RevVar::input(CMC[h]);
    const RevVar v_albase    = RevVar::input(ALBASE[h]);
    const RevVar v_z0base    = RevVar::input(Z0BASE[h]);
    const RevVar v_rib_in    = RevVar::input(RIB[h]);
    const RevVar v_cqs2_in   = RevVar::input(CQS2[h]);

    RevVar v_dzsoil[NOAH_NSOIL_MAX];
    for (int ns = 0; ns < nsoil; ++ns) v_dzsoil[ns] = RevVar::input(DZSOIL[ns]);

    RevVar v_smc_in[NOAH_NSOIL_MAX], v_stc_in[NOAH_NSOIL_MAX], v_sh2o_in[NOAH_NSOIL_MAX];
    RevVar smc[NOAH_NSOIL_MAX], stc[NOAH_NSOIL_MAX], swc[NOAH_NSOIL_MAX], et[NOAH_NSOIL_MAX];
    for (int ns = 0; ns < nsoil; ++ns) {
        const size_t idx3 = IDX3(i0, j0, ns, im, jm);
        v_stc_in[ns] = RevVar::input(STC[idx3]);
        stc[ns] = v_stc_in[ns];
        if (ice == 0) {
            v_smc_in[ns]  = RevVar::input(SMC[idx3]);
            v_sh2o_in[ns] = RevVar::input(SH2O[idx3]);
            smc[ns] = v_smc_in[ns];
            swc[ns] = v_sh2o_in[ns];
        } else {
            v_smc_in[ns]  = RevVar(1.0f);
            v_sh2o_in[ns] = RevVar(1.0f);
            smc[ns] = 1.0f;
            swc[ns] = 1.0f;
        }
    }

    int vegtyp = IVGTYP[h];
    int soiltyp = ISLTYP[h];
    if (soiltyp == 14 && SICE[h] == 0.f) soiltyp = 7;
    if (ucmcall != 1) {
        if (IVGTYP[h] == iw || IVGTYP[h] == 31 || IVGTYP[h] == 32 || IVGTYP[h] == 33) {
            vegtyp = 1;
            if (ivegsrc == 1) vegtyp = 13;
        }
    }
    const int slopetyp = 1;
    const int vt = min(max(vegtyp, 1), 50) - 1;
    const int st = min(max(soiltyp, 1), 30) - 1;
    const int sp = min(max(slopetyp, 1), 30) - 1;

    NoahTblRev tb;
    tb.albtbl  = RevVar::input(albtbl[vt]);
    tb.z0tbl   = RevVar::input(z0tbl[vt]);
    tb.shdtbl  = RevVar::input(shdtbl[vt]);
    tb.rstbl   = RevVar::input(rstbl[vt]);
    tb.rgltbl  = RevVar::input(rgltbl[vt]);
    tb.hstbl   = RevVar::input(hstbl[vt]);
    tb.snuptbl = RevVar::input(snuptbl[vt]);
    tb.laitbl  = RevVar::input(laitbl[vt]);
    tb.nrotbl  = nrotbl[vt];
    tb.bb      = RevVar::input(bb[st]);
    tb.drysmc  = RevVar::input(drysmc[st]);
    tb.f11     = RevVar::input(f11[st]);
    tb.maxsmc  = RevVar::input(maxsmc[st]);
    tb.refsmc  = RevVar::input(refsmc[st]);
    tb.satpsi  = RevVar::input(satpsi[st]);
    tb.satdk   = RevVar::input(satdk[st]);
    tb.satdw   = RevVar::input(satdw[st]);
    tb.wltsmc  = RevVar::input(wltsmc[st]);
    tb.qtz     = RevVar::input(qtz[st]);
    tb.slope_data = RevVar::input(slope_data[sp]);
    tb.sbeta_data = sbeta_data; tb.fxexp_data = fxexp_data; tb.csoil_data = csoil_data;
    tb.salp_data = salp_data; tb.refdk_data = refdk_data; tb.refkdt_data = refkdt_data;
    tb.frzk_data = frzk_data; tb.zbot_data = zbot_data; tb.czil_data = czil_data;
    tb.topt_data = topt_data; tb.cmcmax_data = cmcmax_data; tb.cfactr_data = cfactr_data;
    tb.rsmax_data = rsmax_data; tb.bare = bare;

    const float rimef1 = RIMEF[h];
    const RevVar sfcprs = (v_ph_kl + v_psfc) * 0.5f;
    RevVar q2sat = v_qgh;
    const RevVar apes = powf(1.e5f / v_psfc, NOAH_CAPA);
    const RevVar apelm = powf(1.e5f / sfcprs, NOAH_CAPA);
    const RevVar sfcth2 = v_sfctmp * apelm;
    const RevVar th2 = sfcth2 / apes;
    const RevVar lwdn = v_rlw * v_emissi;
    const RevVar soldn = v_rsw;
    const RevVar solnet = soldn * (1.f - v_albedo_in);
    const RevVar prcp = v_rainbl / dt;
    RevVar shdfac = v_vgfrck / 100.f;
    RevVar t1 = v_tsfc_in;
    RevVar chk = v_chs_in;
    const RevVar snoalb1 = v_mxsnal;
    RevVar sneqv = v_snow_in * 0.001f;
    RevVar snowhk = v_snowh_in;
    const RevVar ffrozp = (frpcpn != 0) ? v_sr : ((v_sfctmp <= 273.15f) ? RevVar(1.f) : RevVar(0.f));

    RevVar dqsdt2 = q2sat * NOAH_A23M4 / ((v_sfctmp - NOAH_A4) * (v_sfctmp - NOAH_A4));

    if (SNOW[h] > 0.f) {
        const RevVar sfctsno = v_sfctmp;
        const RevVar e2sat = 611.2f * expf(6174.f * (1.f / 273.15f - 1.f / sfctsno));
        RevVar q2sati = 0.622f * e2sat / (v_psfc - e2sat);
        q2sati = q2sati / (1.0f + q2sati);
        if (t1 > 273.14f) {
            q2sat = q2sat * (1.f - v_snowc_in) + q2sati * v_snowc_in;
            dqsdt2 = dqsdt2 * (1.f - v_snowc_in) + q2sati * 6174.f / (sfctsno * sfctsno) * v_snowc_in;
        } else {
            q2sat = q2sati;
            dqsdt2 = q2sati * 6174.f / (sfctsno * sfctsno);
        }
        if (t1 > 273.14f && SNOWC[h] > 0.f) dqsdt2 = dqsdt2 * (1.f - v_snowc_in);
    }

    const RevVar tbot = (ice == 0) ? v_tg : RevVar(271.16f);
    const int ivg_orig = IVGTYP[h];
    if (ivg_orig == 25 || ivg_orig == 26 || ivg_orig == 27) shdfac = 0.f;

    RevVar cmc = v_cmc_in;
    const RevVar albbrd = v_albase;
    const RevVar z0brd = v_z0base;
    RevVar ribb = v_rib_in;

    if ((sneqv != 0.f && snowhk == 0.f) || (snowhk <= sneqv)) {
        snowhk = 5.f * sneqv;
    }

    RevVar z0k = 0.f, albedok = 0.f;
    RevVar eta = 0.f, sheat = 0.f, eta_kin = 0.f, fdown = 0.f;
    RevVar ec = 0.f, edir = 0.f, ett = 0.f, esnow = 0.f, drip = 0.f, dew = 0.f;
    RevVar beta = 0.f, etp = 0.f, ssoil = 0.f;
    RevVar flx1 = 0.f, flx2 = 0.f, flx3 = 0.f;
    RevVar snomlt = 0.f, sncovr = 0.f;
    RevVar runoff1 = 0.f, runoff2 = 0.f, runoff3 = 0.f;
    RevVar rc = 0.f, pc = 0.f, rsmin = 0.f, xlai = 0.f, rcs = 0.f, rct = 0.f, rcq = 0.f, rcsoil = 0.f;
    RevVar soilw = 0.f, soilm = 0.f, q1 = 0.f;
    RevVar smcwlt = 0.f, smcdry = 0.f, smcref = 0.f, smcmax = 0.f;
    int nroot = 0;
    const int local = 0;

    noah_sflx_rev(ffrozp, ice, dt, nsoil, v_dzsoil,
                  local, ivegsrc,
                  lwdn, soldn, solnet, sfcprs, prcp, v_sfctmp, v_q2k,
                  th2, q2sat, dqsdt2,
                  vegtyp, vt, shdfac,
                  albbrd, snoalb1, tbot, z0brd, &z0k, v_emissi,
                  &cmc, &t1, stc, smc, swc, &snowhk, &sneqv, &albedok, &chk,
                  &eta, &sheat, &eta_kin, &fdown,
                  &ec, &edir, et, &ett, &esnow, &drip, &dew,
                  &beta, &etp, &ssoil,
                  &flx1, &flx2, &flx3,
                  &snomlt, &sncovr, rimef1,
                  &runoff1, &runoff2, &runoff3,
                  &rc, &pc, &rsmin, &xlai, &rcs, &rct, &rcq, &rcsoil,
                  &soilw, &soilm, &q1,
                  &smcwlt, &smcdry, &smcref, &smcmax, &nroot, &ribb, tb);

    const RevVar snow_out   = sneqv * 1000.f;
    const RevVar potevp_add = etp * fdtw;
    const RevVar chs2_out   = v_cqs2_in;
    const RevVar cqs2_out   = (q1 > (double)QSH[h]) ? v_chs_in : v_cqs2_in;
    const RevVar qsh_out    = q1 / (1.0f - q1);
    const RevVar smstot_out = soilm * 1000.f;
    const RevVar ssroff_add = runoff1 * dt * 1000.0f;
    const RevVar bgroff_add = (runoff2 + runoff3) * dt * 1000.0f;
    const bool do_acsnow    = (ffrozp > 0.f);
    const RevVar acsnow_add = do_acsnow ? (ffrozp * prcp * dt) : RevVar(0.0f);
    const bool do_snomlt    = (snow_out > 0.f);
    const RevVar acsnom_add = do_snomlt ? (snomlt * 1000.f) : RevVar(0.0f);
    const RevVar snopcx_add = do_snomlt ? (-snomlt / fdtliw) : RevVar(0.0f);

    if (tape.overflow) atomicOr(tape_overflow, 1);
    if (tape_maxlen) atomicMax(tape_maxlen, tape.len);

    tape.zero_adjs();
    tape.seed(cmc.idx,        g_cmc);
    tape.seed(snow_out.idx,   g_snow);
    tape.seed(snowhk.idx,     g_snowh);
    tape.seed(albedok.idx,    g_albedo);
    tape.seed(t1.idx,         g_tsfc);
    tape.seed(sheat.idx,      g_twbs);
    tape.seed(potevp_add.idx, g_potevp);
    tape.seed(eta_kin.idx,    g_qwbs);
    tape.seed(eta.idx,        g_elflx);
    tape.seed(ssoil.idx,      g_grnflx);
    tape.seed(sncovr.idx,     g_snowc);
    tape.seed(chs2_out.idx,   g_chs2);
    tape.seed(cqs2_out.idx,   g_cqs2);
    tape.seed(qsh_out.idx,    g_qsh);
    for (int ns = 0; ns < nsoil; ++ns) {
        tape.seed(smc[ns].idx, g_smc[ns]);
        tape.seed(stc[ns].idx, g_stc[ns]);
        tape.seed(swc[ns].idx, g_sh2o[ns]);
    }
    tape.seed(soilw.idx,      g_smstav);
    tape.seed(smstot_out.idx, g_smstot);
    tape.seed(ssroff_add.idx, g_ssroff);
    tape.seed(bgroff_add.idx, g_bgroff);
    if (do_acsnow) tape.seed(acsnow_add.idx, g_acsnow);
    if (do_snomlt) {
        tape.seed(acsnom_add.idx, g_acsnom);
        tape.seed(snopcx_add.idx, g_snopcx);
    }
    tape.backward();

    adj_PHINT[idx_ks] += tape.grad(v_psfc.idx);
    adj_PHINT[idx_kl] += tape.grad(v_ph_kl.idx);
    adj_Q[idx_kl]     += tape.grad(v_q2k.idx);
    adj_QGH[h]        += tape.grad(v_qgh.idx);
    adj_T[idx_kl]     += tape.grad(v_sfctmp.idx);
    adj_EPSR[h]       += tape.grad(v_emissi.idx);
    adj_RLW_DN_SFC[h] += tape.grad(v_rlw.idx);
    adj_RSW_DN_SFC[h] += tape.grad(v_rsw.idx);
    adj_RAINBL[h]     += tape.grad(v_rainbl.idx);
    adj_VGFRCK[h]     += tape.grad(v_vgfrck.idx);
    adj_CHS[h]        += tape.grad(v_chs_in.idx);
    adj_MXSNAL[h]     += tape.grad(v_mxsnal.idx);
    adj_SR[h]         += tape.grad(v_sr.idx);
    adj_TG[h]         += tape.grad(v_tg.idx);
    adj_ALBASE[h]     += tape.grad(v_albase.idx);
    adj_Z0BASE[h]     += tape.grad(v_z0base.idx);
    adj_RIB[h]        += tape.grad(v_rib_in.idx);

    adj_CMC[h]    = tape.grad(v_cmc_in.idx);
    adj_SNOW[h]   = tape.grad(v_snow_in.idx);
    adj_SNOWH[h]  = tape.grad(v_snowh_in.idx);
    adj_ALBEDO[h] = tape.grad(v_albedo_in.idx);
    adj_TSFC[h]   = tape.grad(v_tsfc_in.idx);
    adj_SNOWC[h]  = tape.grad(v_snowc_in.idx);
    adj_CQS2[h]   = tape.grad(v_cqs2_in.idx);
    for (int ns = 0; ns < nsoil; ++ns) {
        const size_t idx3 = IDX3(i0, j0, ns, im, jm);
        adj_STC[idx3]  = tape.grad(v_stc_in[ns].idx);
        adj_SMC[idx3]  = (ice == 0) ? tape.grad(v_smc_in[ns].idx) : 0.0;
        adj_SH2O[idx3] = (ice == 0) ? tape.grad(v_sh2o_in[ns].idx) : 0.0;
    }

    shared_idx[col * 3 + 0] = vt;
    shared_idx[col * 3 + 1] = st;
    shared_idx[col * 3 + 2] = sp;
    double* sg = shared_grads + (size_t)col * 23;
    for (int ns = 0; ns < nsoil; ++ns) sg[ns] = tape.grad(v_dzsoil[ns].idx);
    sg[4]  = tape.grad(tb.albtbl.idx);
    sg[5]  = tape.grad(tb.z0tbl.idx);
    sg[6]  = tape.grad(tb.shdtbl.idx);
    sg[7]  = tape.grad(tb.rstbl.idx);
    sg[8]  = tape.grad(tb.rgltbl.idx);
    sg[9]  = tape.grad(tb.hstbl.idx);
    sg[10] = tape.grad(tb.snuptbl.idx);
    sg[11] = tape.grad(tb.laitbl.idx);
    sg[12] = tape.grad(tb.bb.idx);
    sg[13] = tape.grad(tb.drysmc.idx);
    sg[14] = tape.grad(tb.f11.idx);
    sg[15] = tape.grad(tb.maxsmc.idx);
    sg[16] = tape.grad(tb.refsmc.idx);
    sg[17] = tape.grad(tb.satpsi.idx);
    sg[18] = tape.grad(tb.satdk.idx);
    sg[19] = tape.grad(tb.satdw.idx);
    sg[20] = tape.grad(tb.wltsmc.idx);
    sg[21] = tape.grad(tb.qtz.idx);
    sg[22] = tape.grad(tb.slope_data.idx);
}

extern "C" __global__ void phys_noah_reduce_tables(
    const double* __restrict__ shared_grads,
    const int32_t* __restrict__ shared_idx,
    int n_cols, int nsoil,
    double* __restrict__ adj_DZSOIL,
    double* __restrict__ adj_albtbl, double* __restrict__ adj_z0tbl, double* __restrict__ adj_shdtbl,
    double* __restrict__ adj_rstbl, double* __restrict__ adj_rgltbl, double* __restrict__ adj_hstbl,
    double* __restrict__ adj_snuptbl, double* __restrict__ adj_laitbl,
    double* __restrict__ adj_bb, double* __restrict__ adj_drysmc, double* __restrict__ adj_f11,
    double* __restrict__ adj_maxsmc, double* __restrict__ adj_refsmc, double* __restrict__ adj_satpsi,
    double* __restrict__ adj_satdk, double* __restrict__ adj_satdw, double* __restrict__ adj_wltsmc,
    double* __restrict__ adj_qtz, double* __restrict__ adj_slope_data)
{
    const int tid = threadIdx.x;
    if (tid < 4) {
        if (tid < nsoil) {
            double s = 0.0;
            for (int c = 0; c < n_cols; ++c) {
                if (shared_idx[c * 3 + 0] >= 0) s += shared_grads[(size_t)c * 23 + tid];
            }
            adj_DZSOIL[tid] += s;
        }
        return;
    }
    if (tid >= 4 && tid < 54) {
        const int v = tid - 4;
        double s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int c = 0; c < n_cols; ++c) {
            if (shared_idx[c * 3 + 0] == v) {
                const double* sg = shared_grads + (size_t)c * 23 + 4;
                for (int k = 0; k < 8; ++k) s[k] += sg[k];
            }
        }
        adj_albtbl[v]  += s[0];
        adj_z0tbl[v]   += s[1];
        adj_shdtbl[v]  += s[2];
        adj_rstbl[v]   += s[3];
        adj_rgltbl[v]  += s[4];
        adj_hstbl[v]   += s[5];
        adj_snuptbl[v] += s[6];
        adj_laitbl[v]  += s[7];
        return;
    }
    if (tid >= 54 && tid < 84) {
        const int idx = tid - 54;
        double s[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        double s_slope = 0.0;
        for (int c = 0; c < n_cols; ++c) {
            if (shared_idx[c * 3 + 1] == idx) {
                const double* sg = shared_grads + (size_t)c * 23 + 12;
                for (int k = 0; k < 10; ++k) s[k] += sg[k];
            }
            if (shared_idx[c * 3 + 2] == idx) {
                s_slope += shared_grads[(size_t)c * 23 + 22];
            }
        }
        adj_bb[idx]         += s[0];
        adj_drysmc[idx]     += s[1];
        adj_f11[idx]        += s[2];
        adj_maxsmc[idx]     += s[3];
        adj_refsmc[idx]     += s[4];
        adj_satpsi[idx]     += s[5];
        adj_satdk[idx]      += s[6];
        adj_satdw[idx]      += s[7];
        adj_wltsmc[idx]     += s[8];
        adj_qtz[idx]        += s[9];
        adj_slope_data[idx] += s_slope;
        return;
    }
}
