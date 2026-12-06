// phys_fer_fer_hires_fast.cu -- FER_HIRES column driver without the diagnostic rates, for the fast kernels (the
// default; NAMGPU_FAST_KERNELS=0 runs phys_fer_fer_hires.cu) when the run asks for no microphysics diagnostics
// (d_ss == 1, every NAM run). The same arithmetic as phys_fer_fer_hires.cu: the column routine of
// phys_fer_column.cuh compiled with FER_NODSS, without the 24 rate arrays nobody reads (9,216 -> 2,560 bytes of
// per-thread memory), with the init and write-back passes over global memory fused.
//
// NOTICE: NAM source file phys/module_MP_FER_HIRES.F90 (NOAA/NCEP/EMC, US Government work, no
// licence file). Subroutine name kept as the notice: SUBROUTINE FER_HIRES (NOAA/NCEP/EMC,
// Ferrier-Aligo high-resolution microphysics, nam.v4.2.11).
#define FER_NODSS 1
#include "nmmb_common.cuh"
#define FER_MAXLEV 64
#include "fer_hires.cuh"
#define FER_GRAV FER_G

struct FerCol {
    float P_col[FER_MAXLEV], QI_col[FER_MAXLEV], QR_col[FER_MAXLEV], Q_col[FER_MAXLEV];
    float QW_col[FER_MAXLEV], RimeF_col[FER_MAXLEV], T_col[FER_MAXLEV], THICK_col[FER_MAXLEV];
    float WC_col[FER_MAXLEV], DBZ_col[FER_MAXLEV];
};

#include "phys_fer_column.cuh"

extern "C" __global__ void __launch_bounds__(64, 1) fer_hires_nodss(
    const float* __restrict__ dz8w, const float* __restrict__ rho_phy,
    const float* __restrict__ p_phy, const float* __restrict__ pi_phy,
    float* __restrict__ th_phy, float* __restrict__ q, float* __restrict__ qt,
    float* __restrict__ qc, float* __restrict__ qr, float* __restrict__ qs,
    float* __restrict__ f_ice_phy, float* __restrict__ f_rain_phy, float* __restrict__ f_rimef_phy,
    float* __restrict__ refl_10cm,
    float* __restrict__ rainnc, float* __restrict__ rainncv, float* __restrict__ sr,
    const int* __restrict__ lowlyr,
    float* __restrict__ mprates, int d_ss,
    const float* __restrict__ mp_state, const float* __restrict__ tbpvs, const float* __restrict__ tbpvs0,
    float dt, float rhgrd, int im, int jm, int lm,
    int its_b1, int ite_b1, int jts_b1, int jte_b1,
    const float* __restrict__ massi, const float* __restrict__ vsnowi, const float* __restrict__ accri,
    const float* __restrict__ venti1, const float* __restrict__ venti2, const float* __restrict__ massr,
    const float* __restrict__ vrain, const float* __restrict__ accrr, const float* __restrict__ ventr1,
    const float* __restrict__ ventr2, const float* __restrict__ vel_rf, const float* __restrict__ growth,
    const float* __restrict__ sc, int* __restrict__ nonconv, int* __restrict__ warn2)
{
    (void)mp_state; (void)mprates; (void)d_ss;
    COLUMN_IJ(im, jm)
    const int kts = 1, kte = lm;
    if (kte > FER_MAXLEV) return;
    const int i = i0 + 1, j = j0 + 1;
    if (i < its_b1 || i > ite_b1 || j < jts_b1 || j > jte_b1) return;

    FerTbl tb;
    tb.massi = massi; tb.vsnowi = vsnowi; tb.accri = accri; tb.venti1 = venti1; tb.venti2 = venti2;
    tb.massr = massr; tb.vrain = vrain; tb.accrr = accrr; tb.ventr1 = ventr1; tb.ventr2 = ventr2;
    tb.vel_rf = vel_rf; tb.growth = growth; tb.tbpvs = tbpvs; tb.tbpvs0 = tbpvs0; tb.sc = sc;
    tb.nonconv = nonconv; tb.warn2 = warn2;

    const size_t plane = (size_t)im * (size_t)jm;
    const size_t colbase = (size_t)j0 * (size_t)im + (size_t)i0;
    #define IDXL(l) (colbase + (size_t)((l) - 1) * plane)

    FerCol col;
    const int lsfc = kte - lowlyr[colbase] + 1;

    // Fused pass 1: load column inputs once for l = 1..lsfc
    for (int l = 1; l <= lsfc; ++l) {
        const size_t o = IDXL(l);
        const float tk = th_phy[o] * pi_phy[o];
        const float dp = rho_phy[o] * FER_GRAV * dz8w[o];
        col.P_col[l - 1] = p_phy[o];
        col.THICK_col[l - 1] = dp * FER_RGRAV;
        col.T_col[l - 1] = tk;
        const float TC = tk - FER_T0C;
        col.Q_col[l - 1] = fmaxf(FER_EPSQ, q[o]);

        float qt_v = qt[o];
        float fice, frain, frime;
        if (l == 1) {
            if (qt_v <= FER_EPSQ) { qt_v = FER_EPSQ; qt[o] = qt_v; }
            fice = 1.0f; frain = 0.0f; frime = 1.0f;
            f_ice_phy[o] = 1.0f; f_rain_phy[o] = 0.0f; f_rimef_phy[o] = 1.0f;
        } else {
            fice = f_ice_phy[o]; frain = f_rain_phy[o]; frime = f_rimef_phy[o];
        }

        if (qt_v <= FER_EPSQ1) {
            col.WC_col[l - 1] = 0.0f;
            fice = (TC < FER_T_ICE) ? 1.0f : 0.0f;
            frain = 0.0f;
            frime = 1.0f;
            f_ice_phy[o] = fice; f_rain_phy[o] = 0.0f; f_rimef_phy[o] = 1.0f;
        } else {
            col.WC_col[l - 1] = qt_v;
        }
        if (FER_T_ICE <= -100.0f) { fice = 0.0f; f_ice_phy[o] = 0.0f; }

        const float wc = col.WC_col[l - 1];
        float qi = 0.0f, qrdum = 0.0f, qw = 0.0f;
        if (fice >= 1.0f) { qi = wc; }
        else if (fice <= 0.0f) { qw = wc; }
        else { qi = fice * wc; qw = wc - qi; }

        if (qw > 0.0f && frain > 0.0f) {
            if (frain >= 1.0f) { qrdum = qw; qw = 0.0f; }
            else { qrdum = frain * qw; qw = qw - qrdum; }
        }
        if (qi <= 0.0f) { frime = 1.0f; f_rimef_phy[o] = 1.0f; }
        col.RimeF_col[l - 1] = frime;
        col.QI_col[l - 1] = qi;
        col.QR_col[l - 1] = qrdum;
        col.QW_col[l - 1] = qw;
    }

    float arain = 0.0f, asnow = 0.0f;
    fer_egcp01column_hr(&arain, &asnow, dt, rhgrd, i, j, lsfc, kts, kte, &col, tb);

    // Fused pass 2: writeback + TH = T/PI + QS/QC/QR split in one pass for l = 1..lsfc
    for (int l = 1; l <= lsfc; ++l) {
        const size_t o = IDXL(l);
        const float tk = col.T_col[l - 1];
        const float wc = col.WC_col[l - 1];
        const float qi_c = col.QI_col[l - 1];
        const float qr_c = col.QR_col[l - 1];

        q[o] = col.Q_col[l - 1];
        qt[o] = wc;
        th_phy[o] = tk / pi_phy[o];

        float fice_o, frime_o;
        if (qi_c <= FER_EPSQ) {
            fice_o = (tk < FER_T_ICEK) ? 1.0f : 0.0f;
            frime_o = 1.0f;
        } else {
            fice_o = fmaxf(0.0f, fminf(1.0f, qi_c / wc));
            frime_o = fmaxf(1.0f, col.RimeF_col[l - 1]);
        }
        const float frain_o = (qr_c <= FER_EPSQ) ? 0.0f : (qr_c / (qr_c + col.QW_col[l - 1]));

        f_ice_phy[o] = fice_o;
        f_rimef_phy[o] = frime_o;
        f_rain_phy[o] = frain_o;
        refl_10cm[o] = col.DBZ_col[l - 1];

        float qs_o = 0.0f, qr_o = 0.0f, qc_o = 0.0f;
        if (fice_o >= 1.0f) { qs_o = wc; }
        else if (fice_o <= 0.0f) { qc_o = wc; }
        else { qs_o = fice_o * wc; qc_o = wc - qs_o; }

        if (qc_o > 0.0f && frain_o > 0.0f) {
            if (frain_o >= 1.0f) { qr_o = qc_o; qc_o = 0.0f; }
            else { qr_o = frain_o * qc_o; qc_o = qc_o - qr_o; }
        }
        qs[o] = qs_o;
        qr[o] = qr_o;
        qc[o] = qc_o;
    }

    // Rare underground levels (k > lsfc, only if lowlyr > 1)
    for (int k = lsfc + 1; k <= kte; ++k) {
        const size_t o = IDXL(k);
        const float wc = qt[o];
        const float fice_o = f_ice_phy[o];
        const float frain_o = f_rain_phy[o];
        float qs_o = 0.0f, qr_o = 0.0f, qc_o = 0.0f;
        if (fice_o >= 1.0f) { qs_o = wc; }
        else if (fice_o <= 0.0f) { qc_o = wc; }
        else { qs_o = fice_o * wc; qc_o = wc - qs_o; }
        if (qc_o > 0.0f && frain_o > 0.0f) {
            if (frain_o >= 1.0f) { qr_o = qc_o; qc_o = 0.0f; }
            else { qr_o = frain_o * qc_o; qc_o = qc_o - qr_o; }
        }
        qs[o] = qs_o; qr[o] = qr_o; qc[o] = qc_o;
    }

    const float aprec = (arain + asnow) * FER_RRHOL;
    sr[colbase] = (aprec < 1.0e-8f) ? 0.0f : (FER_RRHOL * asnow / aprec);
    rainnc[colbase] = aprec * 1000.0f + rainnc[colbase];
    rainncv[colbase] = aprec * 1000.0f;
    #undef IDXL
}
