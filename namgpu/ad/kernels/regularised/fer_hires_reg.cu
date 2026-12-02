// woof-nam (namgpu.ad): optional regularised tangent-linear and adjoint of Ferrier-Aligo (experimental, off by default).
// Derived from the forward kernel namgpu/kernels/phys_fer_fer_hires.cu and from the hand-written adjoint
// namgpu/ad/kernels/microphysics/fer_hires_adj.cu, which it equals but for the rain table interpolation.
// Forward lineage: NOAA/NCEP NAM (Ferrier-Aligo microphysics), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// One source, two builds: the adjoint (reverse tape) by default, the tangent-linear with -DAD_TL_MODE.
// table_width <= 0 leaves the interpolation off; the session then uses the plain adjoint, not this file.
// (phys_fer_fer_hires.cu + phys_fer_column.cuh + phys_fer_condense.cu
//  + phys_fer_deposit.cu + phys_fer_fpvs.cu).
// Runs the forward Ferrier-Aligo column microphysics on RevVar
// per thread (1 thread per (i, j) column, no inter-thread communication, no atomicAdd),
// walks each thread's Wengert tape backward once, and writes exact FP64 input adjoints
// (including deterministic FP64 adjoints for all lookup tables and sc[39]).
#include "reg_ad_shim.cuh"
#include "nmmb_common.cuh"
#include "fer_hires.cuh"

#define FER_MAXLEV  64
#define FER_GRAV    FER_G

#define FPVS_NX     7501
#define FPVS_XMIN   180.0f
#define FPVS_XMAX   330.0f

#define FER_RHLIMIT         ((double)0.001f)
#define FER_DEPOSIT_RHLIMIT ((double)0.001f)

#define FC_TOLER   5.E-7f
#define FC_C2      (1.f / 6.f)
#define FC_RHO0    1.194f
#define FC_XRATIO  .025f
#define FC_ZMIN    0.01f
#define FC_DBZMIN  (-20.f)
#define FC_BLEND   1.f
#define FC_XMIMAX  (1.0e6f * 1.0e-3f)
#define FC_XMIEXP  .0536f
#define FC_XMRMIN  (1.0e6f * 0.05e-3f)
#define FC_XMRMAX  (1.0e6f * 1.0e-3f)

// Flat table offset map (15 read-only float arrays, total 24914 elements)
#define FER_OFF_TBPVS   0
#define FER_OFF_TBPVS0  7501
#define FER_OFF_MASSI   15002
#define FER_OFF_VSNOWI  15953
#define FER_OFF_ACCRI   16904
#define FER_OFF_VENTI1  17855
#define FER_OFF_VENTI2  18806
#define FER_OFF_MASSR   19757
#define FER_OFF_VRAIN   20708
#define FER_OFF_ACCRR   21659
#define FER_OFF_VENTR1  22610
#define FER_OFF_VENTR2  23561
#define FER_OFF_VEL_RF  24512
#define FER_OFF_GROWTH  24840
#define FER_OFF_SC      24875
#define FER_TBL_TOTAL   24914

// Helper: load a read-only table element as a tagged leaf RevVar (if track_tables != 0)
// or as a constant RevVar (if track_tables == 0).
// Tagging uses nodes[id].i1 = -2 - flat_idx (< 0), so AdThreadTape::backward() treats it
// identically to a normal leaf (i1 == -1), while the post-backward scan recovers flat_idx.
__device__ __forceinline__ RevVar fer_tbl_var(const float* ptr, int idx, int flat_base, int track_tables)
{
    if (!track_tables) return RevVar(ptr[idx]);
    AdThreadTape* tp = ad_get_tape();
    int32_t id = tp->push_leaf();
#ifndef AD_TL_MODE
    if (id >= 0) {
        tp->nodes[id].i1 = -2 - (flat_base + idx);
    }
#endif
    return RevVar((double)ptr[idx], id);
}

// Smooth continuous lookup table interpolation across integer bin width `w_bin` (exact identity when w_bin <= 0)
__device__ __forceinline__ RevVar fer_tbl_smooth(
    const float* ptr, const RevVar& m_cont, int m_min, int m_max, int flat_base,
    int track_tables, float w_bin)
{
    int idx_i = min(m_max, max(m_min, (int)m_cont.v));
    if (w_bin <= 0.0f) {
        return fer_tbl_var(ptr, idx_i - 50, flat_base, track_tables);
    }
    RevVar mc = fminf(fmaxf(m_cont, (float)m_min), (float)m_max);
    double u = mc.v;
    int lo = max(m_min, (int)floor(u - 0.5 * (double)w_bin));
    int hi = min(m_max, (int)ceil(u + 0.5 * (double)w_bin));
    if (hi <= lo) {
        return fer_tbl_var(ptr, lo - 50, flat_base, track_tables);
    }
    RevVar v_lo = fer_tbl_var(ptr, lo - 50, flat_base, track_tables);
    RevVar v_hi = fer_tbl_var(ptr, hi - 50, flat_base, track_tables);
    RevVar frac = (mc - (double)lo) / (double)(hi - lo);
    return v_lo + frac * (v_hi - v_lo);
}

struct FerTblRev {
    const float *massi, *vsnowi, *accri, *venti1, *venti2;
    const float *massr, *vrain, *accrr, *ventr1, *ventr2;
    const float *vel_rf, *growth, *tbpvs, *tbpvs0;
    const float *sc;
    int track_tables;
    float reg_fer_bin_width;
};

struct FerColRev {
    RevVar P_col[FER_MAXLEV], QI_col[FER_MAXLEV], QR_col[FER_MAXLEV], Q_col[FER_MAXLEV];
    RevVar QW_col[FER_MAXLEV], RimeF_col[FER_MAXLEV], T_col[FER_MAXLEV], THICK_col[FER_MAXLEV];
    RevVar WC_col[FER_MAXLEV], DPCOL[FER_MAXLEV];
    RevVar pcond1d[FER_MAXLEV], pidep1d[FER_MAXLEV], piacw1d[FER_MAXLEV], piacwi1d[FER_MAXLEV];
    RevVar piacwr1d[FER_MAXLEV], piacr1d[FER_MAXLEV], picnd1d[FER_MAXLEV], pievp1d[FER_MAXLEV];
    RevVar pimlt1d[FER_MAXLEV], praut1d[FER_MAXLEV], pracw1d[FER_MAXLEV], prevp1d[FER_MAXLEV];
    RevVar pisub1d[FER_MAXLEV], pevap1d[FER_MAXLEV], DBZ_col[FER_MAXLEV], NR_col[FER_MAXLEV];
    RevVar NS_col[FER_MAXLEV], vsnow1d[FER_MAXLEV], vrain11d[FER_MAXLEV], vrain21d[FER_MAXLEV];
    RevVar vci1d[FER_MAXLEV], NSmICE1d[FER_MAXLEV], INDEXS1d[FER_MAXLEV], INDEXR1d[FER_MAXLEV];
    RevVar RFlag1d[FER_MAXLEV];
};

// ---------------------------------------------------------------------------
// FPVS / FPVS0 on RevVar (exact linear interpolation + Magnus-Tetens fallbacks)
// ---------------------------------------------------------------------------
__device__ __forceinline__ RevVar nam_fpvs_rev(const RevVar& T, const float* __restrict__ tbpvs,
                                               const RevVar& c1xpvs, const RevVar& c2xpvs,
                                               int track_tables)
{
    if (T >= FPVS_XMIN && T <= FPVS_XMAX) {
        RevVar xj = fminf(fmaxf(c1xpvs + c2xpvs * T, 1.0f), (float)FPVS_NX);
        int jx = (int)fminf((float)xj.v, (float)(FPVS_NX - 1));
        RevVar t0 = fer_tbl_var(tbpvs, jx - 1, FER_OFF_TBPVS, track_tables);
        RevVar t1 = fer_tbl_var(tbpvs, jx,     FER_OFF_TBPVS, track_tables);
        return t0 + (xj - (double)jx) * (t1 - t0);
    } else if (T > FPVS_XMAX) {
        return 0.61078f * expf(17.2694f * (T - 273.16f) / (T - 35.86f));
    } else {
        return 0.61078f * expf(21.8746f * (T - 273.16f) / (T - 7.66f));
    }
}

__device__ __forceinline__ RevVar nam_fpvs0_rev(const RevVar& T, const float* __restrict__ tbpvs0,
                                                const RevVar& c1xpvs0, const RevVar& c2xpvs0,
                                                int track_tables)
{
    if (T >= FPVS_XMIN && T <= FPVS_XMAX) {
        RevVar xj1 = fminf(fmaxf(c1xpvs0 + c2xpvs0 * T, 1.0f), (float)FPVS_NX);
        int jx1 = (int)fminf((float)xj1.v, (float)(FPVS_NX - 1));
        RevVar t0 = fer_tbl_var(tbpvs0, jx1 - 1, FER_OFF_TBPVS0, track_tables);
        RevVar t1 = fer_tbl_var(tbpvs0, jx1,     FER_OFF_TBPVS0, track_tables);
        return t0 + (xj1 - (double)jx1) * (t1 - t0);
    } else {
        return 0.61078f * expf(17.2694f * (T - 273.16f) / (T - 35.86f));
    }
}

// ---------------------------------------------------------------------------
// CONDENSE on RevVar (phys_fer_condense.cu)
// ---------------------------------------------------------------------------
__device__ __forceinline__ RevVar nam_condense_rev(
    const RevVar& PP, const RevVar& QW, const RevVar& TK, const RevVar& WV, float RHgrd,
    const float* __restrict__ tbpvs0, const RevVar& c1xpvs0, const RevVar& c2xpvs0,
    int track_tables)
{
    const double RHLIMIT  = FER_RHLIMIT;
    const double RHLIMIT1 = -RHLIMIT;
    const double EPSQ_d   = (double)FER_EPSQ;
    const float  EPS      = FER_EP2;
    const float  XLV1     = FER_XLV1;
    const float  XLV3     = FER_XLV3;

    RevVar Tdum  = TK;
    RevVar WVdum = WV;
    RevVar WCdum = QW;

    // FP32 shadow state matching phys_fer_condense.cu bit-for-bit for loop exit count
    const float PP_f = (float)PP.v;
    const float c1_f = (float)c1xpvs0.v;
    const float c2_f = (float)c2xpvs0.v;
    auto fpvs0_f = [&](float Tf) -> float {
        if (Tf >= FPVS_XMIN && Tf <= FPVS_XMAX) {
            float xj1 = ::fminf(::fmaxf(c1_f + c2_f * Tf, 1.0f), (float)FPVS_NX);
            int jx1 = (int)::fminf(xj1, (float)(FPVS_NX - 1));
            return tbpvs0[jx1 - 1] + (xj1 - (float)jx1) * (tbpvs0[jx1] - tbpvs0[jx1 - 1]);
        } else {
            return 0.61078f * ::expf(17.2694f * (Tf - 273.16f) / (Tf - 35.86f));
        }
    };
    float  Tdum_f  = (float)TK.v;
    float  WVdum_f = (float)WV.v;
    double WCdum_d = (double)(float)QW.v;
    float  ESW_f   = ::fminf(1000.0f * fpvs0_f(Tdum_f), 0.99f * PP_f);
    float  WS_f    = RHgrd * EPS * ESW_f / (PP_f - ESW_f);
    float  DWV_f   = WVdum_f - WS_f;

    RevVar ESW = fminf(1000.0f * nam_fpvs0_rev(Tdum, tbpvs0, c1xpvs0, c2xpvs0, track_tables), 0.99f * PP);
    RevVar WS  = (RHgrd * EPS) * ESW / (PP - ESW);
    RevVar DWV = WVdum - WS;
    RevVar CONDENSE(0.0);
    const RevVar DWVinp = DWV;

    bool done = false;
    for (int niter = 1; niter <= FER_MAX_ITERATIONS; ++niter) {
        RevVar COND = DWV / (1.0f + XLV3 * WS / (Tdum * Tdum));
        COND = fmax(COND, -WCdum);
        Tdum     = Tdum + XLV1 * COND;
        WVdum    = WVdum - COND;
        WCdum    = WCdum + COND;
        CONDENSE = CONDENSE + COND;
        ESW  = fminf(1000.0f * nam_fpvs0_rev(Tdum, tbpvs0, c1xpvs0, c2xpvs0, track_tables), 0.99f * PP);
        WS   = (RHgrd * EPS) * ESW / (PP - ESW);
        DWV  = WVdum - WS;

        // Exact FP32/FP64 hybrid exit check matching phys_fer_condense.cu
        double COND_d = (double)(DWV_f / (1.0f + XLV3 * WS_f / (Tdum_f * Tdum_f)));
        COND_d  = ::fmax(COND_d, -WCdum_d);
        Tdum_f  = (float)((double)Tdum_f + (double)XLV1 * COND_d);
        WVdum_f = (float)((double)WVdum_f - COND_d);
        WCdum_d = WCdum_d + COND_d;
        ESW_f   = ::fminf(1000.0f * fpvs0_f(Tdum_f), 0.99f * PP_f);
        WS_f    = RHgrd * EPS * ESW_f / (PP_f - ESW_f);
        DWV_f   = WVdum_f - WS_f;
        double SSAT_d = (double)(DWV_f / WS_f);
        if (SSAT_d >= RHLIMIT1 && SSAT_d <= RHLIMIT) { done = true; break; }
        if (SSAT_d < RHLIMIT1 && WCdum_d <= EPSQ_d)  { done = true; break; }
    }

    if (!done) {
        CONDENSE = DWVinp;
    }
    return CONDENSE;
}

// ---------------------------------------------------------------------------
// DEPOSIT on RevVar (phys_fer_deposit.cu)
// ---------------------------------------------------------------------------
__device__ __forceinline__ RevVar nam_deposit_rev(
    const RevVar& PP, RevVar& Tdum, RevVar& WVdum, float RHgrd,
    const float* __restrict__ tbpvs, const RevVar& c1xpvs, const RevVar& c2xpvs,
    int track_tables)
{
    const double RHLIMIT  = FER_DEPOSIT_RHLIMIT;
    const double RHLIMIT1 = -RHLIMIT;

    RevVar esi  = fminf(1000.0f * nam_fpvs_rev(Tdum, tbpvs, c1xpvs, c2xpvs, track_tables), 0.99f * PP);
    RevVar ws   = (RHgrd * FER_EP2) * esi / (PP - esi);
    RevVar dwv  = WVdum - ws;
    RevVar ssat = dwv / ws;
    RevVar deposit(0.0);

    const RevVar dwv_inp = dwv;

    int niter;
    for (niter = 1; niter <= FER_MAX_ITERATIONS; ++niter) {
        RevVar dep = dwv / (1.0f + FER_XLS3 * ws / (Tdum * Tdum));
        Tdum    = Tdum + FER_XLS1 * dep;
        WVdum   = WVdum - dep;
        deposit = deposit + dep;

        esi  = fminf(1000.0f * nam_fpvs_rev(Tdum, tbpvs, c1xpvs, c2xpvs, track_tables), 0.99f * PP);
        ws   = (RHgrd * FER_EP2) * esi / (PP - esi);
        dwv  = WVdum - ws;
        ssat = dwv / ws;

        if (ssat.v >= RHLIMIT1 && ssat.v <= RHLIMIT) break;
    }

    if (niter > FER_MAX_ITERATIONS) {
        deposit = dwv_inp;
    }
    return deposit;
}

// ---------------------------------------------------------------------------
// EGCP01COLUMN_hr on RevVar (phys_fer_column.cuh, the forward algorithm)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fer_egcp01column_hr_rev(
    RevVar* ARAIN_io, RevVar* ASNOW_io, float DTPH, float RHgrd,
    int LSFC, FerColRev* col, const FerTblRev& tb)
{
    const int tt = tb.track_tables;
#define TBL_SC(k)    fer_tbl_var(tb.sc,     (k),           FER_OFF_SC,     tt)
#define MASSI(m)     fer_tbl_var(tb.massi,  (m) - 50,      FER_OFF_MASSI,  tt)
#define VSNOWI(m)    fer_tbl_var(tb.vsnowi, (m) - 50,      FER_OFF_VSNOWI, tt)
#define ACCRI(m)     fer_tbl_var(tb.accri,  (m) - 50,      FER_OFF_ACCRI,  tt)
#define VENTI1(m)    fer_tbl_var(tb.venti1, (m) - 50,      FER_OFF_VENTI1, tt)
#define VENTI2(m)    fer_tbl_var(tb.venti2, (m) - 50,      FER_OFF_VENTI2, tt)
#define MASSR(m)     fer_tbl_smooth(tb.massr,  RevVar((double)(m)), MDRmin, MDRmax, FER_OFF_MASSR,  tt, tb.reg_fer_bin_width)
#define VRAIN(m)     fer_tbl_smooth(tb.vrain,  RevVar((double)(m)), MDRmin, MDRmax, FER_OFF_VRAIN,  tt, tb.reg_fer_bin_width)
#define ACCRR(m)     fer_tbl_smooth(tb.accrr,  RevVar((double)(m)), MDRmin, MDRmax, FER_OFF_ACCRR,  tt, tb.reg_fer_bin_width)
#define VENTR1(m)    fer_tbl_smooth(tb.ventr1, RevVar((double)(m)), MDRmin, MDRmax, FER_OFF_VENTR1, tt, tb.reg_fer_bin_width)
#define VENTR2(m)    fer_tbl_smooth(tb.ventr2, RevVar((double)(m)), MDRmin, MDRmax, FER_OFF_VENTR2, tt, tb.reg_fer_bin_width)
#define MASSR_C(mc)  fer_tbl_smooth(tb.massr,  (mc), MDRmin, MDRmax, FER_OFF_MASSR,  tt, tb.reg_fer_bin_width)
#define VRAIN_C(mc)  fer_tbl_smooth(tb.vrain,  (mc), MDRmin, MDRmax, FER_OFF_VRAIN,  tt, tb.reg_fer_bin_width)
#define ACCRR_C(mc)  fer_tbl_smooth(tb.accrr,  (mc), MDRmin, MDRmax, FER_OFF_ACCRR,  tt, tb.reg_fer_bin_width)
#define VENTR1_C(mc) fer_tbl_smooth(tb.ventr1, (mc), MDRmin, MDRmax, FER_OFF_VENTR1, tt, tb.reg_fer_bin_width)
#define VENTR2_C(mc) fer_tbl_smooth(tb.ventr2, (mc), MDRmin, MDRmax, FER_OFF_VENTR2, tt, tb.reg_fer_bin_width)
#define VEL_RF(ixs, ixrf) fer_tbl_var(tb.vel_rf, FER_TBL_VEL_RF_INDEX(ixs, ixrf), FER_OFF_VEL_RF, tt)
#define GROWTH(k)    fer_tbl_var(tb.growth, (k),           FER_OFF_GROWTH, tt)
#define FPVS(t)      nam_fpvs_rev((t),  tb.tbpvs,  C1XPVS,  C2XPVS,  tt)
#define FPVS0(t)     nam_fpvs0_rev((t), tb.tbpvs0, C1XPVS0, C2XPVS0, tt)

    // FERRIER_INIT_hr SAVE scalars (sc slots)
    const RevVar C1XPVS = TBL_SC(0), C2XPVS = TBL_SC(1), C1XPVS0 = TBL_SC(2), C2XPVS0 = TBL_SC(3);
    const RevVar PI = TBL_SC(4), ABFR = TBL_SC(5), CBFR = TBL_SC(6), CIACW = TBL_SC(7), CIACR = TBL_SC(8);
    const RevVar CRACW = TBL_SC(9), BRAUT = TBL_SC(10), RQR_DRmin = TBL_SC(11), RQR_DRmax = TBL_SC(12);
    const RevVar Crain = TBL_SC(21), CN0r0 = TBL_SC(23), ESW0 = TBL_SC(26), RFmax = TBL_SC(27);
    const RevVar RFmx1 = TBL_SC(28), ARAUT = TBL_SC(30), QAUT0 = TBL_SC(31), ARcw = TBL_SC(32);
    const RevVar RH_NgC = TBL_SC(33), RQhail = TBL_SC(34), BVhail = TBL_SC(35), AVhail = TBL_SC(36);
    const RevVar RH_NgT = TBL_SC(37);

    const float EPSQ = FER_EPSQ, CLIMIT = FER_CLIMIT, T0C = FER_T0C, EPS = FER_EP2, EPS1 = FER_EP1;
    const float RD = FER_RD, C1 = FER_C1, T_ICE = FER_T_ICE, T_ICE_init = FER_T_ICE_INIT;
    const float XLV1 = FER_XLV1, XLF1 = FER_XLF1, XLS1 = FER_XLS1, XLS2 = FER_XLS2, XLS3 = FER_XLS3;
    const float XLV2 = FER_XLV2, XLF = FER_XLF, N0r0 = FER_N0R0, RHOL = FER_RHOL, Cdry = FER_CDRY;
    const float NSI_max = FER_NSI_MAX, NLImin = FER_NLIMIN;
    const int MDImin = FER_MDI_MIN, MDImax = FER_MDI_MAX, MDRmin = FER_MDR_MIN, MDRmax = FER_MDR_MAX;
    const int Nrime = FER_NRIME, MY_T1 = FER_MY_T1, MY_T2 = FER_MY_T2;
    const int INDEXRstrmax = FER_INDEXRSTRMAX;

    RevVar EMAIRI, N0r, NLICE, NSmICE, NInuclei, Nrain, Nsnow;
    bool CLEAR, ICE_logical, RAIN_logical, STRAT, DRZL;
    int INDEX_MY, INDEXR, INDEXR1, INDEXR2, INDEXS, IPASS, IXRF, IXS, LBEF, L, INDEXRmin, INDEXS0C, IDR;
    RevVar INDEXR_c((double)MDRmin);
    RevVar ABI, ABW, AIEVP, ARAINnew, ASNOWnew, BLDTRH, CREVP, DELI, DELR, DELT, DELV, DELW, DIDEP,
           DIEVP, DIFFUS, DLI, DTRHO, DUM, DUM1, DUM2, DUM3, DWV0, DWVi, DWVr, DYNVIS, ESI, ESW, FIR,
           FLIMASS, FWR, FWS, GAMMAR, GAMMAS, PCOND, PIACR, PIACW, PIACWI, PIACWR, PICND, PIDEP,
           PIDEP_max, PIEVP, PILOSS, PIMLT, PINIT, PP, PRACW, PRAUT, PREVP, PRLOSS, QI, QInew, QLICE, QR,
           QRnew, QSI, QSIgrd, QSW, QSW0, QSWgrd, QTICE, QTRAIN, Q, QW, QWnew, Rcw, RFACTOR, RFmx,
           RFrime, RHO, RIMEF, RimeF1, RQR, RRHO, SFACTOR, TC, TCC, TFACTOR, THERM_COND, THICK, TK,
           TK2, TNEW, TOT_ICE, TOT_ICEnew, TOT_RAIN, TOT_RAINnew, VEL_INC, VENTR, VENTIL, VENTIS,
           VRAIN1, VRAIN2, VrimeF, VSNOW, VSNOW1, WC, WCnew, WSgrd, WS, WV, WVnew, XLI, XLIMASS, XRF,
           NSImax, QSmICE, QLgICE, RQLICE, VCI, TIMLT, RQSnew, RQRnew, Zrain, Zsnow, Ztot, RHOX0C,
           RFnew, PSDEP, DELS, ARAIN, ASNOW;
    (void)DLI; (void)XLIMASS; (void)XLI;

    ARAIN = RevVar(0.0);
    VRAIN1 = RevVar(0.0);
    VSNOW1 = RevVar(0.0);
    ASNOW = RevVar(0.0);
    INDEXS0C = MDImin;
    RHOX0C = RevVar(22.5f);
    TIMLT = RevVar(0.0);
    STRAT = false;
    DRZL = false;
    INDEXRmin = MDRmin;
    QLICE = RevVar(0.0); QTICE = RevVar(0.0); NLICE = RevVar(0.0); NSmICE = RevVar(0.0);
    VEL_INC = RevVar(1.0); PILOSS = RevVar(0.0); NInuclei = RevVar(0.0);
    FLIMASS = RevVar(1.0); VCI = RevVar(0.0); VSNOW = RevVar(0.0); TOT_ICE = RevVar(0.0);
    QSmICE = RevVar(0.0); Rcw = RevVar(0.0); DWVi = RevVar(0.0);
    RQLICE = RevVar(0.0); INDEXS = MDImin; RimeF1 = RevVar(1.0);

    for (L = 1; L <= LSFC; ++L) {
        const int l0 = L - 1;
        col->pcond1d[l0] = RevVar(0.0);  col->pidep1d[l0] = RevVar(0.0);  col->piacw1d[l0] = RevVar(0.0);
        col->piacwi1d[l0] = RevVar(0.0); col->piacwr1d[l0] = RevVar(0.0); col->piacr1d[l0] = RevVar(0.0);
        col->picnd1d[l0] = RevVar(0.0);  col->pievp1d[l0] = RevVar(0.0);  col->pimlt1d[l0] = RevVar(0.0);
        col->praut1d[l0] = RevVar(0.0);  col->pracw1d[l0] = RevVar(0.0);  col->prevp1d[l0] = RevVar(0.0);
        col->pisub1d[l0] = RevVar(0.0);  col->pevap1d[l0] = RevVar(0.0);  col->vsnow1d[l0] = RevVar(0.0);
        col->vrain11d[l0] = RevVar(0.0); col->vrain21d[l0] = RevVar(0.0); col->vci1d[l0] = RevVar(0.0);
        col->NSmICE1d[l0] = RevVar(0.0); col->DBZ_col[l0] = RevVar(FC_DBZMIN); col->NR_col[l0] = RevVar(0.0);
        col->NS_col[l0] = RevVar(0.0);   col->INDEXR1d[l0] = RevVar(0.0); col->INDEXS1d[l0] = RevVar(0.0);
        col->RFlag1d[l0] = RevVar(0.0);

        if (ARAIN > CLIMIT) { CLEAR = false; VRAIN1 = RevVar(0.0); }
        else { CLEAR = true; ARAIN = RevVar(0.0); }
        if (ASNOW > CLIMIT) { CLEAR = false; VSNOW1 = RevVar(0.0); }
        else { ASNOW = RevVar(0.0); }

        TK = col->T_col[l0];
        TC = TK - T0C;
        PP = col->P_col[l0];
        Q = col->Q_col[l0];
        WV = Q / (1.f - Q);
        WC = col->WC_col[l0];

        ESW = fminf(1000.f * FPVS0(TK), 0.99f * PP);
        QSW = EPS * ESW / (PP - ESW);
        WS = QSW;
        QSI = QSW;
        if (TC < 0.f) {
            ESI = fminf(1000.f * FPVS(TK), 0.99f * PP);
            QSI = EPS * ESI / (PP - ESI);
            WS = QSI;
        }
        QSWgrd = RHgrd * QSW;
        QSIgrd = RHgrd * QSI;
        WSgrd = RHgrd * WS;
        if (WV > WSgrd || WC > EPSQ) CLEAR = false;
        if (CLEAR) {
            STRAT = false;
            DRZL = false;
            INDEXRmin = MDRmin;
            TIMLT = RevVar(0.0);
            continue;
        }

        RHO = PP / (RD * TK * (1.f + EPS1 * Q));
        RRHO = 1.f / RHO;
        DTRHO = DTPH * RHO;
        BLDTRH = FC_BLEND * DTRHO;
        THICK = col->THICK_col[l0];
        ARAINnew = RevVar(0.0);
        ASNOWnew = RevVar(0.0);
        QI = col->QI_col[l0];
        QInew = RevVar(0.0);
        QR = col->QR_col[l0];
        QRnew = RevVar(0.0);
        QW = col->QW_col[l0];
        QWnew = RevVar(0.0);
        PCOND = RevVar(0.0); PIDEP = RevVar(0.0); PINIT = RevVar(0.0); PIACW = RevVar(0.0);
        PIACWI = RevVar(0.0); PIACWR = RevVar(0.0); PIACR = RevVar(0.0);
        PICND = RevVar(0.0); PIEVP = RevVar(0.0); PIMLT = RevVar(0.0); PRAUT = RevVar(0.0);
        PRACW = RevVar(0.0); PREVP = RevVar(0.0);
        NSmICE = RevVar(0.0); Nrain = RevVar(0.0); Nsnow = RevVar(0.0);
        RQRnew = RevVar(0.0); RQSnew = RevVar(0.0);
        Zrain = RevVar(0.0); Zsnow = RevVar(0.0); Ztot = RevVar(0.0);
        INDEXR = MDRmin; INDEXR_c = RevVar((double)MDRmin);
        INDEXR1 = INDEXR;
        INDEXR2 = INDEXR;
        N0r = RevVar(0.0);
        DUM1 = fminf(0.f, TC);
        DUM = FC_XMIMAX * expf(FC_XMIEXP * DUM1);
        INDEXS = min(MDImax, max(MDImin, (int)DUM.v));
        VCI = RevVar(0.0);
        VSNOW = RevVar(0.0);
        VRAIN2 = RevVar(0.0);
        RimeF1 = RevVar(1.0);

        TK2 = 1.f / (TK * TK);
        TFACTOR = sqrtf(TK * TK * TK) / (TK + 120.f);
        DYNVIS = 1.496E-6f * TFACTOR;
        THERM_COND = 2.116E-3f * TFACTOR;
        DIFFUS = 8.794E-5f * powf(TK, 1.81f) / PP;
        GAMMAS = fminf(1.5f, powf(1.E5f / PP, C1));
        GAMMAR = powf(FC_RHO0 / RHO, .4f);

        if (TC < 0.f || QI > EPSQ || ASNOW > CLIMIT) {
            ICE_logical = true;
        } else {
            ICE_logical = false;
            QLICE = RevVar(0.0);
            QTICE = RevVar(0.0);
        }
        if (T_ICE <= -100.f) { ICE_logical = false; QLICE = RevVar(0.0); QTICE = RevVar(0.0); }
        RAIN_logical = false;
        if (ARAIN > CLIMIT || QR > EPSQ) RAIN_logical = true;

        if (ICE_logical) {
            NInuclei = RevVar(0.0);
            NSmICE = RevVar(0.0);
            QSmICE = RevVar(0.0);
            Rcw = RevVar(0.0);
            if (TC < 0.f) {
                RevVar m_min = MASSI(MDImin);
                NSImax = fmaxf(NSI_max, 0.1f * RHO * QI / m_min);
                NInuclei = fminf(0.01f * expf(-0.6f * TC), NSImax);
                NInuclei = fminf(5.f * expf(-0.304f * TC), NInuclei);
                if (QI > EPSQ) {
                    DUM = RRHO * m_min;
                    NSmICE = fminf(NInuclei, QI / DUM);
                    QSmICE = NSmICE * DUM;
                }
            }
            if (QI <= EPSQ && ASNOW <= CLIMIT) {
                TOT_ICE = RevVar(0.0);
                PILOSS = RevVar(0.0);
                RimeF1 = RevVar(1.0);
                VrimeF = RevVar(1.0);
                VEL_INC = GAMMAS;
                VSNOW = RevVar(0.0);
                VSNOW1 = RevVar(0.0);
                VCI = RevVar(0.0);
                EMAIRI = THICK;
                XLIMASS = RimeF1 * MASSI(INDEXS);
                FLIMASS = RevVar(1.0);
                QLICE = RevVar(0.0);
                RQLICE = RevVar(0.0);
                QTICE = RevVar(0.0);
                NLICE = RevVar(0.0);
            } else {
                TOT_ICE = THICK * QI + FC_BLEND * ASNOW;
                PILOSS = -TOT_ICE / THICK;
                QLgICE = fmaxf(0.f, QI - QSmICE);
                VCI = GAMMAS * VSNOWI(MDImin);
                LBEF = max(1, L - 1);
                RimeF1 = (col->RimeF_col[l0] * THICK * QLgICE
                          + col->RimeF_col[LBEF - 1] * FC_BLEND * ASNOW) / TOT_ICE;
                if (RimeF1 > 2.f) {
                    DUM3 = RH_NgC * powf(RHO * QLgICE, C1);
                    DUM2 = RH_NgT * powf(RHO * QLgICE, C1);
                    if (RimeF1 >= 10.f) {
                        DUM = DUM3;
                    } else if (RimeF1 >= 5.f) {
                        DUM = 0.2f * (RimeF1 - 5.f);
                        DUM = DUM3 * DUM + DUM2 * (1.f - DUM);
                    } else {
                        DUM1 = RevVar((float)INDEXS);
                        DUM = 0.33333f * (RimeF1 - 2.f);
                        DUM = DUM2 * DUM + DUM1 * (1.f - DUM);
                    }
                    INDEXS = min(MDImax, max(MDImin, (int)DUM.v));
                }
                EMAIRI = THICK + BLDTRH * VSNOW1;
                QLICE = (THICK * QLgICE + FC_BLEND * ASNOW) / EMAIRI;
                RQLICE = RHO * QLICE;
                QTICE = QLICE + QSmICE;
                FLIMASS = QLICE / QTICE;
                for (IPASS = 1; IPASS <= 2; ++IPASS) {
                    double dum_s = (double)(1.E-6f * (float)INDEXS);
                    RevVar mi_s = MASSI(INDEXS);
                    RFmx = RFmx1 * (dum_s * dum_s * dum_s) / mi_s;
                    RimeF1 = fminf(RimeF1, RFmx);
                    if (RimeF1 <= 1.f) {
                        RimeF1 = RevVar(1.0);
                        VrimeF = RevVar(1.0);
                    } else {
                        RimeF1 = fminf(RimeF1, RFmax);
                        IXS = max(2, min(INDEXS / 100, 9));
                        XRF = 10.492f * logf(RimeF1);
                        IXRF = max(0, min((int)XRF.v, Nrime));
                        if (IXRF >= Nrime) {
                            VrimeF = VEL_RF(IXS, Nrime);
                        } else {
                            RevVar v0 = VEL_RF(IXS, IXRF);
                            RevVar v1 = VEL_RF(IXS, IXRF + 1);
                            VrimeF = v0 + (XRF - (double)IXRF) * (v1 - v0);
                        }
                        VrimeF = fmaxf(1.f, VrimeF);
                    }
                    VEL_INC = GAMMAS * VrimeF;
                    RevVar vsi_s = VSNOWI(INDEXS);
                    VSNOW = VEL_INC * vsi_s;
                    if (RimeF1 >= 5.f && INDEXS == MDImax && RQLICE > RQhail) {
                        DUM = GAMMAS * AVhail * powf(RQLICE, BVhail);
                        if (DUM > VSNOW) {
                            VSNOW = DUM;
                            VEL_INC = VSNOW / vsi_s;
                        }
                    }
                    XLIMASS = RimeF1 * mi_s;
                    NLICE = RQLICE / XLIMASS;
                    if (IPASS >= 2 || (NLICE >= NLImin && NLICE <= NSI_max)) break;
                    NLICE = fmaxf(NLImin, fminf(NSI_max, NLICE));
                    XLI = RQLICE / (NLICE * RimeF1);
                    if (XLI <= MASSI(MDImin)) {
                        INDEXS = MDImin;
                    } else if (XLI <= MASSI(450)) {
                        DLI = 9.5885E5f * powf(XLI, .42066f);
                        INDEXS = min(MDImax, max(MDImin, (int)DLI.v));
                    } else if (XLI < MASSI(MDImax)) {
                        DLI = 3.9751E6f * powf(XLI, .49870f);
                        INDEXS = min(MDImax, max(MDImin, (int)DLI.v));
                    } else {
                        INDEXS = MDImax;
                    }
                }
            }
        }

        if (TC <= 0.f) {
            STRAT = false;
            INDEXRmin = MDRmin;
            TIMLT = RevVar(0.0);
            INDEXS0C = INDEXS;
            RHOX0C = 22.5f * fmaxf(1.f, fminf(RimeF1, 40.f));
        } else {
            if (!RAIN_logical) {
                STRAT = false;
                INDEXRmin = MDRmin;
                if (!ICE_logical) TIMLT = RevVar(0.0);
            } else {
                if (TIMLT > EPSQ && RHOX0C <= 225.f) {
                    STRAT = true;
                } else {
                    STRAT = false;
                    INDEXRmin = MDRmin;
                }
                if (STRAT && INDEXRmin <= MDRmin) {
                    INDEXRmin = (int)((float)INDEXS0C * powf((float)(0.001f * RHOX0C.v), C1));
                    INDEXRmin = max(MDRmin, min(INDEXRmin, INDEXRstrmax));
                }
            }
        }
        if (STRAT || TIMLT > EPSQ) DRZL = false;
        else DRZL = true;

        // ---- individual processes
        if (QW > EPSQ && TC >= T_ICE) {
            DUM2 = RHO * QW;
            if (DUM2 > QAUT0) {
                DUM2 = DUM2 * DUM2;
                DUM = BRAUT * DUM2 * QW;
                DUM1 = ARAUT * DUM2;
                PRAUT = fminf(QW, DUM * (1.f - expf(-DUM1 * DUM1)));
            }
            if (QLICE > EPSQ) {
                FWS = fminf(1.f, CIACW * VEL_INC * NLICE * ACCRI(INDEXS));
                PIACW = FWS * QW;
                if (TC < 0.f) {
                    PIACWI = PIACW;
                    Rcw = ARcw * powf(DUM2, C1);
                }
            }
        }
        if (TC < T_ICE && (WV > QSWgrd || QW > EPSQ)) {
            PIACW = QW;
            PIACWI = PIACW;
            Rcw = RevVar(0.0);
            DUM1 = TK + XLF1 * PIACW;
            DUM2 = WV;
            DUM = fminf(1000.f * FPVS(DUM1), 0.99f * PP);
            DUM = (RHgrd * EPS) * DUM / (PP - DUM);
            if (DUM2 > DUM)
                PIDEP = nam_deposit_rev(PP, DUM1, DUM2, RHgrd, tb.tbpvs, C1XPVS, C2XPVS, tt);
            DWVi = RevVar(0.0);
        } else if (TC < 0.f) {
            const RevVar DENOMI = 1.f + XLS3 * QSI * TK2;
            DWVi = WV - QSIgrd;
            PIDEP_max = fmaxf(PILOSS, DWVi / DENOMI);
            DIDEP = RevVar(0.0);
            if (QTICE > 0.f) {
                ABI = 1.f / (RHO * XLS2 * QSI * TK2 / THERM_COND + 1.f / DIFFUS);
                DUM = powf(RHO / (DIFFUS * DIFFUS * DYNVIS), FC_C2);
                SFACTOR = sqrtf(GAMMAS) * DUM;
                VENTIS = (VENTI1(MDImin) + SFACTOR * VENTI2(MDImin)) * NSmICE;
                SFACTOR = sqrtf(VEL_INC) * DUM;
                VENTIL = (VENTI1(INDEXS) + SFACTOR * VENTI2(INDEXS)) * NLICE;
                DIDEP = ABI * (VENTIL + VENTIS) * DTPH;
            }
            if (WV > QSWgrd && TC < T_ICE_init && NSmICE < NInuclei) {
                INDEX_MY = max(MY_T1, min((int)(.5f - (float)TC.v), MY_T2));
                DUM = fmaxf(0.f, NInuclei - NSmICE);
                PINIT = fmaxf(0.f, DUM * GROWTH(INDEX_MY - 1) * RRHO);
            }
            if (DWVi > 0.f) PIDEP = fminf(DWVi * DIDEP + PINIT, PIDEP_max);
            else if (DWVi < 0.f) PIDEP = fmaxf(DWVi * DIDEP, PIDEP_max);
        }
        if (TC >= T_ICE && (QW > EPSQ || WV > QSWgrd)) {
            DUM1 = QW - PIACWI;
            DUM2 = TK + XLS1 * PIDEP + XLF1 * PIACWI;
            DUM3 = WV - PIDEP;
            PCOND = nam_condense_rev(PP, DUM1, DUM2, DUM3, RHgrd, tb.tbpvs0, C1XPVS0, C2XPVS0, tt);
        }
        TCC = TC + XLV1 * PCOND + XLS1 * PIDEP + XLF1 * PIACWI;
        if (TCC > 0.f) {
            PIACWI = RevVar(0.0);
            Rcw = RevVar(0.0);
            PIDEP = RevVar(0.0);
            TCC = TC + XLV1 * PCOND;
        }
        QSW0 = RevVar(0.0);
        DWV0 = RevVar(0.0);

        // ---- melting and evaporation of ice
        if (TC > 0.f && TCC > 0.f && ICE_logical) {
            SFACTOR = sqrtf(VEL_INC) * powf(RHO / (DIFFUS * DIFFUS * DYNVIS), FC_C2);
            VENTIL = NLICE * (VENTI1(INDEXS) + SFACTOR * VENTI2(INDEXS));
            AIEVP = VENTIL * DIFFUS * DTPH;
            if (AIEVP < FC_XRATIO) DIEVP = AIEVP;
            else DIEVP = 1.f - expf(-AIEVP);
            DUM = QW + PCOND;
            if (WV < QSW && DUM <= EPSQ) {
                DUM = fminf(ESW0, 0.99f * PP);
                QSW0 = fmaxf(EPSQ, EPS * DUM / (PP - DUM));
                DWV0 = fminf(WV, QSW) - QSW0;
                DUM = DWV0 * DIEVP;
                PIEVP = fmaxf(fminf(0.f, DUM), PILOSS);
                PICND = fmaxf(0.f, DUM);
            }
            PIMLT = THERM_COND * TCC * VENTIL * RRHO * DTPH / XLF;
            DUM1 = fmaxf(0.f, (TCC + XLV1 * PIEVP) / XLF1);
            PIMLT = fminf(PIMLT, DUM1);
            DUM = PIEVP - PIMLT;
            if (DUM < PILOSS) {
                DUM1 = PILOSS / DUM;
                PIMLT = PIMLT * DUM1;
                PIEVP = PIEVP * DUM1;
            }
        }

        // ---- rain
        TOT_RAIN = RevVar(0.0);
        QTRAIN = RevVar(0.0);
        PRLOSS = RevVar(0.0);
        RQR = RevVar(0.0);
        if (RAIN_logical) {
            TOT_RAIN = THICK * QR + FC_BLEND * ARAIN;
            PRLOSS = -TOT_RAIN / THICK;
            QTRAIN = TOT_RAIN / (THICK + BLDTRH * VRAIN1);
            RQR = RHO * QTRAIN;
            if (STRAT && RQR > 1.E-3f) STRAT = false;
            if (DRZL && PIMLT > EPSQ) DRZL = false;
            if (RQR <= RQR_DRmin) {
                INDEXR = MDRmin; INDEXR_c = RevVar((double)MDRmin);
                N0r = RQR / MASSR_C(INDEXR_c);
            } else if (DRZL) {
                DUM = fmaxf(1.0f, 0.5E-3f / RQR);
                N0r = fminf(1.E9f, N0r0 * DUM * sqrtf(DUM));
                DUM1 = RQR / (PI * RHOL * N0r);
                DUM = 1.E6f * sqrtf(sqrtf(DUM1));
                INDEXR_c = fmaxf(FC_XMRMIN, fminf(DUM, FC_XMRMAX)); INDEXR = (int)INDEXR_c.v;
                N0r = RQR / MASSR_C(INDEXR_c);
            } else if (RQR >= RQR_DRmax) {
                INDEXR = MDRmax; INDEXR_c = RevVar((double)MDRmax);
                N0r = RQR / MASSR_C(INDEXR_c);
            } else {
                N0r = RevVar(N0r0);
                DUM = CN0r0 * sqrtf(sqrtf(RQR));
                INDEXR_c = fmaxf(FC_XMRMIN, fminf(DUM, FC_XMRMAX)); INDEXR = (int)INDEXR_c.v;
                if (STRAT && INDEXR < INDEXRmin) {
                    INDEXR = INDEXRmin; INDEXR_c = RevVar((double)INDEXRmin);
                    N0r = RQR / MASSR_C(INDEXR_c);
                }
            }
            VRAIN2 = GAMMAR * VRAIN_C(INDEXR_c);
            if (TC < T_ICE) {
                PIACR = -PRLOSS;
            } else {
                DWVr = WV - PCOND - QSW;
                DUM = QW + PCOND;
                if (DWVr < 0.f && DUM <= EPSQ) {
                    RFACTOR = sqrtf(GAMMAR) * powf(RHO / (DIFFUS * DIFFUS * DYNVIS), FC_C2);
                    ABW = 1.f / (RHO * XLV2 * QSW * TK2 / THERM_COND + 1.f / DIFFUS);
                    VENTR = N0r * (VENTR1_C(INDEXR_c) + RFACTOR * VENTR2_C(INDEXR_c));
                    CREVP = ABW * VENTR * DTPH;
                    PREVP = fmaxf(DWVr * CREVP, PRLOSS);
                } else if (QW > EPSQ) {
                    FWR = CRACW * GAMMAR * N0r * ACCRR_C(INDEXR_c);
                    PRACW = fminf(1.f, FWR) * QW;
                }
                if (ICE_logical && TC < 0.f && TCC < 0.f) {
                    double dum_r = (double)(.001f * (float)INDEXR);
                    double dum_r7 = dum_r * dum_r * dum_r * dum_r * dum_r * dum_r * dum_r;
                    DUM = (expf(ABFR * TC) - 1.f) * dum_r7;
                    PIACR = fminf(CBFR * N0r * RRHO * DUM, QTRAIN);
                    FIR = RevVar(0.0);
                    if (QLICE > EPSQ) {
                        DUM = GAMMAR * VRAIN_C(INDEXR_c);
                        DUM1 = DUM - VSNOW;
                        DUM2 = sqrtf(DUM1 * DUM1 + .04f * DUM * VSNOW);
                        double d1_c = (double)(5.E-12f * INDEXR * INDEXR + 2.E-12f * INDEXR * INDEXS
                                               + .5E-12f * INDEXS * INDEXS);
                        FIR = fminf(1.f, CIACR * NLICE * d1_c * DUM2);
                        PIACR = fminf(PIACR + FIR * QTRAIN, QTRAIN);
                    }
                    DUM = PREVP - PIACR;
                    if (DUM < PRLOSS) {
                        DUM1 = PRLOSS / DUM;
                        PREVP = DUM1 * PREVP;
                        PIACR = DUM1 * PIACR;
                    }
                }
            }
        }
        INDEXR1 = INDEXR;

        // ---- cloud water budget
        DUM1 = PIACW + PRAUT + PRACW - fminf(0.f, PCOND);
        if (DUM1 > QW) {
            DUM = QW / DUM1;
            PIACW = DUM * PIACW;
            PIACWI = DUM * PIACWI;
            PRAUT = DUM * PRAUT;
            PRACW = DUM * PRACW;
            if (PCOND < 0.f) PCOND = DUM * PCOND;
        }
        PIACWR = PIACW - PIACWI;
        DELW = PCOND - PIACW - PRAUT - PRACW;
        QWnew = QW + DELW;
        if (QWnew <= EPSQ) QWnew = RevVar(0.0);
        if (QW > 0.f && QWnew != 0.f) {
            DUM = QWnew / QW;
            if (DUM < FC_TOLER) QWnew = RevVar(0.0);
        }
        DELT = XLV1 * (PCOND + PIEVP + PICND + PREVP) + XLS1 * PIDEP + XLF1 * (PIACWI + PIACR - PIMLT);
        TNEW = TK + DELT;
        DELV = -PCOND - PIDEP - PIEVP - PICND - PREVP;
        WVnew = WV + DELV;

        // ---- ice budget
        DELI = RevVar(0.0);
        RIMEF = RevVar(1.0);
        if (ICE_logical) {
            DELI = PIDEP + PIEVP + PIACWI + PIACR - PIMLT;
            TOT_ICEnew = TOT_ICE + THICK * DELI;
            if (TOT_ICE > 0.f && TOT_ICEnew != 0.f) {
                DUM = TOT_ICEnew / TOT_ICE;
                if (DUM < FC_TOLER) TOT_ICEnew = RevVar(0.0);
            }
            if (TOT_ICEnew <= CLIMIT) {
                TOT_ICEnew = RevVar(0.0);
                RIMEF = RevVar(1.0);
                QInew = RevVar(0.0);
                ASNOWnew = RevVar(0.0);
            } else {
                if (PINIT <= EPSQ) PSDEP = fmaxf(0.f, PIDEP);
                else PSDEP = RevVar(0.0);
                DELS = PIACWI + PIACR + PSDEP;
                if (DELS <= EPSQ || TNEW >= T0C) {
                    RIMEF = RimeF1;
                } else {
                    double dum_s = (double)(1.E-6f * (float)INDEXS);
                    DUM1 = (dum_s * dum_s * dum_s) / MASSI(INDEXS);
                    RFmx = RFmx1 * DUM1;
                    if (PIACWI > 0.f && Rcw > 0.f) {
                        DUM = -Rcw * VSNOW / fminf(-0.5f, TC);
                        DUM = fminf(12.14f, fmaxf(0.275f, DUM));
                        DUM = 300.f * powf(DUM, 0.44f);
                        DUM = fminf(900.f, fmaxf(170.f, DUM));
                        RFrime = PI * DUM * DUM1;
                    } else {
                        RFrime = RevVar(1.0);
                    }
                    RFnew = (PSDEP + RFrime * PIACWI + RFmx * PIACR) / DELS;
                    DUM2 = TOT_ICE + THICK * DELS;
                    DUM3 = RimeF1 * TOT_ICE + RFnew * THICK * DELS;
                    if (DUM2 <= CLIMIT) RIMEF = RimeF1;
                    else RIMEF = fminf(RFmx, fmaxf(1.f, DUM3 / DUM2));
                }
                DUM1 = BLDTRH * (FLIMASS * VSNOW + (1.f - FLIMASS) * VCI);
                QInew = TOT_ICEnew / (THICK + DUM1);
                if (QInew <= EPSQ) QInew = RevVar(0.0);
                if (QI > 0.f && QInew != 0.f) {
                    DUM = QInew / QI;
                    if (DUM < FC_TOLER) QInew = RevVar(0.0);
                }
                ASNOWnew = QInew * DUM1;
                if (ASNOW > 0.f && ASNOWnew != 0.f) {
                    DUM = ASNOWnew / ASNOW;
                    if (DUM < FC_TOLER) ASNOWnew = RevVar(0.0);
                }
                RQSnew = FLIMASS * RHO * QInew;
                if (RQSnew > 0.f) {
                    Nsnow = RQSnew / (RIMEF * MASSI(INDEXS));
                    if (RQSnew > 0.0025f && RIMEF > 5.f) {
                        if (RQSnew <= 0.005f) {
                            DUM = fminf(1.f, 400.f * RQSnew - 1.f);
                            Nsnow = 1.E3f * DUM + Nsnow * (1.f - DUM);
                        } else {
                            DUM = 180.f * (RQSnew - 0.005f);
                            Nsnow = 1.E3f * (1.f - fminf(DUM, 0.8f));
                        }
                    }
                    Zsnow = Cdry * RQSnew * RQSnew / Nsnow;
                }
            }
        }

        // ---- rain budget
        TIMLT = TIMLT + PIMLT * THICK;
        DELR = PRAUT + PRACW + PIACWR - PIACR + PIMLT + PREVP + PICND;
        TOT_RAINnew = TOT_RAIN + THICK * DELR;
        if (TOT_RAIN > 0.f && TOT_RAINnew != 0.f) {
            DUM = TOT_RAINnew / TOT_RAIN;
            if (DUM < FC_TOLER) TOT_RAINnew = RevVar(0.0);
        }
        if (TOT_RAINnew <= CLIMIT) {
            TOT_RAINnew = RevVar(0.0);
            VRAIN2 = RevVar(0.0);
            QRnew = RevVar(0.0);
            ARAINnew = RevVar(0.0);
        } else {
            QRnew = TOT_RAINnew / (THICK + BLDTRH * VRAIN2);
            RQRnew = RHO * QRnew;
            if (STRAT && RQRnew > 1.E-3f) STRAT = false;
            if (DRZL && TIMLT > EPSQ) DRZL = false;
            INDEXR2 = INDEXR1;
            for (IPASS = 1; IPASS <= 3; ++IPASS) {
                if (RQRnew <= RQR_DRmin) {
                    INDEXR = MDRmin; INDEXR_c = RevVar((double)MDRmin);
                    N0r = RQRnew / MASSR_C(INDEXR_c);
                } else if (DRZL) {
                    DUM = fmaxf(1.0f, 0.5E-3f / RQRnew);
                    N0r = fminf(1.E9f, N0r0 * DUM * sqrtf(DUM));
                    DUM1 = RQRnew / (PI * RHOL * N0r);
                    DUM = 1.E6f * sqrtf(sqrtf(DUM1));
                    INDEXR_c = fmaxf(FC_XMRMIN, fminf(DUM, FC_XMRMAX)); INDEXR = (int)INDEXR_c.v;
                    N0r = RQRnew / MASSR_C(INDEXR_c);
                } else if (RQRnew >= RQR_DRmax) {
                    INDEXR = MDRmax; INDEXR_c = RevVar((double)MDRmax);
                    N0r = RQRnew / MASSR_C(INDEXR_c);
                } else {
                    N0r = RevVar(N0r0);
                    DUM = CN0r0 * sqrtf(sqrtf(RQRnew));
                    INDEXR_c = fmaxf(FC_XMRMIN, fminf(DUM, FC_XMRMAX)); INDEXR = (int)INDEXR_c.v;
                    if (STRAT && INDEXR < INDEXRmin) {
                        INDEXR = INDEXRmin; INDEXR_c = RevVar((double)INDEXRmin);
                        N0r = RQRnew / MASSR_C(INDEXR_c);
                    }
                }
                VRAIN2 = GAMMAR * VRAIN_C(INDEXR_c);
                QRnew = TOT_RAINnew / (THICK + BLDTRH * VRAIN2);
                RQRnew = RHO * QRnew;
                IDR = abs(INDEXR - INDEXR2);
                INDEXR2 = INDEXR;
                if (IDR <= 5) break;
            }
            if (QRnew <= EPSQ) QRnew = RevVar(0.0);
            if (QR.v > 0.0 && QRnew.v != 0.0) {
                DUM = QRnew / QR;
                if (DUM < FC_TOLER) QRnew = RevVar(0.0);
            }
            ARAINnew = BLDTRH * VRAIN2 * QRnew;
            if (ARAIN.v > 0.0 && ARAINnew.v != 0.0) {
                DUM = ARAINnew / ARAIN;
                if (DUM < FC_TOLER) ARAINnew = RevVar(0.0);
            }
            RQRnew = RHO * QRnew;
            if (RQRnew > EPSQ) {
                Nrain = N0r * (double)(1.E-6f * (float)INDEXR2);
                Zrain = Crain * RQRnew * RQRnew / Nrain;
            }
        }

        // ---- array updates
        WCnew = QWnew + QRnew + QInew;
        col->T_col[l0] = TNEW;
        col->Q_col[l0] = fmaxf(EPSQ, WVnew / (1.f + WVnew));
        col->WC_col[l0] = fmaxf(EPSQ, WCnew);
        col->QI_col[l0] = fmaxf(EPSQ, QInew);
        col->QR_col[l0] = fmaxf(EPSQ, QRnew);
        col->QW_col[l0] = fmaxf(EPSQ, QWnew);
        col->RimeF_col[l0] = RIMEF;
        col->NR_col[l0] = Nrain;
        col->NS_col[l0] = Nsnow;
        Ztot = Zrain + Zsnow;
        if (Ztot > FC_ZMIN) col->DBZ_col[l0] = 10.f * (ad_log(Ztot) / 2.302585092994046);
        ASNOW = ASNOWnew;
        VSNOW1 = VSNOW;
        ARAIN = ARAINnew;
        VRAIN1 = VRAIN2;
        if (PCOND > 0.f) col->pcond1d[l0] = PCOND;
        else if (PCOND < 0.f) col->pevap1d[l0] = PCOND;
        if (PIDEP > 0.f) col->pidep1d[l0] = PIDEP;
        else if (PIDEP < 0.f) col->pisub1d[l0] = PIDEP;
        col->piacw1d[l0] = PIACW;
        col->piacwi1d[l0] = PIACWI;
        col->piacwr1d[l0] = PIACWR;
        col->piacr1d[l0] = PIACR;
        col->picnd1d[l0] = PICND;
        col->pievp1d[l0] = PIEVP;
        col->pimlt1d[l0] = PIMLT;
        col->praut1d[l0] = PRAUT;
        col->pracw1d[l0] = PRACW;
        col->prevp1d[l0] = PREVP;
        if (QInew > EPSQ) {
            col->vsnow1d[l0] = VSNOW;
            if (FLIMASS < 1.f) {
                col->vci1d[l0] = VCI;
                col->NSmICE1d[l0] = NSmICE;
            }
            col->INDEXS1d[l0] = RevVar((float)INDEXS);
        }
        if (QRnew > EPSQ) {
            col->vrain11d[l0] = VRAIN1;
            col->vrain21d[l0] = VRAIN2;
            col->INDEXR1d[l0] = RevVar((float)INDEXR2);
            IDR = 0;
            if (STRAT) IDR = 1;
            if (DRZL) IDR = IDR + 2;
            col->RFlag1d[l0] = RevVar((float)IDR);
        }
    }
    *ARAIN_io = ARAIN;
    *ASNOW_io = ASNOW;

#undef TBL_SC
#undef MASSI
#undef VSNOWI
#undef ACCRI
#undef VENTI1
#undef VENTI2
#undef MASSR
#undef VRAIN
#undef ACCRR
#undef VENTR1
#undef VENTR2
#undef VEL_RF
#undef GROWTH
#undef FPVS
#undef FPVS0
}

// ---------------------------------------------------------------------------
// Main fer_hires reverse-mode adjoint kernel (1 thread per (i0, j0) column)
// ---------------------------------------------------------------------------
extern "C" __global__ void fer_hires_adj(
    // Pre-launch forward inputs (const: NEVER modified!)
    const float* __restrict__ dz8w, const float* __restrict__ rho_phy,
    const float* __restrict__ p_phy, const float* __restrict__ pi_phy,
    const float* __restrict__ th_phy, const float* __restrict__ q, const float* __restrict__ qt,
    const float* __restrict__ f_ice_phy, const float* __restrict__ f_rain_phy,
    const float* __restrict__ f_rimef_phy,
    const float* __restrict__ rainnc,
    const int* __restrict__ lowlyr,
    const float* __restrict__ tbpvs, const float* __restrict__ tbpvs0,
    float dt, float rhgrd, int d_ss, int im, int jm, int lm,
    int its_b1, int ite_b1, int jts_b1, int jte_b1,
    const float* __restrict__ massi, const float* __restrict__ vsnowi,
    const float* __restrict__ accri, const float* __restrict__ venti1,
    const float* __restrict__ venti2, const float* __restrict__ massr,
    const float* __restrict__ vrain, const float* __restrict__ accrr,
    const float* __restrict__ ventr1, const float* __restrict__ ventr2,
    const float* __restrict__ vel_rf, const float* __restrict__ growth,
    const float* __restrict__ sc,
    // FP64 adjoint arrays (nullable)
    double* __restrict__ adj_dz8w, double* __restrict__ adj_rho_phy,
    double* __restrict__ adj_p_phy, double* __restrict__ adj_pi_phy,
    double* __restrict__ adj_th_phy, double* __restrict__ adj_q, double* __restrict__ adj_qt,
    double* __restrict__ adj_qc, double* __restrict__ adj_qr, double* __restrict__ adj_qs,
    double* __restrict__ adj_f_ice_phy, double* __restrict__ adj_f_rain_phy,
    double* __restrict__ adj_f_rimef_phy,
    double* __restrict__ adj_refl_10cm,
    double* __restrict__ adj_rainnc, double* __restrict__ adj_rainncv, double* __restrict__ adj_sr,
    double* __restrict__ adj_mprates,
    // Tape pool buffers + optional per-thread table gradient scratch
    AdTapeNode* __restrict__ all_nodes,
    double* __restrict__ all_adjs,
    int32_t cap_per_thread,
    int32_t* __restrict__ overflow_flag,
    double* __restrict__ tbl_scratch,
    int track_tables,
    float reg_fer_bin_width,
    int tid_base, int tid_count)
{
    // This launch's range of threads (namgpu.ad._buffers.tape_chunks): the tape is held for these only.
    if (_ad_flat_tid() < tid_base || _ad_flat_tid() >= tid_base + tid_count) return;
    COLUMN_IJ(im, jm)
    const int kts = 1, kte = lm;
    if (kte > FER_MAXLEV) return;
    const int i = i0 + 1, j = j0 + 1;
    if (i < its_b1 || i > ite_b1 || j < jts_b1 || j > jte_b1) return;

    const int tid = _ad_flat_tid() - tid_base;
    AdThreadTape tape;
    tape.init(all_nodes + (size_t)tid * (size_t)cap_per_thread,
              all_adjs  + (size_t)tid * (size_t)cap_per_thread,
              cap_per_thread);
    ad_bind_tape(&tape);

    FerTblRev tb;
    tb.massi = massi; tb.vsnowi = vsnowi; tb.accri = accri; tb.venti1 = venti1; tb.venti2 = venti2;
    tb.massr = massr; tb.vrain = vrain; tb.accrr = accrr; tb.ventr1 = ventr1; tb.ventr2 = ventr2;
    tb.vel_rf = vel_rf; tb.growth = growth; tb.tbpvs = tbpvs; tb.tbpvs0 = tbpvs0; tb.sc = sc;
    tb.track_tables = track_tables;
    tb.reg_fer_bin_width = reg_fer_bin_width;

#define IDXL(l) IDX3(i0, j0, (l) - 1, im, jm)
    const size_t h = IDX2(i0, j0, im);

    // Leaf indices for per-column inputs
    int32_t id_dz8w[FER_MAXLEV], id_rho[FER_MAXLEV], id_p[FER_MAXLEV], id_pi[FER_MAXLEV];
    int32_t id_th[FER_MAXLEV], id_q[FER_MAXLEV], id_qt[FER_MAXLEV];
    int32_t id_fice[FER_MAXLEV], id_frain[FER_MAXLEV], id_frimef[FER_MAXLEV];

    // Working RevVar column copies (never mutate orig_args!)
    RevVar dz_w[FER_MAXLEV], rho_w[FER_MAXLEV], p_w[FER_MAXLEV], pi_w[FER_MAXLEV];
    RevVar th_w[FER_MAXLEV], q_w[FER_MAXLEV], qt_w[FER_MAXLEV];
    RevVar qc_w[FER_MAXLEV], qr_w[FER_MAXLEV], qs_w[FER_MAXLEV];
    RevVar fice_w[FER_MAXLEV], frain_w[FER_MAXLEV], frimef_w[FER_MAXLEV], refl_w[FER_MAXLEV];
    RevVar t_phy[FER_MAXLEV];

    for (int k = kts; k <= kte; ++k) {
        const size_t o = IDXL(k);
        const int k0 = k - 1;
#ifdef AD_TL_MODE
        dz_w[k0]     = RevVar::input(dz8w[o],        adj_dz8w        ? adj_dz8w[o]        : 0.0);
        rho_w[k0]    = RevVar::input(rho_phy[o],     adj_rho_phy     ? adj_rho_phy[o]     : 0.0);
        p_w[k0]      = RevVar::input(p_phy[o],       adj_p_phy       ? adj_p_phy[o]       : 0.0);
        pi_w[k0]     = RevVar::input(pi_phy[o],      adj_pi_phy      ? adj_pi_phy[o]      : 0.0);
        th_w[k0]     = RevVar::input(th_phy[o],      adj_th_phy      ? adj_th_phy[o]      : 0.0);
        q_w[k0]      = RevVar::input(q[o],           adj_q           ? adj_q[o]           : 0.0);
        qt_w[k0]     = RevVar::input(qt[o],          adj_qt          ? adj_qt[o]          : 0.0);
        fice_w[k0]   = RevVar::input(f_ice_phy[o],   adj_f_ice_phy   ? adj_f_ice_phy[o]   : 0.0);
        frain_w[k0]  = RevVar::input(f_rain_phy[o],  adj_f_rain_phy  ? adj_f_rain_phy[o]  : 0.0);
        frimef_w[k0] = RevVar::input(f_rimef_phy[o], adj_f_rimef_phy ? adj_f_rimef_phy[o] : 0.0);
        id_dz8w[k0] = id_rho[k0] = id_p[k0] = id_pi[k0] = id_th[k0] = id_q[k0] = id_qt[k0] = id_fice[k0] = id_frain[k0] = id_frimef[k0] = 0;
#else
        dz_w[k0]     = RevVar::input(dz8w[o]);        id_dz8w[k0]   = dz_w[k0].idx;
        rho_w[k0]    = RevVar::input(rho_phy[o]);     id_rho[k0]    = rho_w[k0].idx;
        p_w[k0]      = RevVar::input(p_phy[o]);       id_p[k0]      = p_w[k0].idx;
        pi_w[k0]     = RevVar::input(pi_phy[o]);      id_pi[k0]     = pi_w[k0].idx;
        th_w[k0]     = RevVar::input(th_phy[o]);      id_th[k0]     = th_w[k0].idx;
        q_w[k0]      = RevVar::input(q[o]);           id_q[k0]      = q_w[k0].idx;
        qt_w[k0]     = RevVar::input(qt[o]);          id_qt[k0]     = qt_w[k0].idx;
        fice_w[k0]   = RevVar::input(f_ice_phy[o]);   id_fice[k0]   = fice_w[k0].idx;
        frain_w[k0]  = RevVar::input(f_rain_phy[o]);  id_frain[k0]  = frain_w[k0].idx;
        frimef_w[k0] = RevVar::input(f_rimef_phy[o]); id_frimef[k0] = frimef_w[k0].idx;
#endif
        qc_w[k0]     = RevVar(0.0);
        qr_w[k0]     = RevVar(0.0);
        qs_w[k0]     = RevVar(0.0);
        refl_w[k0]   = RevVar(0.0);
    }

#ifdef AD_TL_MODE
    RevVar rainnc_in = RevVar::input(rainnc[h], adj_rainnc ? adj_rainnc[h] : 0.0);
#else
    RevVar rainnc_in = RevVar::input(rainnc[h]);
#endif
    int32_t id_rainnc = rainnc_in.idx;

    FerColRev col;

    // T_phy = TH_PHY * PI_PHY for all levels
    for (int k = kts; k <= kte; ++k) {
        t_phy[k - 1] = th_w[k - 1] * pi_w[k - 1];
    }

    RevVar sr_w(0.0);
    RevVar aprec(0.0);

    const int lsfc = kte - lowlyr[h] + 1;

    for (int k = kts; k <= kte; ++k) {
        col.DPCOL[k - 1] = rho_w[k - 1] * FER_GRAV * dz_w[k - 1];
    }

    // L = 1 block
    {
        if (qt_w[0] <= FER_EPSQ) qt_w[0] = RevVar(FER_EPSQ);
        fice_w[0]   = RevVar(1.0);
        frain_w[0]  = RevVar(0.0);
        frimef_w[0] = RevVar(1.0);
    }

    for (int l = 1; l <= lsfc; ++l) {
        const int l0 = l - 1;
        col.P_col[l0] = p_w[l0];
        col.THICK_col[l0] = col.DPCOL[l0] * FER_RGRAV;
        col.T_col[l0] = t_phy[l0];
        const RevVar TC = col.T_col[l0] - FER_T0C;
        col.Q_col[l0] = fmaxf(FER_EPSQ, q_w[l0]);

        if (qt_w[l0] <= FER_EPSQ1) {
            col.WC_col[l0] = RevVar(0.0);
            fice_w[l0]   = (TC < FER_T_ICE) ? RevVar(1.0) : RevVar(0.0);
            frain_w[l0]  = RevVar(0.0);
            frimef_w[l0] = RevVar(1.0);
        } else {
            col.WC_col[l0] = qt_w[l0];
        }
        if (FER_T_ICE <= -100.0f) fice_w[l0] = RevVar(0.0);

        const RevVar wc = col.WC_col[l0];
        RevVar qi(0.0), qrdum(0.0), qw(0.0);
        const RevVar fice  = fice_w[l0];
        const RevVar frain = frain_w[l0];

        if (fice >= 1.0f) {
            qi = wc;
        } else if (fice <= 0.0f) {
            qw = wc;
        } else {
            qi = fice * wc;
            qw = wc - qi;
        }

        if (qw > 0.0f && frain > 0.0f) {
            if (frain >= 1.0f) {
                qrdum = qw;
                qw = RevVar(0.0);
            } else {
                qrdum = frain * qw;
                qw = qw - qrdum;
            }
        }
        if (qi <= 0.0f) frimef_w[l0] = RevVar(1.0);
        col.RimeF_col[l0] = frimef_w[l0];
        col.QI_col[l0] = qi;
        col.QR_col[l0] = qrdum;
        col.QW_col[l0] = qw;
    }

    // Column microphysics
    RevVar arain(0.0), asnow(0.0);
    fer_egcp01column_hr_rev(&arain, &asnow, dt, rhgrd, lsfc, &col, tb);

    // Update storage for levels 1..lsfc
    for (int l = 1; l <= lsfc; ++l) {
        const int l0 = l - 1;
        t_phy[l0] = col.T_col[l0];
        q_w[l0]   = col.Q_col[l0];
        qt_w[l0]  = col.WC_col[l0];

        const RevVar qi_c = col.QI_col[l0];
        const RevVar wc_c = col.WC_col[l0];
        if (qi_c <= FER_EPSQ) {
            fice_w[l0] = RevVar(0.0);
            if (col.T_col[l0] < FER_T_ICEK) fice_w[l0] = RevVar(1.0);
            frimef_w[l0] = RevVar(1.0);
        } else {
            fice_w[l0]   = fmaxf(0.0f, fminf(1.0f, qi_c / wc_c));
            frimef_w[l0] = fmaxf(1.0f, col.RimeF_col[l0]);
        }
        const RevVar qr_c = col.QR_col[l0];
        RevVar dum;
        if (qr_c <= FER_EPSQ) {
            dum = RevVar(0.0);
        } else {
            dum = qr_c / (qr_c + col.QW_col[l0]);
        }
        frain_w[l0] = dum;
        refl_w[l0]  = col.DBZ_col[l0];
    }

    // Surface precip & SR
    aprec = (arain + asnow) * FER_RRHOL;
    if (aprec < 1.0e-8f) {
        sr_w = RevVar(0.0);
    } else {
        sr_w = FER_RRHOL * asnow / aprec;
    }

    RevVar rainnc_w  = aprec * 1000.0f + rainnc_in;
    RevVar rainncv_w = aprec * 1000.0f;

    // Final pass over all levels 1..kte: TH = T/PI and QS/QC/QR split
    for (int k = kts; k <= kte; ++k) {
        const int k0 = k - 1;
        th_w[k0] = t_phy[k0] / pi_w[k0];
        const RevVar wc = qt_w[k0];
        qs_w[k0] = RevVar(0.0);
        qr_w[k0] = RevVar(0.0);
        qc_w[k0] = RevVar(0.0);

        if (fice_w[k0] >= 1.0f) {
            qs_w[k0] = wc;
        } else if (fice_w[k0] <= 0.0f) {
            qc_w[k0] = wc;
        } else {
            qs_w[k0] = fice_w[k0] * wc;
            qc_w[k0] = wc - qs_w[k0];
        }

        if (qc_w[k0] > 0.0f && frain_w[k0] > 0.0f) {
            if (frain_w[k0] >= 1.0f) {
                qr_w[k0] = qc_w[k0];
                qc_w[k0] = RevVar(0.0);
            } else {
                qr_w[k0] = frain_w[k0] * qc_w[k0];
                qc_w[k0] = qc_w[k0] - qr_w[k0];
            }
        }
    }

    // Check overflow
    if (tape.overflow) {
        atomicExch(overflow_flag, 1);
    }

#ifdef AD_TL_MODE
    for (int k = kts; k <= kte; ++k) {
        const size_t o = IDXL(k);
        const int k0 = k - 1;
        if (adj_th_phy) adj_th_phy[o] = th_w[k0].d;
        if (adj_qc)     adj_qc[o]     = qc_w[k0].d;
        if (adj_qr)     adj_qr[o]     = qr_w[k0].d;
        if (adj_qs)     adj_qs[o]     = qs_w[k0].d;
    }
    for (int l = 1; l <= lsfc; ++l) {
        const size_t o = IDXL(l);
        const int l0 = l - 1;
        if (adj_q)           adj_q[o]           = q_w[l0].d;
        if (adj_qt)          adj_qt[o]          = qt_w[l0].d;
        if (adj_f_ice_phy)   adj_f_ice_phy[o]   = fice_w[l0].d;
        if (adj_f_rain_phy)  adj_f_rain_phy[o]  = frain_w[l0].d;
        if (adj_f_rimef_phy) adj_f_rimef_phy[o] = frimef_w[l0].d;
        if (adj_refl_10cm)   adj_refl_10cm[o]   = refl_w[l0].d;
    }
    if (adj_rainnc)  adj_rainnc[h]  = rainnc_w.d;
    if (adj_rainncv) adj_rainncv[h] = rainncv_w.d;
    if (adj_sr)      adj_sr[h]      = sr_w.d;
    return;
#else
    // ==================== REVERSE SWEEP ====================
    tape.zero_adjs();

    // Seed outputs written for all k = 1..kte
    for (int k = kts; k <= kte; ++k) {
        const size_t o = IDXL(k);
        const int k0 = k - 1;
        if (adj_th_phy) tape.seed(th_w[k0].idx, adj_th_phy[o]);
        if (adj_qc)     tape.seed(qc_w[k0].idx, adj_qc[o]);
        if (adj_qr)     tape.seed(qr_w[k0].idx, adj_qr[o]);
        if (adj_qs)     tape.seed(qs_w[k0].idx, adj_qs[o]);
    }

    // Seed outputs written for l = 1..lsfc
    for (int l = 1; l <= lsfc; ++l) {
        const size_t o = IDXL(l);
        const int l0 = l - 1;
        if (adj_q)           tape.seed(q_w[l0].idx,      adj_q[o]);
        if (adj_qt)          tape.seed(qt_w[l0].idx,     adj_qt[o]);
        if (adj_f_ice_phy)   tape.seed(fice_w[l0].idx,   adj_f_ice_phy[o]);
        if (adj_f_rain_phy)  tape.seed(frain_w[l0].idx,  adj_f_rain_phy[o]);
        if (adj_f_rimef_phy) tape.seed(frimef_w[l0].idx, adj_f_rimef_phy[o]);
        if (adj_refl_10cm)   tape.seed(refl_w[l0].idx,   adj_refl_10cm[o]);

        if (adj_mprates) {
            if (d_ss == 1) {
                // Pure out = 0.0f
                adj_mprates[IDX4(i0, j0, l0, 0, im, jm, lm)] = 0.0;
            } else if (d_ss >= 24) {
#define ADJ_MPR(n) adj_mprates[IDX4(i0, j0, l0, (n) - 1, im, jm, lm)]
                tape.seed(col.pcond1d[l0].idx,  ADJ_MPR(1));
                tape.seed(col.pidep1d[l0].idx,  ADJ_MPR(2));
                tape.seed(col.piacw1d[l0].idx,  ADJ_MPR(3));
                tape.seed(col.piacwi1d[l0].idx, ADJ_MPR(4));
                tape.seed(col.piacwr1d[l0].idx, ADJ_MPR(5));
                tape.seed(col.piacr1d[l0].idx,  ADJ_MPR(6));
                tape.seed(col.picnd1d[l0].idx,  ADJ_MPR(7));
                tape.seed(col.pievp1d[l0].idx,  ADJ_MPR(8));
                tape.seed(col.pimlt1d[l0].idx,  ADJ_MPR(9));
                tape.seed(col.praut1d[l0].idx,  ADJ_MPR(10));
                tape.seed(col.pracw1d[l0].idx,  ADJ_MPR(11));
                tape.seed(col.prevp1d[l0].idx,  ADJ_MPR(12));
                tape.seed(col.pisub1d[l0].idx,  ADJ_MPR(13));
                tape.seed(col.pevap1d[l0].idx,  ADJ_MPR(14));
                // Pure out MPR(15..24)
                tape.seed(col.vsnow1d[l0].idx,  ADJ_MPR(15)); ADJ_MPR(15) = 0.0;
                tape.seed(col.vrain11d[l0].idx, ADJ_MPR(16)); ADJ_MPR(16) = 0.0;
                tape.seed(col.vrain21d[l0].idx, ADJ_MPR(17)); ADJ_MPR(17) = 0.0;
                tape.seed(col.vci1d[l0].idx,    ADJ_MPR(18)); ADJ_MPR(18) = 0.0;
                tape.seed(col.NSmICE1d[l0].idx, ADJ_MPR(19)); ADJ_MPR(19) = 0.0;
                tape.seed(col.NS_col[l0].idx,   ADJ_MPR(20)); ADJ_MPR(20) = 0.0;
                tape.seed(col.NR_col[l0].idx,   ADJ_MPR(21)); ADJ_MPR(21) = 0.0;
                tape.seed(col.INDEXS1d[l0].idx, ADJ_MPR(22)); ADJ_MPR(22) = 0.0;
                tape.seed(col.INDEXR1d[l0].idx, ADJ_MPR(23)); ADJ_MPR(23) = 0.0;
                tape.seed(col.RFlag1d[l0].idx,  ADJ_MPR(24)); ADJ_MPR(24) = 0.0;
#undef ADJ_MPR
            }
        }
    }

    // Seed 2D surface outputs
    if (adj_rainnc)  tape.seed(rainnc_w.idx,  adj_rainnc[h]);
    if (adj_rainncv) tape.seed(rainncv_w.idx, adj_rainncv[h]);
    if (adj_sr)      tape.seed(sr_w.idx,      adj_sr[h]);

    // Walk Wengert tape backward ONCE
    tape.backward();

    // Write back input adjoints & zero pure outputs
    for (int k = kts; k <= kte; ++k) {
        const size_t o = IDXL(k);
        const int k0 = k - 1;
        // const_in -> ACCUMULATE
        if (adj_dz8w)    adj_dz8w[o]    += tape.grad(id_dz8w[k0]);
        if (adj_rho_phy) adj_rho_phy[o] += tape.grad(id_rho[k0]);
        if (adj_p_phy)   adj_p_phy[o]   += tape.grad(id_p[k0]);
        if (adj_pi_phy)  adj_pi_phy[o]  += tape.grad(id_pi[k0]);

        // inout written on all k=1..kte -> REPLACE
        if (adj_th_phy)  adj_th_phy[o]   = tape.grad(id_th[k0]);

        // pure outputs written on all k=1..kte -> no
        if (adj_qc)      adj_qc[o]       = 0.0;
        if (adj_qr)      adj_qr[o]       = 0.0;
        if (adj_qs)      adj_qs[o]       = 0.0;

        if (k <= lsfc) {
            // inout written on l=1..lsfc -> REPLACE
            if (adj_q)           adj_q[o]           = tape.grad(id_q[k0]);
            if (adj_qt)          adj_qt[o]          = tape.grad(id_qt[k0]);
            if (adj_f_ice_phy)   adj_f_ice_phy[o]   = tape.grad(id_fice[k0]);
            if (adj_f_rain_phy)  adj_f_rain_phy[o]  = tape.grad(id_frain[k0]);
            if (adj_f_rimef_phy) adj_f_rimef_phy[o] = tape.grad(id_frimef[k0]);
            // pure output written on l=1..lsfc -> no
            if (adj_refl_10cm)   adj_refl_10cm[o]   = 0.0;
        } else {
            // Read-only for k > lsfc -> ACCUMULATE
            if (adj_q)           adj_q[o]           += tape.grad(id_q[k0]);
            if (adj_qt)          adj_qt[o]          += tape.grad(id_qt[k0]);
            if (adj_f_ice_phy)   adj_f_ice_phy[o]   += tape.grad(id_fice[k0]);
            if (adj_f_rain_phy)  adj_f_rain_phy[o]  += tape.grad(id_frain[k0]);
            if (adj_f_rimef_phy) adj_f_rimef_phy[o] += tape.grad(id_frimef[k0]);
        }
    }

    // 2D surface outputs
    if (adj_rainnc)  adj_rainnc[h]  = tape.grad(id_rainnc);  // REPLACE inout
    if (adj_rainncv) adj_rainncv[h] = 0.0;                   // no pure out
    if (adj_sr)      adj_sr[h]      = 0.0;                   // no pure out

    // Optional per-thread table gradient accumulation (no atomicAdd)
    if (track_tables && tbl_scratch != nullptr) {
        double* my_tbl = tbl_scratch + (size_t)tid * (size_t)FER_TBL_TOTAL;
        for (int32_t k = 0; k < tape.len; ++k) {
            const int32_t tag = tape.nodes[k].i1;
            if (tag <= -2) {
                const double g = tape.adjs[k];
                if (g != 0.0) {
                    my_tbl[-2 - tag] += g;
                }
            }
        }
    }
#endif
#undef IDXL
}

// ---------------------------------------------------------------------------
// Deterministic 1D reduction of per-thread table gradients into adj_tbpvs..adj_sc
// ---------------------------------------------------------------------------
extern "C" __global__ void fer_hires_reduce_tables(
    const double* __restrict__ tbl_scratch,
    int n_threads,
    double* __restrict__ adj_tbpvs,  double* __restrict__ adj_tbpvs0,
    double* __restrict__ adj_massi,  double* __restrict__ adj_vsnowi,
    double* __restrict__ adj_accri,  double* __restrict__ adj_venti1,
    double* __restrict__ adj_venti2, double* __restrict__ adj_massr,
    double* __restrict__ adj_vrain,  double* __restrict__ adj_accrr,
    double* __restrict__ adj_ventr1, double* __restrict__ adj_ventr2,
    double* __restrict__ adj_vel_rf, double* __restrict__ adj_growth,
    double* __restrict__ adj_sc)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= FER_TBL_TOTAL) return;

    double s = 0.0;
    for (int tid = 0; tid < n_threads; ++tid) {
        s += tbl_scratch[(size_t)tid * (size_t)FER_TBL_TOTAL + (size_t)k];
    }
    if (s == 0.0) return;

    if (k < FER_OFF_TBPVS0) {
        if (adj_tbpvs) adj_tbpvs[k - FER_OFF_TBPVS] += s;
    } else if (k < FER_OFF_MASSI) {
        if (adj_tbpvs0) adj_tbpvs0[k - FER_OFF_TBPVS0] += s;
    } else if (k < FER_OFF_VSNOWI) {
        if (adj_massi) adj_massi[k - FER_OFF_MASSI] += s;
    } else if (k < FER_OFF_ACCRI) {
        if (adj_vsnowi) adj_vsnowi[k - FER_OFF_VSNOWI] += s;
    } else if (k < FER_OFF_VENTI1) {
        if (adj_accri) adj_accri[k - FER_OFF_ACCRI] += s;
    } else if (k < FER_OFF_VENTI2) {
        if (adj_venti1) adj_venti1[k - FER_OFF_VENTI1] += s;
    } else if (k < FER_OFF_MASSR) {
        if (adj_venti2) adj_venti2[k - FER_OFF_VENTI2] += s;
    } else if (k < FER_OFF_VRAIN) {
        if (adj_massr) adj_massr[k - FER_OFF_MASSR] += s;
    } else if (k < FER_OFF_ACCRR) {
        if (adj_vrain) adj_vrain[k - FER_OFF_VRAIN] += s;
    } else if (k < FER_OFF_VENTR1) {
        if (adj_accrr) adj_accrr[k - FER_OFF_ACCRR] += s;
    } else if (k < FER_OFF_VENTR2) {
        if (adj_ventr1) adj_ventr1[k - FER_OFF_VENTR1] += s;
    } else if (k < FER_OFF_VEL_RF) {
        if (adj_ventr2) adj_ventr2[k - FER_OFF_VENTR2] += s;
    } else if (k < FER_OFF_GROWTH) {
        if (adj_vel_rf) adj_vel_rf[k - FER_OFF_VEL_RF] += s;
    } else if (k < FER_OFF_SC) {
        if (adj_growth) adj_growth[k - FER_OFF_GROWTH] += s;
    } else {
        if (adj_sc) adj_sc[k - FER_OFF_SC] += s;
    }
}
