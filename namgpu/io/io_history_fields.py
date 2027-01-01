"""io-history-fields: wrfout-shaped history fields on device, from the NMMB state.

Unit io-history-fields (mode "new"); kernel namgpu/kernels/io_history_fields.cu:
  hist_moist_theta (grid_2d, LM levels), hist_ph (grid_cols, LM+1 interfaces), hist_surface (2-D),
  hist_refl_conv (grid_cols: REFL_10CM with the convective rain, and COMPOSITE).
Reads  : T, Q, CW, F_ICE, F_RAIN, PD [JM,IM] (or [LM,JM,IM]); FIS, PINT (LM+1), ACPREC_TOT, CUPREC_TOT [m];
         UE10, VE10 = earth-relative 10 m winds on H points, written by io-wind-rotate (dep, must run
         before this unit; it raises if they are absent); Z (state, midlayer). Grid: psgml1, sgml2 (ctx.tables).
         UEARTH, VEARTH = earth-relative winds on H points, LM levels (io-wind-rotate). W, TSHLTR, QSHLTR
         (state). REFL_10CM (LM levels) only when the Ferrier microphysics (phys-fer-calmict) has
         written it; history REFL_10CM and COMPOSITE add the convective-rain reflectivity (_refl_conv), from
         CPRATE, CNVTOP and T.
Writes (scratch via st.add, names H_*): H_P, H_T, H_QVAPOR, H_QCLOUD, H_QRAIN, H_QICE, H_QSNOW, H_PH,
         H_PSFC, H_HGT, H_RAINNC, H_RAINC, H_COMPOSITE, and H_CW_SPEC, H_FICE_SPEC, H_FRAIN_SPEC when
         spec_adv is on (see "Condensate" below).
Returns: dict  name -> (device array, dims) for io-history (history.write_history). Names:
         PSFC, HGT, T (theta-300), PRES (full mid-layer pressure, Pa; NOT WRF's perturbation P, and
         there is no PB, so no reader may add a base state), PH (g*Z, m2 s-2, interfaces), QVAPOR,
         QCLOUD, QRAIN, QICE, QSNOW (mixing ratios), U10, V10 (earth-relative), RAINNC, RAINC (mm),
         SNOWNC (grid-scale snowfall since start, mm water, RAINNCV*SR summed as WRF's SNOWNC; phys-fer-driver),
         U, V (earth-relative at mass points, LM levels, not WRF's staggered U/V), W (LM levels),
         T2 (2 m temperature from TSHLTR theta and PSHLTR), Q2 (QSHLTR), MSLP (MEMBRANE_MSLP, Pa, when
         io-quasipost-driver ran for this output; it sets ctx.quasipost_done), and REFL_10CM and
         COMPOSITE when the Ferrier field exists. With the configfile key history_handoff: true also the
         parent hand-off set (HANDOFF_FIELDS below: skin/SST, sea ice, soil, snow, canopy water, land mask) and
         the parent grid keys as global attributes (handoff_attrs); off, the field list is unchanged.
Launch: kernels and the small array ops on ctx.stream, no host sync, no per-step allocation after
the first call.

Owners and conventions (review of io-history-fields, 2026-11-04):
  Z.      Midlayer height. dyn-cdzdt-nonhydro writes it every step (Fortran z(i,j,l) = zlo + dz/2,
          module_DYNAMICS_ROUTINES.F90:3075); init-derive-state writes the same convention at init, so the
          0 h history is consistent. Interfaces are rebuilt here from FIS: zint(l) = 2 Z(l) - zint(l+1).
          The state table (parm/nam_solver_state.txt) says "Height at midlayers". Z[LM] is not used.
  Accumulators. ACPREC_TOT is the total precip since start, convective plus grid-scale (Fortran
          module_MICROPHYSICS.F90:548 and module_CONVECTION.F90:619); reset only at restart output
          (module_SOLVER_GRID_COMP.F90:10317), which is not ported yet. CUPREC_TOT is a port addition,
          the convective total since start, because the Fortran keeps only the NPREC bucket CUPREC,
          which drv-bucket-reset empties every NPREC steps. RAINC = CUPREC_TOT, RAINNC = ACPREC_TOT - CUPREC_TOT.
          Neither is the bucket.
  Condensate. Only the fer and fer_hires microphysics are ported (UPDATE_WATER, module_SOLVER_GRID_COMP.F90
          11144-11200). Other microphysics refuse. With spec_adv=F the state CW, F_ICE, F_RAIN are the
          output. With spec_adv=T (ELSE branch 11169-11200) the output condensate is rebuilt from QC, QR, QS
          here, read-only. At step 0 (CLD_INIT) the CW path is used, as the Fortran F branch does.
          Declared gap: the step-path write-back of that ELSE branch (CWM, F_ICE, F_RAIN in the state) is not
          ported yet, so physics under spec_adv=T still reads the state values.
  EPSQ. 1e-12 (nmm/module_CONSTANTS.F90 "epsq=1.e-12", same as nmmb_common.cuh NMMB_EPSQ). Checked.
"""
from __future__ import annotations

import contextlib

import cupy as cp
import numpy as np

from namgpu import kernels

UNIT = "io_history_fields"
EPSQ = 1.0e-12  # module_CONSTANTS epsq (nmm/module_CONSTANTS.F90)

DIMS2 = ("south_north", "west_east")
DIMS3 = ("bottom_top", "south_north", "west_east")
DIMS3S = ("bottom_top_stag", "south_north", "west_east")

MICROPHYSICS_PORTED = ("fer", "fer_hires", "thompson", "tempo")   # tempo: phys-column-suite keeps CW/F_ICE/F_RAIN

# The physics fields NAM's awphys GRIB2 reads (woof-nam products, namgpu/products/awphys.tsv), written under their
# NMMB state names (parm/nam_phy_state.txt) when the state holds them, H points, [JM,IM]: fluxes, surface layer,
# radiation at the ground, land/sea/snow state, cloud cover, and the hourly extremes io-max-fields keeps (reset
# every hour, so each history hour holds the maximum or minimum of the hour that ends there). Views of the state:
# no device copy. U10MAX/V10MAX (the u, v of the hour's strongest 10 m wind) are written next to U10/V10, rotated
# to earth-relative the same way (H points: io_max_fields reads U10/V10 at the H cell).
PRODUCT_CARRIERS_2D = (
    "TWBS", "QWBS", "USTAR", "Z0", "PBLH", "AKMS", "ALBEDO", "RSWIN", "RLWIN", "RSWOUT", "RADOT", "THS", "SST",
    "SICE", "SM", "SNO", "SI", "SNOWC", "CMC", "TG", "VEGFRC", "ISLTYP", "IVGTYP", "CFRACL", "CFRACM", "CFRACH",
    "PSHLTR", "POTEVP", "SFCEVP",
    "T02MAX", "T02MIN", "RH02MAX", "RH02MIN", "SPD10MAX", "REFDMAX", "UPVVELMAX", "DNVVELMAX", "PRATEMAX",
    "UPHLMAX25", "UPHLMIN25", "UPHLMAX03", "UPHLMIN03",
    # soil moisture availability and total (Noah), the radiation time factors that go with RSWIN/RSWOUT/RLWIN
    # (CZEN, CZMEAN, SIGT4), and the BMJ convective cloud bottom/top between outputs (cloud base)
    "SMSTAV", "SMSTOT", "CZEN", "CZMEAN", "SIGT4", "CNVBOT", "CNVTOP",
    # the NAM nest (hiresf) records: the accumulators NMMB empties every nhrs_* hours (drv_bucket_reset: NCEP's 3 h
    # bucket) with their counters, surface and 10 m humidity and theta, the step precipitation and its snow ratio,
    # top-of-atmosphere longwave, base and maximum snow albedo, the exchange coefficients
    "ACSNOW", "ACSNOM", "SSROFF", "BGROFF", "SFCSHX", "SFCLHX", "SUBSHX", "SNOPCX", "ASRFC",
    "ASWIN", "ASWOUT", "ASWTOA", "ALWIN", "ALWOUT", "ALWTOA", "ARDSW", "ARDLW",
    "QSH", "TH10", "Q10", "PREC", "SR", "RLWTOA", "RSWTOA", "ALBASE", "MXSNAL", "AKHS_OUT", "SFCEXC", "CPRATE",
    # io-max-fields' hourly maximum -10 C reflectivity and frozen precipitation rate (the nests' REFD 263 K and
    # SRWEQ maxima)
    "REFDMAX263K", "FPRATEMAX",
)
# [LM,JM,IM] carriers: cloud fraction, and the MYJ turbulent kinetic energy (Q2 holds 2 TKE).
PRODUCT_CARRIERS_3D = ("CLDFRA", "F_RIMEF")
# Noah soil layers, wrfout names, on soil_layers_stag with layer 1 at the top (0-10/10-40/40-100/100-200 cm):
# the history writer flips only bottom_top fields, on one card and on several (io_history._write_slab; until
# 2026-11-06 the several-card writer flipped every 3-D field, so these records were left out there and the 8-card
# CONUS nest had no TSOIL/SOILW/SOILL for its hiresf files).
DIMS_SOIL = ("soil_layers_stag", "south_north", "west_east")
SOIL_CARRIERS = {"TSLB": "STC", "SMOIS": "SMC", "SH2O": "SH2O"}


def _dragco(ctx, scope):
    """History DRAGCO, the surface drag coefficient: not carried in the history, which leaves DRAGCO out. The CD
    record is computed by the products from u* and the lowest-layer wind, u*^2 / M^2 (Stull 1988, 7.4;
    products/land_cloud.py cd), and written."""
    return None


def _vec(ctx, key: str, host):
    """Upload a small host vector once and keep it in ctx.tables."""
    if key not in ctx.tables:
        import cupy as cp
        if host is None:
            raise RuntimeError(f"io-history-fields: host vector {key!r} is not set on the grid")
        ctx.tables[key] = cp.asarray(np.ascontiguousarray(host, dtype=np.float32))
    return ctx.tables[key]


def _spec_adv_condensate(ctx, s3):
    """spec_adv=T output condensate: UPDATE_WATER ELSE branch (module_SOLVER_GRID_COMP.F90:11169-11200).

    CWM = QC+QR+QS; F_ICE = QS/CWM if QS > EPSQ else 0; F_RAIN = QR/(QC+QR) if QR > EPSQ else 0.
    Whole-array operations on the device; the state is read, never written.
    """
    import cupy as cp
    st = ctx.st
    from namgpu.steps.drv_tracer_index import family, host_index
    if family(ctx.cfg.microphysics) == "thompson":
        # UPDATE_WATER thompson ELSE branch: CWM = QC+QR+QI+QS+QG, every ice species in F_ICE. The ArWen schemes
        # (modernise/mp-thompson-p3) keep their species in the TRACERS water slots; a slot the scheme does not
        # carry (P3: no snow, no graupel) counts as zero.
        tab = ctx.tables.get("indx") or host_index(ctx.cfg.microphysics, ctx.cfg.raw.get("num_tracers_chem", 0))
        tr = st["TRACERS"]
        sl = lambda k: tr[int(tab[k]) - 1] if int(tab.get(k, 0) or 0) > 0 else None  # noqa: E731
        qc, qr = sl("INDX_QC"), sl("INDX_QR")
        qs = sum(a for a in (sl("INDX_QI"), sl("INDX_QS"), sl("INDX_QG")) if a is not None)
    else:
        qc, qr, qs = st["QC"], st["QR"], st["QS"]
    cw = st.add("H_CW_SPEC", s3)
    f_ice = st.add("H_FICE_SPEC", s3)
    f_rain = st.add("H_FRAIN_SPEC", s3)
    scope = ctx.stream if ctx.stream is not None else contextlib.nullcontext()
    with scope:
        liq = qc + qr
        cwm = liq + qs
        cw[...] = cwm
        f_ice[...] = cp.where(qs > EPSQ, qs / cp.where(cwm > 0, cwm, 1.0), 0.0)
        f_rain[...] = cp.where(qr > EPSQ, qr / cp.where(liq > 0, liq, 1.0), 0.0)
    return cw, f_ice, f_rain


class StreamField:
    """A history field computed on demand into the shared buffer H_STREAM (memory work,
    2026-11-04). The writer calls compute() right before it queues the field's copy to the host, on the same
    stream, so the next field's kernel overwrites the buffer only after that copy (stream order). Eight full 3-D
    history arrays (1.4 GiB at 12 km) become one. Same kernels and arithmetic as the eager form."""

    __slots__ = ("shape", "_fill")
    dtype = np.dtype(np.float32)

    def __init__(self, shape, fill):
        self.shape = tuple(shape)
        self._fill = fill

    @property
    def ndim(self):
        return len(self.shape)

    def compute(self):
        return self._fill()


def device_array(arr):
    """The device (or host) array behind a history field: StreamField computed now, anything else as is."""
    return arr.compute() if isinstance(arr, StreamField) else arr


def _history_t2(st, s2, scope):
    """Return the history T2: the 2 m air temperature (K), a float32 device array of shape s2 at H points.

    T2 = TSHLTR * (PSHLTR / 1e5) ** KAPPA: Poisson's equation at the 2 m pressure, TSHLTR being the 2 m potential
    temperature and PSHLTR the 2 m pressure (namgpu/io/poisson.py gives the sources and the exponent)."""
    from namgpu.io import poisson
    t2 = st.add("H_T2", s2)
    with scope:
        t2[...] = poisson.temperature(st["TSHLTR"], st["PSHLTR"])
    return t2


def run(ctx):
    st = ctx.st
    g = ctx.grid
    im, jm, lm = int(g.im), int(g.jm), int(g.lm)

    from namgpu.steps.drv_tracer_index import family
    mp = family(ctx.cfg.microphysics)          # thompson_aero, p3: the NMMB thompson branch (modernise)
    if mp not in MICROPHYSICS_PORTED:
        raise RuntimeError(
            f"io-history-fields: microphysics {mp!r} has no CWM/F_ICE/F_RAIN couple ported; "
            f"only {MICROPHYSICS_PORTED} are. The history would read stale condensate.")
    from namgpu.io import io_wind_rotate
    compact = io_wind_rotate.stream_3d(ctx)
    required = ("UE10", "VE10") if compact else ("UE10", "VE10", "UEARTH", "VEARTH")
    for need in required:
        if need not in st.fields:
            raise RuntimeError(
                f"io-history-fields: {need} missing; io-wind-rotate must run first")
    if "ACPREC_TOT" not in st.fields:
        raise RuntimeError("io-history-fields: ACPREC_TOT missing (state table ACPREC_TOT)")
    # CUPREC_TOT is zero until a convection scheme writes it; zero is the correct value with no convection.
    cup_tot = st.add("CUPREC_TOT", (jm, im))
    # SNOWNC_TOT (phys-fer-driver step 5): grid-scale snowfall since the start, mm, zero before the first
    # microphysics call
    snow_tot = st.add("SNOWNC_TOT", (jm, im))

    s3 = (lm, jm, im)
    s3s = (lm + 1, jm, im)
    s2 = (jm, im)

    spec_adv = str(ctx.cfg.raw.get("spec_adv", False)).strip().lower() in ("true", ".true.", "t", "yes", "1")
    if spec_adv and int(ctx.ntimestep) > 0 and mp != "tempo":
        cw, f_ice, f_rain = _spec_adv_condensate(ctx, s3)
    else:
        cw, f_ice, f_rain = st["CW"], st["F_ICE"], st["F_RAIN"]

    psgml1 = _vec(ctx, "hist_psgml1", g.psgml1)
    sgml2 = _vec(ctx, "hist_sgml2", g.sgml2)
    k_ph = kernels.get(UNIT, "hist_ph")
    k_sfc = kernels.get(UNIT, "hist_surface")
    g3 = kernels.grid_2d(im, jm, lm)
    gcol = kernels.grid_cols(im, jm)
    g2 = kernels.grid_2d(im, jm, 1)
    scope = ctx.stream if ctx.stream is not None else contextlib.nullcontext()
    if getattr(ctx, "history_stream", False):
        # the eight 3-D derived fields as StreamField (one shared H_STREAM buffer, computed as each is written)
        d3 = _stream_fields(ctx, cw, f_ice, f_rain, psgml1, sgml2)
    else:
        p_out = st.add("H_P", s3)
        t_out = st.add("H_T", s3)
        qv = st.add("H_QVAPOR", s3)
        qc = st.add("H_QCLOUD", s3)
        qr = st.add("H_QRAIN", s3)
        qi = st.add("H_QICE", s3)
        qs = st.add("H_QSNOW", s3)
        ph = st.add("H_PH", s3s)
        k_moist = kernels.get(UNIT, "hist_moist_theta")
        with scope:
            k_moist(g3, kernels.BLOCK_2D, (
                np.int32(im), np.int32(jm), np.int32(lm),
                st.T, st.Q, cw, f_ice, f_rain, st.PD, psgml1, sgml2,
                p_out, t_out, qv, qc, qr, qi, qs,
            ))
            k_ph(gcol, kernels.BLOCK_COL, (
                np.int32(im), np.int32(jm), np.int32(lm), st.Z, st.FIS, ph,
            ))
        d3 = {"T": t_out, "PRES": p_out, "PH": ph, "QVAPOR": qv, "QCLOUD": qc, "QRAIN": qr, "QICE": qi, "QSNOW": qs}
    psfc = st.add("H_PSFC", s2)
    hgt = st.add("H_HGT", s2)
    rainnc = st.add("H_RAINNC", s2)
    rainc = st.add("H_RAINC", s2)
    with scope:
        k_sfc(g2, kernels.BLOCK_2D, (
            np.int32(im), np.int32(jm), np.int32(lm),
            st.PINT, st.FIS, st.ACPREC_TOT, cup_tot, psfc, hgt, rainnc, rainc,
        ))

    if compact:
        ue3 = StreamField(s3, lambda: io_wind_rotate.component(ctx, True))
        ve3 = StreamField(s3, lambda: io_wind_rotate.component(ctx, False))
    else:
        ue3, ve3 = st.UEARTH, st.VEARTH
    # T2: the 2 m air temperature (NMMB's TSHLTR is the 2 m potential temperature, parm/nam_phy_state.txt).
    t2 = _history_t2(st, s2, scope)
    out = {
        "PSFC": (psfc, DIMS2),
        "HGT": (hgt, DIMS2),
        "T": (d3["T"], DIMS3),
        "PRES": (d3["PRES"], DIMS3),
        "PH": (d3["PH"], DIMS3S),
        "QVAPOR": (d3["QVAPOR"], DIMS3),
        "QCLOUD": (d3["QCLOUD"], DIMS3),
        "QRAIN": (d3["QRAIN"], DIMS3),
        "QICE": (d3["QICE"], DIMS3),
        "QSNOW": (d3["QSNOW"], DIMS3),
        "U10": (st.UE10, DIMS2),
        "V10": (st.VE10, DIMS2),
        "RAINNC": (rainnc, DIMS2),
        "RAINC": (rainc, DIMS2),
        "U": (ue3, DIMS3),
        "V": (ve3, DIMS3),
        "W": (st["W"], DIMS3),
        "T2": (t2, DIMS2),
        "Q2": (st["QSHLTR"], DIMS2),
    }
    if mp in ("fer", "fer_hires"):   # SNOWNC_TOT is summed by phys-fer-driver; other microphysics leave it unwritten
        out["SNOWNC"] = (snow_tot, DIMS2)
    if "MEMBRANE_MSLP" in st.fields and getattr(ctx, "quasipost_done", False):
        out["MSLP"] = (st["MEMBRANE_MSLP"], DIMS2)
    for name in PRODUCT_CARRIERS_2D:
        if name in st.fields and tuple(st[name].shape) == s2:
            out.setdefault(name, (st[name], DIMS2))
    for name in PRODUCT_CARRIERS_3D:
        if name in st.fields and tuple(st[name].shape) == s3:
            out.setdefault(name, (st[name], DIMS3))
    for name, src in SOIL_CARRIERS.items():
        if src in st.fields and st[src].ndim == 3 and tuple(st[src].shape[1:]) == s2:
            out.setdefault(name, (st[src], DIMS_SOIL))
    drag = _dragco(ctx, scope)
    if drag is not None:
        out["DRAGCO"] = (drag, DIMS2)
    # SPD10MAX: io-max-fields keeps the hour's largest U10**2 + V10**2, as MAX_FIELDS_HR does (MAGW2, stored as is,
    # module_DIAGNOSE.F90:2460-2465); NCEP's post never reads it (it reads U10MAX/V10MAX), so the native history
    # carries m2 s-2 under a speed name, and the 3 km nests wrote values over 3,000 (Helene f57: 2670 = 51.7 m/s).
    # The history writes the speed in m s-1, the square root. A cell with no sample since the reset still holds the
    # -999 start value; the start frame (NTIMESTEP 0, written before the first step's hourly reset, so the state there
    # still holds its allocation zeros) has no sample either. Both are written as the 10 m speed of that instant (the
    # maximum over a window holding one time), and U10MAX/V10MAX below as U10/V10.
    nosample = None
    if "SPD10MAX" in st.fields and tuple(st["SPD10MAX"].shape) == s2 and "U10" in st.fields and "V10" in st.fields:
        spd = st.add("H_SPD10MAX", s2)
        with scope:
            nosample = (st["SPD10MAX"] < cp.float32(0.0)) | (int(ctx.ntimestep) == 0)
            u10g, v10g = st["U10"], st["V10"]
            spd[...] = cp.sqrt(cp.where(nosample, u10g * u10g + v10g * v10g, st["SPD10MAX"]))
        out["SPD10MAX"] = (spd, DIMS2)
    if "U10MAX" in st.fields and "V10MAX" in st.fields and tuple(st["U10MAX"].shape) == s2:
        # NMMB U10/V10 are H-point, grid-relative (io_wind_rotate); io_max_fields keeps the pair of the hour's
        # strongest 10 m wind at the same cell, so the extreme is rotated with the same H-point coefficients
        from namgpu.io.io_wind_rotate import h_coefficients
        he_e, he_n, hn_e, hn_n = h_coefficients(ctx)
        ue = st.add("H_UE10MAX", s2)
        ve = st.add("H_VE10MAX", s2)
        u10x, v10x = st["U10MAX"], st["V10MAX"]
        with scope:
            if nosample is not None:
                u10x = cp.where(nosample, st["U10"], u10x)
                v10x = cp.where(nosample, st["V10"], v10x)
            ue[...] = u10x * he_e + v10x * hn_e
            ve[...] = u10x * he_n + v10x * hn_n
        out["U10MAX"] = (ue, DIMS2)
        out["V10MAX"] = (ve, DIMS2)
    # The total vertical velocity W + BARO (VSOUND), which NMMB's history writes as 'vvel' (module_WRITE_ROUTINES
    # RUNHISTORY: W_TOT -> vvel), from which the products take DZDT and omega; the state holds LM+1 levels, VSOUND
    # writes the first LM (the mid layers).
    if "W_TOT" in st.fields and st["W_TOT"].shape[0] >= lm:
        out["W_TOT"] = (st["W_TOT"][:lm], DIMS3)
    # The model's own (nonhydrostatic) interface pressures, for the products' isobaric heights
    out["PINT"] = (st.PINT, DIMS3S)
    if "Q2" in st.fields and tuple(st["Q2"].shape) == s3:
        # MYJ Q2 = 2 TKE (parm/nam_phy_state.txt)
        if compact:
            def fill_tke():
                with scope:
                    buf = st.add("H_STREAM", s3s)[:lm]
                    cp.multiply(st["Q2"], cp.float32(0.5), out=buf)
                return buf
            tke = StreamField(s3, fill_tke)
        else:
            tke = st.add("H_TKE_PBL", s3)
            with scope:
                tke[...] = st["Q2"] * cp.float32(0.5)
        out["TKE_PBL"] = (tke, DIMS3)
    if "REFL_10CM" in st.fields:
        refl3, comp = _refl_conv(ctx, s2, s3, scope)
        out["REFL_10CM"] = (refl3, DIMS3)
        out["COMPOSITE"] = (comp, DIMS2)
    if "MAX_HAIL_DIAM" in st.fields:
        out["MAX_HAIL_DIAM"] = (st["MAX_HAIL_DIAM"], DIMS2)
    if handoff_on(ctx.cfg):
        out.update(handoff_fields(ctx, scope))
    with scope:                                # on the history's stream, after the fills it reads
        out.update(map_2d(out, compact=compact))  # MSLET: a light frame's map drawer runs no relaxation
    return out


def map_2d(out, *, compact=False) -> dict:
    """MSLET, the membrane sea-level pressure (namgpu.products.memslp.membrane_slp, Pa), computed here on the card from
    this history time's own arrays: T, QVAPOR and PRES on the levels memslp.from_history reads, PINT at the ground and
    HGT, as float32 and bottom-up as the file holds them (the state is top-down: history.py flips on the host), the
    same inputs and the same call the map drawer and the GRIB2 carrier make. Not U850/V850: a float32 plane of the 850 hPa
    wind changes the 850 hPa map (5 of 6 PNGs differ against the map drawer's float64 interpolation).
    Breakage it prevents: a run with output every 5 or 15 minutes spent about 26 s of CPU per light frame relaxing
    sea-level pressure on the map drawer (50.6 s a frame against 9.7 s with MSLET written), so such runs could not end inside their told time. A history without an input leaves the field out."""
    from namgpu.products import memslp
    f = {}
    if not all(n in out for n in memslp.NEEDS):
        return f

    def dev(name, top=None):
        a = device_array(out[name][0])
        if a.ndim == 3:
            a = a[::-1]                                            # NMMB l=1 top -> the file's bottom-up
        a = a[:top] if top is not None else a
        return cp.array(a, dtype=cp.float32, copy=True)        # the history's StreamFields share one buffer

    hgt = dev("HGT")
    ps = dev("PINT", 1)[0]
    # Compact output reads pressure from H_STREAM directly. Recompute it there after
    # theta and vapour have used the same buffer, avoiding a second full pressure array.
    p = device_array(out["PRES"][0])[::-1] if compact else dev("PRES")
    lm = p.shape[0]
    top = memslp.levels_for(ps)
    nk = lm
    if top:
        for k in range(lm):
            if float(cp.max(p[k])) < top[0]:
                nk = min(k + 1, lm)
                break
    nk = max(nk, 3)
    th, qv = dev("T", nk), dev("QVAPOR", nk)
    if compact:
        p = device_array(out["PRES"][0])[::-1]
    f["MSLET"] = (cp.asarray(memslp.membrane_slp(cp, th, qv, p[:nk], ps, hgt)), DIMS2)
    return f



def convective_rate_scale(ctx) -> np.float32:
    """mm h-1 per unit CPRATE: CPRATE is the convection scheme's precipitation (m) over its call interval of
    NPRECIP steps of DT seconds."""
    return np.float32(3.6e6) / (np.float32(ctx.cfg.dt) * np.float32(int(ctx.cfg.nprecip)))


def _refl_conv(ctx, s2, s3, scope):
    """History REFL_10CM and COMPOSITE: the microphysics reflectivity with the convective rain added (kernel
    hist_refl_conv, method in namgpu/kernels/io_history_fields.cu: Z = 300 R^1.4 from CPRATE, up to the convective
    cloud top CNVTOP, falling off with height above the 0 C level). COMPOSITE is the column maximum. Columns without
    convective rain keep the microphysics values unchanged. The state REFL_10CM is read, never written. With
    history_stream on, REFL_10CM is computed into the shared H_STREAM buffer right before its copy."""
    st = ctx.st
    g = ctx.grid
    im, jm, lm = int(g.im), int(g.jm), int(g.lm)
    refl = st["REFL_10CM"]
    comp = st.add("H_COMPOSITE", s2)
    cprate, cnvtop = st["CPRATE"], st["CNVTOP"]
    k = kernels.get(UNIT, "hist_refl_conv")
    gcol = kernels.grid_cols(im, jm)
    rate = convective_rate_scale(ctx)

    def launch(write3, out3):
        k(gcol, kernels.BLOCK_COL, (np.int32(im), np.int32(jm), np.int32(lm), refl, st.T, st.Z, cprate, cnvtop,
                                    rate, np.int32(write3), out3, comp))

    if getattr(ctx, "history_stream", False):
        with scope:
            launch(0, comp)

        def fill():
            o = st.add("H_STREAM", (lm + 1, jm, im)).reshape(-1)[:lm * jm * im].reshape(s3)
            with scope:
                launch(1, o)
            return o
        return StreamField(s3, fill), comp
    o = st.add("H_REFL_10CM", s3)
    with scope:
        launch(1, o)
    return o, comp

# ---- parent hand-off field set (configfile key history_handoff: true) ---------------------------------------------
# What a one-way nest started from this history needs beyond the atmosphere (namgpu/init/parent_start.py, the
# 'parent' SOURCES row): the land and water surface state. WRF wrfout names and units, so the file still reads as a
# wrfout. Off (the default) the field list, and so the file, is unchanged.
#   TSK     TSKIN (K)                     SST     SST (K)                      SEAICE  SICE (fraction)
#   TSLB    STC [4 soil layers] (K)       SMOIS   SMC (m3 m-3)                 SH2O    SH2O liquid (m3 m-3)
#   SNOW    SNO (kg m-2, the state's mm)  SNOWH   SI * 0.001 (m; SI is mm)     CANWAT  CMC * 1000 (kg m-2; CMC is m)
#   TMN     TG deep soil (K)              LANDMASK 1 - SM (1 = land)           SNOWC   SNOWC (fraction)
# Soil fields are on soil_layers_stag, layer 1 at the top (NMMB order, Noah 0-10/10-40/40-100/100-200 cm): the
# writer flips only bottom_top / bottom_top_stag fields (history.LEVEL_DIMS).
HANDOFF_KEY = "history_handoff"
#: The run door's choice, for every process of the run: "1" writes the hand-off set, "0" does not, unset leaves it to
#: the configfile key. `woof-nam run` sets it (on by default on one card, --no-handoff off): before, only the
#: suite12 configfile wrote the set, so a nest inside the README's own 12 km run was refused
#: (woof-nam nest --source parent --parent-run <a woof-nam run folder>).
HANDOFF_ENV = "NAMGPU_HISTORY_HANDOFF"
DIMS_SOIL = ("soil_layers_stag", "south_north", "west_east")
HANDOFF_FIELDS = ("TSK", "SST", "SEAICE", "TSLB", "SMOIS", "SH2O", "SNOW", "SNOWH", "CANWAT", "TMN",
                  "LANDMASK", "SNOWC")


def handoff_on(cfg) -> bool:
    import os
    env = os.environ.get(HANDOFF_ENV, "").strip()
    if env in ("0", "1"):
        return env == "1"
    raw = getattr(cfg, "raw", None)
    v = raw.get(HANDOFF_KEY, False) if raw is not None else False
    if isinstance(v, str):
        return v.strip().strip(".").lower() in ("true", "t", "yes", "y", "1")
    return bool(v)


def handoff_fields(ctx, scope) -> dict:
    st = ctx.st
    jm, im = int(ctx.grid.jm), int(ctx.grid.im)
    if getattr(ctx, "slab", None) is not None:
        # tools/history_merge.py (several cards) writes no soil_layers_stag dimension and io_history._write_slab
        # flips every 3-D field, so the soil layers would come out reversed or the merge would fail.
        raise RuntimeError("io-history-fields: history_handoff is one-card only for now (the several-card merge "
                           "writer has no soil_layers_stag dimension and flips every 3-D field)")
    need = ("TSKIN", "SST", "SICE", "STC", "SMC", "SH2O", "SNO", "SI", "CMC", "TG", "SM", "SNOWC")
    miss = [n for n in need if n not in st.fields]
    if miss:
        raise RuntimeError(f"io-history-fields: history_handoff needs {miss} in the state (init-native-sfc)")
    s2 = (jm, im)
    snowh = st.add("H_SNOWH", s2)
    canwat = st.add("H_CANWAT", s2)
    land = st.add("H_LANDMASK", s2)
    with scope:
        snowh[...] = st["SI"] * cp.float32(0.001)
        canwat[...] = st["CMC"] * cp.float32(1000.0)
        land[...] = cp.float32(1.0) - st["SM"]
    return {
        "TSK": (st["TSKIN"], DIMS2), "SST": (st["SST"], DIMS2), "SEAICE": (st["SICE"], DIMS2),
        "TSLB": (st["STC"], DIMS_SOIL), "SMOIS": (st["SMC"], DIMS_SOIL), "SH2O": (st["SH2O"], DIMS_SOIL),
        "SNOW": (st["SNO"], DIMS2), "SNOWH": (snowh, DIMS2), "CANWAT": (canwat, DIMS2),
        "TMN": (st["TG"], DIMS2), "LANDMASK": (land, DIMS2), "SNOWC": (st["SNOWC"], DIMS2),
    }


def handoff_attrs(ctx) -> dict:
    """Global attributes a child reads to place itself in this grid (parent_start.parent_grid)."""
    cfg, g = ctx.cfg, ctx.grid
    return {"HANDOFF": np.int32(1), "PARENT_TPH0D": float(cfg.tph0d), "PARENT_TLM0D": float(cfg.tlm0d),
            "PARENT_WBD": float(cfg.wbd), "PARENT_SBD": float(cfg.sbd),
            "PARENT_DLMD": float(cfg.dlmd), "PARENT_DPHD": float(cfg.dphd),
            "PARENT_IM": np.int32(g.im), "PARENT_JM": np.int32(g.jm), "PARENT_LM": np.int32(g.lm),
            "PARENT_LNSH": np.int32(cfg.lnsh), "PARENT_LNSV": np.int32(cfg.lnsv),
            "PARENT_PT": float(g.pt), "PARENT_PDTOP": float(g.pdtop), "PARENT_DT": float(cfg.dt),
            **_soil_model(ctx), **_start_credit(ctx)}


def _soil_model(ctx) -> dict:
    """SOIL_MODEL: whose soil water this run's SMOIS is, for a nest that runs another land model (init/ruc_water.py)."""
    import os
    from namgpu import config
    from namgpu.physics import suites
    if config.as_release():
        return {}
    ruc = suites.row(suites.selected(ctx.cfg.raw)).get("ruc_soil") or os.environ.get("NAMGPU_LSM", "").strip().lower() == "ruc"
    return {"SOIL_MODEL": "ruc" if ruc else "noah"}


def _start_credit(ctx) -> dict:
    """START_SOURCE, DATA_CREDIT, DATA_LICENCES of this run (the door's NAMGPU_START_SOURCE / NAMGPU_DATA_* env, else
    nest.cli.data_credits of ctx.init_source): a child nest's maps carry its parent's start-source credit from these
    (a nest under an IFS-started parent showed no ECMWF CC BY credit; fix round 2)."""
    import json
    import os
    src = os.environ.get("NAMGPU_START_SOURCE") or str(getattr(ctx, "init_source", "") or "")
    lic = os.environ.get("NAMGPU_DATA_LICENCES")
    credit = os.environ.get("NAMGPU_DATA_CREDIT", "")
    if not lic and src and src != "parent":
        from namgpu.nest.cli import data_credits
        credit, lines = data_credits(src)
        lic = json.dumps(lines)
    if not lic:
        return {}
    return {"START_SOURCE": src, "DATA_CREDIT": credit, "DATA_LICENCES": lic}


# hist_moist_one output selector, in the eager kernel's argument order
MOIST = {"PRES": 0, "T": 1, "QVAPOR": 2, "QCLOUD": 3, "QRAIN": 4, "QICE": 5, "QSNOW": 6}


def _stream_fields(ctx, cw, f_ice, f_rain, psgml1, sgml2) -> dict:
    """The eight 3-D derived history fields as StreamField (one shared H_STREAM buffer): run() uses them in place
    of its eager arrays, everything else in the field list is the same."""
    st = ctx.st
    g = ctx.grid
    im, jm, lm = int(g.im), int(g.jm), int(g.lm)
    s3, s3s = (lm, jm, im), (lm + 1, jm, im)
    k_one = kernels.get(UNIT, "hist_moist_one")
    k_ph = kernels.get(UNIT, "hist_ph")
    g3 = kernels.grid_2d(im, jm, lm)
    gcol = kernels.grid_cols(im, jm)
    scope = ctx.stream if ctx.stream is not None else contextlib.nullcontext()

    def buf(shape):
        b = st.add("H_STREAM", s3s)
        return b.reshape(-1)[:int(np.prod(shape))].reshape(shape)

    def moist(which):
        def fill():
            o = buf(s3)
            with scope:
                k_one(g3, kernels.BLOCK_2D, (
                    np.int32(im), np.int32(jm), np.int32(lm), np.int32(which),
                    st.T, st.Q, cw, f_ice, f_rain, st.PD, psgml1, sgml2, o,
                ))
            return o
        return StreamField(s3, fill)

    def ph():
        o = buf(s3s)
        with scope:
            k_ph(gcol, kernels.BLOCK_COL, (np.int32(im), np.int32(jm), np.int32(lm), st.Z, st.FIS, o))
        return o

    return {"T": moist(MOIST["T"]), "PRES": moist(MOIST["PRES"]), "PH": StreamField(s3s, ph),
            "QVAPOR": moist(MOIST["QVAPOR"]), "QCLOUD": moist(MOIST["QCLOUD"]), "QRAIN": moist(MOIST["QRAIN"]),
            "QICE": moist(MOIST["QICE"]), "QSNOW": moist(MOIST["QSNOW"])}
