"""phys-column-suite: an ArWen physics suite on the NMMB columns (NAM modernisation, 2026-11-08).

One plan unit runs a whole physics suite (a parm/physics_suites.json row, e.g. hrrrv5) on every NMMB H column,
on the GPU, through two seams that already exist:
  * namgpu.physics.arwen_adapter.ArwenColumn: NMMB state <-> ArWen column views (bottom-up, mixing ratios,
    mass-point winds; only changed values go back; interior minus one row, where NMMB TURBL writes);
  * gpuwm.core.mpas_column_suite.run_mpas_column_physics: ArWen's generic two-phase column seam, the one
    gpuwm-hex runs ArWen physics through on MPAS columns. Phase 1 = radiation, surface layer, land surface, PBL,
    drag (and cumulus when selected) as held raw tendencies; phase 2 = microphysics in place.

Order inside one call (every NPHS steps, dt_phys = NPHS*DT, NMMB's DTPHS): gather -> per tile: phase 1, apply
its tendencies (th, qv, the six masses, the scalars it forces, u, v), phase 2 -> scatter. NMMB's own physics
applies its turbulence increments before its microphysics the same way.

Tiles. The 12 km grid is 796,590 columns. ArWen's MYNN keeps ~67 KB of per-call work arrays per column in the
seam state's scratch dict; equal-size tiles (NAMGPU_SUITE_TILE columns, default 100,000) share the first tile's
work arrays (NAMGPU_SUITE_SHARE=0 turns it off), so that memory is one tile's, not the domain's. A last tile that is
shorter is filled up to that size with copies of its last column, whose results are dropped (fill). What a scheme
keeps between calls (soil, snow, qke, radiation rates, TEMPO aerosols, accumulators) lives in the driver fields
and tendencies, per tile.

Surface hand-back (each call, to the NMMB names the history and products read): TSHLTR (2 m theta), QSHLTR
(2 m specific humidity), PSHLTR, U10/V10 (H points, grid-relative; io-wind-rotate rotates them as before),
TH10/Q10, TSKIN, THS, PBLH, USTAR, TWBS, QWBS, SNO, SI, SNOWC, Z0, RLWIN, RSWIN, ALBEDO, EPSR; precipitation into
PREC, ACPREC, ACPREC_TOT (m), SR, ACSNOW; REFL_10CM (TEMPO's own) on the call before each history write.
CW/F_ICE/F_RAIN are kept as the condensate total and fractions, so history and post read the TEMPO species.

Restarts. The object itself cannot be pickled, so a restart set leaves it out; what it keeps between calls goes into the
set as plain arrays (export_state, ctx.tables[STATE]) and a resumed run builds the object from them. THE BREAKAGE THIS
PREVENTS (0.3.4, found 30 Dec 2026): a run resumed with hrrrv5 built it again from the start's four soil layers with no
turbulence, and set the aerosols and the droplet, rain and ice numbers anew: 30 min later the boundary layer height was up
to 543 m and the composite reflectivity up to 52 dBZ away from the run that was not stopped.

Not in the TDFI: while the filter runs (ctx.filter_active) the unit does nothing (adiabatic filter), because
the filter rewinds the NMMB state but not the schemes' own column state.
"""
from __future__ import annotations

import os
import time
from datetime import datetime

import numpy as np

UNIT_ID = "phys-column-suite"
STATE = "suite_column_state"      # ctx.tables key of the suite's own state in a restart set
STATE_FORMAT = 1
MOVED = "suite_column_moved"       # ctx.tables key: the state of a moving nest's last window, and by how much it moved
G = np.float32(9.80665)
KAPPA = np.float32(287.04 / 1004.6)
RUC_DEPTHS = np.array([0.0, 0.01, 0.04, 0.10, 0.30, 0.60, 1.00, 1.60, 3.00])   # m, WRF RUC soil levels
NOAH_MID = np.array([0.05, 0.25, 0.70, 1.50])                                   # NAM Noah layer centres (m)
TG_DEPTH = 8.0                    # NMMB Noah ZBOT: TG is the deep soil temperature at 8 m
LS_STATS = {"VARLS": "HSTDV", "CONLS": "HCNVX", "OA1LS": "HASYW", "OA2LS": "HASYS", "OA3LS": "HASYSW",
            "OA4LS": "HASYNW", "OL1LS": "HLENW", "OL2LS": "HLENS", "OL3LS": "HLENSW", "OL4LS": "HLENNW"}
SS_STATS = ("VARSS", "CONSS", "OA1SS", "OA2SS", "OA3SS", "OA4SS", "OL1SS", "OL2SS", "OL3SS", "OL4SS")
EXTRA_SLOT = {"nc": 8, "ng": 9, "volg": 10, "nwfa": 11, "nifa": 12}   # TEMPO water slots past Thompson's 7


def to_ruc(noah, top=None, deep=None):
    """Noah's four layers onto RUC's nine levels: linear in depth through the layer centres; for temperature the
    skin is the value at 0 m, so the 1 and 4 cm levels lie between the skin and the 5 cm layer centre (as WRF's
    init_soil_3_real and the lsm-ruc lane build RUC levels from a Noah source); for moisture the first layer holds
    up to 5 cm; below 1.5 m toward the deep temperature at TG_DEPTH.

    Defect this replaces (2026-11-09, dump of the first call): the 1 and 4 cm levels took the 0-10 cm layer value
    outright, an 11 K step in the top centimetre under snow on the cold Plains; RUC's ground heat flux was ~700
    W/m2 into the skin, the snow skin warmed at night (sensible heat 150 W/m2 upward), and 2 m T and Td ran warm
    and moist (+4.5/+5.6 F Td2 bias against ASOS at +6/+12 h)."""
    z = NOAH_MID
    out = np.empty((9, noah.shape[1]), np.float32)
    for k, d in enumerate(RUC_DEPTHS):
        if top is not None and d == 0.0:
            out[k] = top
        elif top is not None and d < z[0]:
            w = d / z[0]
            out[k] = (1.0 - w) * top + w * noah[0]
        elif d <= z[0]:
            out[k] = noah[0]
        elif d >= z[-1]:
            if deep is not None:
                w = (d - z[-1]) / (TG_DEPTH - z[-1])
                out[k] = (1.0 - w) * noah[-1] + w * deep
            else:
                out[k] = noah[-1]
        else:
            i = int(np.searchsorted(z, d)) - 1
            w = (d - z[i]) / (z[i + 1] - z[i])
            out[k] = (1.0 - w) * noah[i] + w * noah[i + 1]
    return out


def fill(x, a, b, width):
    """Columns a..b of the last axis, contiguous, filled up to `width` with copies of the last one. The physics is
    column by column, so the copies change no other column. Until 0.3.5 a shorter last tile ran at its own size and so
    kept a second set of work arrays: 95,524 columns in tiles of 31,842 needed over 9 GiB, in equal tiles 7.4."""
    if type(x).__module__.split(".")[0] == "cupy":
        import cupy as xp  # noqa: PLC0415
    else:
        xp = np
    y = x[..., a:b]
    if b - a < width:
        y = xp.concatenate([y, xp.repeat(y[..., -1:], width - (b - a), axis=-1)], axis=-1)
    return xp.ascontiguousarray(y)


class SuiteColumn:
    """Built on the first call; one per run (ctx.tables['suite_column'])."""

    def __init__(self, ctx, state=None, moved=None):
        """`state`: what export_state gave, from a restart set; None on a fresh start. `moved`: what hand_over left for the
        new window of a moving nest; the ground both windows hold goes on with it, the rest starts here (_settle)."""
        import cupy as cp
        from gpuwm.core import mpas_column_suite as seam
        from namgpu.physics import suites
        from namgpu.physics.arwen_adapter import ArwenColumn

        t0 = time.time()
        self.cp, self.ctx = cp, ctx
        cfg, g, st = ctx.cfg, ctx.grid, ctx.st
        self.name = suites.selected(cfg.raw)
        self.row = suites.row(self.name)
        self.sel = dict(self.row["arwen_selection"])
        self.im, self.jm, self.nz = int(g.im), int(g.jm), int(g.lm)
        self.N = self.im * self.jm
        self.dt = float(np.float32(cfg.dt) * np.float32(cfg.nphs))
        rad_s = float(cfg.dt) * float(max(int(cfg.nrads), int(cfg.nphs)))
        self.rad_s = self.dt * max(1, round(rad_s / self.dt))
        self.receipt = {"suite": self.name, "selection": self.sel, "dt_phys": self.dt, "radiation_s": self.rad_s,
                        "declared": list(self.row.get("declared", ()))}
        self.col = ArwenColumn(
            ctx, read=("p", "p8w", "th", "pii", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr",
                       "u", "v", "w8w", "z8w", "alt"),
            write=("th", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "u", "v"), name=self.name)
        tile = int(os.environ.get("NAMGPU_SUITE_TILE", "100000"))
        nt = max(1, -(-self.N // tile))
        size = -(-self.N // nt)
        if state is not None:
            size = int(state["tile_columns"])       # each tile's state is stored as it ran
        self.tiles = [(a, min(self.N, a + size)) for a in range(0, self.N, size)]
        self.share = os.environ.get("NAMGPU_SUITE_SHARE", "1") != "0"
        self.size = size
        self.receipt["tiles"] = {"count": len(self.tiles), "columns": size, "shared_work": self.share}
        # ---- per-column inputs the seams are built from (host, once, at the first call; a resumed run takes the ones
        # its set holds, since the state they were read from has moved on) ----
        def flat(a):
            return cp.asnumpy(a).reshape(-1)
        lat = np.degrees(flat(st["GLAT"])).astype(np.float32)
        lon = np.degrees(flat(st["GLON"])).astype(np.float32)
        lon = np.where(lon > 180.0, lon - 360.0, lon).astype(np.float32)
        hgt = (flat(st["FIS"]) / G).astype(np.float32)
        dxh = np.asarray(g.dxh, np.float64)[:, None] * np.ones((1, self.im))
        area = (dxh * float(g.dyh)).reshape(-1)
        dxc = np.sqrt(area).astype(np.float32)
        self.moved = moved
        if state is None:
            self.inputs = self._start_inputs(flat, lat, lon)
            if moved is not None:
                self.new, self.kept_new, self.kept_old = _shared_columns(self.jm, self.im, *moved["shift"])
                _lay_over(self.inputs, moved["held"]["inputs"], self.kept_new, self.kept_old)
        else:
            self.inputs = state["inputs"]
            self.receipt.update(state["receipt"])
        self.water, surf, stats = (self.inputs[k] for k in ("water", "surface", "statics"))
        zi = np.asarray(self._nominal_interfaces(), np.float64)
        start = ctx.start if isinstance(ctx.start, datetime) else datetime(2000, 1, 1)
        self.seams = []
        shared = None
        for a, b in self.tiles:
            w = self.width(a, b)
            s = seam.run_mpas_column_physics(
                physics=self.sel, n_levels=self.nz, n_columns=w, dt=self.dt,
                radiation_seconds=self.rad_s, surface_pbl_seconds=self.dt, start_time=start,
                latitude_deg=fill(lat, a, b, w), longitude_deg=fill(lon, a, b, w), terrain_height_m=fill(hgt, a, b, w),
                z_interface_nominal_m=zi, p_top_pa=float(g.pt), dx_m=float(np.median(dxc)),
                dx_column_m=fill(dxc, a, b, w), cell_area_m2=fill(area, a, b, w),
                surface={k: fill(v, a, b, w) for k, v in surf.items()},
                statics={k: fill(v, a, b, w) for k, v in stats.items()})
            if self.share and shared is not None:
                s._state._scratch = _SharedScratch(shared, s._state._scratch)
            self.seams.append(s)
            if shared is None:
                shared = s._state._scratch      # the first tile fills it on its first call
        self.species = self.seams[0].species
        self.receipt["species"] = list(self.species)
        indx = ctx.tables.get("indx") or {}
        wstart = int(indx.get("INDX_WATER_START", 4))
        self.extra = {n: wstart - 1 + p - 1 for n, p in EXTRA_SLOT.items() if n in self.species}
        self.first = state is None
        self.calls = 0
        if state is not None:
            for s, held in zip(self.seams, state["seams"]):
                s.restore_state(held)
            self.calls = int(state["calls"])
        self.receipt["build_s"] = round(time.time() - t0, 1)

    def _start_inputs(self, flat, lat, lon) -> dict:
        """Surface, soil and terrain statistics of every column, from the start's fields."""
        ctx, st, cp, g = self.ctx, self.ctx.st, self.cp, self.ctx.grid
        sm = flat(st["SM"])
        sice = flat(st["SICE"])
        water = (sm > 0.5) & (sice < 0.5)
        tsk = flat(st["TSKIN"]).astype(np.float32)
        tg = flat(st["TG"]).astype(np.float32)
        surf = dict(
            landmask=(~water).astype(np.float32), xland=np.where(water, 2.0, 1.0).astype(np.float32),
            tsk=tsk, tmn=tg, sst=flat(st["SST"]).astype(np.float32), xice=sice.astype(np.float32),
            ivgtyp=flat(st["IVGTYP"]).astype(np.int32), isltyp=flat(st["ISLTYP"]).astype(np.int32),
            vegfra=(100.0 * flat(st["VEGFRC"])).astype(np.float32), snow=flat(st["SNO"]).astype(np.float32),
            snow_depth=(flat(st["SI"]) * 1.0e-3).astype(np.float32),
            canwat=(1.0e3 * flat(st["CMC"])).astype(np.float32))
        stc = cp.asnumpy(st["STC"]).reshape(4, -1)
        smc = cp.asnumpy(st["SMC"]).reshape(4, -1)
        sh2o = cp.asnumpy(st["SH2O"]).reshape(4, -1)
        surf["soil_temperature"] = to_ruc(stc, tsk, tg)
        surf["soil_moisture"] = to_ruc(smc)
        surf["liquid_moisture"] = to_ruc(sh2o)
        hrrr = os.environ.get("NAMGPU_RUC_HRRR_SOIL", "").strip()
        if hrrr and int(self.sel.get("sf_surface_physics", 0)) == 3:
            self._hrrr_soil(surf, hrrr, lat, lon, water | (sice >= 0.5), tsk)
        else:
            self.receipt["ruc_soil_start"] = "start's four Noah layers remapped to nine RUC levels (TG at 8 m)"
        for k in ("soil_moisture", "liquid_moisture"):
            surf[k][:, water] = 1.0                     # WRF's value over water
        stats = {k: flat(st[v]).astype(np.float32) for k, v in LS_STATS.items()}
        ss = os.environ.get("NAMGPU_GSL_SS")
        if ss:
            z = np.load(ss)
            for k in SS_STATS:
                stats[k] = np.asarray(z[k], np.float32).reshape(-1)
            self.receipt["gsl_small_scale"] = ss
        else:
            # The twenty RRFS ugwp_oro_data statistics (large and small scale) built for this grid by the gwd-ugwp
            # lane's init_ugwp_oro (Rust, every core, cached per grid). It refuses (no zero-statistics fallback)
            # when its binary or terrain is missing.
            from namgpu.init import init_ugwp_oro as oro
            a20 = oro.build(g)
            for k, v in enumerate(oro.VARIABLES):
                stats[v.upper().replace("VAR2D", "VAR")] = np.ascontiguousarray(a20[k], np.float32).reshape(-1)
            self.receipt["gsl_small_scale"] = f"init_ugwp_oro ({oro.METHOD}): large + small scale, 20 statistics"
        return {"water": water, "surface": surf, "statics": stats}

    # ------------------------------------------------------------------ restarts
    def export_state(self) -> dict:
        """What the suite keeps between calls, as arrays and plain values: each tile's ArWen state (the driver's fields
        and held tendencies, soil, snow, turbulence, radiation rates, clocks), and the inputs its seams were built from.
        The arrays are the live ones on the card: the set's writer copies them in stream order, as the rest of the state."""
        return {"format": STATE_FORMAT, "suite": self.name, "selection": dict(self.sel), "columns": self.N,
                "tile_columns": self.size, "calls": self.calls, "inputs": self.inputs,
                "receipt": {k: v for k, v in self.receipt.items() if k not in ("suite", "selection", "tiles", "build_s")},
                "seams": [_live_state(s) for s in self.seams]}

    # ------------------------------------------------------------------ helpers
    def width(self, a, b):
        """The columns tile a..b runs with: every tile the first one's size when they share its work arrays."""
        return self.size if self.share else b - a

    def _hrrr_soil(self, surf, path, lat, lon, notland, tsk):
        """Every land point inside HRRR's grid takes HRRR's own nine-level TSOIL/SOILW (bilinear over HRRR land
        neighbours; level 0 stays the model skin), moisture capped at the RUC porosity of the point's class; with
        NAMGPU_RUC_SOIL_STATIC, those points also take HRRR's static soil classes (BNU), so HRRR's moisture is read
        against the classes HRRR cycled it with. The lsm-ruc lane's start (namgpu.init.ruc_hrrr_soil)."""
        from gpuwm.core import ruc as _ruc
        ht, hw, ok = _hrrr_sample(path, lat.astype(np.float64), lon.astype(np.float64))
        ok &= ~notland
        isl = surf["isltyp"].copy()
        scls = os.environ.get("NAMGPU_RUC_SOIL_STATIC", "").strip()
        if scls:
            sot = np.asarray(np.load(scls)["SOTYP"], np.int32).reshape(-1)
            use = ok & (sot > 0) & (sot != 14) & (surf["ivgtyp"] != 15)
            isl[use] = sot[use]
            surf["isltyp"] = isl
            self.receipt["ruc_soil_classes"] = f"HRRR static soil (BNU) at {int(use.sum())} points ({scls})"
        por = np.concatenate([[1.0], np.asarray(_ruc.load_ruc_parameters().soil.column("MAXSMC"), np.float32)])
        cap = por[np.clip(isl, 0, por.size - 1)]
        hw = np.minimum(hw, cap[None, :])
        before = float(surf["soil_moisture"][0][ok].mean()) if ok.any() else float("nan")
        for k, v in (("soil_temperature", ht), ("soil_moisture", hw), ("liquid_moisture", hw)):
            surf[k][:, ok] = v[:, ok]
        surf["soil_temperature"][0] = tsk                     # level 0 is the skin
        self.receipt["ruc_soil_start"] = (f"HRRR nine-level soil analysis at {int(ok.sum())} land points ({path}; "
                                          f"top-level moisture there {before:.3f} -> {float(hw[0][ok].mean()):.3f}); "
                                          "the rest remapped from the start (TG at 8 m)")

    def _nominal_interfaces(self):
        """Nominal interface heights (m) of the NMMB levels over standard sea-level pressure, bottom-up."""
        g = self.ctx.grid
        p = (np.asarray(g.sg2, np.float64) * (101325.0 - float(g.pt) - float(g.pdtop))
             + np.asarray(g.psg1, np.float64))[::-1]
        t0, l0 = 288.15, 0.0065
        z = np.where(p > 22632.1, t0 / l0 * (1.0 - (p / 101325.0) ** 0.190263),
                     11000.0 + 6341.62 * np.log(22632.1 / np.maximum(p, 1.0)))
        z[0] = 0.0
        return np.maximum.accumulate(z + np.arange(z.size) * 1e-3)

    def _flat3(self, a):
        return a.reshape(a.shape[0], self.N)

    def _tracer(self, slot):
        """TRACERS slot as a bottom-up (nz, N) view (writes go to the state)."""
        return self.ctx.st["TRACERS"][slot][::-1].reshape(self.nz, self.N)

    def _first_contact(self, col):
        """Species from the start's condensate (CW, F_ICE, F_RAIN), numbers from the masses with Thompson's own
        relations, aerosols from the Thompson-Eidhammer monthly climatology (the file WRF and RRFS read). Once; after a
        move of the nest for the new ground alone."""
        cp, st = self.cp, self.ctx.st
        new = None if self.moved is None else cp.asarray(self.new)

        def put(to, what):
            to[...] = what if new is None else cp.where(new, what, to)
        from gpuwm.ingest import wif_climatology as wif
        from gpuwm.ingest.handover_numbers import _thompson_number_per_kg as num
        f = self._flat3
        cw, fi, fr = f(st["CW"][::-1]), f(st["F_ICE"][::-1]), f(st["F_RAIN"][::-1])
        have = cp.abs(cp.stack([f(x) for x in (col.qc, col.qr, col.qi, col.qs, col.qg)]))
        have = float((have if new is None else have * new).max())
        self.receipt["start_species_max"] = have
        if have == 0.0 or (self.moved or {}).get("from_cw"):
            liq = cw * (1.0 - fi)
            put(f(col.qc), liq * (1.0 - fr))
            put(f(col.qr), liq * fr)
            put(f(col.qs), cw * fi)
            for x in (col.qi, col.qg) if new is not None else ():
                put(f(x), cp.float32(0.0))
            self.receipt["species_from"] = "the start's CW, F_ICE, F_RAIN"
        res = wif.acquire_wif_climatology(requested_by="woof-nam hrrrv5 suite (TEMPO aerosols)")
        clim = wif.load_wif_climatology(res.path)
        latd = np.degrees(cp.asnumpy(st["GLAT"])).astype(np.float64)
        lond = np.degrees(cp.asnumpy(st["GLON"])).astype(np.float64)
        lond = np.where(lond > 180.0, lond - 360.0, lond)
        pb = cp.asnumpy(col.p).astype(np.float32)
        phb = (cp.asnumpy(col.z8w) * G).astype(np.float32)
        w, wrec = wif.wif_fields_for_grid(clim, latd, lond, self.ctx.start.strftime("%Y-%m-%d_%H:%M:%S"), pb, phb)
        self.receipt["aerosol_ingest"] = {k: wrec.get(k) for k in ("schema", "engine", "temporal")}
        for n in ("nwfa", "nifa"):
            put(self._tracer(self.extra[n]), cp.asarray(np.asarray(w[n], np.float32).reshape(self.nz, self.N)))
        got = float(self.ctx.st["TRACERS"][self.extra["nwfa"]].max())
        if not got > 0.0:
            raise RuntimeError("phys-column-suite: DEFECT: the nwfa climatology did not reach TRACERS (view is a copy); "
                               "TEMPO would run with zero water-friendly aerosol")
        self.receipt["aerosol"] = f"Thompson-Eidhammer monthly climatology ({res.path}); TRACERS nwfa max {got:.4g}"
        rho = cp.asnumpy(1.0 / col.alt)
        t = cp.asnumpy(col.th / col.pii)
        for mass, number, kind in ((col.qr, col.nr, "rain"), (col.qi, col.ni, "ice")):
            q = cp.asnumpy(mass)
            put(f(number), f(cp.asarray(np.where(q > 1e-12, num(kind, q, rho, t), 0.0).astype(np.float32))))
        qc = cp.asnumpy(col.qc)
        nwfa = cp.asnumpy(self._tracer(self.extra["nwfa"])).reshape(qc.shape)
        xl = np.broadcast_to(np.where(self.water, 2.0, 1.0).astype(np.float32).reshape(qc.shape[1:]), qc.shape)
        nc = np.where(qc > 1e-12, num("cloud", qc, rho, t, nwfa=nwfa, xland=xl), 0.0).astype(np.float32)
        put(self._tracer(self.extra["nc"]), cp.asarray(nc.reshape(self.nz, self.N)))

    def _views(self, col):
        f = self._flat3
        v = {n: f(getattr(col, n)) for n in ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")}
        for n, slot in self.extra.items():
            v[n] = self._tracer(slot)
        return {n: v[n] for n in self.species}

    def _hist_due(self) -> bool:
        """True in the physics call that comes last before the next history write (it fills the reflectivity)."""
        c, n = self.ctx.cfg, int(self.ctx.ntimestep)
        own = getattr(self.ctx, "own_frames", None)      # a moving nest's own frames (nest/live_move.py)
        if own is not None and own(n, int(c.nphs)):
            return True
        sch = getattr(self.ctx, "outputs", None)
        if sch is not None:                      # the output schedule (namgpu/outputs.py), as driver._due("history")
            nxt = sch.next_due(n)
            return nxt is not None and nxt - n <= int(c.nphs)
        hs = max(1, round(float(c.raw.get("minutes_history", 60)) * 60.0 / float(c.dt)))
        return ((n // hs + 1) * hs) - n <= int(c.nphs)

    # ------------------------------------------------------------------ the call
    def run(self):
        cp, st = self.cp, self.ctx.st
        col = self.col.gather()
        if self.first:
            self._first_contact(col)
        f = self._flat3
        th, p, p8w, z8w, w8w = f(col.th), f(col.p), f(col.p8w), f(col.z8w), f(col.w8w)
        pii, u, v = f(col.pii), f(col.u), f(col.v)
        rho_d = 1.0 / f(col.alt)
        spc = self._views(col)
        inp = (th, u, v, p, p8w, z8w, w8w, rho_d, pii)
        if self.moved is not None:
            self._settle(inp, spc)
        refl_due = self._hist_due()
        rain = cp.zeros(self.N, cp.float32)
        sr = cp.zeros(self.N, cp.float32)
        snowp = cp.zeros(self.N, cp.float32)
        crain = cp.zeros(self.N, cp.float32)
        refl = cp.full((self.nz, self.N), -35.0, cp.float32) if refl_due else None
        for (a, b), s in zip(self.tiles, self.seams):
            sl, n_ = (slice(None), slice(a, b)), b - a
            th_t, u_t, v_t, sp, rec, rc = self._tile(s, a, b, inp, spc, refl_due)
            if rc is not None:
                crain[a:b] = rc[:n_]
            th[sl] = th_t[:, :n_]
            u[sl] = u_t[:, :n_]
            v[sl] = v_t[:, :n_]
            for n, x in sp.items():
                spc[n][sl] = x[:, :n_]
            rain[a:b] = rec["rainncv"].reshape(-1)[:n_]
            if "sr" in rec:
                sr[a:b] = rec["sr"].reshape(-1)[:n_]
            for k in ("snowncv", "graupelncv"):
                if k in rec:
                    snowp[a:b] += rec[k].reshape(-1)[:n_]
            if refl_due:
                refl[:, a:b] = rec["refl_10cm"][:, :n_]
        col.scatter()
        self._condensate(spc)
        self._precip(rain + crain, sr, snowp, crain)
        if refl is not None:
            st.add("REFL_10CM", (self.nz, self.jm, self.im))[...] = refl[::-1].reshape(self.nz, self.jm, self.im)
        self.first = False
        self.calls += 1
        dump = os.environ.get("NAMGPU_SUITE_DUMP")
        if dump and self.calls in {int(c) for c in os.environ.get("NAMGPU_SUITE_DUMP_CALLS", "1,10").split(",")}:
            self._dump(f"{dump}-call{self.calls}.npz")
        if self.calls in (1, 2) or self.calls % 72 == 0:     # host bookkeeping only, no device sync
            mp = cp.get_default_memory_pool()
            print(f"phys-column-suite: call {self.calls} (step {self.ctx.ntimestep}): pool used "
                  f"{mp.used_bytes() / 2**30:.2f} GiB, held {mp.total_bytes() / 2**30:.2f} GiB", flush=True)

    def _tile(self, s, a, b, inp, spc, refl_due, show=True):
        """One call of the suite for the columns a..b, on copies: (theta, u, v, species, phase 2's record, cumulus rain)."""
        cp, dt = self.cp, np.float32(self.dt)
        # The seam takes C-contiguous (nz, ncol) arrays: a column tile of an (nz, N) view is strided, and the
        # TRACERS views run top-down, so each tile works on contiguous copies that go back after phase 2.
        w_ = self.width(a, b)                    # a short last tile: its own columns, filled up to w_
        th_t, u_t, v_t, p_t, p8_t, z_t, w_t, r_t, pi_t = (fill(x, a, b, w_) for x in inp)
        sp = {n: fill(x, a, b, w_) for n, x in spc.items()}
        drv = s._driver
        rc0 = getattr(drv, "rainc", None)
        rc0 = None if rc0 is None else rc0.reshape(-1).copy()
        t1 = s.run_phase1(dt=self.dt, u=u_t, v=v_t, theta=th_t, pressure=p_t,
                          pressure_interface=p8_t, z_interface=z_t, w=w_t, rho_dry=r_t,
                          species=sp, exner=pi_t)
        rc = getattr(drv, "rainc", None)
        if rc is not None:                      # cumulus (GF) rain this call, mm: the bucket's change
            rc = rc.reshape(-1) - (rc0 if rc0 is not None else 0.0)
        th_t += dt * t1.dtheta
        u_t += dt * t1.du
        v_t += dt * t1.dv
        for n, r in (("qv", t1.dqv), ("qc", t1.dqc), ("qr", t1.dqr), ("qi", t1.dqi), ("qs", t1.dqs),
                     ("qg", t1.dqg)):
            if n in sp:
                sp[n] += dt * r
        for n, r in (t1.scalar_rates or {}).items():
            sp[n] += dt * r
        for n in sp:
            cp.maximum(sp[n], 0.0, out=sp[n])
        if show:
            self._surface(s, a, b)
        rec = s.run_phase2(theta=th_t, pressure=p_t, z_interface=z_t, w=w_t, rho_dry=r_t,
                           species=sp, refl_10cm_due=refl_due)
        return th_t, u_t, v_t, sp, rec, rc

    def _settle(self, inp, spc):
        """After a move of the nest, before the first call in the new window. The new ground has one call to itself, on
        copies of the air, so that it has its radiation, surface fluxes and turbulence; then every column both windows hold
        gets the state it had in the old one, word for word, and the clocks (steps, radiation) are the old window's. Until
        0.3.5 the whole window started anew at each move: soil, snow, turbulence, aerosols and numbers."""
        held = self.moved["held"]
        if len(self.tiles) == 1:        # the one tile of a whole window is the window's own arrays, which this call must not move
            inp, spc = tuple(x.copy() for x in inp[:3]) + tuple(inp[3:]), {n: x.copy() for n, x in spc.items()}
        for (a, b), s in zip(self.tiles, self.seams):
            # the first call of a domain that starts at this hour: its radiation has the sun of now, not the run's start
            s._step_index = int(held["seams"][0]["scalars"]["step_index"])
            s._state.domain_start_offset = float(np.float64(s._step_index) * np.float64(s._dt))
            self._tile(s, a, b, inp, spc, False, show=False)
            s._state.domain_start_offset = 0.0
        olds = [(a, min(self.N, a + int(held["tile_columns"]))) for a in range(0, self.N, int(held["tile_columns"]))]
        lives = [_live_state(s) for s in self.seams]
        for k in sorted(set().union(*(x["arrays"] for x in held["seams"]), *(x["arrays"] for x in lives))):
            _carry_array(k, [x["arrays"].get(k) for x in lives], self.tiles, [x["arrays"].get(k) for x in held["seams"]],
                         olds, int(held["tile_columns"]), self.size, self.kept_new, self.kept_old)
        for i, (s, live) in enumerate(zip(self.seams, lives)):
            s._restart_manifest = dict          # the arrays are in place: the clocks and counts alone
            try:
                s.restore_state({**live, "arrays": {}, "scalars": held["seams"][min(i, len(olds) - 1)]["scalars"]})
            finally:
                del s._restart_manifest
        self.calls = int(held["calls"])
        said = _carried_check(self, held, olds)
        self.receipt["moved"] = said
        print(f"phys-column-suite: the nest moved by {self.moved['shift']} cells (rows, columns): {said['kept_columns']} columns "
              f"go on with the state they had ({said['arrays']} arrays, {said['differing_words']} words differ), "
              f"{self.N - said['kept_columns']} columns of new ground start here", flush=True)
        self.moved = None

    def _dump(self, path):
        """Diagnostic only (NAMGPU_SUITE_DUMP): every 1-D/2-D driver field of every tile, one host copy, one file."""
        cp = self.cp
        out = {}
        for k in sorted(self.seams[0]._driver.fields):
            parts = []
            for (a, b), s in zip(self.tiles, self.seams):
                v = s._driver.fields.get(k)
                if v is None or not hasattr(v, "shape") or v.size == 0:
                    break
                parts.append(cp.asnumpy(v).reshape(v.shape[0] if v.ndim == 3 else 1, -1)[:, :b - a])
            else:
                try:
                    out[k] = np.concatenate(parts, axis=1)
                except ValueError:
                    pass
        out["_lat"] = np.degrees(cp.asnumpy(self.ctx.st["GLAT"])).reshape(-1)
        out["_lon"] = np.degrees(cp.asnumpy(self.ctx.st["GLON"])).reshape(-1)
        np.savez(path, **out)
        print(f"phys-column-suite: dumped {len(out)} driver fields to {path}", flush=True)

    def _put2(self, name, src, a, b):
        st = self.ctx.st
        if name not in st.fields:
            st.add(name, (self.jm, self.im))
        st[name].reshape(-1)[a:b] = src.reshape(-1)[:b - a]

    def _surface(self, s, a, b):
        cp = self.cp
        f = s._driver.fields
        q2 = f["q2"].reshape(-1)
        psfc = f["psfc"].reshape(-1)
        qs2 = q2 / (cp.float32(1.0) + q2)
        for nm, src in (("TSHLTR", f["th2"]), ("QSHLTR", qs2), ("PSHLTR", psfc), ("U10", f["u10"]),
                        ("V10", f["v10"]), ("TH10", f["th2"]), ("Q10", qs2)):
            self._put2(nm, src, a, b)
        tsk = f["tsk"].reshape(-1)
        self._put2("TSKIN", tsk, a, b)
        self._put2("THS", tsk * (cp.float32(1.0e5) / psfc) ** KAPPA, a, b)
        for nm, key in (("TWBS", "hfx"), ("QWBS", "lh")):    # NMMB: positive downward; ArWen: positive up
            if key in f:
                self._put2(nm, -f[key].reshape(-1), a, b)
        for nm, key in (("PBLH", "pblh"), ("USTAR", "ust"), ("SNO", "snow"),
                        ("SNOWC", "snowc"), ("Z0", "znt"), ("RLWIN", "glw"), ("RSWIN", "swdown"),
                        ("ALBEDO", "albedo"), ("EPSR", "emiss")):
            if key in f:
                self._put2(nm, f[key], a, b)
        if "snowh" in f:
            self._put2("SI", f["snowh"].reshape(-1) * cp.float32(1000.0), a, b)

    def _condensate(self, spc):
        """CW = total condensate, F_ICE = frozen share, F_RAIN = rain share of the liquid (what history reads)."""
        cp, st = self.cp, self.ctx.st
        qc, qr, qi, qs, qg = (spc[n] for n in ("qc", "qr", "qi", "qs", "qg"))
        liq = qc + qr
        ice = qi + qs + qg
        cw = liq + ice
        eps = cp.float32(1.0e-12)
        f = self._flat3
        f(st["CW"][::-1])[...] = cw
        f(st["F_ICE"][::-1])[...] = cp.where(cw > eps, ice / cp.maximum(cw, eps), 0.0)
        f(st["F_RAIN"][::-1])[...] = cp.where(liq > eps, qr / cp.maximum(liq, eps), 0.0)

    def _precip(self, rain_mm, sr, snow_mm, conv_mm=None):
        st = self.ctx.st
        m = (rain_mm * np.float32(1.0e-3)).reshape(self.jm, self.im)
        if conv_mm is not None and self.sel.get("cu_physics"):
            c = (conv_mm * np.float32(1.0e-3)).reshape(self.jm, self.im)
            for nm in ("CUPREC", "CUPREC_TOT"):
                if nm in st.fields:
                    st[nm][...] += c
        for nm in ("PREC", "ACPREC", "ACPREC_TOT", "SR", "ACSNOW"):
            if nm not in st.fields:
                st.add(nm, (self.jm, self.im))
        st["PREC"][...] = m
        st["ACPREC"][...] += m
        st["ACPREC_TOT"][...] += m
        st["SR"][...] = sr.reshape(self.jm, self.im)
        st["ACSNOW"][...] += snow_mm.reshape(self.jm, self.im)     # kg m-2, as Noah's ACSNOW


def _hrrr_sample(path, lat_deg, lon_deg):
    """HRRR nine-level TSOIL/SOILW at the points: bilinear over HRRR land neighbours on HRRR's Lambert grid.
    Returns (t [9, N], w [9, N], ok [N]). The lsm-ruc lane's sampler (phys_ruc_driver._hrrr_sample), host side, once."""
    z = np.load(path)
    R = float(z["radius"])
    phi1 = np.radians(float(z["latin1"]))
    lov = float(z["lov"])
    n = np.sin(phi1)
    F = np.cos(phi1) * np.tan(np.pi / 4 + phi1 / 2) ** n / n

    def xy(la, lo):
        rho = R * F / np.tan(np.pi / 4 + np.radians(la) / 2) ** n
        th = n * np.radians(((lo - lov + 180.0) % 360.0) - 180.0)
        return rho * np.sin(th), -rho * np.cos(th)

    x0, y0 = xy(float(z["lat1"]), float(z["lon1"]))
    x, y = xy(lat_deg, lon_deg)
    fi, fj = (x - x0) / float(z["dx"]), (y - y0) / float(z["dy"])
    land = np.asarray(z["land"]) > 0.5
    ny, nx = land.shape
    i0, j0 = np.floor(fi).astype(np.int64), np.floor(fj).astype(np.int64)
    inside = (i0 >= 0) & (j0 >= 0) & (i0 < nx - 1) & (j0 < ny - 1)
    i0c, j0c = np.clip(i0, 0, nx - 2), np.clip(j0, 0, ny - 2)
    ax, ay = (fi - i0c).astype(np.float32), (fj - j0c).astype(np.float32)
    tsoil, soilw = np.asarray(z["tsoil"]), np.asarray(z["soilw"])
    wsum = np.zeros(fi.shape, np.float32)
    tacc = np.zeros((9,) + fi.shape, np.float32)
    wacc = np.zeros_like(tacc)
    for dj, di, wgt in ((0, 0, (1 - ax) * (1 - ay)), (0, 1, ax * (1 - ay)), (1, 0, (1 - ax) * ay), (1, 1, ax * ay)):
        jj, ii = j0c + dj, i0c + di
        m = land[jj, ii].astype(np.float32) * wgt
        wsum += m
        tacc += tsoil[:, jj, ii] * m
        wacc += soilw[:, jj, ii] * m
    ok = inside & (wsum > 1e-3)
    d = np.where(ok, wsum, 1.0)
    return (tacc / d).astype(np.float32), (wacc / d).astype(np.float32), ok


def _shared_columns(jm, im, dj, di):
    """(new ground as a mask of the new window's columns, the columns both windows hold: in the new one, in the old one)."""
    from namgpu.nest import move
    both = move.masks(jm, im, dj, di)["overlap"].reshape(-1)
    new = np.flatnonzero(both)
    return ~both, new, new + dj * im + di


def _lay_over(fresh, old, new_i, old_i):
    """The per-column inputs of the shared columns as the old window had them (nested dicts of [..., columns])."""
    for k, v in fresh.items():
        if isinstance(v, dict):
            _lay_over(v, old[k], new_i, old_i)
        else:
            v = fresh[k] = np.array(v)
            v[..., new_i] = np.asarray(old[k])[..., old_i]


def _carry_array(key, news, tiles, olds, old_tiles, old_width, width, new_i, old_i):
    """One kept array of the suite, [..., columns] in tiles: the shared columns from the old window's, in place."""
    if any(x is None for x in news) or any(x is None for x in olds):
        raise RuntimeError(f"phys-column-suite: moving nest: {key} is held by one of the two windows only")
    if news[0].shape[-1:] != (width,) or olds[0].shape[-1:] != (old_width,):
        if width in news[0].shape or news[0].shape != olds[0].shape:
            raise RuntimeError(f"phys-column-suite: moving nest: {key} {news[0].shape} has no rule for its columns")
        for x, y in zip(news, olds):            # one for the whole window
            x[...] = _like(x, y)
        return
    whole = _joined(news[0], olds, old_tiles)
    for x, (a, b) in zip(news, tiles):
        i = np.flatnonzero((new_i >= a) & (new_i < b))
        x[..., _like(x, new_i[i] - a)] = whole[..., _like(x, old_i[i])]
        if x.shape[-1] > b - a:                 # the columns that fill up a short last tile are copies of its last one
            x[..., b - a:] = x[..., b - a - 1:b - a].copy()


def _like(x, y):
    """y where x lives (card or host)."""
    if type(x).__module__.split(".")[0] == "cupy":
        import cupy as cp
        return cp.asarray(y)
    return y.get() if hasattr(y, "get") else np.asarray(y)


def _joined(x, parts, tiles):
    parts = [_like(x, p)[..., :b - a] for p, (a, b) in zip(parts, tiles)]
    if len(parts) == 1:
        return parts[0]
    if type(x).__module__.split(".")[0] == "cupy":
        import cupy as cp
        return cp.concatenate(parts, axis=-1)
    return np.concatenate(parts, axis=-1)


def _carried_check(sc, held, olds) -> dict:
    """Every kept array of the new window, read back from the suite, against the old window's by rows and columns."""
    from namgpu.nest import move
    cp, (dj, di) = sc.cp, sc.moved["shift"]
    o_r, o_c, n_r, n_c = move.overlap(sc.jm, sc.im, dj, di)
    both = cp.asarray(move.masks(sc.jm, sc.im, dj, di)["overlap"][n_r, n_c])
    lives, n, bad = [_live_state(s)["arrays"] for s in sc.seams], 0, []
    for k, x in lives[0].items():
        if x.shape[-1:] != (sc.size,) or not hasattr(x, "get"):
            continue
        a = _joined(x, [y[k] for y in lives], sc.tiles).reshape(x.shape[:-1] + (sc.jm, sc.im))[..., n_r, n_c]
        b = _joined(x, [y["arrays"][k] for y in held["seams"]], olds).reshape(x.shape[:-1] + (sc.jm, sc.im))[..., o_r, o_c]
        u = {1: cp.uint8, 2: cp.uint16, 4: cp.uint32, 8: cp.uint64}[x.dtype.itemsize]
        bad.append(cp.count_nonzero((cp.ascontiguousarray(a).view(u) != cp.ascontiguousarray(b).view(u)) & both))
        n += 1
    return {"shift_dj_di": [int(dj), int(di)], "kept_columns": int(sc.kept_new.size), "arrays": n,
            "differing_words": int(cp.stack(bad).sum()) if bad else 0}


class _NoCopy:
    """cupy as ArWen's seam sees it while a set is taken, with the copies to the host left to the set's writer: on the
    12 km grid they are about 12 GiB, which the forecast would wait for."""

    def __init__(self, cp):
        self._cp = cp

    def __getattr__(self, name):
        return getattr(self._cp, name)

    @staticmethod
    def asnumpy(a, *_, **__):
        return a


def _live_state(s) -> dict:
    cp = s._cp
    s._cp = _NoCopy(cp)
    try:
        return s.export_state()
    finally:
        s._cp = cp


class _SharedScratch(dict):
    """A tile's scratch dict that hands out the first tile's per-call work arrays (MYNN's *_work, *_stage,
    *_level2, ... buffers, rewritten on every call) and keeps everything else (the microphysics surface
    accumulators mp_rainnc/..., anything a scheme carries between calls) the tile's own."""

    OWN_PREFIXES = ("mp_",)

    def __init__(self, shared, own):
        super().__init__(own)
        self._shared = shared

    def get(self, key, default=None):
        if key in self:
            return dict.__getitem__(self, key)
        if not key.startswith(self.OWN_PREFIXES) and key in self._shared:
            return self._shared[key]
        return default


def export(ctx) -> dict | None:
    """The suite's own state for a restart set: None when no suite has run (a set not yet built upon keeps its own)."""
    sc = ctx.tables.get("suite_column")
    return ctx.tables.get(STATE) if sc is None else sc.export_state()


def leave(ctx) -> tuple:
    """What a moving nest's window leaves its successor: (the suite's state, rows and columns it already is behind)."""
    m = ctx.tables.get(MOVED)
    return (export(ctx), 0, 0) if m is None else (m["held"], *m["shift"])


def hand_over(ctx, held: dict | None, dj: int, di: int, from_cw: bool) -> str:
    """A moving nest: `held` (export of the old window, or its restart set's) for the window ctx, dj rows and di columns
    further. The suite's first call in the new window takes it (SuiteColumn._settle). from_cw: the new ground's air came from
    the parent, which gives total condensate alone. Returns "" or one line that says what starts anew."""
    from namgpu.physics import suites
    name = suites.selected(ctx.cfg.raw)
    if suites.row(name).get("plan", "base") == "base":
        return ""
    if held is None or held.get("suite") != name or held.get("format") != STATE_FORMAT:
        return (f"the {name} physics starts its own state anew in the moved nest: what the last window left "
                f"{'does not hold it' if held is None else 'is of ' + str(held.get('suite'))}")
    ctx.tables[MOVED] = {"held": held, "shift": (int(dj), int(di)), "from_cw": bool(from_cw)}
    return ""


def adopt(ctx, name: str) -> str:
    """After a restart set is loaded, before the first step: "" when the set holds the state of the suite this run uses
    (or the suite keeps none here), else one line that says what starts anew."""
    from namgpu.physics import suites
    held = ctx.tables.get(STATE)
    if held is not None and (held.get("suite") != name or held.get("format") != STATE_FORMAT):
        del ctx.tables[STATE]
        why = f"the restart set holds the state of {held.get('suite')} (format {held.get('format')})"
    elif held is None:
        why = "the restart set does not hold it (woof-nam 0.3.4 and older left it out)"
    else:
        return ""
    if suites.row(name).get("plan", "base") == "base":
        return ""
    return (f"the {name} physics starts its own state anew here: {why}. Soil, snow, turbulence, aerosols and the droplet, "
            "rain and ice numbers do not go on from the first run, so this forecast differs from one that was not stopped")


def run(ctx):
    if getattr(ctx, "filter_active", False):
        return
    sc = ctx.tables.get("suite_column")
    if sc is None:
        sc = ctx.tables["suite_column"] = SuiteColumn(ctx, ctx.tables.get(STATE), ctx.tables.pop(MOVED, None))
        ctx.tables.pop(STATE, None)
        print(f"phys-column-suite: {sc.name}: {sc.receipt['tiles']} built in {sc.receipt['build_s']} s; "
              f"species {sc.receipt['species']}; small-scale drag: {sc.receipt['gsl_small_scale']}", flush=True)
    if ctx.stream is not None:
        with ctx.stream:
            sc.run()
    else:
        sc.run()
