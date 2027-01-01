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
and tendencies, per tile. In compact mode the default tile limit is 32,768. A single adapter gathers
and returns each tile in turn, delaying the wind stencil to the end. The suite's vertical arrays share device
storage across tiles. Each tile has a private copy of its persistent data in pinned memory.
NAMGPU_COMPACT_REPORT selects a JSON path for the first call's allocation inventory.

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

Radiation shading (rad_shade: anvils and hills between a cell and the sun) looks at neighbours, which a tile of columns
does not have: _Shade hands each tile its part of what one pass over the whole window gave.

Not in the TDFI: while the filter runs (ctx.filter_active) the unit does nothing (adiabatic filter), because
the filter rewinds the NMMB state but not the schemes' own column state.
"""
from __future__ import annotations

import contextlib
import inspect
import os
import time
from datetime import datetime

import numpy as np

from namgpu import devmem, kernels

UNIT_ID = "phys-column-suite"
BRIDGE = "suite_column_bridge"     # namgpu/kernels: the arithmetic between the halves of a call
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


def start_is_dry(most: float, start_water: bool) -> bool:
    """True when the species hold no water at the first call (`most`: the largest value of them all), so that the start's cloud,
    rain and snow are still to be taken from CW, F_ICE and F_RAIN.
    THE BREAKAGE THIS PREVENTS (30 Dec 2026): the digital filter advects the empty species and leaves the advection's floor,
    1e-20, in them. It was taken for water, and a start from HRRR lost all its cloud, rain and snow in the first step
    (960 km, 18Z 21 May 2024: 1,540 cells over 35 dBZ at the start, none after 5 minutes)."""
    from namgpu.steps.drv_tracer_index import EMPTY_SPECIES  # noqa: PLC0415
    return most <= (EMPTY_SPECIES if start_water else 0.0)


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
        from namgpu.physics.suite_storage import TileStore
        from namgpu.state import compact_on

        t0 = time.time()
        self.cp, self.ctx = cp, ctx
        cfg, g, st = ctx.cfg, ctx.grid, ctx.st
        self.name = suites.selected(cfg.raw)
        self.row = suites.row(self.name)
        self.sel = dict(self.row["arwen_selection"])
        from namgpu import config as _config
        slab = getattr(ctx, "slab", None)
        why = _config.suite_parts_refusal(cfg, 1 if slab is None else int(slab.nranks))
        if why:
            raise RuntimeError(f"suite-column: {why}")
        self.sel.update(_config.suite_parts(cfg.raw))
        self.start_water = _config.start_water(cfg.raw)
        self.start_soil_levels = _config.start_soil_levels(cfg.raw)
        self.plus = _arwen_plus(self.row.get("arwen_plus") if _fast_forms(self.row) else None)
        self.wet_hail = bool(self.sel.get("wet_hail", False))
        self.im, self.jm, self.nz = int(g.im), int(g.jm), int(g.lm)
        self.N = self.im * self.jm
        self.dt = float(np.float32(cfg.dt) * np.float32(cfg.nphs))
        rad_s = float(cfg.dt) * float(max(int(cfg.nrads), int(cfg.nphs)))
        self.rad_s = self.dt * max(1, round(rad_s / self.dt))
        self.receipt = {"suite": self.name, "selection": self.sel, "dt_phys": self.dt, "radiation_s": self.rad_s,
                        "declared": list(self.row.get("declared", ()))}
        # A moved window needs all columns at once for _settle. Other windows can
        # stream through one adapter and one set of scheme allocations.
        self.share = os.environ.get("NAMGPU_SUITE_SHARE", "1") != "0"
        compact = compact_on() and self.share and moved is None
        tile = int(os.environ.get("NAMGPU_SUITE_TILE", "32768" if compact else "100000"))
        if tile <= 0:
            raise ValueError("NAMGPU_SUITE_TILE must be positive")
        nt = max(1, -(-self.N // tile))
        size = -(-self.N // nt)
        if state is not None:
            size = int(state["tile_columns"])       # each tile's state is stored as it ran
        self.tiles = [(a, min(self.N, a + size)) for a in range(0, self.N, size)]
        self.compact = compact and size < self.N
        self.unrecorded = _more_tiles_than_records(self.sel, len(self.tiles))
        self.size = size
        self._initial = None
        self.col = ArwenColumn(
            ctx, read=("p", "p8w", "th", "pii", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr",
                       "u", "v", "w8w", "z8w", "alt"),
            write=("th", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "u", "v"), name=self.name,
            columns=size if self.compact else None)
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
        # the one spacing of the domain: of all its rows, so that every card has the same
        rows = np.asarray(getattr(g, "dxh_domain", g.dxh), np.float64)
        dx_one = float(np.median(np.sqrt(rows * float(g.dyh)).astype(np.float32)))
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
        self.stores = []
        blocks = {}
        shared = None
        for a, b in self.tiles:
            w = self.width(a, b)
            store = TileStore(cp, w, self.nz) if self.compact else None
            with self.plus(), store.build(blocks) if store else contextlib.nullcontext():
                s = seam.run_mpas_column_physics(
                    physics=self.sel, n_levels=self.nz, n_columns=w, dt=self.dt,
                    radiation_seconds=self.rad_s, surface_pbl_seconds=self.dt, start_time=start,
                    latitude_deg=fill(lat, a, b, w), longitude_deg=fill(lon, a, b, w), terrain_height_m=fill(hgt, a, b, w),
                    z_interface_nominal_m=zi, p_top_pa=float(g.pt), dx_m=dx_one,
                    dx_column_m=fill(dxc, a, b, w), cell_area_m2=fill(area, a, b, w),
                    surface={k: fill(v, a, b, w) for k, v in surf.items()},
                    statics={k: fill(v, a, b, w) for k, v in stats.items()})
            if self.share and shared is not None:
                s._state._scratch = _SharedScratch(shared, s._state._scratch, compact=self.compact)
            if store:
                if self.seams:
                    s._scalar_out = self.seams[0]._scalar_out  # rewritten by each phase one
                store.bind(s, keep_outputs=bool(state is not None or getattr(ctx, "restart_writer", None) is not None
                                                or os.environ.get("NAMGPU_SUITE_DUMP")))
            self.stores.append(store)
            self.seams.append(s)
            if shared is None:
                shared = s._state._scratch      # the first tile fills it on its first call
        self.species = self.seams[0].species
        self.arena = 0          # bytes of the schemes' borrowed work memory, as the last call left it (_arena_for_the_call)
        # what phase 2 may leave out without a word of the forecast changed, where gpuwm offers it
        self.lean = "eff_due" in inspect.signature(self.seams[0].run_phase2).parameters
        self._shadows = self._air = None
        if self.sel.get("rad_shade"):
            self._shade_window(lat, lon, hgt)
        self.receipt["species"] = list(self.species)
        indx = ctx.tables.get("indx") or {}
        wstart = int(indx.get("INDX_WATER_START", 4))
        self.extra = {n: wstart - 1 + p - 1 for n, p in EXTRA_SLOT.items() if n in self.species}
        if self.wet_hail and not {"ng", "volg"} <= set(self.extra):
            raise RuntimeError(f"suite-column: wet_hail needs the number and volume of hail; {self.name} carries {sorted(self.extra)}")
        self.first = state is None
        self.calls = 0
        self.unmade = True                      # no call yet in this process, also after a restart
        if state is not None:
            for s, store, held in zip(self.seams, self.stores, state["seams"]):
                with store.active(s, restoring=True) if store else contextlib.nullcontext():
                    s.restore_state(held)
            self.calls = int(state["calls"])
        if self.compact:
            cp.cuda.get_current_stream().synchronize()  # constructors and forecast may use different streams
            live = {ptr: size for store in self.stores for ptr, (_, size) in store.slots.items()}
            self.receipt["tiles"].update(
                shared_device_bytes=sum(live.values()),
                private_host_bytes=sum(store.host_bytes for store in self.stores),
                read_bytes=sum(size for store in self.stores for _, _, size in store.load),
                write_bytes=sum(size for store in self.stores for _, _, size in store.save),
                adapter_bytes=self.col.nbytes())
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
        from namgpu import config as _config
        from namgpu.init import ruc_water
        if _config.start_soil_rescaled(ctx.cfg.raw):
            given = ctx.tables.get(ruc_water.TABLE)
            self.receipt["start_soil_rescaled"] = given is not None
            if given is None:
                print("phys-column-suite: this start holds no soil water placed on RUC's soils (a parent run's, or made before "
                      "0.3.6): RUC starts from its water as it is", flush=True)
            else:
                smc, sh2o = ruc_water.lay(smc, sh2o, water | (sice >= 0.5), np.asarray(given, np.float32).reshape(4, -1))
        surf["soil_temperature"] = to_ruc(stc, tsk, tg)
        surf["soil_moisture"] = to_ruc(smc)
        surf["liquid_moisture"] = to_ruc(sh2o)
        hrrr = os.environ.get("NAMGPU_RUC_HRRR_SOIL", "").strip()
        if hrrr and int(self.sel.get("sf_surface_physics", 0)) == 3:
            self._hrrr_soil(surf, hrrr, lat, lon, water | (sice >= 0.5), tsk)
        elif self.start_soil_levels == 9 and self.moved is None and ctx.tables.get("ruc_soil") is not None:
            self._source_soil(surf, ctx.tables["ruc_soil"], water | (sice >= 0.5), tsk)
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

    # ------------------------------------------------------------------ radiation shading
    def _shade_window(self, lat, lon, hgt):
        from gpuwm.core.rad_shade import RadShadeCoupler
        jm, im = self.jm, self.im
        self._window = RadShadeCoupler(
            start_time=self.seams[0]._driver.rad_shade.start_time, latitude=lat.reshape(jm, im), longitude=lon.reshape(jm, im),
            shape=(jm, im), anvil_hops=self.sel["rad_shade_anvil_hops"], terrain=self.sel["rad_shade_terrain"],
            mode=self.sel["rad_shade_mode"])
        self._ground = self.cp.asarray(hgt).reshape(jm, im)
        for (a, b), s in zip(self.tiles, self.seams):
            s._driver.rad_shade = _Shade(self, s._driver.rad_shade, a, b, self.width(a, b))

    def shadows(self, state, cfg) -> dict:
        """What stands between each cell of the window and the sun of this radiation call: made by the first tile that asks,
        from the air as the call found it, and the same for every tile."""
        if self._shadows is None:
            from gpuwm.core.rad_shade import _sun_words
            from gpuwm.core.swint import calendar_scalars
            if self.compact:
                # First tile, before any scatter. Only the fields used for shading
                # need a full snapshot, and only on a radiation step.
                from namgpu.physics.arwen_adapter import ArwenColumn
                names = ("qv", "qc", "qi", "qs", "qg")
                saved = self._initial or {}
                col = ArwenColumn(self.ctx, read=("z8w", "alt", *(n for n in names if n not in saved))).gather()
                z8w, rho_d = self._flat3(col.z8w), 1.0 / self._flat3(col.alt)
                spc = {n: saved[n] if n in saved else self._flat3(col.a[n]) for n in names}
                self.receipt["tiles"]["shading_adapter_bytes"] = col.nbytes()
                del col
            else:
                z8w, rho_d, spc = self._air
            start, now = self._window.start_time, float(state.elapsed_seconds)
            how = str(getattr(cfg, "solar_generation", "wrf_480"))
            julian, minutes, gmt = calendar_scalars(start, now, generation=how)
            julian, minutes, declin = _sun_words(float(julian), float(minutes), start, now, how)     # the radiation's own sun
            self._shadows = self._window.compute_factors(
                ht_2d=self._ground, z_interface=z8w, rho=(self.cp.float32(1.0) + spc["qv"]) * rho_d,
                qc=spc["qc"], qi=spc["qi"], qs=spc["qs"], qg=spc["qg"], julian=float(julian), xtime_min=float(minutes),
                gmt=float(gmt), radt_min=float(cfg.radt), declin=float(declin))
        return self._shadows

    # ------------------------------------------------------------------ restarts
    def export_state(self) -> dict:
        """What the suite keeps between calls, as arrays and plain values: each tile's ArWen state (the driver's fields
        and held tendencies, soil, snow, turbulence, radiation rates, clocks), and the inputs its seams were built from.
        The arrays are the live ones on the card: the set's writer copies them in stream order, as the rest of the state."""
        return {"format": STATE_FORMAT, "suite": self.name, "selection": dict(self.sel), "columns": self.N,
                "tile_columns": self.size, "calls": self.calls, "inputs": self.inputs,
                "receipt": {k: v for k, v in self.receipt.items() if k not in ("suite", "selection", "tiles", "build_s")},
                "seams": [_live_state(s, store) for s, store in zip(self.seams, self.stores)]}

    # ------------------------------------------------------------------ helpers
    def width(self, a, b):
        """The columns tile a..b runs with: every tile the first one's size when they share its work arrays."""
        return self.size if self.share else b - a

    def _source_soil(self, surf, levels, notland, tsk):
        """Land takes the start source's own nine RUC levels (namgpu.init.gfs_start.ruc_levels), moisture capped at the RUC
        porosity of the point's class, by the source's share of the point: the remapped layers stand outside its grid."""
        from gpuwm.core import ruc as _ruc
        por = np.concatenate([[1.0], np.asarray(_ruc.load_ruc_parameters().soil.column("MAXSMC"), np.float32)]).astype(np.float32)
        t, w = (np.asarray(levels[k], np.float32).reshape(len(RUC_DEPTHS), -1) for k in ("temperature", "moisture"))
        w = np.clip(w, 0.0, por[np.clip(surf["isltyp"], 0, por.size - 1)][None, :])
        share = np.where(notland, 0.0, np.asarray(levels["share"], np.float32).reshape(-1)).astype(np.float32)
        on = share > 0.0
        before = float(surf["soil_moisture"][0][on].mean()) if on.any() else float("nan")
        for k, v in (("soil_temperature", t), ("soil_moisture", w), ("liquid_moisture", w)):
            surf[k][:, on] = share[on] * v[:, on] + (1.0 - share[on]) * surf[k][:, on]
        surf["soil_temperature"][0] = tsk                     # level 0 is the skin
        now = float(surf["soil_moisture"][0][on].mean()) if on.any() else float("nan")
        self.receipt["ruc_soil_start"] = (f"the nine soil levels of the {levels['source']} start at {int(on.sum())} land points "
                                          f"(moisture of the surface there {before:.3f} -> {now:.3f} m3/m3)")
        print(f"phys-column-suite: RUC soil from {self.receipt['ruc_soil_start']}", flush=True)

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

        def peak(x):
            y = cp.abs(f(x))
            return (y if new is None else y * new).max()

        have = float(cp.stack([peak(x) for x in (col.qc, col.qr, col.qi, col.qs, col.qg)]).max())
        self.receipt["start_species_max"] = have
        from_cw = start_is_dry(have, self.start_water) or (self.moved or {}).get("from_cw")
        if from_cw:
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
        nwfa = (np.asarray(w["nwfa"], np.float32) if self.compact and new is None else
                cp.asnumpy(self._tracer(self.extra["nwfa"]))).reshape(qc.shape)
        xl = np.broadcast_to(np.where(self.water, 2.0, 1.0).astype(np.float32).reshape(qc.shape[1:]), qc.shape)
        nc = np.where(qc > 1e-12, num("cloud", qc, rho, t, nwfa=nwfa, xland=xl), 0.0).astype(np.float32)
        put(self._tracer(self.extra["nc"]), cp.asarray(nc.reshape(self.nz, self.N)))
        return from_cw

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
    def _gather_window(self):
        col = self.col.gather()
        if self.first:
            self._first_contact(col)
        f = self._flat3
        th, p, p8w, z8w, w8w = f(col.th), f(col.p), f(col.p8w), f(col.z8w), f(col.w8w)
        pii, u, v = f(col.pii), f(col.u), f(col.v)
        rho_d = 1.0 / f(col.alt)
        spc = self._views(col)
        inp = (th, u, v, p, p8w, z8w, w8w, rho_d, pii)
        self._air, self._shadows = (z8w, rho_d, spc), None
        if self.moved is not None:
            self._settle(inp, spc)
            self._shadows = None
        return inp, spc

    def _start_tiles(self):
        # Aerosol interpolation and the dry-start decision use the entire
        # domain. Keep only the species they initialized. Each tile snapshots
        # the original tracers before it takes these new values.
        from namgpu.physics.arwen_adapter import ArwenColumn
        names = ("qc", "qr", "qi", "qs", "qg", "ni", "nr")
        col = ArwenColumn(self.ctx, read=("p", "z8w", "th", "pii", "alt", *names)).gather()
        from_cw = self._first_contact(col)
        changed = ("nr", "ni")
        if from_cw:
            changed += ("qc", "qr", "qs")
        self._initial = {n: self._flat3(col.a[n]) for n in changed}
        self.receipt["tiles"].update(initial_adapter_bytes=col.nbytes(),
                                     initial_species_bytes=sum(x.nbytes for x in self._initial.values()))

    def _stream_tile(self, s, a, b, refl_due):
        col = self.col.gather(a)
        width = self.size

        def field(name):
            return col.a[name].reshape(-1, width)

        if self._initial is not None:
            for n, values in self._initial.items():
                field(n)[...] = fill(values, a, b, width)
        inp = (field("th"), field("u"), field("v"), field("p"), field("p8w"), field("z8w"),
               field("w8w"), 1.0 / field("alt"), field("pii"))
        sp = {n: fill(self._tracer(self.extra[n]), a, b, width) if n in self.extra else field(n)
              for n in self.species}
        rec, rc = self._advance(s, a, b, inp, sp, refl_due)
        for n, slot in self.extra.items():
            self._tracer(slot)[:, a:b] = sp[n][:, :b - a]
        col.scatter()
        self._condensate(sp, first=a)
        return rec, rc

    def run(self):
        cp, st = self.cp, self.ctx.st
        fresh = self.first and self.moved is None
        if self.compact:
            self._shadows = None
            if self.first:
                self._start_tiles()
        else:
            inp, spc = self._gather_window()
            th, u, v = inp[:3]
        refl_due = self._hist_due()
        rain = cp.zeros(self.N, cp.float32)
        sr = cp.zeros(self.N, cp.float32)
        snowp = cp.zeros(self.N, cp.float32)
        crain = cp.zeros(self.N, cp.float32)
        # the largest hail of the column goes with the reflectivity: made in the call before a history write
        hail_mm = cp.zeros(self.N, cp.float32) if self.wet_hail and refl_due else None
        refl = None
        if refl_due and self.compact:
            # Every tile returns every level and real column on a history call.
            refl = self._flat3(st.add("REFL_10CM", (self.nz, self.jm, self.im))[::-1])
        elif refl_due:
            refl = cp.full((self.nz, self.N), -35.0, cp.float32)
        for (a, b), s, store in zip(self.tiles, self.seams, self.stores):
            n_ = b - a
            if store:
                with store.active(s):
                    rec, rc = self._stream_tile(s, a, b, refl_due)
            else:
                th_t, u_t, v_t, sp, rec, rc = self._tile(s, a, b, inp, spc, refl_due)
                for to, x in ((th, th_t), (u, u_t), (v, v_t), *((spc[n], x) for n, x in sp.items())):
                    if x.data.ptr != to.data.ptr:          # one tile works on the window's own arrays
                        to[:, a:b] = x[:, :n_]
            if rc is not None:
                crain[a:b] = rc[:n_]
            rain[a:b] = rec["rainncv"].reshape(-1)[:n_]
            if "sr" in rec:
                sr[a:b] = rec["sr"].reshape(-1)[:n_]
            for k in ("snowncv", "graupelncv"):
                if k in rec:
                    snowp[a:b] += rec[k].reshape(-1)[:n_]
            if hail_mm is not None:
                hail_mm[a:b] = rec["max_hail_diameter_column"].reshape(-1)[:n_]
            if refl_due:
                refl[:, a:b] = rec["refl_10cm"][:, :n_]
        self._initial = self._air = None
        if not self.compact:
            self.col.scatter()
            self._condensate(spc)
        self._precip(rain + crain, sr, snowp, crain)
        if hail_mm is not None:
            st.add("MAX_HAIL_DIAM", (self.jm, self.im))[...] = (hail_mm * np.float32(1.0e-3)).reshape(self.jm, self.im)
        if refl is not None and not self.compact:
            st.add("REFL_10CM", (self.nz, self.jm, self.im))[...] = refl[::-1].reshape(self.nz, self.jm, self.im)
        if fresh and self.start_water and "TRACERS_PREV" in st.fields:
            ix = self.ctx.tables["indx"]           # the species' time before, which the advection reads, was still empty
            for k in range(int(ix["INDX_WATER_START"]) - 1, int(ix["INDX_WATER_END"])):
                st["TRACERS_PREV"][k] = cp.sqrt(cp.maximum(st["TRACERS"][k], np.float32(0.0)))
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
        # The seam takes C-contiguous (nz, ncol) arrays: a column tile of an (nz, N) view is strided, and the
        # TRACERS views run top-down, so each tile works on contiguous copies that go back after phase 2.
        w_ = self.width(a, b)                    # a short last tile: its own columns, filled up to w_
        fields = tuple(fill(x, a, b, w_) for x in inp)
        sp = {n: fill(x, a, b, w_) for n, x in spc.items()}
        rec, rc = self._advance(s, a, b, fields, sp, refl_due, show)
        return *fields[:3], sp, rec, rc

    def _advance(self, s, a, b, fields, sp, refl_due, show=True):
        dt = np.float32(self.dt)
        th_t, u_t, v_t, p_t, p8_t, z_t, w_t, r_t, pi_t = fields
        drv = s._driver
        rc0 = getattr(drv, "rainc", None)
        rc0 = None if rc0 is None else rc0.reshape(-1).copy()
        with self.plus():
            t1 = s.run_phase1(dt=self.dt, u=u_t, v=v_t, theta=th_t, pressure=p_t,
                              pressure_interface=p8_t, z_interface=z_t, w=w_t, rho_dry=r_t,
                              species=sp, exner=pi_t)
        rc = getattr(drv, "rainc", None)
        if rc is not None:                      # cumulus (GF) rain this call, mm: the bucket's change
            rc = rc.reshape(-1) - (rc0 if rc0 is not None else 0.0)
        self._forced(th_t, u_t, v_t, sp, t1, dt)
        if show:
            self._surface(s, a, b)
            if refl_due:
                self._soil(s._driver.fields, a, b)
        lean = {}
        if self.lean:
            # w, pressure, heights and density are the arrays phase 1 took. The cloud radii are read by radiation alone:
            # made in the call before it runs, and for the new ground of a moved nest, which radiation may read next. The
            # radar stage of wet_hail goes with the reflectivity.
            lean = {"reuse_phase1_geom": True, "radar_only_on_refl_due": True,
                    "eff_due": not show or bool(drv.radiation_is_due(s._cfg, _next_step(s)))}
        with self.plus(), _without_records(self.unrecorded):
            rec = s.run_phase2(theta=th_t, pressure=p_t, z_interface=z_t, w=w_t, rho_dry=r_t,
                               species=sp, refl_10cm_due=refl_due, **lean)
        return rec, rc

    def _forced(self, th, u, v, sp, t1, dt):
        """Phase 1's rates onto theta, the wind and the species, which then stay at or above zero."""
        cp, dt = self.cp, np.float32(dt)
        rates = [("qv", t1.dqv), ("qc", t1.dqc), ("qr", t1.dqr), ("qi", t1.dqi), ("qs", t1.dqs), ("qg", t1.dqg)]
        rates = [(n, r) for n, r in rates if n in sp] + list((t1.scalar_rates or {}).items())
        one = dict(rates)
        if (kernels.fast_kernels() and kernels.LAUNCH_HOOK is None and len(one) == len(rates)
                and all(_plain(x, th.size) for x in (th, u, v, t1.dtheta, t1.du, t1.dv, *sp.values(), *one.values()))):
            grid, n = ((th.size + 255) // 256,), np.int64(th.size)
            kernels.get(BRIDGE, "suite_add3")(grid, (256,), (th, t1.dtheta, u, t1.du, v, t1.dv, dt, n))
            ptr = np.array([[x.data.ptr for x in sp.values()], [one[k].data.ptr if k in one else 0 for k in sp]], np.uint64)
            ptr = cp.asarray(ptr)
            kernels.get(BRIDGE, "suite_species")(grid, (256,), (ptr[0], ptr[1], np.int32(len(sp)), dt, n))
            return
        th += dt * t1.dtheta
        u += dt * t1.du
        v += dt * t1.dv
        for n, r in rates:
            sp[n] += dt * r
        for n in sp:
            cp.maximum(sp[n], 0.0, out=sp[n])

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
            for (a, b), s, store in zip(self.tiles, self.seams, self.stores):
                v = s._driver.fields.get(k)
                if v is None or not hasattr(v, "shape") or v.size == 0:
                    break
                if store:
                    v = store.view(v)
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

    def _soil(self, f, a, b):
        """The NAM's four soil layers and canopy water from RUC's, over land, in the call before a history write.
        THE DEFECT THIS MENDS (until 0.3.5): TSLB, SMOIS, SH2O and CANWAT stood at the start's values through the whole
        forecast, in the soil maps and in the start of a nest inside this run."""
        from namgpu import config
        from namgpu.physics.ruc.phys_ruc_driver import NZ, _layer_weights
        if config.as_release() or "smois" not in f or f["smois"].shape[0] != NZ:
            return
        cp, st, n = self.cp, self.ctx.st, b - a
        land = st["SM"].reshape(-1)[a:b] < 0.5
        weights = _layer_weights()
        for key, to in (("smois", "SMC"), ("tslb", "STC"), ("sh2o", "SH2O")):
            levels, layers = f[key].reshape(NZ, -1)[:, :n], st[to].reshape(4, -1)
            for k in range(4):
                mean = sum(np.float32(w) * levels[i] for i, w in enumerate(weights[k]) if w)
                layers[k, a:b] = cp.where(land, mean, layers[k, a:b])
        if "canwat" in f:                       # RUC: mm; the NAM: m
            held = st["CMC"].reshape(-1)
            held[a:b] = cp.where(land, f["canwat"].reshape(-1)[:n] * np.float32(1.0e-3), held[a:b])

    def _condensate(self, spc, first=0):
        """CW = total condensate, F_ICE = frozen share, F_RAIN = rain share of the liquid (what history reads)."""
        cp, st = self.cp, self.ctx.st
        qc, qr, qi, qs, qg = (spc[n] for n in ("qc", "qr", "qi", "qs", "qg"))
        to = (st["CW"], st["F_ICE"], st["F_RAIN"])
        width = qc.shape[1]
        if (kernels.fast_kernels() and kernels.LAUNCH_HOOK is None
                and all(_plain(x, self.nz * width) for x in (qc, qr, qi, qs, qg))
                and all(_plain(x, self.nz * self.N) for x in to)):
            kernels.get(BRIDGE, "suite_condensate")(
                ((self.nz * width + 255) // 256,), (256,), (qc, qr, qi, qs, qg, *to, np.int32(self.nz),
                                                           np.int32(self.N), np.int32(first), np.int32(width)))
            return
        count = min(width, self.N - first)
        qc, qr, qi, qs, qg = (x[:, :count] for x in (qc, qr, qi, qs, qg))
        liq = qc + qr
        ice = qi + qs + qg
        cw = liq + ice
        eps = cp.float32(1.0e-12)
        f = self._flat3
        f(st["CW"][::-1])[:, first:first + count] = cw
        f(st["F_ICE"][::-1])[:, first:first + count] = cp.where(cw > eps, ice / cp.maximum(cw, eps), 0.0)
        f(st["F_RAIN"][::-1])[:, first:first + count] = cp.where(liq > eps, qr / cp.maximum(liq, eps), 0.0)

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


def _plain(x, n) -> bool:
    """x is n binary32 words in a row on the card."""
    return x.dtype == np.float32 and x.size == n and bool(x.flags.c_contiguous)


def _next_step(s) -> int:
    """The number of the seam's next call as its driver counts it (from 1, from the start of its domain), asked between the
    halves of a call."""
    epoch = float(getattr(s._state, "domain_start_offset", 0.0) or 0.0)
    return int(np.floor((float(s._state.elapsed_seconds) - epoch) / s._cfg.dt + 0.5)) + 2


def _arwen_plus(parts):
    """A context in which gpuwm's fused paths `parts` (the suite's row "arwen_plus") are on for this suite, on this thread.
    THE BREAKAGE THIS PREVENTS: with the switch in the environment every other suite and nest of the process ran other
    kernels from the first call of this one on, and gave other numbers than the day before."""
    if not parts:
        return contextlib.nullcontext
    if not _fused_kernels():
        from importlib import metadata
        print(f"phys-column-suite: gpuwm {metadata.version('gpuwm')} runs this suite without its fused kernels: the same schemes, "
              "slower. A newer gpuwm has them.", flush=True)
        return contextlib.nullcontext
    from gpuwm.core.arwen_plus import these_parts, with_parts
    suite = these_parts(*parts)
    return lambda: with_parts(suite)


def _fused_kernels() -> bool:
    """Whether the installed gpuwm can turn its fused kernels on for one suite alone (3.1.4 and older cannot)."""
    try:
        from gpuwm.core.arwen_plus import these_parts
    except ImportError:
        return False
    return callable(these_parts)


def _fast_forms(row) -> bool:
    """Whether the suite runs gpuwm's 32-bit forms: its row says "gpuwm_fast", and neither GPUWM_FAST_DEFAULTS=0 nor
    NAMGPU_AS_RELEASE asks for the ordinary kernels. A word of GPUWM_FAST_DEFAULTS that gpuwm does not take for on is off here too."""
    from namgpu import config
    asked = os.environ.get("GPUWM_FAST_DEFAULTS", "").strip().lower()
    return bool(row.get("gpuwm_fast")) and asked in ("", "1", "true", "yes", "on") and not config.as_release()


@contextlib.contextmanager
def _fast_parts(ctx):
    """gpuwm's settings for this call of a suite whose row says "gpuwm_fast": its fast parts in 32 bits (GPUWM_FAST_DEFAULTS), which
    its own commands turn on for themselves, and the most work memory of its microphysics and its boundary layer, as the memory
    plan counts it. A value already in the environment stands.
    The fused boundary layer goes in pieces of the row's "batch_columns": on a card of 23 GiB and more gpuwm gives it a whole tile
    in one launch, 2 GiB more for 1 % of the time (RTX 5090, hrrrv5, 343 x 400 x 60).
    THE BREAKAGE THIS PREVENTS: left in the environment, the switch gives every other suite of the process other numbers."""
    from namgpu.physics import suites
    row = suites.row(suites.selected(ctx.cfg.raw))
    want = {}
    if _fast_forms(row):
        want = {"GPUWM_FAST_DEFAULTS": "1"}
        if "work_most_gib" in row["pool"]:
            want["GPUWM_TEMPO_WORK_BYTES"] = str(int(row["pool"]["work_most_gib"] * 2**30))
        if "ARWEN_PLUS_MYNN" in row.get("arwen_plus", ()) and _fused_kernels():
            want["GPUWM_MYNN_COLUMN_CHUNK"] = str(int(row["pool"]["batch_columns"]))
    before = {k: os.environ.get(k) for k in want if not os.environ.get(k, "").strip()}
    os.environ.update({k: want[k] for k in before})
    try:
        yield
    finally:
        for k, was in before.items():
            os.environ.pop(k)
            if was is not None:
                os.environ[k] = was


class _Shade:
    """The radiation shading of one tile's driver, with the tile's part of the whole window's shadows.
    THE BREAKAGE THIS PREVENTS: a tile is one long row of columns, whose neighbours in memory stand elsewhere on the map."""

    def __init__(self, column, own, a, b, width):
        self._column, self._own, self._part = column, own, (a, b, width)

    def __getattr__(self, name):
        return getattr(self.__dict__["_own"], name)

    def after_radiation(self, result, *, state, cfg, **rest):
        a, b, width = self._part
        got = self._column.shadows(state, cfg)
        self._own.set_external_factors(**{k: fill(got[k].reshape(1, -1), a, b, width)
                                          for k in ("topo_svf", "topo_shadow", "topo_slope_factor", "anvil_extra")})
        return self._own.after_radiation(result, state=state, cfg=cfg, **rest)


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


def _live_state(s, store=None) -> dict:
    cp = s._cp
    s._cp = _NoCopy(cp)
    try:
        result = s.export_state()
        if store:
            result["arrays"] = {k: store.view(v) for k, v in result["arrays"].items()}
        return result
    finally:
        s._cp = cp


def _more_tiles_than_records(selection, tiles) -> bool:
    """Whether gpuwm's records of the aerosol Thompson call would push each other out.

    gpuwm records that call as a CUDA graph for each tile, and a second one for the calls that make the cloud radii, and
    replays the records it used last (gpuwm.core.physics_graph.KEPT of them; a gpuwm without that name keeps one).
    THE BREAKAGE THIS PREVENTS: with more tiles than that no record was ever replayed, and each new one left 2 MiB of the
    card behind. rapv5 on the whole 12 km grid, 25 tiles, grew by 3.3 GiB in one forecast hour."""
    if selection.get("mp_physics") not in (28, 38) or tiles < 2:
        return False
    try:
        from gpuwm.core import physics_graph
    except ImportError:             # a gpuwm that records nothing
        return False
    return 2 * tiles > getattr(physics_graph, "KEPT", 1)


@contextlib.contextmanager
def _without_records(off):
    """gpuwm's step graphs off for the enclosed calls (the arithmetic is the same); a setting of the user's own stands."""
    name = "GPUWM_PHYSICS_CUDA_GRAPH"
    if not off or name in os.environ:
        yield
        return
    os.environ[name] = "0"
    try:
        yield
    finally:
        os.environ.pop(name, None)


class _SharedScratch(dict):
    """A tile's scratch dict that hands out the first tile's per-call work arrays (MYNN's *_work, *_stage,
    *_level2, ... buffers, rewritten on every call) and keeps everything else (the microphysics surface
    accumulators mp_rainnc/..., anything a scheme carries between calls) the tile's own."""

    OWN_PREFIXES = ("mp_",)

    # TEMPO initializes these vertical work arrays from the tile's state on
    # every call. Accumulated surface amounts still belong to each tile.
    WORK = frozenset(("mp_th", "mp_pii", "mp_dz8w", "mp_z8w", "mp_tempo_w"))

    # Thompson's (mp_physics 8 and 28) work arrays: 25 fields of the tile's columns with the aerosol form. Every call
    # writes them before it reads them, and gpuwm leaves them out of a restart for that reason
    # (gpuwm.io.restart.REBUILT_SCRATCH_SLOTS). Names, not a prefix: a later array that a call carries over to the
    # next one stays the tile's own.
    WORK |= frozenset("mp_thompson_" + name for name in (
        "temperature", "frozen_reference_density", "frozen_reference_temperature", "rain_reference_density",
        "snow_melt_marker", "graupel_melt_marker", "snow_velocity_boost", "graupel_number_shadow", "micro_columns",
        "graupel_density", "graupel_mvd", "graupel_mvd_max",
        *("aero_" + name for name in (
            "ncten", "nwfaten", "nifaten", "entry_density", "tau1_density", "nwfa_work_m3", "qcten", "qrten", "nrten",
            "qiten", "niten", "qvten", "tten", "qsten", "qgten", "ngten", "qbten", "ni_entry", "condensation_rate",
            "postcond_temperature", "visco_temperature", "rain_columns"))))

    def __init__(self, shared, own, *, compact=False):
        super().__init__(own)
        self._compact = compact
        self._shared = shared

    def get(self, key, default=None):
        if key in self:
            return dict.__getitem__(self, key)
        if (not key.startswith(self.OWN_PREFIXES) or (self._compact and key in self.WORK)) and key in self._shared:
            return self._shared[key]
        return default


@contextlib.contextmanager
def _arena_for_the_call(sc):
    """The arena the column schemes borrow their work memory from (gpuwm.core.column_scratch, one for the card) is there during
    the physics call alone: as large as the last call left it, then back to the pool. It is scratch: no scheme reads what an
    earlier launch wrote there.
    THE BREAKAGE THIS PREVENTS (31 Dec 2026, hrrr_next, 343 x 400 x 60 on 14,600 MiB): it stood idle beside the advection's two
    arrays of 0.46 GiB, the pool had no whole piece of that size left, and the forecast stopped in hour 4 or 5."""
    from gpuwm.core import column_scratch
    if sc.arena:
        column_scratch.borrow(sc.arena)
    try:
        yield
    finally:
        sc.arena = column_scratch.held_bytes()
        if sc.arena:
            column_scratch.release(int(sc.cp.cuda.Device().id))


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
    with _fast_parts(ctx):
        _call(ctx)


def _call(ctx):
    sc = ctx.tables.get("suite_column")
    if sc is None:
        sc = ctx.tables["suite_column"] = SuiteColumn(ctx, ctx.tables.get(STATE), ctx.tables.pop(MOVED, None))
        ctx.tables.pop(STATE, None)
        print(f"phys-column-suite: {sc.name}: {sc.receipt['tiles']} built in {sc.receipt['build_s']} s; "
              f"species {sc.receipt['species']}; small-scale drag: {sc.receipt['gsl_small_scale']}", flush=True)
    # Thompson's 32-bit form makes copies of its tables in the first call, from CuPy's pool itself
    report = sc.unmade and os.environ.get("NAMGPU_COMPACT_REPORT")
    tables, sc.unmade = sc.unmade and int(sc.sel.get("mp_physics", 0)) in (8, 28) and _fast_forms(sc.row), False
    with (ctx.stream if ctx.stream is not None else contextlib.nullcontext(), _arena_for_the_call(sc),
          devmem.to_the_ceiling() if tables else contextlib.nullcontext()):
        sc.run()
    if report:
        from namgpu.physics.suite_storage import write_report
        write_report(sc, report)
