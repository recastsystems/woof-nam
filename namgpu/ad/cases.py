"""States to run the adjoint from: a built-in analytic test state, and a real forecast's restart set.

``synthetic(im, jm, lm)``: a small analytic state (no download): a 3 km box at 38N 96W on 15 June 2025 18Z
with a Gaussian ridge, prescribed temperature, moisture, cloud and wind profiles, land and sea, a snow
patch, in the covered physics suite at every-step cadences, then a few model steps. It is a test state,
not a forecast: it exercises every kernel class of the covered step on a tiny grid.

``from_restart(run_dir)``: the restart set a ``woof-nam nest ... --restart-every`` run wrote, loaded as
``woof-nam run --resume`` loads it, on that run's own configfile. Run the nest with
``NAMGPU_CONFIG_SET`` set to the covered suite (``namgpu.ad.suite.CONFIG_SET``) so the restart is in it.
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path


class _NoHistory:
    """An output schedule that writes nothing (the adjoint's steps write no history)."""

    def due(self, n):
        return False

    def meta(self):
        return {}


def _config(im: int, jm: int, lm: int, suite: str = "covered"):
    from namgpu import config  # noqa: PLC0415
    cfg = config.load()
    cfg.im, cfg.jm, cfg.lm = im, jm, lm
    cfg.tph0d, cfg.tlm0d = 38.0, -96.0
    dlmd = dphd = 0.027                       # about 3 km
    cfg.wbd = -0.5 * (im - 1) * dlmd
    cfg.sbd = -0.5 * (jm - 1) * dphd
    cfg.wbd0 = cfg.sbd0 = None
    cfg.win_i0 = cfg.win_j0 = 0
    cfg.dt_int, cfg.dt_num, cfg.dt_den, cfg.dt = 6, 1, 4, 6.25
    cfg.filter_method = 0
    name = suite
    suite = dict(shortwave="rrtmgp", longwave="rrtmgp", turbulence="ysu", sfc_layer="sfclayrev",
                 land_surface="noah", microphysics="fer_hires", convection="none", gwdflg=True,
                 nphs=1, nprecip=1, nrads=1, nradl=1, idtad=1, idtadt=1)
    if name == "nam-default":            # the NAM default suite without convection (namgpu.ad.suite)
        suite.update(shortwave="rrtm", longwave="rrtm", turbulence="myj", sfc_layer="myj")
    for k, v in suite.items():
        setattr(cfg, k, v)
    cfg.raw.update({"im": im, "jm": jm, "lm": lm, "wbd": cfg.wbd, "sbd": cfg.sbd, "tph0d": cfg.tph0d,
                    "tlm0d": cfg.tlm0d, "dt_int": 6, "dt_num": 1, "dt_den": 4, "filter_method": 0,
                    "restart": False, "spec_adv": False, **suite})
    return cfg


def synthetic(im: int = 32, jm: int = 32, lm: int = 60, spinup_steps: int = 2, work_dir=None,
              suite: str = "covered"):
    """``(ctx, driver)`` of the analytic test state after ``spinup_steps`` steps (see the module text)."""
    from namgpu import kernels as _kernels  # noqa: PLC0415
    _kernels.select_released_path()        # the steps run here are the ones the derivatives are of
    import cupy as cp  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from namgpu import grid as gridmod, state as statemod  # noqa: PLC0415
    from namgpu.boundary import bnd_boundary_init  # noqa: PLC0415
    from namgpu.driver import Ctx, Driver  # noqa: PLC0415
    from namgpu.init import init_derive_state, init_grid_consts, init_grid_geo, init_vcoord_recover, vcoord_nps  # noqa: PLC0415
    from namgpu.steps import (drv_consts, drv_exptbl, drv_loop_limits, drv_physics_initialize,  # noqa: PLC0415
                              drv_psitbl, drv_spline, drv_tablep, drv_tablet, drv_tracer_index)

    cfg = _config(im, jm, lm, suite)
    if len(cfg.coord_levs) != lm + 1:
        raise ValueError(f"the analytic test state uses the configfile's {len(cfg.coord_levs) - 1} levels; "
                         f"asked for {lm}")
    g = gridmod.build(cfg)
    vh = vcoord_nps.vcgenerator(lm, cfg.pt, cfg.ptsgm, cfg.coord_levs)
    vh["SGM"] = np.asarray(cfg.coord_levs, dtype=np.float32)
    g.set_vcoord(float(vh["PT"]), float(vh["PDTOP"]), vh["SG1"], vh["SG2"])
    st = statemod.State(g)
    stream = cp.cuda.Stream(non_blocking=False)
    ctx = Ctx(cfg=cfg, grid=g, st=st, stream=stream)
    ctx.start = ctx.start_time = datetime(2025, 6, 15, 18, 0, 0)
    ctx.dt = float(cfg.dt)
    ctx.restart = False
    ctx.init_source = "gfs"
    ctx.concurrent_parent = True
    ctx.tables["vcoord_header"] = vh
    if work_dir is None:
        import tempfile  # noqa: PLC0415
        work_dir = tempfile.mkdtemp(prefix="woof-nam-ad-")
    ctx.case_dir = Path(work_dir)
    ctx.case_dir.mkdir(parents=True, exist_ok=True)
    ctx.no_boundary_files = "the built-in test state"     # drv-consts: no boco.0000 by design, not a defect

    with stream:
        for unit in (init_grid_geo, init_grid_consts, drv_loop_limits, drv_consts, drv_spline, drv_exptbl,
                     drv_psitbl, drv_tablet, drv_tablep, drv_tracer_index):
            unit.run(ctx)
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, jm), np.linspace(-1.0, 1.0, im), indexing="ij")
        h_m = 1200.0 * np.exp(-((xx - 0.15) ** 2 / 0.35 + (yy + 0.1) ** 2 / 0.45))       # ridge, m
        fis = (9.80665 * h_m).astype(np.float32)
        psfc = (101325.0 * np.exp(-h_m / 8400.0) + 150.0 * np.sin(2.5 * xx) * np.cos(2.0 * yy)).astype(np.float32)
        pd = (psfc - float(g.pt) - (float(g.pdtop) if float(g.sg1[-1]) > 0.5 else 0.0)).astype(np.float32)
        sgml1 = np.asarray(g.sgml1, dtype=np.float64)
        sgml2 = np.asarray(g.sgml2, dtype=np.float64)
        pmid = sgml1[:, None, None] * float(g.pdtop) + sgml2[:, None, None] * pd[None, :, :] + float(g.pt)
        t_sfc = 299.0 - 0.0065 * h_m + 2.5 * np.cos(1.8 * xx) - 2.0 * yy
        p_ratio = np.clip(pmid / psfc[None, :, :], 1e-4, 1.0)
        T = np.maximum(t_sfc[None, :, :] * (p_ratio ** 0.19),
                       216.65 + 15.0 * np.maximum(0.0, np.log(20000.0 / np.maximum(pmid, 200.0))))
        T += 0.8 * np.sin(3.0 * xx)[None] * np.cos(2.0 * yy)[None] * np.exp(-((pmid - 65000.0) / 25000.0) ** 2)
        T = np.clip(T, 195.0, 320.0).astype(np.float32)
        es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
        qs = np.clip(0.622 * es / np.maximum(pmid - 0.378 * es, 100.0), 1e-6, 0.03)
        rh = 0.25 + 0.65 * np.exp(-((pmid - 75000.0) / 28000.0) ** 2)
        core = np.exp(-((xx + 0.1) ** 2 / 0.28 + (yy - 0.1) ** 2 / 0.28))
        rh = np.clip(rh + 0.20 * core[None] * np.exp(-((pmid - 60000.0) / 25000.0) ** 2), 0.05, 0.92)
        Q = np.clip(rh * qs, 2e-6, 0.025).astype(np.float32)
        cld = np.exp(-((pmid - 65000.0) / 28000.0) ** 2) * (0.3 + 0.7 * core[None])
        CW = (3.5e-3 * cld).astype(np.float32)
        CW[pmid < 15000.0] = 0.0
        F_ICE = np.clip((273.15 - T) / 25.0, 0.0, 1.0).astype(np.float32)
        F_RAIN = np.where(T > 270.0, np.clip(0.45 * cld, 0.0, 0.8), 0.0).astype(np.float32)
        F_RIMEF = np.where(F_ICE > 0.01, 2.0 + 3.0 * cld, 1.0).astype(np.float32)
        z = np.maximum(0.0, 8400.0 * np.log(psfc[None] / np.maximum(pmid, 100.0)))
        U = (6.0 + 22.0 * np.exp(-((z - 10500.0) / 4500.0) ** 2) + 2.0 * np.sin(2.0 * yy)[None]).astype(np.float32)
        V = (3.5 + 8.0 * np.sin(2.5 * xx)[None] * np.exp(-((z - 8000.0) / 5000.0) ** 2)).astype(np.float32)
        Q2 = np.full((lm, jm, im), 0.25, dtype=np.float32)
        SM = np.where((xx > 0.35) & (yy < -0.25), 1.0, 0.0).astype(np.float32)
        land = SM < 0.5
        IVGTYP = np.where(land, 12, 17).astype(np.int32)
        IVGTYP[(xx < -0.2) & (yy > 0.2) & land] = 4
        IVGTYP[(xx > 0.0) & (yy > 0.1) & land] = 10
        ISLTYP = np.where(land, 6, 14).astype(np.int32)
        TSKIN = (t_sfc + np.where(land, 2.5, -1.0)).astype(np.float32)
        TG = (t_sfc - 4.0).astype(np.float32)
        SI = np.where((xx < -0.45) & (yy > 0.45) & land, 40.0, 0.0).astype(np.float32)
        STC = np.stack([TSKIN - 1.0, TSKIN - 2.5, TSKIN - 4.0, TG], axis=0).astype(np.float32)
        SMC = (np.where(land[None], 0.28, 1.0) * np.ones((4, 1, 1))).astype(np.float32)
        MXSNAL = np.where(land, 0.60, 0.08).astype(np.float32)
        oro = np.where(land, np.clip(h_m / 1200.0, 0.05, 1.0), 0.0).astype(np.float32)
        f32 = np.float32
        fields = [
            ("FIS", fis), ("PD", pd), ("T", T), ("Q", Q), ("CW", CW), ("U", U), ("V", V), ("Q2", Q2),
            ("F_ICE", F_ICE), ("F_RAIN", F_RAIN), ("F_RIMEF", F_RIMEF), ("SM", SM),
            ("SICE", np.zeros((jm, im), f32)), ("IVGTYP", IVGTYP), ("ISLTYP", ISLTYP),
            ("VEGFRC", np.where(land, 0.65 + 0.15 * np.cos(2.0 * xx), 0.0).astype(f32)),
            ("ALBASE", np.where(land, 0.18, 0.08).astype(f32)), ("ALBEDO", np.where(land, 0.18, 0.08).astype(f32)),
            ("MXSNAL", MXSNAL), ("EPSR", np.where(land, 0.96, 0.985).astype(f32)),
            ("Z0", np.where(land, 0.15, 0.001).astype(f32)), ("Z0BASE", np.where(land, 0.15, 0.001).astype(f32)),
            ("USTAR", np.full((jm, im), 0.35, f32)), ("PBLH", np.full((jm, im), 800.0, f32)),
            ("TSKIN", TSKIN), ("TSFC", TSKIN.copy()), ("SST", np.where(land, 290.0, TSKIN).astype(f32)),
            ("TG", TG), ("CMC", np.where(land, 1.5e-4, 0.0).astype(f32)), ("SI", SI),
            ("SNO", (SI * 0.25).astype(f32)), ("SNOWC", np.where(SI > 0.0, 0.8, 0.0).astype(f32)),
            ("QSH", Q[-1].copy()), ("SLDPTH", np.array([0.1, 0.3, 0.6, 1.0], f32)), ("STC", STC), ("SMC", SMC),
            ("SH2O", np.where(STC > 273.15, SMC, SMC * 0.4).astype(f32)),
            ("SMSTAV", np.where(land, 0.55, 1.0).astype(f32)), ("SMSTOT", np.where(land, 560.0, 1000.0).astype(f32)),
            ("SHDMIN", np.where(land, 0.15, 0.0).astype(f32)), ("SHDMAX", np.where(land, 0.85, 0.0).astype(f32)),
            ("SLOPETYP", np.where(land, 2, 0).astype(np.int32)), ("SNOALB", MXSNAL.copy()),
            ("HSTDV", 180.0 * oro), ("HCNVX", 0.8 * oro), ("HASYW", 0.15 * oro), ("HASYS", 0.12 * oro),
            ("HASYSW", 0.10 * oro), ("HASYNW", 0.08 * oro), ("HLENW", 0.35 * oro), ("HLENS", 0.30 * oro),
            ("HLENSW", 0.28 * oro), ("HLENNW", 0.25 * oro), ("HANGL", 0.4 * oro), ("HANIS", 0.5 * oro),
            ("HSLOP", 0.04 * oro), ("HZMAX", 450.0 * oro),
            ("STDH", 180.0 * oro + 1.0),     # read by the RRTM surface emissivity (suite nam-default)
            ("SG1", np.asarray(g.sg1, f32)), ("SG2", np.asarray(g.sg2, f32)), ("DSG1", np.asarray(g.dsg1, f32)),
            ("DSG2", np.asarray(g.dsg2, f32)), ("SGML1", np.asarray(g.sgml1, f32)), ("SGML2", np.asarray(g.sgml2, f32)),
            ("PSG1", (np.asarray(g.sg1, np.float64) * g.pdtop + g.pt).astype(f32)),
            ("PDSG1", (np.asarray(g.dsg1, np.float64) * g.pdtop).astype(f32)),
            ("PSGML1", (np.asarray(g.sgml1, np.float64) * g.pdtop + g.pt).astype(f32)),
        ]
        for name, arr in fields:
            arr = np.asarray(arr)
            if name in st.fields:
                st.fields[name][...] = cp.asarray(arr, dtype=st.fields[name].dtype)
            else:
                st.add(name, arr.shape, dtype=str(arr.dtype))[...] = cp.asarray(arr)
        init_vcoord_recover.publish_vcoord_tables(ctx, header_lpt2=int(vh["LPT2"]))
        init_derive_state.run(ctx)
        bnd_boundary_init.run(ctx)
        drv_physics_initialize.run(ctx)
        for nm in ("SL_ZNT", "SL_MOL", "SL_ZOL", "SL_HFX", "SL_QFX", "SL_FM", "SL_FH", "SL_WSPD"):
            if nm not in st.fields:
                st.add(nm, (jm, im))
        st["SL_ZNT"][...] = st["Z0"]
        st["SL_WSPD"][...] = cp.float32(5.0)
    stream.synchronize()
    drv = Driver(ctx)
    ctx.driver = drv
    ctx.outputs = _NoHistory()
    with stream:
        for _ in range(int(spinup_steps)):
            drv.step()
    stream.synchronize()
    return ctx, drv


def restart_set(run_dir, restart: str | None = None) -> Path:
    """The restart set folder of ``run_dir``: the one ``restart`` names, else the latest (restart/LATEST)."""
    run_dir = Path(run_dir)
    roots = [p for p in (run_dir / "run" / "restart", run_dir / "restart", run_dir) if (p / "LATEST").exists()]
    if not roots:
        raise FileNotFoundError(f"namgpu.ad: no restart folder under {run_dir}; run the forecast with --restart-every")
    root = roots[0]
    name = restart or (root / "LATEST").read_text().strip()
    rset = root / name
    if not (rset / "COMPLETE").exists():
        raise FileNotFoundError(f"namgpu.ad: {rset} is not a complete restart set")
    return rset


def from_restart(run_dir, restart: str | None = None, configfile=None, work_dir=None):
    """``(ctx, driver)`` at a restart set of a finished run, loaded as ``woof-nam run --resume`` loads it.

    The restart records the configfile and, from 0.3.5, the physics switches of the run (``NAMGPU_CONFIG_SET`` among
    them), which are taken from it; for an older set, set ``NAMGPU_CONFIG_SET`` as it was for the run (the covered suite
    is ``namgpu.ad.suite.CONFIG_SET``). A run in another suite is refused by name.
    """
    from namgpu import kernels as _kernels  # noqa: PLC0415
    _kernels.select_released_path()        # the steps run here are the ones the derivatives are of
    import cupy as cp  # noqa: PLC0415
    from namgpu import restart as rstmod  # noqa: PLC0415
    rset = restart_set(run_dir, restart)
    meta = rstmod.read_meta(rset)
    os.environ["NAMGPU_CONFIGFILE"] = str(configfile or meta["configfile"])
    rstmod.take_switches(meta)
    from namgpu import config, grid as gridmod, state as statemod  # noqa: PLC0415
    from namgpu.driver import Ctx, Driver  # noqa: PLC0415
    from namgpu.init import slab_init  # noqa: PLC0415
    from namgpu.steps import drv_loop_limits  # noqa: PLC0415
    cfg = config.load()
    g = gridmod.build(cfg)
    st = statemod.State(g, names={k for k, v in statemod.all_specs().items() if v.rank == 0})
    ctx = Ctx(cfg=cfg, grid=g, st=st, stream=cp.cuda.Stream(non_blocking=False))
    ctx.case_dir = Path(meta["case_dir"])
    ctx.start = ctx.start_time = datetime.strptime(meta["start"], "%Y-%m-%d_%H:%M:%S")
    ctx.init_source = meta.get("source", "gfs")
    ctx.parent_run = None
    out = Path(work_dir) if work_dir else Path(run_dir) / "adjoint-work"
    out.mkdir(parents=True, exist_ok=True)
    ctx.out_dir = out
    ctx.forecast_hours = float(meta.get("hours", 1.0)) + 6.0
    ctx.outputs = _NoHistory()
    drv = Driver(ctx)
    ctx.driver = drv
    ctx.dt = cfg.dt
    drv.check_ready()
    slab_init.load(ctx, rset)
    ctx.slab = ctx.comm = ctx.decomp = None
    ctx.case_dir = Path(meta["case_dir"])
    ctx.out_dir = out
    ctx.outputs = _NoHistory()
    rstmod.resume_boco(ctx, rset)
    with ctx.stream:
        drv_loop_limits.run(ctx)
    ctx.stream.synchronize()
    return ctx, drv
