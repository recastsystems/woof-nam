"""NAM configfile parser.

The NAM 12 km parent is configured by ``parm/nam_configfile`` (copied unmodified from the
NAM clone).  Lines are ``key: value   # comment``.  Placeholders that the NAM job script
substitutes with sed (``YSTART``, ``LENGTH``, ``FILTEROPTION`` ...) are filled from
``SCRIPT_SUBSTITUTIONS`` below, which records what ``scripts/exnam_fcst.sh`` sets for a
12 km parent free forecast (tm00), so a bare ``load()`` gives the operational parent run.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from . import paths  # noqa: E402
from .paths import PARM  # noqa: E402  (shipped inside the package)

DEFAULT_CONFIGFILE = PARM / "nam_configfile"
# Domain selection: NAMGPU_CONFIGFILE names the configfile that every default config.load() reads (a relative
# path is looked up from the current folder, then the work root, then the package: parm/nam_configfile_4km), so one setting moves the whole run (init, bocos, driver, done-rule stubs,
# every rank) to another grid. Unset = parm/nam_configfile, the NAM 12 km parent, unchanged; an explicit path
# given to load() always wins. A domain configfile may carry two port keys NAM does not have: static_npz (the
# init-static-build file for that grid) and domain_name (the case boco folder is boco-<domain_name>, so the
# 12 km boco files are never overwritten).
CONFIG_ENV = "NAMGPU_CONFIGFILE"
# Radiation override for modernisation arms (port addition): NAMGPU_RADIATION=rrtmgp sets shortwave and longwave
# to rrtmgp (RTE+RRTMGP, namgpu.physics.rrtmgp); the configfile and its static set stay as they are.
RADIATION_ENV = "NAMGPU_RADIATION"
SCHEME_ENV = {"NAMGPU_CONVECTION": "convection", "NAMGPU_NTIEDTKE_SHALLOW": "ntiedtke_shallow"}


def configfile_path(path=None) -> Path:
    """The configfile to read: an explicit non-default path; else NAMGPU_CONFIGFILE; else parm/nam_configfile."""
    p = Path(path) if path is not None else DEFAULT_CONFIGFILE
    if p == DEFAULT_CONFIGFILE and os.environ.get(CONFIG_ENV):
        p = Path(os.environ[CONFIG_ENV])
    if p.is_absolute() or p.exists():
        return p
    for base in (paths.work_root(), paths.PKG):
        if (base / p).exists():
            return base / p
    return paths.PKG / p

# What exnam_fcst.sh substitutes for the tm00 parent forecast (scripts/exnam_fcst.sh:270-300).
SCRIPT_SUBSTITUTIONS = {
    "FILTEROPTION": "3",      # exnam_fcst.sh:280-285, TDFI on every cold-start forecast
    "USE_RADAR": "0",         # no GSI radar heating (we start from the archived analysis)
    "PFLAG": "false",         # no precip assimilation in the free forecast
    "FREE": "true",
    "REST": "false",
    "OUTRST": "false",
    "WRTLAST": "false",
    "RESINT": "720",
    "NUMDOM": "1",
    "NCHILD": "0",
    "PRECIPBUCKET": "3",
    "HEATBUCKET": "3",
    "CLOUDBUCKET": "3",
    "LWBUCKET": "3",
    "SWBUCKET": "3",
    "EVAPBUCKET": "3",
}


def _coerce(text: str):
    t = text.strip().strip("'")
    low = t.lower()
    if low in ("true", ".true."):
        return True
    if low in ("false", ".false."):
        return False
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        return t


FILTER_CHOICES = ("auto", "on", "off")


def start_filter(cfg, source, choice: str = "auto") -> int:
    """The start's digital filter (TDFI, configfile filter_method) for this start source; sets cfg.filter_method.

    auto (default): off for the archived NAM analysis (source native), the configfile's TDFI for every other source.
    bgrd3d00 is the NAM's own 0 h state written after its filter had run (module_NMM_INTEGRATE.F90 writes the 00 h
    history only once FILTER_METHOD is 0, set at the filter's end), so a second TDFI re-filters a filtered state and
    loses its rain fractions (first-hour grid-scale rain 69 % of the NAM's with it, 91 % without; NAM start study,
    2026-11-05). on: the configfile's filter for every source (filter_method stays as read). off: no filter."""
    if choice not in FILTER_CHOICES:
        raise ValueError(f"--filter {choice!r}: one of {FILTER_CHOICES}")
    if choice == "off" or (choice == "auto" and str(source) == "native"):
        cfg.filter_method = 0
        cfg.raw["filter_method"] = 0
    return int(cfg.filter_method)


def parse_configfile(path: Path, subs: dict[str, str] | None = None) -> dict:
    subs = dict(SCRIPT_SUBSTITUTIONS, **(subs or {}))
    out: dict = {}
    for raw in configfile_path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, val = line.split(":", 1)
        val = val.strip()
        if val in subs:
            val = subs[val]
        out[key.strip()] = _coerce(val)
    return _overrides(out)


# NAMGPU_CONFIG_SET="key=value[,key=value...]": configfile keys replaced for this process, e.g. a scheme option such as
# convection=gf on the stock conus12 row (its static surface and domain row stay as they are). Unset: the file as written.
CONFIG_SET_ENV = "NAMGPU_CONFIG_SET"


def _overrides(out: dict) -> dict:
    spec = os.environ.get(CONFIG_SET_ENV, "").strip()
    for item in filter(None, (s.strip() for s in spec.split(","))):
        if "=" not in item:
            raise ValueError(f"{CONFIG_SET_ENV}: {item!r} is not key=value")
        k, v = (s.strip() for s in item.split("=", 1))
        out[k] = _coerce(v)
    return out


@dataclass
class NamConfig:
    raw: dict
    # grid
    im: int
    jm: int
    lm: int
    tph0d: float
    tlm0d: float
    wbd: float
    sbd: float
    # time
    dt: float
    filt_dt: float
    nphs: int
    nprecip: int
    nrads: int
    nradl: int
    idtad: int
    idtadt: int
    # dynamics
    lnsh: int
    lnsv: int
    secadv: bool
    smag2: float
    codamp: float
    wcor: float
    hydro: bool
    global_: bool
    # physics
    microphysics: str
    convection: str
    turbulence: str
    sfc_layer: str
    land_surface: str
    shortwave: str
    longwave: str
    gwdflg: bool
    rhgrd: float
    np3d: int
    filter_method: int
    # orographic drag scheme: nam (NAM module_GWD, the frozen default), ugwp (NOAA-GSL UGWP drag suite, the RRFS
    # one; on wherever selected, it is scale-aware), off. NAMGPU_GWD (woof-nam run --gwd) or configfile gwd_scheme.
    gwd_scheme: str = "nam"
    # hybrid levels (nam_namelist.nps &nemsinterp)
    pt: float = 200.0
    ptsgm: float = 30000.0
    coord_levs: list = field(default_factory=list)
    # NPS nemsinterp flags that change the cold-start mapping (nam_namelist.nps &nemsinterp;
    # defaults are gridinfo_module.F90 defaults).
    vcoord: int = 1              # 1 = PD = PSFC - PT (NAM); 0 = PD = PSFC - PDTOP - PT
    direct_temp: bool = True     # .true. = TMP already direct temperature (no devirtualisation)
    do_clouds: bool = False      # .false. = NPS writes CWM = 0 everywhere (CONUS coldstart)
    # RRTM control values NAM sets in module_SOLVER_GRID_COMP.F90 (NAM v4.2.11 83df4e13c1), not in a file.
    iaer: int = 11               # :10658 3-digit aerosol flag
    iems: int = 0                # :10681 surface emissivity scheme
    ntcw: int = 3                # :10684 cloud condensate index (>0 prognostic cloud, icldflg 1)
    ntoz: int = 0                # :10691 0 = climatological ozone (loz1st path)
    # physparam.f defaults, not in parm/nam_configfile (the NAM 12 km configfile does not set them).
    # Read by phys-rrtm-radupdate (radupdate_nmmb) and its sibling units.
    isolar: int = 0             # solar constant scheme control flag (physparam.f:102)
    ictmflg: int = 0            # external data time/date control flag (physparam.f:126)
    ioznflg: int = 0            # runtime value: rad_initialize_nmmb.f:139 ioznflg = NTOZ = 0 (physparam.f:127 default 1 is overwritten)
    ico2flg: int = 1            # runtime value: rad_initialize_nmmb.f:138 ico2flg = ICO2 = 1 (module_SOLVER_GRID_COMP.F90:10656)
    ivflip: int = 0             # runtime value: rad_initialize_nmmb.f:183 ivflip = IFLIP = 0 (module_SOLVER_GRID_COMP.F90:10714)
    isubcsw: int = 0            # module_SOLVER_GRID_COMP.F90:10697 ISUBCSW=0 (McICA sub-columns off on the NAM path)
    mp_column: str = ""         # column microphysics replacing the NMMB scheme of that slot ('tempo': TEMPO v3 on the thompson layout)
    iovrsw: int = 1             # module_SOLVER_GRID_COMP.F90:10693 IOVR_SW=1 (max-random overlap, sw)
    iovrlw: int = 1             # module_SOLVER_GRID_COMP.F90:10695 IOVR_LW=1 (max-random overlap, lw)
    isubclw: int = 0            # module_SOLVER_GRID_COMP.F90:10702 ISUBCLW=0 (McICA sub-columns off, lw)
    ialbflg: int = 2            # module_SOLVER_GRID_COMP.F90:10676 IALB=2 -> rad_initialize ialbflg (externally provided albedo)
    co2dat_file: str = "co2historicaldata_2004.txt"  # physparam.f:133 (year written at 19:22)
    co2gbl_file: str = "co2historicaldata_glob.txt"  # physparam.f:134
    co2usr_file: str = "co2userdata.txt"             # physparam.f:135
    co2cyc_file: str = "co2monthlycyc.txt"           # physparam.f:136
    lfdncmp: bool = True         # swrad always fills FDNCMP: grrad_nmmb.f:1910 scmpsw is unconditional (phys-rrtm-grrad-sw)
    # Moving-nest window (port keys window_i0/window_j0/window_wbd0/window_sbd0, namgpu/nest/move.py): this grid is the
    # reference grid (the first window, symmetric about the fixed pole tph0d/tlm0d) shifted by win_i0 columns and
    # win_j0 rows. Every geometry kernel takes the reference origin and the offsets and computes rotated
    # coordinates as wb0 + (i + win_i0) dlm, so a point of two windows that is the same ground point gets the same
    # bits. No window keys: win_i0 = win_j0 = 0 and wbd0/sbd0 = wbd/sbd, the same operations and values as before.
    win_i0: int = 0
    win_j0: int = 0
    wbd0: float | None = None
    sbd0: float | None = None

    @property
    def ref_wbd(self) -> float:
        """West edge of the reference (first) window, degrees: the origin every geometry kernel offsets from."""
        return self.wbd if self.wbd0 is None else self.wbd0

    @property
    def ref_sbd(self) -> float:
        return self.sbd if self.sbd0 is None else self.sbd0

    # A grid-associated nest (module_NESTING.F90:4263-4592 SET_NEST_GRIDS) sits off centre on its parent's pole, so its
    # spacing cannot be derived from wbd/sbd: its configfile carries the port keys dlmd/dphd (namgpu/nest/domain.py
    # nest_grid_associated). Without them a grid is symmetric about its pole and the derived value is used, as before.
    @property
    def dlmd(self) -> float:
        v = self.raw.get("dlmd")
        if v is not None:
            return float(v)
        return -2.0 * self.ref_wbd / (self.im - 1)

    @property
    def dphd(self) -> float:
        v = self.raw.get("dphd")
        if v is not None:
            return float(v)
        return -2.0 * self.ref_sbd / (self.jm - 1)


def static_npz(cfg, base: bool = False) -> Path | None:
    """The domain's own static file (configfile key static_npz), or None for the NAM grid."""
    v = cfg.raw.get("static_npz")
    if not v:
        return None
    # domains.ensure_static points the run at the month file it checked or built (NAMGPU_STATIC_NPZ): the shared
    # file was rebuilt in place by every run of another month, so two runs started together wrote one .part file
    # (BadZipFile 'VEG.npy', concurrent runs, 2026-11-09 04:44Z) and a run could read the other month's
    if not base and os.environ.get("NAMGPU_STATIC_NPZ"):
        return Path(os.environ["NAMGPU_STATIC_NPZ"])
    p = Path(str(v))
    return p if p.is_absolute() else paths.work_root() / p


def boco_dirname(cfg) -> str:
    """Case boco folder name: boco for the NAM grid, boco-<domain_name> for another domain."""
    d = cfg.raw.get("domain_name")
    return f"boco-{d}" if d else "boco"


def grid_stamp(cfg) -> dict:
    """The grid a boco folder was built on (written into its source marker and compared on reuse): the case folder
    boco-<domain_name> is shared by every domain of that cycle with the same name, so a folder built on another
    grid (other jm, or a centre that rounds to the same name) must be rebuilt, never reused (review round 3, #1)."""
    return {"im": int(cfg.im), "jm": int(cfg.jm), "lm": int(cfg.lm), "tph0d": round(float(cfg.tph0d), 4),
            "tlm0d": round(float(cfg.tlm0d), 4), "wbd": round(float(cfg.wbd), 6), "sbd": round(float(cfg.sbd), 6)}


def nps_namelist(r: dict) -> Path:
    """The NPS namelist that gives this grid's hybrid levels: the configfile port key nps_namelist (a file in parm/
    or an absolute path; a domain with another layer count carries its own coord_levs), else parm/nam_namelist.nps."""
    v = r.get("nps_namelist")
    if not v:
        return PARM / "nam_namelist.nps"
    p = Path(str(v))
    return p if p.is_absolute() else PARM / p


def parse_nps_coord_levs(path: Path) -> tuple[float, float, list[float]]:
    pt = ptsgm = None
    levs: list[float] = []
    for raw in Path(path).read_text().splitlines():
        s = raw.strip().rstrip(",")
        if s.startswith("pt ") or s.startswith("pt="):
            pt = float(s.split("=", 1)[1])
        elif s.startswith("ptsgm"):
            ptsgm = float(s.split("=", 1)[1])
        elif s.startswith("coord_levs"):
            levs = [float(x) for x in s.split("=", 1)[1].split(",") if x.strip()]
    return pt, ptsgm, levs


def parse_nps_flags(path: Path) -> dict:
    """vcoord, direct_temp and do_clouds from the &nemsinterp namelist (absent keys -> NPS defaults)."""
    out: dict = {}
    for raw in Path(path).read_text().splitlines():
        key, _, val = raw.strip().rstrip(",").partition("=")
        key, val = key.strip(), val.strip().lower()
        if key == "vcoord":
            out["vcoord"] = int(val)
        elif key in ("direct_temp", "do_clouds"):
            out[key] = val in (".true.", ".t.", "t", "true")
    return out


def row_window(r: dict) -> dict:
    """NAMGPU_ROW_WINDOW=a:b (1-based rows of the configured grid, symmetric about its rotated equator): the
    centre-band sub-domain of the same grid (MULTICARD-PLAN.md section 10.2, the 954 x 279 proof band = 279:557 of
    the 12 km parent, sbd -15.012). jm and sbd change, every other key stays; jm_full and row_window record the
    parent so the native static decode can cut the same rows. Symmetric only: config derives dphd from sbd and jm,
    so an off-centre window would change the row spacing."""
    import os
    win = os.environ.get("NAMGPU_ROW_WINDOW", "").strip()
    if not win:
        return r
    a, b = (int(x) for x in win.split(":"))
    jf = int(r["jm"])
    if not (1 <= a <= b <= jf) or (a - 1) != (jf - b):
        raise ValueError(f"NAMGPU_ROW_WINDOW={win}: rows must lie in 1..{jf} and be symmetric (a-1 == jm-b) so the "
                         "row spacing dphd = -2 sbd/(jm-1) is unchanged")
    dph = -2.0 * float(r["sbd"]) / (jf - 1)
    r = dict(r, jm_full=jf, row_window=(a, b), jm=b - a + 1, sbd=round(float(r["sbd"]) + (a - 1) * dph, 6))
    return r


# Window envelope (moving nests): a window centre must stay inside the rotated-latitude/longitude range NAM's own
# 12 km grid runs with one dt (parm/nam_configfile sbd -45.036, wbd -60.039). dx = a cos(rotated lat) dlmd, so past
# 45 deg dx falls below anything NAM runs at that step.
WINDOW_ENVELOPE = {"tph_deg": 45.0, "tlm_deg": 60.0, "src": "parm/nam_configfile sbd -45.036, wbd -60.039 (NAM 12 km)"}
WINDOW_KEYS = ("window_i0", "window_j0", "window_wbd0", "window_sbd0")


def window(r: dict) -> dict:
    """Moving-nest window keys -> the window's own wbd/sbd (namgpu/nest/move.py writes them).

    window_wbd0/window_sbd0 are the reference grid's west/south edges (degrees, repr-exact) and window_i0/window_j0
    the window's offset from it in whole H cells. dlmd/dphd stay the reference spacing (-2 wbd0/(im-1)); the window
    edges are wbd = wbd0 + i0 dlmd, sbd = sbd0 + j0 dphd (the configfile's own wbd/sbd must agree to 1e-6 deg). A
    centre past WINDOW_ENVELOPE is refused by name. No window keys: r unchanged."""
    if not any(k in r for k in WINDOW_KEYS):
        return r
    missing = [k for k in WINDOW_KEYS if k not in r]
    if missing:
        raise ValueError(f"configfile window keys: {missing} missing (a window needs all of {WINDOW_KEYS})")
    if r.get("global"):
        raise ValueError("configfile window keys on a global grid: a window is a regional nest only")
    if r.get("row_window"):
        raise ValueError("configfile window keys with NAMGPU_ROW_WINDOW: give one of the two")
    i0, j0 = int(r["window_i0"]), int(r["window_j0"])
    wbd0, sbd0 = float(r["window_wbd0"]), float(r["window_sbd0"])
    im, jm = int(r["im"]), int(r["jm"])
    dlmd = float(r["dlmd"]) if "dlmd" in r else -2.0 * wbd0 / (im - 1)
    dphd = float(r["dphd"]) if "dphd" in r else -2.0 * sbd0 / (jm - 1)
    wbd, sbd = wbd0 + i0 * dlmd, sbd0 + j0 * dphd
    for k, v in (("wbd", wbd), ("sbd", sbd)):
        if k in r and abs(float(r[k]) - v) > 1e-6:
            raise ValueError(f"configfile {k} {r[k]} != window {k}0 + offset x spacing = {v!r} (window keys "
                             f"{ {kk: r[kk] for kk in WINDOW_KEYS} })")
    ctr_lat = sbd + 0.5 * (jm - 1) * dphd
    ctr_lon = wbd + 0.5 * (im - 1) * dlmd
    env = WINDOW_ENVELOPE
    if abs(ctr_lat) > env["tph_deg"] or abs(ctr_lon) > env["tlm_deg"]:
        raise ValueError(f"window centre at rotated ({ctr_lon:.3f}, {ctr_lat:.3f}) deg: the window would leave NAM's "
                         f"rotated envelope (|tph| <= {env['tph_deg']}, |tlm| <= {env['tlm_deg']} deg; {env['src']}): "
                         f"dx below NAM's own minimum for this dt. Refused: a move this far needs a new pole")
    return dict(r, wbd=wbd, sbd=sbd, win_i0=i0, win_j0=j0, wbd0=wbd0, sbd0=sbd0)


# Modernised column microphysics a configfile may name in `microphysics:`: the NMMB slot whose tracer layout and
# Fortran branches (tracer index, UPDATE_WATER, RRTM np3d 8, history) the run uses, and the column scheme that
# replaces that slot's scheme (driver.physics_plan). Modernisation lane mp-tempo (2026-11-08).
MP_COLUMNS = {"tempo": ("thompson",)}
MP_ENV = "NAMGPU_MP"


GWD_SCHEMES = ("nam", "ugwp", "off")


def _gwd_scheme(r: dict) -> str:
    v = (os.environ.get("NAMGPU_GWD") or str(r.get("gwd_scheme", "nam"))).strip().lower()
    if v not in GWD_SCHEMES:
        raise ValueError(f"gwd scheme {v!r}: choose one of {GWD_SCHEMES} (NAMGPU_GWD / --gwd / configfile gwd_scheme)")
    return v


def _gwdflg(r: dict) -> bool:
    return {"off": False, "ugwp": True}.get(_gwd_scheme(r), bool(r["gwdflg"]))


def load(configfile: Path | None = None, npsfile: Path | None = None) -> NamConfig:
    r = window(row_window(parse_configfile(configfile or PARM / "nam_configfile")))
    from .physics import suites as _suites  # noqa: PLC0415  (a suite row's env knobs and configfile keys)
    r = _suites.prepare(r)
    mp = os.environ.get(MP_ENV, "").strip()
    if mp:            # NAMGPU_MP=tempo: the column microphysics on the configured grid (thompson layout, np3d 8)
        if mp not in MP_COLUMNS:
            raise ValueError(f"{MP_ENV}={mp!r}: known column microphysics are {sorted(MP_COLUMNS)}")
        r = dict(r, microphysics=mp, np3d=8, spec_adv=True)
    if os.environ.get(RADIATION_ENV, "").strip() == "rrtmgp":
        r["shortwave"] = r["longwave"] = "rrtmgp"
    # Scheme overrides for modernisation arms (port addition): the configfile and its static set stay as they
    # are; only the named scheme key changes. NAMGPU_CONVECTION=ntiedtke picks New Tiedtke in CUCNVC.
    for env, key in SCHEME_ENV.items():
        v = os.environ.get(env, "").strip()
        if v:
            r[key] = v
    # NAMGPU_FAST_MATH=2: the long-step profile's step and cadences on the 12 km parent row (refused elsewhere)
    from . import fast_profile  # noqa: PLC0415
    r = fast_profile.apply(r, configfile or PARM / "nam_configfile")
    npsfile = npsfile or nps_namelist(r)
    pt, ptsgm, levs = parse_nps_coord_levs(npsfile)
    flags = parse_nps_flags(npsfile)
    dt = r["dt_int"] + (r["dt_num"] / r["dt_den"] if r["dt_den"] else 0.0)
    fdt = r["filt_dt_int"] + (r["filt_dt_num"] / r["filt_dt_den"] if r["filt_dt_den"] else 0.0)
    cfg = NamConfig(
        raw=r, im=r["im"], jm=r["jm"], lm=r["lm"], tph0d=r["tph0d"], tlm0d=r["tlm0d"],
        wbd=r["wbd"], sbd=r["sbd"], dt=dt, filt_dt=fdt, nphs=r["nphs"], nprecip=r["nprecip"],
        nrads=r["nrads"], nradl=r["nradl"], idtad=r["idtad"], idtadt=r["idtadt"],
        lnsh=r["lnsh"], lnsv=r["lnsv"], secadv=r["secadv"], smag2=r["smag2"],
        codamp=r["codamp"], wcor=r["wcor"], hydro=r["hydro"], global_=r["global"],
        microphysics=MP_COLUMNS.get(str(r["microphysics"]).strip(), (str(r["microphysics"]),))[0],
        mp_column=("" if str(r["microphysics"]).strip() not in MP_COLUMNS else str(r["microphysics"]).strip()),
        convection=r["convection"],
        turbulence=os.environ.get("NAMGPU_TURBULENCE") or r["turbulence"],
        sfc_layer=os.environ.get("NAMGPU_SFC_LAYER") or r["sfc_layer"],
        land_surface=r["land_surface"], shortwave=r["shortwave"], longwave=r["longwave"],
        gwdflg=_gwdflg(r), gwd_scheme=_gwd_scheme(r), rhgrd=r["rhgrd"], np3d=r["np3d"],
        filter_method=int(r["filter_method"]), pt=pt, ptsgm=ptsgm, coord_levs=levs,
        win_i0=int(r.get("win_i0", 0)), win_j0=int(r.get("win_j0", 0)), wbd0=r.get("wbd0"), sbd0=r.get("sbd0"),
        **flags,
    )
    from .physics import suites  # noqa: PLC0415  (physics suite row: configfile keys it owns)
    suites.apply(cfg)
    return cfg


# The NAM schemes whose kernels hold exactly 60 levels a column (BMJ_LM, phys_gwd_driver.LM_KERNEL), and what turns each off.
LEVELS_FIXED = 60


def level_refusal(cfg) -> str:
    """Why this run's number of levels cannot run with its physics, in one line; empty when it can.

    The breakage it prevents: lm 40 or 50 with the NAM's convection or its mountain drag stopped at the first physics
    call ("the kernel is sized for 60 levels"), after the download, the start and the boundary files. Without the two,
    40 and 50 levels run."""
    from .physics import suites  # noqa: PLC0415
    lm = int(cfg.lm)
    if lm == LEVELS_FIXED or suites.row(suites.selected(cfg.raw)).get("plan", "base") != "base":
        return ""
    bad = []
    if str(cfg.convection).strip() == "bmj":
        bad.append(("the BMJ convection (convection: bmj)", "convection: none"))
    if cfg.gwdflg and cfg.gwd_scheme == "nam":
        bad.append(("the NAM's mountain drag (gwdflg: true)", "gwdflg: false or --gwd off"))
    if not bad:
        return ""
    return (f"{lm} levels with {' and '.join(b[0] for b in bad)}: {'its kernels hold' if len(bad) == 1 else 'their kernels hold'} "
            f"{LEVELS_FIXED} levels. Keep lm {LEVELS_FIXED}, or set {' and '.join(b[1] for b in bad)}")



# The parts of the hrrr_next suite that a run may switch on their own, each a stage of gpuwm after one of its schemes (the
# module gpuwm.core.<name> holds what it does): the configfile keys and their defaults. A suite's row turns them on.
WET_HAIL = {"wet_hail": False, "wet_hail_refl_mode": "nexrad_realistic", "wet_hail_refl_blend": 0.25,
            "wet_hail_phys_frac": 0.25, "wet_hail_physics": True, "wet_hail_radar": True, "wet_hail_cloud_riming": False}
WINTER_PBL = {"winter_pbl": False}
LAND_FLUX = {"land_flux": False, "land_flux_use_urban_frac": False}
RAD_SHADE = {"rad_shade": False, "rad_shade_mode": "hybrid", "rad_shade_anvil_hops": 1, "rad_shade_terrain": True}
RUC_FORM = {"ruc_version": "wrf_461"}                # the form of the RUC land model
SUITE_PARTS = {"wet_hail": ("wet hail", WET_HAIL), "winter_pbl": ("winter boundary layer", WINTER_PBL),
               "land_flux": ("land flux", LAND_FLUX), "rad_shade": ("radiation shading", RAD_SHADE), "ruc_version": ("RUC", RUC_FORM)}
# what each part follows: the slot of the suite's row it needs, the scheme there, its name, and the module that carries it
_PART_NEEDS = {"wet_hail": ("mp_physics", 900, "the TEMPO microphysics", "wet_hail"),
               "winter_pbl": ("bl_pbl_physics", 5, "the MYNN boundary layer", "winter_pbl"),
               "land_flux": ("sf_surface_physics", 3, "the RUC land model", "land_flux"),
               "rad_shade": ("ra_sw_physics", 4, "the RRTMG radiation", "rad_shade"),
               "ruc_version": ("sf_surface_physics", 3, "the RUC land model", "ruc_8c9f1a8_gpu")}
_WORDS = {"wet_hail_refl_mode": ("nexrad_realistic", "legacy"), "rad_shade_mode": ("hybrid",), "ruc_version": ("wrf_461", "ruc_8c9f1a8")}
_YES, _NO = ("true", ".true.", "1"), ("false", ".false.", "0")       # in any case; every other word is refused by name


def suite_parts(raw: dict) -> dict:
    """The keys of SUITE_PARTS that the configfile (or NAMGPU_CONFIG_SET) names, each with its own type; ValueError in one
    line.

    The breakage it prevents: a switch read as text.  "off", "no" or ".F." is a non-empty string, which Python takes for
    true, so that a run asked to leave the scheme off ran it. Such a word is refused."""
    out = {}
    for key, value in raw.items():
        name, known = next((SUITE_PARTS[p] for p in SUITE_PARTS if str(key).startswith(p)), (None, None))
        if known is None:
            continue
        if key not in known:
            raise ValueError(f"{key}: no such setting. The {name} settings are {', '.join(known)}")
        default, text = known[key], str(value).strip().strip("'\"")
        if isinstance(default, bool):
            if text.lower() not in _YES + _NO:
                raise ValueError(f"{key}: {text} is neither true nor false (true, false, .true., .false., 1 or 0)")
            out[key] = text.lower() in _YES
        elif isinstance(default, int):               # cells the anvil shadow walks toward the sun
            if not (text.isascii() and text.isdigit() and int(text) <= 16):
                raise ValueError(f"{key}: {text} is not a whole number from 0 to 16")
            out[key] = int(text)
        elif isinstance(default, float):
            try:
                out[key] = float(text)
            except ValueError:
                raise ValueError(f"{key}: {text} is not a number") from None
            if not 0.0 <= out[key] <= 1.0:
                raise ValueError(f"{key}: {text} is outside 0 to 1")
        else:
            if key in _WORDS and text not in _WORDS[key]:
                raise ValueError(f"{key}: {text} is not {' or '.join(_WORDS[key])}")
            out[key] = text
    return out


AS_RELEASE = "NAMGPU_AS_RELEASE"
AS_RELEASES = {"0.3.5": ("nam", "hrrrv5", "rapv5", "woof-nam-next-12km", "woof-nam-next-7p6km")}


def as_release() -> str:
    """The earlier version whose words this run gives, or "" (the default): NAMGPU_AS_RELEASE=0.3.5 takes back together every
    change of a default run's digits since then, each of which also has a switch of its own (README "Physics suites and options")."""
    said = os.environ.get(AS_RELEASE, "").strip()
    if said and said not in AS_RELEASES:
        raise ValueError(f"{AS_RELEASE}: {said} is not a version a run can repeat ({', '.join(AS_RELEASES)})")
    return said


def start_soil_levels(raw: dict) -> int:
    """9: RUC starts from the source's own nine soil levels (HRRR, RAP and RRFS have them); 4: from the start's four Noah layers, as
    in 0.3.5. The configfile key start_soil_levels, else 9 for a suite whose row says ruc_soil."""
    from .physics import suites  # noqa: PLC0415
    if "start_soil_levels" not in raw:
        return 9 if suites.row(suites.selected(raw)).get("ruc_soil") and not as_release() else 4
    text = str(raw["start_soil_levels"]).strip().strip("'\"")
    if text not in ("9", "4"):
        raise ValueError(f"start_soil_levels: {text} is neither 9 nor 4")
    return int(text)


def start_soil_rescaled(raw: dict) -> bool:
    """Whether the soil water of a start is placed on the soils of RUC (init/ruc_water.py): the configfile key start_soil_rescaled,
    else true for a suite whose row says ruc_soil. False is the start of 0.3.5, which took the source's water as it was."""
    from .physics import suites  # noqa: PLC0415
    if "start_soil_rescaled" not in raw:
        return bool(suites.row(suites.selected(raw)).get("ruc_soil")) and not as_release()
    text = str(raw["start_soil_rescaled"]).strip().strip("'\"")
    if text.lower() not in _YES + _NO:
        raise ValueError(f"start_soil_rescaled: {text} is neither true nor false (true, false, .true., .false., 1 or 0)")
    return text.lower() in _YES


def start_water(raw: dict) -> bool:
    """Whether the run's suite keeps the cloud, rain and snow of its start: the configfile key start_water, else what the suite's
    row says. False is the start of 0.3.5, which lost them in the first step."""
    from .physics import suites  # noqa: PLC0415
    if "start_water" not in raw:
        return bool(suites.row(suites.selected(raw)).get("start_water")) and not as_release()
    text = str(raw["start_water"]).strip().strip("'\"")
    if text.lower() not in _YES + _NO:
        raise ValueError(f"start_water: {text} is neither true nor false (true, false, .true., .false., 1 or 0)")
    return text.lower() in _YES


# rad_shade looks 32 rows up and down the grid for a hill before the sun; a card holds 3 rows of its neighbour's.
RAD_SHADE_ONE_CARD = ("rad_shade: true runs on one card: a hill 32 rows away shades a cell, and a card holds 3 rows of its "
                      "neighbour's. Take --cards 1, or leave the shading off with NAMGPU_CONFIG_SET=rad_shade=false")


def suite_parts_refusal(cfg, cards: int = 1) -> str:
    """Why this run's SUITE_PARTS, its suite's row included, cannot run, in one line; empty when they can, and always when
    they are off and their settings read."""
    import importlib.util  # noqa: PLC0415
    from .physics import suites  # noqa: PLC0415
    try:
        got = suite_parts(cfg.raw)
        start_water(cfg.raw), start_soil_levels(cfg.raw), start_soil_rescaled(cfg.raw)
    except ValueError as e:
        return str(e)
    name = suites.selected(cfg.raw)
    if as_release() and name not in AS_RELEASES[as_release()]:
        return f"{AS_RELEASE}={as_release()}: that version has no physics suite {name}"
    for key, mark in (("start_water", "start_water"), ("start_soil_levels", "ruc_soil"), ("start_soil_rescaled", "ruc_soil")):
        if key in cfg.raw and mark not in suites.row(name):
            with_it = [n for n in suites.names() if mark in suites.row(n)]
            return f"{key} is a setting of the suites {', '.join(with_it)}, not {name}"
    row = suites.row(name).get("arwen_selection") or {}
    for key, (slot, needs, what, unit) in _PART_NEEDS.items():
        on = got.get(key, row.get(key, False))
        if not on or on == "wrf_461":
            continue
        said = f"{key}: {'true' if on is True else on}"
        if row.get(slot) != needs:
            runs = [n for n in suites.names() if (suites.row(n).get("arwen_selection") or {}).get(slot) == needs]
            return f"{said} needs a suite with {what} ({', '.join(runs)}), not {name}"
        if importlib.util.find_spec(f"gpuwm.core.{unit}") is None:
            if key in got:
                return f"{said} needs a gpuwm that carries it (gpuwm.core.{unit}); the installed one does not"
            return f"the physics suite {name} needs a gpuwm that carries it (gpuwm.core.{unit}); {_gpuwm_here()}"
        if key == "land_flux" and got.get("land_flux_use_urban_frac"):
            return "land_flux_use_urban_frac: true needs a map of the urban share of each cell, which a NAM case does not hold"
        if key == "rad_shade" and cards > 1:
            return RAD_SHADE_ONE_CARD
    return ""


def _gpuwm_here() -> str:
    from importlib import metadata  # noqa: PLC0415
    try:
        return f"this one is {metadata.version('gpuwm')}: pip install -U gpuwm"
    except metadata.PackageNotFoundError:
        return "none is installed: pip install -U gpuwm"

if __name__ == "__main__":
    c = load()
    print({k: v for k, v in c.__dict__.items() if k not in ("raw", "coord_levs")})
    print("dlmd", c.dlmd, "dphd", c.dphd, "nlev_int", len(c.coord_levs))
