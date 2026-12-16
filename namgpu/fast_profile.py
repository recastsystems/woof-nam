"""NAMGPU_FAST_MATH=2: the long-step profile of the 12 km parent (experimental, off by default).

Level 2 of the one fast switch (namgpu.kernels.FAST_MATH_LEVELS; kernels.FAST_MATH_MEMBERS lists every member). It
runs everything of NAMGPU_FAST_MATH=1 and, on the 12 km parent (domain conus12, 954 x 835 x 60, the NAM's own
physics), these configfile values in place of the NAM's:

  dt 27 3/11 s (dt_int 27, dt_num 3, dt_den 11) in place of 25 s: 132 steps an hour in place of 144;
  nphs = nprecip = 6 in place of 2: turbulence, surface, convection and microphysics every 6 steps (164 s);
  idtad = idtadt = 4 in place of 2: passive and tracer advection every 4 steps;
  nrads = nradl = 88 in place of 48: short- and long-wave radiation every 40 min in place of 20 min;

and the radiation on a grid of every second row and column (namgpu/physics/rrtm/coarse_rad.py: 477 x 418 columns),
its heating rates and fluxes interpolated back to the full grid. Every one of these moves the forecast; README "Speed
and memory" gives by how much against observations.

Where it runs: one card, the conus12 row with the NAM physics, a start without the digital filter (the NAM's own
analysis, or --filter off). Anywhere else the run is refused by name (refusal() and config_refusal()): those
combinations have not been run, and a longer step on another grid can pass that grid's stability limit. The proof
mode (NAMGPU_FAST_KERNELS=0) and namgpu.ad refuse it, as they refuse NAMGPU_FAST_MATH=1 asked for by name.

A restart set written by this profile records its step length; resuming it at another step length is refused
(run_forecast: a set's hour is its step count times its dt)."""
from __future__ import annotations

import os

from namgpu import kernels

#: The configfile values the profile sets (the long step and the cadences).
PROFILE = {"dt_int": 27, "dt_num": 3, "dt_den": 11, "nphs": 6, "nprecip": 6, "idtad": 4, "idtadt": 4,
           "nrads": 88, "nradl": 88}
#: The radiation grid's stride (every second row and column).
COARSE = 2
#: The configfile values of the row the profile was measured on (parm/nam_configfile, the 12 km parent). A run whose
#: values differ (another grid, a NAMGPU_CONFIG_SET of one of these keys) is refused.
PARENT = {"im": 954, "jm": 835, "lm": 60, "dt_int": 25, "dt_num": 0, "nphs": 2, "nprecip": 2, "idtad": 2,
          "idtadt": 2, "nrads": 48, "nradl": 48}
#: Settings that change the physics the profile was measured with; any of them set is refused with the profile.
PHYSICS_ENVS = ("NAMGPU_PHYSICS_SUITE", "NAMGPU_MP", "NAMGPU_RADIATION", "NAMGPU_CONVECTION",
                "NAMGPU_NTIEDTKE_SHALLOW", "NAMGPU_TURBULENCE", "NAMGPU_SFC_LAYER", "NAMGPU_GWD")


def level() -> int:
    """The fast level in force: 0 off, 1 the binary32 physics (the default), 2 that and this profile (0 in the proof
    mode)."""
    return kernels.fast_math_level_set() if kernels.fast_kernels() else 0


def on() -> bool:
    return level() >= 2


def rad_coarse() -> int:
    """The radiation grid's stride for this call: COARSE under the profile, else 1 (and 1 while namgpu.ad records)."""
    return COARSE if on() and kernels.LAUNCH_HOOK is None else 1


def _name() -> str:
    return f"{kernels.FAST_MATH_ENV}=2 (the long-step profile of the 12 km parent)"


def config_refusal(r: dict, configfile) -> str | None:
    """Why the profile cannot apply to this configfile row, or None. r: the parsed configfile (after overrides)."""
    from namgpu.config import DEFAULT_CONFIGFILE, configfile_path  # noqa: PLC0415
    try:
        same = configfile_path(configfile).resolve() == DEFAULT_CONFIGFILE.resolve()
    except OSError:
        same = False
    if not same:
        return (f"{_name()} was measured on the conus12 row only; this run reads {configfile_path(configfile).name} "
                f"(a nest or another domain): use {kernels.FAST_MATH_ENV}=1")
    bad = [k for k, v in PARENT.items() if r.get(k) != v]
    if bad:
        return (f"{_name()} sets {', '.join(sorted(PROFILE))} itself; this run's configfile changes "
                f"{', '.join(bad)} (NAMGPU_CONFIG_SET?): unset that or use {kernels.FAST_MATH_ENV}=1")
    envs = [e for e in PHYSICS_ENVS if os.environ.get(e, "").strip()]
    if envs:
        return (f"{_name()} was measured with the NAM physics; {', '.join(envs)} changes it: unset it or use "
                f"{kernels.FAST_MATH_ENV}=1")
    return None


def apply(r: dict, configfile) -> dict:
    """config.load(): the row with the profile's values when the profile is on; refused (SystemExit) where it
    cannot apply. Unchanged when the profile is off."""
    if not on():
        return r
    why = config_refusal(r, configfile)
    if why:
        raise SystemExit(f"woof-nam: refused: {why}")
    return dict(r, **PROFILE)


def refusal(cards: int = 1, start: str = "cold", filter_method: int | None = None, moving: bool = False) -> str | None:
    """Why this run cannot take the profile, or None (woof-nam run, before the init)."""
    if not on():
        return None
    if cards > 1:
        return (f"{_name()} with --cards {cards}: the coarse radiation grid is not split over cards; run it on one "
                "card or use NAMGPU_FAST_MATH=1")
    if start == "spinup":
        return f"{_name()} with --start spinup: not run with the spin-up; use NAMGPU_FAST_MATH=1"
    if moving:
        return f"{_name()} with a moving window: not run with moves; use NAMGPU_FAST_MATH=1"
    if filter_method:
        return (f"{_name()} with the digital filter (filter_method {filter_method}): measured from the NAM's own "
                "analysis with no filter; start from it (--source native) or give --filter off")
    return None


def receipt() -> dict | None:
    """The receipt's record of the profile (None when off)."""
    if not on():
        return None
    return {"level": 2, "configfile": dict(PROFILE), "radiation_stride": rad_coarse()}
