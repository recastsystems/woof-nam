"""The physics suites the adjoint covers, and the refusal of everything else by name.

``covered`` (the default): RRTMGP shortwave and longwave, YSU boundary layer, revised MM5 surface layer
(sfclayrev), Noah land surface, Ferrier-Aligo microphysics (fer_hires), no convection, and the NMMB gravity-wave
drag (on or off).

``nam-default`` (experimental, asked for by name): WOOF-NAM's default NAM suite, RRTM shortwave and longwave, MYJ
boundary layer with its surface layer (JSFC), Noah, fer_hires, gravity-wave drag on or off, and convection off.
BMJ convection, the default suite's convection, is refused by name (:data:`REFUSED`): the reverse kernel's own
forward does not reproduce the released BMJ kernel. Run the default suite with ``convection=none`` to use it.

A session is also refused for a nest that runs with a live parent, a run split over several cards, and while the
digital filter's legs run (a start's initialisation; the forecast steps after it are covered): those paths launch
kernels no adjoint is written for.
"""
from __future__ import annotations

SUITES = ("covered", "nam-default")

#: config attribute -> the values each suite's adjoint covers
SUPPORTED = {
    "shortwave": ("rrtmgp",),
    "longwave": ("rrtmgp",),
    "turbulence": ("ysu",),
    "sfc_layer": ("sfclayrev",),
    "land_surface": ("noah",),
    "microphysics": ("fer_hires",),
    "convection": ("none",),
}
SUPPORTED_NAM_DEFAULT = {
    "shortwave": ("rrtm",),
    "longwave": ("rrtm",),
    "turbulence": ("myj",),
    "sfc_layer": ("myj",),
    "land_surface": ("noah",),
    "microphysics": ("fer_hires",),
    "convection": ("none",),
}

#: schemes of the default suite whose adjoint is refused, and why (each named in the refusal)
REFUSED = {
    ("convection", "bmj"): "BMJ convection: its reverse kernel's own forward (phys_bmj_bmjdrv_column) does not "
                           "reproduce the released kernel's outputs, so its derivative is of another computation",
}

#: nam-default differentiates its short-wave path. The two kernels that were open (the short-wave solver and
#: band 20) pass their checks one by one on sm_120 and on sm_89 (the kernel's own forward against the released
#: kernel, dot tests, repeat, Taylor), and the whole step passed with the path differentiated (daytime clear
#: start, 1 and 6 steps, sm_120: docs/adjoint.md). NAMGPU_AD_SHORTWAVE=held holds the path as it was held before
#: that check: the solver passes no gradient back and band 20's adjoint is not launched. The forecast is
#: untouched either way.
HELD_SHORTWAVE = ("phys_rrtm_sw_spcvrtc", "rrtm_sw_taumol20")
ENV_SHORTWAVE = "NAMGPU_AD_SHORTWAVE"
HOLDS_NAM_DEFAULT = ("suite nam-default with NAMGPU_AD_SHORTWAVE=held holds its short-wave path: the adjoints of "
                     "phys_rrtm_sw_spcvrtc (the short-wave solver) and rrtm_sw_taumol20 (band 20) are not used, so "
                     "short-wave fluxes and heating pass no gradient back; long-wave radiation, MYJ, its surface "
                     "layer, Noah, Ferrier-Aligo and the dynamics are differentiated")
LIVE_NAM_DEFAULT = ("suite nam-default: the short-wave path is differentiated (phys_rrtm_sw_spcvrtc and "
                    "rrtm_sw_taumol20; the whole step passed with them on a daytime clear start, 1 and 6 steps, "
                    "sm_120); NAMGPU_AD_SHORTWAVE=held holds it")


def shortwave_live() -> bool:
    """True unless NAMGPU_AD_SHORTWAVE=held asks for the short-wave path held (the default is live)."""
    import os  # noqa: PLC0415
    v = os.environ.get(ENV_SHORTWAVE, "live").strip().lower()
    if v not in ("held", "live"):
        raise ValueError(f"{ENV_SHORTWAVE} must be held or live, not {v!r}")
    return v == "live"


def shortwave_line() -> str:
    """The one line both doors print about the short-wave path of nam-default."""
    return LIVE_NAM_DEFAULT if shortwave_live() else HOLDS_NAM_DEFAULT

#: kernels of the nam-default family that no checked start launched (kernel by kernel on the cloudy and clear
#: real 3 km starts, and the whole step on the clear one): their adjoints were never run, so a step that
#: launches one is refused, naming it
NOT_LAUNCHED = {
    **{k: "BMJ convection" for k in ("phys_bmj_bmjdrv_column", "phys_bmj_driver_prep", "phys_bmj_driver_post",
                                     "phys_bmj_driver_rad_reset")},
    **{k: "a path of the RRTM radiation unit" for k in (
        "fer_fpvs_eval", "rrtm_post_cloud_old", "grrad_clouds_gfdl_fill", "grrad_top_copy", "grrad_clouds_np8_prep",
        "grrad_clouds_diag_vvel", "grrad_clouds_diag_cvt", "phys_rrtm_setaer_volc", "rrtm_sw_setcoef")},
}

#: what to put in NAMGPU_CONFIG_SET to run a forecast each suite covers
#: the physics and radiation schedule every gate of both suites ran with: physics, microphysics and radiation on
#: every step, advection of every tracer on every step. A plain nest's configfile calls them less often (nphs 2,
#: nprecip 2, nrads and nradl 192), so these go into NAMGPU_CONFIG_SET with the scheme choices.
STEP_SETTINGS = ("nphs", "nprecip", "nrads", "nradl", "idtad", "idtadt")
STEP_CONFIG_SET = "nphs=1,nprecip=1,nrads=1,nradl=1,idtad=1,idtadt=1"
CONFIG_SET = ("shortwave=rrtmgp,longwave=rrtmgp,turbulence=ysu,sfc_layer=sfclayrev,land_surface=noah,"
              "microphysics=fer_hires,convection=none," + STEP_CONFIG_SET)
CONFIG_SET_NAM_DEFAULT = "convection=none," + STEP_CONFIG_SET

DESCRIPTION = ("RRTMGP radiation, YSU boundary layer, revised MM5 surface layer, Noah land surface, "
               "Ferrier-Aligo microphysics, no convection, gravity-wave drag on or off")
DESCRIPTION_NAM_DEFAULT = ("EXPERIMENTAL: the NAM default suite, RRTM radiation, MYJ boundary layer and surface "
                           "layer, Noah, Ferrier-Aligo, gravity-wave drag on or off, convection off (BMJ refused); "
                           "RRTM's clouds are held")


class UnsupportedSuite(ValueError):
    """The run's physics or setup is outside what the adjoint covers."""


def table(name: str) -> dict:
    if name not in SUITES:
        raise ValueError(f"suite must be one of {SUITES}, not {name!r}")
    return SUPPORTED if name == "covered" else SUPPORTED_NAM_DEFAULT


def problems(cfg, name: str = "covered") -> list[str]:
    """Every reason ``cfg`` is outside suite ``name``, as one line each (empty when covered)."""
    bad = []
    for attr, allowed in table(name).items():
        val = str(getattr(cfg, attr, "")).strip().lower()
        if val in allowed:
            continue
        why = REFUSED.get((attr, val)) if name == "nam-default" else None
        if why:
            bad.append(f"{attr}={val} is refused: {why}")
        else:
            bad.append(f"{attr}={val or '(unset)'} has no adjoint in the {name} suite (covered: {', '.join(allowed)})")
    return bad


def step_problems(cfg) -> list[str]:
    """Every step setting of ``cfg`` outside what the gates ran with, as one line each (empty when all are 1).

    The breakage it prevents: with nprecip > 1 the step launches ``cltend`` (temperature change by cloud
    processes spread over NPRECIP steps), which has no adjoint, and the recording stopped minutes in with a
    MissingAdjoint traceback (woof-nam adjoint-test --suite nam-default on a plain 3 km nest). The other settings
    change which steps call the boundary layer, radiation and tracer advection; no gate has run with any of them
    other than 1, so no gradient is offered on that strength."""
    bad = []
    for key in STEP_SETTINGS:
        v = getattr(cfg, key, None)
        if v is None:
            continue
        try:
            n = int(v)
        except (TypeError, ValueError):
            n = None
        if n == 1:
            continue
        if key == "nprecip":
            bad.append(f"nprecip={v}: a step with nprecip > 1 launches cltend (cloud-process heating spread over "
                       "nprecip steps), which has no adjoint")
        else:
            bad.append(f"{key}={v}: every gate of the adjoint ran with {key}=1; a step schedule with {key}={v} has "
                       "not been checked")
    return bad


def gwd_problems(cfg, st) -> list[str]:
    """gwdflg on over a state that holds no gravity-wave drag terrain fields, as one line (empty otherwise).

    The breakage it prevents: a plain nest runs gwdflg=false and its restart keeps no GWD terrain fields; with
    gwdflg=true set for the adjoint's run, the recorded forecast stopped in the GWD driver with KeyError 'HCNVX'
    (woof-nam adjoint-test --suite nam-default on a plain 87 x 101 nest). Both suites cover the drag on or off."""
    on = str(getattr(cfg, "gwdflg", "false")).strip().lower() in ("true", ".true.", "t", "1", "yes")
    fields = getattr(st, "fields", None)
    if not on or not isinstance(fields, dict):
        return []
    from namgpu.physics.gwd.phys_gwd_driver import _TERRAIN2  # noqa: PLC0415
    missing = [n for n in _TERRAIN2 if n not in fields]
    if not missing:
        return []
    return [f"gwdflg=true, but this run's state holds no gravity-wave drag terrain fields ({', '.join(missing[:3])}"
            f"{', ...' if len(missing) > 3 else ''}): the run was made with gwdflg=false; leave gwdflg as the run "
            "had it (both suites cover the drag on or off)"]


def detect(cfg) -> str | None:
    """The suite ``cfg`` is in, or None."""
    for name in SUITES:
        if not problems(cfg, name):
            return name
    return None


#: the least CUDA compute capability nam-default is offered on (89 is 8.9, sm_89): its whole step has passed on
#: 12.0 (1 and 6 steps) and on 8.9 (1 step, RTX 4090), and on nothing older
NAM_DEFAULT_MIN_CAPABILITY = 89


def check_card(name: str, compute_capability) -> None:
    """Refuse suite ``name`` on a card architecture where its whole step has not been checked.
    ``compute_capability`` as CuPy gives it ("89" for 8.9). Breakage it prevents: a gradient offered on an
    architecture on the strength of another's gates alone. What was measured on an RTX 4090 (sm_89), kernel by kernel on a real
    cloudy 3 km start: the differentiated MYJ kernel's float32 forward differs from the forecast's MYJ in 5,980
    of 449,988 values, and that is where NVRTC fuses multiply-adds, not another computation: the two are
    separately compiled, the released kernel itself differs between an RTX 4090 and an RTX PRO 6000 in 16,726
    values on one launch, and with neither contracted the two are equal word for word on both cards. Three
    long-wave band checks stopped there on an illegal address in the per-kernel check's Taylor step, which had
    moved absorber amounts below zero (tools/ad_nam_default_check.py keeps the sign since). The whole step
    (woof-nam adjoint-test --suite nam-default, the short-wave path differentiated, 1 step, daytime clear start)
    has since passed on an RTX 4090 with the recorded forecast byte for byte the released 0.2.2's own process, so
    sm_89 is offered; nothing below it has run. The covered suite is not affected.
    ``NAMGPU_AD_UNCHECKED_CARD=1`` lets the suite through and says so on stderr: it is how that whole step is
    run on such a card in the first place."""
    if name != "nam-default":
        return
    cc = int(str(compute_capability))
    if cc < NAM_DEFAULT_MIN_CAPABILITY:
        import os  # noqa: PLC0415
        import sys  # noqa: PLC0415
        if os.environ.get("NAMGPU_AD_UNCHECKED_CARD") == "1":
            print(f"namgpu.ad: suite nam-default on compute capability {cc // 10}.{cc % 10} (sm_{cc}), where its "
                  "whole-step gates have not run: allowed by NAMGPU_AD_UNCHECKED_CARD=1, unchecked", file=sys.stderr)
            return
        raise UnsupportedSuite(
            f"namgpu.ad suite nam-default is refused on this card (compute capability {cc // 10}.{cc % 10}, sm_{cc}): "
            "its whole-step gates (woof-nam adjoint-test --suite nam-default) have run on compute capability 12.0 "
            "(sm_120) and 8.9 (sm_89, an RTX 4090) only, and no gradient of it is offered on another architecture on "
            "that strength. NAMGPU_AD_UNCHECKED_CARD=1 runs it anyway (unchecked). The covered suite runs on every "
            "card the forecast runs on.")


def check_options(name: str, cloud_fraction: str, regularisation=None) -> None:
    """Options a suite refuses, by name."""
    if name == "nam-default" and regularisation is not None:
        if getattr(regularisation, "pbl_top", "exact") != "exact":
            raise UnsupportedSuite("namgpu.ad suite nam-default runs the MYJ boundary layer: pbl_top='held' is refused "
                                   "(it holds the top height of the YSU boundary layer, which this suite does not run)")
        if float(getattr(regularisation, "microphysics_table_width", 0.0)) > 0.0:
            raise UnsupportedSuite("namgpu.ad suite nam-default: microphysics_table_width is refused (the "
                                   "interpolated Ferrier-Aligo adjoint was checked only in the covered suite; no "
                                   "run of it exists in this one)")
    if name == "nam-default" and cloud_fraction != "held":
        raise UnsupportedSuite("namgpu.ad suite nam-default holds RRTM's clouds: cloud_fraction='live' is refused "
                               "(the derivatives of phys_rrtm_progcld2_column and phys_rrtm_lw_cldprop fail the Taylor "
                               "test on a real cloudy start); use cloud_fraction='held'")


def check(ctx, name: str = "covered") -> None:
    """Raise :class:`UnsupportedSuite` naming every scheme or path suite ``name`` does not cover."""
    bad = problems(ctx.cfg, name) + step_problems(ctx.cfg) + gwd_problems(ctx.cfg, getattr(ctx, "st", None))
    if getattr(ctx, "parent_run", None) is not None:
        bad.append("a nest coupled to a live parent: the coupling kernels have no adjoint")
    from namgpu import parallel  # noqa: PLC0415
    if parallel.get(ctx) is not None:
        bad.append("a run split over several cards: the halo exchange has no adjoint")
    if getattr(ctx, "filter_active", False):
        bad.append("the digital filter is running: its legs have no adjoint")
    from namgpu import state  # noqa: PLC0415
    if state.fit_on():
        bad.append("the small-card memory path drops work arrays inside a step, which a recording must keep: "
                   "set NAMGPU_MEMORY_PATH=full before namgpu is imported (woof-nam adjoint-test does)")
    from namgpu import kernels  # noqa: PLC0415
    if kernels.kernel_guards():
        bad.append(f"{kernels.KERNEL_GUARDS_ENV}=1: the guarded BMJ and short-wave kernels have no adjoint (the "
                   "adjoint's kernels follow the released text); unset it for a recording")
    if kernels.fast_math_asked() and kernels.fast_kernels():
        bad.append(f"{kernels.FAST_MATH_ENV}={kernels.fast_math_asked()}: the binary32 physics has no adjoint (the "
                   "adjoint's kernels follow the released text) and moves the forecast the gradient is checked "
                   "against; unset it for a recording")
    kernels.select_released_path()         # not asked for, the default gives way: the derivatives are of that step
    if bad:
        if name == "covered":
            other = "" if problems(ctx.cfg, "nam-default") else (
                "\nThis run is in the NAM default suite without convection: ask for it with suite=\"nam-default\" "
                "(woof-nam adjoint-test --suite nam-default; experimental)")
            raise UnsupportedSuite("namgpu.ad covers one physics suite by default (" + DESCRIPTION + "); this run "
                                   "is outside it:\n  " + "\n  ".join(bad)
                                   + f"\nA covered forecast: NAMGPU_CONFIG_SET={CONFIG_SET}" + other)
        raise UnsupportedSuite("namgpu.ad suite nam-default (" + DESCRIPTION_NAM_DEFAULT + "); this run is outside "
                               "it:\n  " + "\n  ".join(bad)
                               + f"\nA covered forecast in the NAM default suite: NAMGPU_CONFIG_SET={CONFIG_SET_NAM_DEFAULT}")
