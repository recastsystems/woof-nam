"""The `woof-nam` command: one front door for the steps the README walks through.

Each subcommand runs the same code as its `python -m ...` form, with the same options.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import textwrap


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Wraps a one-paragraph description to the terminal; keeps multi-line text (examples) as written."""

    def _fill_text(self, text, width, indent):
        if "\n" in text:
            return super()._fill_text(text, width, indent)
        return textwrap.fill(" ".join(text.split()), width, initial_indent=indent, subsequent_indent=indent)

# name -> (module, summary). The module's main(argv) does the work and owns --help.
COMMANDS = {
    "fetch": ("namgpu.init.init_fetch_case",
              "download one case's inputs: the NAM analysis, GFS and MRMS from NOAA's open data on AWS, or another "
              "start source's (--source: IFS, ERA5, GEFS, RAP, HRRR, RRFS, AIFS, AIGFS)"),
    "static": ("namgpu.init.gfs_start",
               "build the NAM grid's static surface fields once (needed by GFS starts)"),
    "init": ("namgpu.run_init_case",
             "build the initial state only and write its 0 h history and maps (no forecast)"),
    "nest": ("namgpu.nest.cli",
             "run a 1.5, 3, 4, 5, 7.6 or 12 km domain anywhere on Earth from GFS, IFS, ERA5, GEFS, RAP, HRRR, "
             "RRFS, AIFS, AIGFS or a WOOF-NAM parent: static, start, boundaries, forecast, maps and sheets in "
             "one command"),
    "suite": ("namgpu.suite.cli",
              "one cycle of the WOOF-NAM suite: the 12 km parent and the CONUS, Alaska, Hawaii, Puerto Rico and "
              "fire-weather nests NCEP ran beside it, with their GRIB2 files, on every card of one machine"),
    "run": ("namgpu.run_forecast",
            "run one forecast: hourly history, maps and a timing receipt"),
    "bench": ("namgpu.bench",
              "the benchmark recipes that ship with the package (list, show, run) and the report of a run's "
              "figures from its own receipts (docs/benchmarks.md)"),
    "ensemble": ("namgpu.ensemble",
                 "run a named member roster (parm/ensembles/*.json): one forecast per member, its physics keys, "
                 "source member and soil factor, over one or more cards"),
    "maps": ("namgpu.io.maps",
             "draw maps from history files"),
    "columns": ("namgpu.io.columns",
                "write the any-point sounding column store (.wcol per hour) from history files"),
    "side-by-side": ("namgpu.io.io_referee_panels",
                     "draw MRMS | WOOF-NAM | archived NAM panels, then compose comparison sheets"),
    "products": ("namgpu.io.products",
                 "write the hourly NAM product files (nam.tHHz.awphysFF.tm00.grib2 on grid 218) from a run's history"),
    "inventory": ("namgpu.products.inventory",
                  "account for every archived NAM record and level, and check existing GRIB2 message bytes"),
    "fetch-geog": ("namgpu.geog_fetch",
                   "stage the WPS_GEOG terrain and land data `nest`, `suite` and `run` read under ~/WPS_GEOG, with "
                   "gpuwm's pinned fetch (--terrain-only: the terrain alone, all the 12 km `run` reads)"),
    "fetch-bridges": ("namgpu.exporter",
                      "download the GRIB2 writer `woof-nam products` uses (rw_rrfs_upp), checked against this "
                      "release's SHA-256 pin"),
    "score": ("namgpu.io.namscore",
              "score runs against observations (ASOS T2/Td2/wind, MRMS reflectivity FSS, Stage IV 6 h QPE, the archived NAM) "
              "and draw obs | control | run sheets, one command"),
    "fetch-soil-cdf": ("namgpu.init.soil_cdf_fetch",
                       "download the monthly soil-moisture CDF tables the CDF soil start (NAMGPU_SOIL_START=cdf) reads, "
                       "checked against this release's SHA-256 pins"),
    "compare": ("namgpu.io.hist_compare",
                "check that two runs wrote the same history, bit for bit (e.g. 1 card against N cards)"),
    "doctor": ("namgpu.doctor",
               "check this machine (card, CuPy/NVRTC, terrain data, renderer, GRIB2 writer) and what its card can run"),
    "sources": ("namgpu.sources_cmd",
                "list every source a run can start from: its archive, the hours it posts, its edges (--json for the "
                "WOOF site's table)"),
    "licence-check": ("namgpu.licence_check",
                      "check the per-file licence notices in this install"),
    "adjoint-test": ("namgpu.ad._door_test",
                     "check the adjoint of the step against finite differences of the forecast, on a built-in "
                     "test state or a run's restart: the covered suite (RRTMGP, YSU) by default, the NAM "
                     "default suite without convection with --suite nam-default (experimental; "
                     "docs/adjoint.md)"),
    "sensitivity": ("namgpu.ad._door_sensitivity",
                    "the gradient of a forecast quantity with respect to the state some steps earlier (the adjoint)"),
}

SIDE_BY_SIDE_HELP = """\
usage: woof-nam side-by-side {mrms,archive,woof-nam,sheets} [options]

Draw the same products from each source with the same colour scales and map frame, then put them
side by side: MRMS (observed) | WOOF-NAM (your run) | archived NAM (same cycle).

steps (each has its own --help):
  mrms       panels from the fetched MRMS reflectivity:
               woof-nam side-by-side mrms --raw cases/2025-03-14_12z/raw/mrms --panels panels --hours 2025031418
  archive    panels from the archived NAM forecast of the same cycle (cycles before 2026-11-03 12Z):
               woof-nam side-by-side archive --raw cases/2025-03-14_12z/raw/nam --cycle 2025031412 --panels panels --hours 2025031418
  woof-nam   panels from your run's history files:
               woof-nam side-by-side woof-nam --history runs/2025-03-14_12z/wrfout_d01_* --panels panels --hours 2025031418
  sheets     compose the panels into one sheet per product and hour:
               woof-nam side-by-side sheets --panels panels --out sheets --hours 2025031418

--hours takes valid times as YYYYmmddHH (one or more). A sheet needs every source's panel for its hour
(reflectivity: MRMS, WOOF-NAM, archived NAM; 2 m temperature and precipitation: WOOF-NAM, archived
NAM); a missing panel stops with its path.
"""


def _usage() -> str:
    from namgpu import __version__
    w = max(len(n) for n in COMMANDS)
    lines = [f"usage: woof-nam <command> [options]      (woof-nam {__version__})", "",
             "WOOF-NAM: the NAM 12 km (NMMB) model on the GPU: one NVIDIA card with 24 GB or more, or several",
             "cards of one machine (woof-nam run --cards N). Run every command from one working folder:",
             "cases/, static/ and runs/ are made there (or set NAMGPU_ROOT).", "", "commands:"]
    lines += [f"  {n:<{w}}  {s}" for n, (_, s) in COMMANDS.items()]
    lines += ["", "Each command has --help. A first run, in order:",
              "  woof-nam fetch --cycle 2025031412 --hours 24 --case-dir cases/2025-03-14_12z",
              "  woof-nam static cases/2025-03-14_12z/raw/nam/bgrd3d00.grib2",
              "  woof-nam run --case 2025-03-14_12z --source native --hours 24 --out runs/2025-03-14_12z",
              "  woof-nam side-by-side --help",
              "On several cards of one machine, the same run with --cards N (same history from the same start state):",
              "  woof-nam run --case 2025-03-14_12z --source native --hours 24 --out runs/2025-03-14_12z-2c --cards 2",
              "  woof-nam compare runs/2025-03-14_12z runs/2025-03-14_12z-2c",
              "A start from a GFS forecast hour (hours 0-120, then every 3 h to 378), or at a chosen time:",
              "  woof-nam fetch --cycle 2026111212 --lead 201 --hours 24 --case-dir cases/2026-11-20_21z --gfs-only",
              "  woof-nam fetch --at 2026012315 --hours 24 --gfs-only",
              "  woof-nam run --case 2026-11-20_21z --source gfs --hours 24 --out runs/2026-11-20_21z",
              "Other grids are rows of parm/domains.json (woof-nam run --domain NAME), e.g. 4 km CONUS from GFS:",
              "  woof-nam fetch --cycle 2026110412 --hours 24 --case-dir cases/2026-11-04_12z --gfs-only --inputs-only",
              "  woof-nam run --case 2026-11-04_12z --source gfs --hours 24 --domain conus4 --cards 4 --out runs/4km"]
    return "\n".join(lines)


class _CommandProg:
    """Top-level parsers made while a command runs are named after it ("woof-nam run"), however Python started.

    argparse (3.14) takes the default name from __main__.__spec__, so under `python -m namgpu.cli` or pytest the
    usage line would read "python -m ..."; parsers that pass prog themselves (subparsers) are left alone.
    """

    def __init__(self, prog: str):
        self.prog, self.orig = prog, argparse.ArgumentParser.__init__

    def __enter__(self):
        prog, orig = self.prog, self.orig

        def init(parser, *args, **kw):
            if not args and kw.get("prog") is None:
                kw["prog"] = prog
            orig(parser, *args, **kw)
        argparse.ArgumentParser.__init__ = init
        return self

    def __exit__(self, *exc):
        argparse.ArgumentParser.__init__ = self.orig
        return False


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(_usage())
        return 0
    if argv[0] in ("-V", "--version"):
        from namgpu import __version__
        print(f"woof-nam {__version__}")
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd not in COMMANDS:
        print(f"woof-nam: unknown command {cmd!r}\n\n{_usage()}", file=sys.stderr)
        return 2
    mod_name = COMMANDS[cmd][0]
    if cmd == "side-by-side":
        if not rest or rest[0] in ("-h", "--help", "help"):
            print(SIDE_BY_SIDE_HELP)
            return 0
        if rest[0] == "sheets":
            mod_name, rest = "namgpu.io.io_referee_sheets", rest[1:]
            cmd = "side-by-side sheets"
    if cmd in ("nest", "suite", "ensemble") and not any(x in ("-h", "--help") for x in rest):
        # TEMPO or MYNN v6.1 asked for through the environment: one line now if gpuwm-hex is missing, not a traceback
        # at the physics start after the fetch and the start (`woof-nam run` checks its --physics-suite itself)
        from namgpu import hexdep
        hexdep.require(prog=f"woof-nam {cmd}")
    if cmd == "nest":
        rest = ["nest", *rest]                # namgpu.nest.cli parses the subcommand itself (tools/woof-nam nest)
    if cmd == "run":
        # `woof-nam run` itself decides the nest hand-off set (run_forecast.handoff_choice: on, on one card); a run
        # another door starts (python -m namgpu.run_forecast) keeps its configfile's choice
        import os
        os.environ.setdefault("NAMGPU_HISTORY_HANDOFF", "door")
    sys.argv[0] = f"woof-nam {cmd}"          # the command's name in its usage lines
    with _CommandProg(f"woof-nam {cmd}"):
        try:
            rc = importlib.import_module(mod_name).main(rest)
        except FileNotFoundError as e:
            # a WPS_GEOG dataset the command reads is not on disk (static_build.GeogMissing): its one line, which
            # names every missing dataset and the command that fetches them, in place of a traceback
            if type(e).__name__ != "GeogMissing":
                raise
            print(f"woof-nam {cmd}: refused: {e}", file=sys.stderr, flush=True)
            return 2
    return int(rc or 0)


if __name__ == "__main__":
    sys.exit(main())
