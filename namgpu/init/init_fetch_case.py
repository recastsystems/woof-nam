"""init-fetch-case: fetch one case's raw inputs from AWS NODD into cases/<case>/raw/, for any domain.

Unit: init-fetch-case (group init, mode new, no Fortran counterpart, no GPU work).
Inputs:  ctx.start (datetime of the cycle, 00/06/12/18 UTC), ctx.case_dir (cases/<case>), ctx.cfg (the
         domain: its grid decides which regional rows apply), the init source (ctx.init_source or
         ctx.cfg.raw["init_source"], default gfs here), optional hours (default 48). Without ctx, pass
         cycle and case-dir explicitly.
Outputs: the rows of fetch_case.FETCH_ROWS that apply to this cycle and domain:
         raw/gfs/  GFS 0.25 deg analysis subset (the start) and forecast-lead subsets every 3 h covering the
                   run from the cycle boco_age_h older (boundaries; 6 h as operational NAM, 0 h for past
                   cases), anywhere on Earth, any cycle from 2021-01-01 00Z
         raw/nam/  NAM native analysis bgrd3d00, bgrdsfFF and grid 218 awphysFF(.sub), only where the domain
                   overlaps those grids and before the NAM retirement (2026-11-03 12Z)
         raw/mrms/ MRMS composite reflectivity nearest each hour, only where the domain overlaps MRMS CONUS
Kernel:  none (pure I/O: no kernel is expected, and UNITS.json records kernel ""). Fetches are I/O bound
         and run in a thread pool.
Limit:   hourly awphys.sub subsets cover f=1..36 (NAM's own hourly output limit).
Reuses:  namgpu/init/fetch_case.py (plan, fetch). Existing files are skipped ("have"), so a rerun fetches
         only what is missing. Failed referee/truth requests are reported, not counted.
Run:     python -m namgpu.init.init_fetch_case --cycle 2025031412 --hours 48 --case-dir cases/2025-03-14_12z
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

from namgpu.init import fetch_case
from namgpu.init.fetch_case import NAM, _mrms_hour, plan_source

UNIT = "init-fetch-case"
DEFAULT_HOURS = 48
DEFAULT_WORKERS = 16


def _nam_cycle_exists(cycle: datetime) -> bool:
    """True if NODD holds this cycle's NAM native analysis (or the check itself could not be made)."""
    import urllib.error  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415
    url = f"{NAM}/nam.{cycle:%Y%m%d}/nam.t{cycle:%H}z.bgrd3d00.tm00.grib2"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30):
            return True
    except urllib.error.HTTPError as e:
        return e.code not in (403, 404)
    except OSError:
        return True


def fetch(cycle: datetime, case_dir: Path, hours: int = DEFAULT_HOURS, workers: int = DEFAULT_WORKERS,
          gfs_only: bool = False, source: str | None = None, cfg=None, age_h: int | None = None,
          inputs_only: bool = False, spinup_hours: int = 0, lead_h: int = 0) -> int:
    """Fetch every input of one case for the configured domain (fetch_case.FETCH_ROWS). Returns the number of
    failed required requests (0 = complete).
    cycle: the run's start time. lead_h above 0: the start is that forecast hour of the GFS run lead_h hours
    before it, and the boundaries are that run's later hours (source gfs; fetch_case.plan).
    hours: the forecast length. The boundaries cover exactly what a run of that length reads (domains.bc_hours:
    at least 6 h, in 3-hourly steps); the referee and truth rows (archived NAM forecast, MRMS) cover 0..hours.
    source None: the NAM set (native start) when NODD holds this cycle's NAM files, else GFS only.
    source with its own fetch entry (sources.SOURCES: ifs, ifs-0p25): its start and boundary leads, its donor
    fields and MRMS. gfs_only: no NAM rows (any cycle, including after the NAM's 2026-11-03 retirement).
    inputs_only: only the rows a forecast reads (roles init and boco): no referee or truth files (MRMS, the
    archived NAM forecast and native surface files), which only the side-by-side comparison uses.
    spinup_hours: also the inputs of woof-nam run --start spinup --spinup-hours N (fetch_case.fetch_spinup: the
    analysis N hours before the cycle and the boundaries over that window), for the start source (gfs when
    source is native or unset)."""
    if spinup_hours:
        spin_src = source if source and source != "native" else "gfs"
        sbad = fetch_case.fetch_spinup(cycle, Path(case_dir), int(spinup_hours), workers, cfg=cfg, source=spin_src,
                                       age_h=age_h, log=lambda m: print(m, flush=True))
        print(f"{UNIT}: spin-up inputs ({spinup_hours} h before the cycle, {spin_src}): {sbad} failed", flush=True)
    else:
        sbad = 0
    if source and source not in ("gfs", "native") and not any(r["source"] == source for r in fetch_case.FETCH_ROWS):
        # a row with its own fetch entry (ifs, era5); a source with FETCH_ROWS rows (rap) is planned below
        return _fetch_source(cycle, Path(case_dir), hours, workers, source) + sbad
    import json
    import time
    t0 = time.perf_counter()
    if source is None:
        source = "gfs" if (gfs_only or lead_h) else "native"
    if source == "native" and not _nam_cycle_exists(cycle):
        # NCEP retired the NAM on 2026-11-03 12Z: later cycles (and gaps in the archive) have no NAM files
        print(f"{UNIT}: no NAM files for cycle {cycle:%Y%m%d%H} on NODD; fetching GFS and MRMS only "
              "(a GFS start: --source gfs)", flush=True)
        source, gfs_only = "gfs", True
    rows = tuple(r for r in fetch_case.FETCH_ROWS if not (gfs_only and r["name"].startswith("nam-"))
                 and not (inputs_only and r["role"] in ("referee", "truth")))
    if hours > 36 and not gfs_only and not inputs_only:
        print(f"{UNIT}: note, hourly NAM picture-referee subsets stop at 36 h (NAM hourly limit)", flush=True)
    bad = fetch_case.fetch(cycle, Path(case_dir), hours, workers, cfg=cfg, source=source, age_h=age_h,
                           log=lambda m: print(m, flush=True), rows=rows, lead_h=int(lead_h))
    secs = round(time.perf_counter() - t0, 1)
    raw = Path(case_dir) / "raw"
    nbytes = sum(p.stat().st_size for p in raw.rglob("*") if p.is_file()) if raw.is_dir() else 0
    print(f"{UNIT}: done, {bad} failed, {secs} s", flush=True)
    (Path(case_dir) / "fetch-receipt.json").write_text(json.dumps(
        {"cycle": f"{cycle:%Y%m%d%H}", "hours": hours, "source": source, "gfs_only": gfs_only,
         "inputs_only": inputs_only, "rows": [r["name"] for r in rows], "failed": bad, "seconds": secs,
         "raw_bytes": nbytes, "parallelism": f"{workers} threads (I/O)"}
        | ({"source_cycle": f"{cycle - timedelta(hours=int(lead_h)):%Y%m%d%H}", "source_lead_h": int(lead_h)}
           if lead_h else {})
        | ({"spinup_hours": int(spinup_hours), "spinup_failed": sbad} if spinup_hours else {}), indent=1))
    return bad + sbad


def choose(a, now: datetime | None = None, posted=None) -> dict:
    """The fetch's plan from --cycle [--lead H] or --at TIME, on any source (namgpu/init/window.py). A plain --cycle
    (no --lead, no --at) is the analysis of that cycle, as before: {"start", "lead_h": 0, "plan": None}. Otherwise
    window.resolve: the wanted hour, or the nearest posted one before it with the run that much longer, said in one
    line. SystemExit in one plain line only when nothing can run, or the options contradict each other."""
    from namgpu.init import window  # noqa: PLC0415

    def stop(msg):
        raise SystemExit(f"woof-nam fetch: refused: {msg}")

    def when(s, opt):
        try:
            return window.parse_time(s, opt)
        except ValueError as e:
            stop(str(e))

    if a.at is not None and (a.cycle is not None or a.lead is not None):
        stop("--at chooses the source run and its forecast hour itself; give --at TIME, or --cycle with --lead")
    if a.at is None and a.cycle is None:
        stop("give --cycle YYYYMMDDHH (with --lead H for a start from a forecast hour) or --at TIME")
    if a.at is None and not a.lead:
        cyc = when(a.cycle, "--cycle")
        why = window.reach_error(a.source or "gfs", cyc, float(a.hours))
        if why:
            stop(why)
        return {"start": cyc, "lead_h": 0, "plan": None, "how": "--cycle",
                "line": f"start {cyc:%Y-%m-%d %H}Z from the analysis of that hour"}
    source = a.source or "gfs"
    if a.spinup_hours:
        stop("--spinup-hours with --at or --lead: the spin-up reads an analysis six hours before a cycle start; fetch "
             "the cycle with --cycle")
    try:
        p = window.resolve(source, hours=float(a.hours), at=when(a.at, "--at") if a.at is not None else None,
                           cycle=when(a.cycle, "--cycle") if a.at is None else None,
                           lead=float(a.lead) if a.lead is not None else None, now=now,
                           posted=posted if posted is not None else fetch_case.posted_for(source))
    except ValueError as e:
        stop(str(e))
    if a.boco_age is not None and p.get("lead_h") and int(a.boco_age) != int(p["lead_h"]):
        stop(f"--boco-age {a.boco_age} with a start from forecast hour {p['lead_h']}: the boundaries are the same "
             "run's later hours")
    return {"start": p["start"], "lead_h": int(p.get("gfs_lead_h") or 0), "plan": p, "how": p["how"],
            "line": p["line"]}


def choose_start(a, now: datetime | None = None, posted=None) -> tuple[datetime, int, str]:
    """(model start, GFS forecast hour, the line) of choose()."""
    c = choose(a, now, posted)
    return c["start"], c["lead_h"], c["line"]


def case_folder(case_dir, start: datetime, lead: int, how: str, plan: dict | None = None) -> Path:
    """The case folder: --case-dir, or cases/<start> under the work root. woof-nam run reads the start time from
    the folder's name, so a start that is not the --cycle (a forecast hour, --at) must be named for the start.
    A window that starts the model before the time asked (--at on a time the source has no start for: the native
    12Z analysis for 14Z) gets its own folder, cases/<start>-at-<time asked>: its plan (raw/START.json, the
    receipt) is not the plain cycle's, and in the cycle's own folder it rewrote that case's plan, so the README's
    Quick start run then ran 2 h longer than asked from 14Z (woof-nam run reads the start from the name's first
    14 characters, so the suffix keeps the model start)."""
    from namgpu import paths  # noqa: PLC0415
    name = f"{start:%Y-%m-%d_%H}z"
    if case_dir is None:
        off = float((plan or {}).get("offset_h") or 0.0)
        want = (plan or {}).get("wanted")
        if off > 1e-9 and want is not None:
            tag = f"{want:%Y%m%d%H}" + (f"{want:%M}" if want.minute else "")
            return paths.work_root() / "cases" / f"{name}-at-{tag}"
        return paths.work_root() / "cases" / name
    if (lead or how == "--at") and Path(case_dir).name[:14] != name:
        raise SystemExit(f"woof-nam fetch: refused: --case-dir {case_dir}: name the case folder for the start time, "
                         f"{name} (woof-nam run reads the start time from the folder's name)")
    return Path(case_dir)


def _fetch_source(cycle: datetime, case_dir: Path, hours: int, workers: int, source: str) -> int:
    from namgpu.init.sources import SOURCES  # noqa: PLC0415
    row = SOURCES.get(source)
    if row is None or "fetch" not in row:
        have = sorted(k for k, r in SOURCES.items() if "fetch" in r)
        raise SystemExit(f"{UNIT}: --source {source!r} has no fetch entry (sources with one: {', '.join(have)}; "
                         "native and gfs are the default set)")
    if row.get("valid_from") and cycle.strftime("%Y-%m-%dT%H") < row["valid_from"]:
        alt = f"; use --source {row['before_use']}" if row.get("before_use") else ""
        raise SystemExit(f"{UNIT}: source {source!r} is published from {row['valid_from']}Z, "
                         f"not {cycle:%Y-%m-%d %H}Z{alt}")
    raw = Path(case_dir) / "raw"
    (raw / "mrms").mkdir(parents=True, exist_ok=True)
    jobs = plan_source(source, cycle, hours, raw)
    bad = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fn, *args) for fn, *args in jobs]
        futs += [ex.submit(_mrms_hour, cycle + timedelta(hours=h), raw / "mrms") for h in range(0, hours + 1)]
        for fu in as_completed(futs):
            try:
                print(fu.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"FAILED {type(e).__name__}: {e}", flush=True)
    print(f"{UNIT}: {source} done, {bad} failed ({row.get('attribution', '')})", flush=True)
    return bad


def run(ctx, hours: int = DEFAULT_HOURS, workers: int = DEFAULT_WORKERS) -> int:
    """Driver entry point: ctx.start is the cycle, ctx.case_dir the case folder, ctx.cfg the domain."""
    if ctx.start is None or ctx.case_dir is None:
        raise ValueError(f"{UNIT}: ctx.start and ctx.case_dir must be set")
    cfg = getattr(ctx, "cfg", None)
    src = getattr(ctx, "init_source", None) or (cfg.raw.get("init_source") if cfg is not None else None) or "gfs"
    # the run's own length when the driver knows it (a 6 h run fetched 48 h of inputs before 0.1.1)
    hours = int(getattr(ctx, "forecast_hours", None) or hours)
    return fetch(ctx.start, Path(ctx.case_dir), hours, workers, cfg=cfg, source=str(src).lower())


def main(argv=None) -> int:
    from namgpu.cli import HelpFormatter
    ap = argparse.ArgumentParser(
        description="Download one case's inputs from NOAA's open data on AWS (no account needed) into "
                    "<case-dir>/raw/: the NAM native analysis and the archived NAM forecast (cycles before "
                    "the NAM's retirement, 2026-11-03 12Z), the GFS start and boundaries and MRMS reflectivity, "
                    "each only where the domain overlaps it. Another --source fetches that source's start and "
                    "boundaries from its own open archive (woof-nam sources lists each). Files already there "
                    "are skipped. A 24 h case is about 3.4 GB.",
        epilog="examples:\n"
               "  woof-nam fetch --cycle 2025031412 --hours 24 --case-dir cases/2025-03-14_12z\n"
               "  woof-nam fetch --cycle 2026110412 --hours 24 --case-dir cases/2026-11-04_12z --gfs-only\n"
               "  woof-nam fetch --cycle 2025031412 --hours 24 --case-dir cases/2025-03-14_12z --source ifs-0p25\n"
               "  woof-nam fetch --cycle 2025031412 --hours 24 --case-dir cases/2025-03-14_12z --source era5\n"
               "a start from a GFS forecast hour, or at a chosen time (the case folder is named for the start):\n"
               "  woof-nam fetch --cycle 2026111212 --lead 201 --hours 24 --case-dir cases/2026-11-20_21z --gfs-only\n"
               "  woof-nam fetch --at 2026012315 --hours 24 --gfs-only\n"
               "  woof-nam fetch --source gfs --cycle 2026111212 --lead 200 --hours 24   (hour 200 is not posted: starts at 198)\n"
               "  woof-nam fetch --source native --at 2025031414 --hours 6     (the 12Z analysis, 2 h longer)\n"
               "  woof-nam fetch --source gefs --member p07 --cycle 2026111206 --lead 246 --hours 48\n"
               "  woof-nam fetch --source hrrr --at 2026111215 --hours 18      (GFS 12Z hour 3 around it)\n"
               "Name the case folder YYYY-MM-DD_HHz: woof-nam run reads the start time from it. Any domain: "
               "woof-nam nest fetches for its own grid.",
        formatter_class=HelpFormatter)
    ap.add_argument("--cycle", default=None,
                    help="start cycle, YYYYMMDDHH (00, 06, 12 or 18 UTC); with --lead, the GFS run the start is read from")
    ap.add_argument("--lead", type=float, default=None, metavar="H",
                    help="the window starts at hour H of the --cycle run of --source (default gfs). gfs and gefs: the "
                         "start is that forecast (soil, snow, sea ice and the sea surface are the source's own forecast "
                         "of them) and the edges are the same run's later hours. An hour the source does not post (GFS "
                         "goes 3-hourly after 120, GEFS 6-hourly after 240) starts at the nearest posted hour before "
                         "it and runs that much longer; the outputs stay on the hours asked (woof-nam run --write). "
                         "Other sources: their analysis at or before that time, the same way")
    ap.add_argument("--at", default=None, metavar="TIME",
                    help="the window starts at this time, YYYYMMDDHH or YYYYMMDDHHMM (UTC), in place of --cycle, on "
                         "any --source: gfs reads the analysis when TIME is a cycle it has posted, else the newest "
                         "posted run that reaches TIME (its nearest posted hour at or before TIME); an analysis-only "
                         "source reads its newest analysis at or before TIME (hourly: era5, rap, hrrr, rrfs). The "
                         "model starts there and runs that much longer, and the first output is TIME. Prints the plan "
                         "in one line and writes it to <case-dir>/raw/START.json, which woof-nam run reads")
    ap.add_argument("--hours", type=int, default=DEFAULT_HOURS,
                    help=f"forecast length to fetch inputs for, in hours (default {DEFAULT_HOURS})")
    ap.add_argument("--case-dir", default=None,
                    help="case folder, e.g. cases/2025-03-14_12z (default: cases/<start time> in the working folder)")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help=f"parallel fetches (default {DEFAULT_WORKERS})")
    ap.add_argument("--inputs-only", action="store_true",
                    help="only what a forecast reads (the NAM analysis and the GFS boundaries): no MRMS and no "
                         "archived NAM forecast, which only the side-by-side comparison uses")
    ap.add_argument("--gfs-only", action="store_true",
                    help="GFS boundaries/start and MRMS only, no NAM files (for --source gfs; any cycle, "
                         "including after the NAM's 2026-11-03 retirement)")
    ap.add_argument("--source", default=None,
                    help="native (default: the NAM set when the cycle has it), gfs, or another start source's start "
                         "and boundaries, any row of woof-nam sources: ifs (ECMWF open data IFS 0.1 deg, cycles "
                         "from 2026-10-20 12Z) or ifs-0p25 (0.25 deg, from 2025-03-14 12Z), era5 (ECMWF ERA5 "
                         "reanalysis, from 1940 to about 6 days ago, from Google's public ARCO-ERA5 copy, no "
                         "account), aifs (ECMWF AIFS Single, from 2025-03-14 12Z), the ECMWF sources CC BY 4.0; "
                         "rap, hrrr, rrfs (NOAA's radar-cycled analyses, GFS boundaries), gefs (a GEFS v12 "
                         "member, --member) or aigfs (NOAA AIGFS, from 2025-12-01 00Z)")
    ap.add_argument("--config", type=Path, default=None,
                    help="domain configfile (default NAMGPU_CONFIGFILE, else the NAM 12 km grid)")
    ap.add_argument("--member", default=None,
                    help="the source member, for a source with members (gefs: c00 control, p01-p30); default the "
                         "configfile key source_member, else the control. Sets NAMGPU_SOURCE_MEMBER for the run")
    ap.add_argument("--boco-age", type=int, default=None,
                    help="boundary cycle age in hours (default: the source row's, 6 h as operational NAM)")
    ap.add_argument("--spinup-hours", type=int, default=0,
                    help="also fetch what woof-nam run --start spinup --spinup-hours N reads: the analysis N hours "
                         "before the cycle and the boundaries over that window (default 0: none; woof-nam run "
                         "--start spinup fetches them itself when they are missing)")
    a = ap.parse_args(argv)
    if getattr(a, "member", None):
        __import__("os").environ["NAMGPU_SOURCE_MEMBER"] = str(a.member)
    from namgpu import config
    from namgpu.init import sources as srcmod
    import math
    import os
    from namgpu.init import window
    c = choose(a)
    start, lead, plan = c["start"], c["lead_h"], c["plan"]
    case_dir = case_folder(a.case_dir, start, lead, c["how"] if plan is not None else "--cycle", plan)
    if plan is not None:
        print(f"woof-nam fetch: {c['line']}; case folder {case_dir}", flush=True)
    cfg = config.load(a.config) if a.config else config.load()
    # the choice is written before the files arrive, so a fetch that is run again, the run and a resume agree
    if plan is None:
        srcmod.record_start(case_dir, start, 0, "--cycle")
        hours, source = a.hours, a.source
    else:
        rec = window.record(case_dir, plan)
        os.environ.update(window.env_for(rec))       # a gefs window's run age and spacing for its fetch
        hours, source = int(math.ceil(plan["model_hours"] - 1e-9)), plan["source"]
    try:
        bad = fetch(start, case_dir, hours, a.workers, a.gfs_only or source == "gfs", source,
                    cfg=cfg, age_h=None if (lead or (plan or {}).get("source") == "gefs") else a.boco_age,
                    inputs_only=a.inputs_only, spinup_hours=a.spinup_hours, lead_h=lead)
    except ValueError as e:
        raise SystemExit(f"woof-nam fetch: refused: {str(e).replace('fetch-case: ', '')}") from None
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
