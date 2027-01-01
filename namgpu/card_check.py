"""Estimate one forecast before opening a case, a CUDA context or an output folder."""
from __future__ import annotations

import math
import os
import subprocess
import sys
from contextlib import contextmanager
from copy import copy

from namgpu import compact, config, domains, state
from namgpu.nest import domain
from namgpu.physics import suites
from namgpu.physics.rrtm import rrtm_chunk

# Planning estimates in seconds per six model hours on a 5090, 954 x 835 x 60,
# dt=25 s. The tile count and the transfer rate to mapped pages both affect
# compact runs. These rates exclude case preparation, disk I/O and rendering.
# Keys are (column physics, compact).
SIX_HOURS_S = {(False, False): 112, (False, True): 110,
               (True, False): 420, (True, True): 900}
# The two filter legs use different physics from an ordinary step. Host
# accumulators on the compact path also cost PCIe traffic for all 300 steps.
FILTER_S = {(False, False): 40, (False, True): 75,
            (True, False): 90, (True, True): 150}
# Rounded planning allowances, including the CUDA context. A column call can include
# radiation, outside the dynamic step's working set.
COMPACT_BELOW_PEAK = {False: (2.0, 0.0, 1.0, 1.0),
                      True: (5.0, 3.0, 0.0, 2.0)}      # start, step, radiation, history
WRITER_GIB = 0.8
HISTORY_S = 7
GRIB_S = 20
REFERENCE_SMS = 170


@contextmanager
def _settings(a):
    """Use run's grid and physics selection, including config.load's suite defaults."""
    keys = {config.CONFIG_ENV, suites.ENV, "NAMGPU_GWD", "NAMGPU_TURBULENCE", "NAMGPU_SFC_LAYER"}
    for row in suites.table()["suites"].values():
        keys.update(row.get("env", {}))
    saved = {key: os.environ.get(key) for key in keys}
    try:
        if a.physics_suite:
            os.environ[suites.ENV] = a.physics_suite
            if not a.domain and not os.environ.get(config.CONFIG_ENV):
                a.domain = suites.row(suites.selected()).get("domain")
        if a.gwd:
            os.environ["NAMGPU_GWD"] = a.gwd
        if a.pbl:
            os.environ["NAMGPU_TURBULENCE"] = a.pbl
            os.environ["NAMGPU_SFC_LAYER"] = "myj" if a.pbl == "myj" else "sfclayrev"
        domains.select(a.domain, a.source)
        cfg = config.load()
        os.environ[suites.ENV] = suites.selected(cfg.raw)
        yield cfg
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _card(a):
    """Plan for the least free card. An offline check never needs CUDA."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1"):
        return None, 0, REFERENCE_SMS
    cards = [s.strip() for s in a.card_list.split(",") if s.strip()] or [str(i) for i in range(a.cards)]
    if a.cards == 1:
        cards = [domain._visible_index()]
    if len(cards) < a.cards:
        raise ValueError("fewer entries in --card-list than --cards")
    try:
        free, idx = min((domain.free_gib(c), c) for c in cards[:a.cards])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, SystemExit):
        return None, 0, REFERENCE_SMS
    return free, domain.card_total_gib(idx), domain.sm_threads(idx) // 1536


def _standard(cfg, a, free, total, sms, column):
    """Use run's whole-grid planning model or the nest model for other grids."""
    grid = {"im": cfg.im, "jm": cfg.jm}
    want = os.environ.get("NAMGPU_MEMORY_PATH", "")
    if not want and os.environ.get("NAMGPU_SCRATCH_ARENA") in ("0", "1"):
        want = "fit" if os.environ["NAMGPU_SCRATCH_ARENA"] == "1" else "full"
    full = domain.full_run_gib(grid, a.cards)
    path = state.resolve_memory_path(want, total)
    if path["path"] == "full" and (path["how"] == "set" or free is None or full <= free):
        return "full", full, 0.0
    rows = int(os.environ.get("NAMGPU_RRTM_ROWS", "").strip() or state.FIT_RRTM_ROWS)
    # The same fastest fitting radiation row count or suite tile as memory_check.
    # No SM query when no device is visible.
    choices = domain.choices(rows)
    if not column and not os.environ.get("NAMGPU_RRTM_ROWS"):
        recommended = int(domains.current().get("fit_rrtm_rows") or 0)
        if recommended > rows:
            choices.insert(0, {"rows": recommended})
    for c in choices:
        e = domain.vram_estimate(grid, min(cfg.jm, c["rows"]), a.cards, path="fit",
                                 tile=c.get("tile"), threads=sms * 1536)
        if free is None or e["total_gib"] <= free:
            break
    return f"fit ({domain.pick_words(e)})", e["total_gib"], e["rrtm_gib"]


def _workspace(cfg, column, rows, small):
    """Transient GiB above the resident estimate during a radiation call."""
    if not column:
        return rows * cfg.im * domain.VRAM_PATH["fit"]["rrtm_mb_per_row_col"] * 1e6 / 2**30
    su = suites.row()["pool"]
    tile = int(os.environ.get(domain.TILE_ENV, "").strip() or (32768 if small else domain.SUITE_TILES[0]))
    cols = cfg.im * cfg.jm
    n = math.ceil(cols / math.ceil(cols / tile))
    batch = min(n, su.get("batch_columns", n))
    work = max(su.get("work_least_gib", 0), min(n * su.get("work_column_kb", 0) / 2**20,
                                               su.get("work_most_gib", 0)))
    return work + (batch * su["per_tile_column_kb"] + (n - batch) * su.get("past_batch_kb", 0)) / 2**20


def _estimate(a, cfg):
    if a.cards < 1 or not math.isfinite(a.hours) or a.hours <= 0:
        raise ValueError("--hours and --cards must be positive")
    if int(os.environ.get("NAMGPU_RRTM_ROWS", "").strip() or state.FIT_RRTM_ROWS) < rrtm_chunk.MIN_ROWS:
        raise ValueError(f"NAMGPU_RRTM_ROWS must be at least {rrtm_chunk.MIN_ROWS}")
    column = bool(suites.row().get("pool"))
    if column and int(os.environ.get(domain.TILE_ENV, "").strip() or 1) <= 0:
        raise ValueError(f"{domain.TILE_ENV} must be positive")
    free, total, sms = _card(a)
    filtered = config.start_filter(cfg, a.source, a.filter) == 3 and not a.resume
    filter_steps = 0
    if filtered:
        from namgpu.steps import drv_dfi_tdfi_driver
        schedule = drv_dfi_tdfi_driver.schedule(cfg)
        filter_steps = schedule.n_bck + schedule.n_fwd
    hours = a.hours + (a.spinup_hours if a.start == "spinup" else 0)
    steps = math.ceil(hours * 3600 / cfg.dt)
    print(f"woof-nam run --check   {cfg.im} x {cfg.jm} x {cfg.lm}   {hours:g} h   {a.cards} card(s)")
    print(f"{'Column' if column else 'NAM'} physics   {steps} forecast steps   {filter_steps} filter steps")
    if a.resume:
        print("Estimate uses the requested grid and hours. Restart metadata was not read.")
    eligible = compact.eligible(a, cfg)
    if free is None:
        print("Free card memory unavailable. Showing estimates for an RTX 5090.")
        paths = [False, True] if eligible else [False]
    else:
        print(f"Available memory per card   {free:.2f} GiB")
        paths = [eligible and compact.pick(_standard(cfg, a, free, total, sms, column)[1] <= free)]
    if not eligible and a.source == "native" and (cfg.im, cfg.jm, cfg.lm) == (954, 835, 60):
        print("For a cold GFS start, use --source gfs to include compact planning.")
    counts = None
    if eligible:
        from namgpu.run_forecast import output_schedule
        counts = output_schedule(a).counts()
        print(f"Scheduled history files {counts['files']}   GRIB2 files {counts['grib'] if a.products else 0}")
        if not a.no_handoff:
            print("Nest handoff included in history. Three extra surface arrays use 9.2 MiB on the parent.")
    for small in paths:
        if small:
            label, peak = "compact", compact.peak_gib(column, sms * 1536)
            start, step, radiation, history = (peak - d for d in COMPACT_BELOW_PEAK[column])
        else:
            label, peak, work = _standard(cfg, a, free, total, sms, column)
            start = step = history = max(0, peak - work)
            radiation = peak
        scale = cfg.im * cfg.jm * cfg.lm / (954 * 835 * 60) * REFERENCE_SMS / (sms * a.cards)
        seconds = scale * (SIX_HOURS_S[column, small] * steps / 864
                           + FILTER_S[column, small] * filter_steps / 300)
        print(f"{label}   estimated peak {peak:.2f} GiB/card   estimated compute time {seconds:.0f} s")
        print(f"  Estimated GiB/card   start {start:.2f}   step {step:.2f}"
              f"   radiation {radiation:.2f}   history {history:.2f}")
        if counts is not None:
            if small:
                print(f"  Estimated pinned host budget {32 if column else 3} GiB plus ordinary host RAM.")
            write = counts["history"] * HISTORY_S
            post = counts["grib"] * GRIB_S if a.products else 0
            if a.products:
                after = small and not (free is not None and compact.beside(free, column, sms * 1536))
                schedule = "after forecast" if after else "alongside forecast"
                print(f"  GRIB2 writer alone about {WRITER_GIB:g} GiB, {schedule}.")
            total_s = seconds + write + post if small and (not post or after) else max(seconds + write * small, write, post)
            print(f"  Estimated time including scheduled history and GRIB2 {total_s:.0f} s"
                  f" ({total_s / 60:.1f} min, approximate, depends on host and storage).")
    print("Times exclude data preparation, compilation, maps and sounding columns."
          " Separate nest runs need their own estimate.")
    if free is not None and peak > free:
        print(f"Insufficient card memory. Estimated shortfall {peak - free:.2f} GiB/card.", file=sys.stderr)
        return 3
    return 0


def check(a) -> int:
    """Estimate without running the model. Exit 3 if a visible card is too small."""
    a = copy(a)
    if a.start not in ("cold", "spinup"):
        a.source, a.start = a.start, "cold"
    if a.hours is None:
        a.hours = 1.0
    try:
        with _settings(a) as cfg:
            return _estimate(a, cfg)
    except ValueError as exc:
        print(f"woof-nam run --check: {exc}", file=sys.stderr)
        return 2
