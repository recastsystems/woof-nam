"""woof-nam bench: the benchmark recipes that ship with the package, and the report read from a run's own receipt.

    woof-nam bench list                         the recipes (namgpu/bench/*.toml)
    woof-nam bench show conus12-24h             the commands of one recipe, as they will run
    woof-nam bench run conus12-24h --out runs/b [--hours H] [--fast 1|2] [--skip-fetch]
    woof-nam bench report runs/b [--json]       the figures, from the run's receipts only

A recipe is a case and its commands: fetch (the inputs, from NOAA's open data), prepare (the kernels compiled into
the cache with the switches of the run, and for a nest the static fields), and run. `bench run` runs them in that
order and times each apart into <out>/bench-receipt.json; the forecast writes <out>/forecast-receipt.json (a nest:
<out>/run/forecast-receipt.json and <out>/nest-receipt.json). `bench report` reads those files and nothing else, so
a figure in a table can be traced to the run that made it.

docs/benchmarks.md describes each recipe and every figure the report prints."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
#: Keys every recipe file has.
RECIPE_KEYS = ("name", "title", "door", "grid", "hours", "case", "fetch", "prepare", "run", "card")
DOORS = ("run", "nest")
#: Environment names recorded as a run's switches (NAMGPU_*); names with these words are never recorded.
SECRET_WORDS = ("TOKEN", "KEY", "SECRET", "PASS", "CRED")


# ------------------------------------------------------------------------------------------------ recipes
def recipe_files() -> list[Path]:
    return sorted(HERE.glob("*.toml"))


def load(name_or_path) -> dict:
    """One recipe: a name of namgpu/bench/<name>.toml, or a path to a recipe file."""
    p = Path(name_or_path)
    if not p.suffix:
        p = HERE / f"{name_or_path}.toml"
    if not p.is_file():
        raise SystemExit(f"woof-nam bench: no recipe {name_or_path!r}; recipes: "
                         f"{', '.join(f.stem for f in recipe_files())}")
    r = tomllib.loads(p.read_text())
    missing = [k for k in RECIPE_KEYS if k not in r]
    if missing:
        raise ValueError(f"{p.name}: recipe keys missing: {', '.join(missing)}")
    if r["door"] not in DOORS:
        raise ValueError(f"{p.name}: door {r['door']!r} is not one of {DOORS}")
    if r["name"] != p.stem:
        raise ValueError(f"{p.name}: name {r['name']!r} is not the file's name")
    return r


def commands(r: dict, out, hours: float | None = None) -> dict:
    """The recipe's commands as argument lists, with {hours}, {out} and {python} filled in."""
    h = r["hours"] if hours is None else hours
    h = int(h) if float(h).is_integer() else h
    subs = {"hours": h, "out": str(out), "python": sys.executable}
    return {k: (shlex.split(r[k].format(**subs)) if r[k] else []) for k in ("fetch", "prepare", "run")}


# ------------------------------------------------------------------------------------------------ the run's record
def package_record() -> dict:
    """The package version, the sha256 of the installed wheel's RECORD (names every file and its hash: one
    published wheel, one value) and, run from a git checkout, the commit."""
    import namgpu
    rec = {"version": namgpu.__version__, "record_sha256": None, "commit": None}
    try:
        from importlib import metadata
        dist = metadata.distribution("recast-woof-nam")
        txt = dist.read_text("RECORD")
        if txt and Path(str(dist.locate_file("namgpu"))).resolve() == Path(namgpu.__file__).resolve().parent:
            rec["record_sha256"] = hashlib.sha256(txt.encode()).hexdigest()
    except Exception:  # noqa: BLE001  (not installed as a wheel: an editable or source tree)
        pass
    try:
        top = Path(namgpu.__file__).resolve().parents[1]
        if (top / ".git").exists():
            c = subprocess.run(["git", "-C", str(top), "rev-parse", "HEAD"], capture_output=True, text=True,
                               timeout=10)
            d = subprocess.run(["git", "-C", str(top), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10)
            if c.returncode == 0:
                rec["commit"] = c.stdout.strip() + (" (modified)" if d.stdout.strip() else "")
    except Exception:  # noqa: BLE001
        pass
    return rec


def card_record() -> dict:
    """The card the run is on: name, memory and compute capability (CUDA runtime)."""
    try:
        import cupy as cp
        dev = cp.cuda.Device()
        p = cp.cuda.runtime.getDeviceProperties(dev.id)
        name = p["name"].decode() if isinstance(p["name"], bytes) else str(p["name"])
        return {"name": name, "memory_gib": round(p["totalGlobalMem"] / 2**30, 1),
                "compute_capability": f"{p['major']}.{p['minor']}", "multiprocessors": int(p["multiProcessorCount"])}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def switches() -> dict:
    """The NAMGPU_* settings of this process, and what they resolve to."""
    from namgpu import fast_profile, kernels
    env = {k: v for k, v in sorted(os.environ.items())
           if k.startswith("NAMGPU_") and not any(w in k for w in SECRET_WORDS)}
    return {"env": env, "fast_kernels": kernels.fast_kernels(), "fast_math_level": fast_profile.level(),
            "cuda_graphs": os.environ.get("NAMGPU_CUDA_GRAPHS", "").strip() != "0",
            "history_par_zlib": os.environ.get("NAMGPU_HISTORY_PAR_ZLIB", "").strip() != "0",
            "profile": fast_profile.receipt()}


def output_files(out: Path) -> list[Path]:
    return sorted(p for p in Path(out).glob("wrfout_d0*") if p.is_file())


def run_record(out: Path) -> dict:
    """rec["bench"] of a forecast receipt: package, card, switches and the history the run wrote."""
    files = output_files(out)
    return {"package": package_record(), "card": card_record(), "switches": switches(),
            "history_files": len(files), "history_bytes": int(sum(p.stat().st_size for p in files))}


# ------------------------------------------------------------------------------------------------ bench run
def run(name: str, out: Path, hours: float | None = None, fast: int | None = None, skip_fetch: bool = False) -> int:
    r = load(name)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if fast is not None:
        env["NAMGPU_FAST_MATH"] = str(fast)
    cmds = commands(r, out, hours)
    rec = {"recipe": r["name"], "title": r["title"], "door": r["door"], "hours": hours or r["hours"],
           "fast": fast, "commands": {k: shlex.join(v) for k, v in cmds.items()}, "stages": {}}
    order = ([] if skip_fetch else ["fetch"]) + ["prepare", "run"]
    rc = 0
    for stage in order:
        argv = cmds[stage]
        if not argv:
            continue
        if argv[0] == "woof-nam":
            argv = [sys.executable, "-m", "namgpu.cli"] + argv[1:]
        print(f"woof-nam bench: {stage}: {shlex.join(cmds[stage])}", flush=True)
        t = time.perf_counter()
        rc = subprocess.run(argv, env=env).returncode
        rec["stages"][stage] = {"s": round(time.perf_counter() - t, 2), "rc": rc}
        (out / "bench-receipt.json").write_text(json.dumps(rec, indent=1))
        if rc:
            print(f"woof-nam bench: {stage} stopped with rc {rc}", flush=True)
            return rc
    print(f"woof-nam bench: done; woof-nam bench report {out}", flush=True)
    return rc


# ------------------------------------------------------------------------------------------------ report
_HOUR = re.compile(r"fh\s+([\d.]+)\s+step\s+(\d+)\s+wall\s+([\d.]+)\s+s")


def _read(p: Path):
    return json.loads(p.read_text()) if p.is_file() else None


def receipts(run_dir) -> dict:
    """The receipts of one run folder: forecast (always), nest (a nest door run) and bench (a bench run)."""
    d = Path(run_dir)
    fr = _read(d / "forecast-receipt.json") or _read(d / "run" / "forecast-receipt.json")
    if fr is None:
        raise SystemExit(f"woof-nam bench report: no forecast-receipt.json in {d} or {d / 'run'}")
    return {"forecast": fr, "nest": _read(d / "nest-receipt.json"), "bench": _read(d / "bench-receipt.json")}


def figures(rc: dict) -> dict:
    """The paper's figures from the receipts (receipts()), each from a named field of a receipt."""
    fr, nr, br = rc["forecast"], rc.get("nest") or {}, rc.get("bench") or {}
    b = fr.get("bench") or {}
    stages = {s["stage"]: s["s"] for s in fr.get("stages", []) if isinstance(s, dict) and "stage" in s}
    hours = float(fr.get("hours") or 0.0)
    n0 = int(round(float(fr.get("resumed_at_fhr") or 0.0) * 3600.0 / float(fr["dt"]))) if fr.get("dt") else 0
    steps = int(fr.get("steps_done") or 0) - n0
    pts = [(float(m[1]), int(m[2]), float(m[3])) for m in (_HOUR.search(x) for x in fr.get("hour_lines", [])) if m]
    warm = None
    if len(pts) >= 2 and pts[-1][1] > pts[0][1]:
        warm = (pts[-1][2] - pts[0][2]) / (pts[-1][1] - pts[0][1]) * 1e3      # after the first hour line
    tdfi = float(fr.get("tdfi_s") or 0.0)
    fc = float(stages.get("forecast", fr.get("run_s") or 0.0))
    drain = float(fr.get("history_drain_s") or 0.0)
    fo = tdfi + fc + drain
    sim = (hours - float(fr.get("resumed_at_fhr") or 0.0)) * 3600.0
    sw = b.get("switches") or {}
    f = {
        "package": b.get("package") or {"version": fr.get("woof_nam")},
        "card": b.get("card"),
        "cards": fr.get("cards"),
        "layout": "1 card" if int(fr.get("cards") or 1) == 1 else f"{fr.get('cards')} cards, row slabs",
        "memory_path": (fr.get("memory_path") or {}).get("path"),
        "case": fr.get("case"), "domain": fr.get("domain"), "grid": fr.get("grid"), "hours": hours,
        "steps": steps,
        "dt_s": fr.get("dt"),
        "mean_dt_s": round(sim / steps, 4) if steps else None,
        "warm_step_ms": round(warm, 1) if warm is not None else None,
        "mean_step_ms": fr.get("ms_per_step"),
        "init_s": fr.get("init_s"), "tdfi_s": tdfi or None, "forecast_s": round(fc, 2),
        "history_drain_s": drain if "history_drain_s" in fr else None,
        "forecast_and_output_min": round(fo / 60.0, 3),
        "times_real_time": round(sim / fo, 1) if fo else None,
        "times_real_time_warm": (round(float(fr["dt"]) / (warm / 1e3), 1) if warm else None),
        "card_used_high_gib": fr.get("card_used_high_gib"),
        "pool_reserved_high_gib": (fr.get("pool") or {}).get("reserved_high_gib"),
        "nest_vram_peak_gib": nr.get("vram_peak_gib"),
        "history_files": b.get("history_files"), "history_bytes": b.get("history_bytes"),
        "switches": sw.get("env"), "fast_math_level": sw.get("fast_math_level"),
        "cuda_graphs": sw.get("cuda_graphs"), "profile": sw.get("profile"),
        "nonfinite_end": fr.get("nonfinite_end"), "error": fr.get("error"),
        "bench_stages": br.get("stages") or None,
        "nest_stages": ({k: v.get("wall_s") for k, v in (nr.get("stages") or {}).items() if isinstance(v, dict)}
                        or None),
    }
    return f


def report_lines(f: dict) -> list[str]:
    p, c = f.get("package") or {}, f.get("card") or {}
    gb = (lambda v: "-" if v is None else f"{v:,.2f} GiB")  # noqa: E731
    lines = [
        f"package        recast-woof-nam {p.get('version')}  record sha256 {p.get('record_sha256') or '-'}"
        f"  commit {p.get('commit') or '-'}",
        f"card           {c.get('name', '-')}, {c.get('memory_gib', '-')} GB, compute capability "
        f"{c.get('compute_capability', '-')}; {f['layout']}; memory path {f['memory_path']}",
        f"case           {f['case']} on {f['domain']} {' x '.join(str(x) for x in (f['grid'] or []))}, "
        f"{f['hours']:g} h",
        f"steps          {f['steps']:,} at dt {f['dt_s']} s (mean {f['mean_dt_s']} s)",
        f"warm step      {f['warm_step_ms']} ms (from the hour lines after the first; mean over all steps "
        f"{f['mean_step_ms']} ms)",
        f"forecast       {f['forecast_and_output_min']:.2f} min with its output (filter {f['tdfi_s'] or 0:g} s, "
        f"steps {f['forecast_s']:g} s, last history frames {f['history_drain_s'] or 0:g} s); init {f['init_s']} s",
        f"speed          {f['times_real_time']} times real time; {f['times_real_time_warm']} on the warm step",
        f"card memory    {gb(f['card_used_high_gib'])} used on the card at the hour lines (all processes); pool "
        f"high-water {gb(f['pool_reserved_high_gib'])}"
        + (f"; nest door peak {gb(f['nest_vram_peak_gib'])}" if f.get("nest_vram_peak_gib") is not None else ""),
        f"output         {f['history_files']} history files, {f['history_bytes'] or 0:,} bytes",
        f"switches       fast level {f['fast_math_level']}, CUDA graphs {'on' if f['cuda_graphs'] else 'off'}; "
        + (", ".join(f"{k}={v}" for k, v in (f['switches'] or {}).items()) or "no NAMGPU_* setting"),
    ]
    if f.get("bench_stages"):
        lines.append("bench stages   " + ", ".join(f"{k} {v['s']:g} s" for k, v in f["bench_stages"].items()))
    if f.get("nest_stages"):
        lines.append("nest stages    " + ", ".join(f"{k} {v:g} s" for k, v in f["nest_stages"].items() if v is not None))
    if f.get("error") or f.get("nonfinite_end"):
        lines.append(f"NOT A RESULT   error {f.get('error')}; non-finite at the end {f.get('nonfinite_end')}")
    return lines


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="woof-nam bench", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="the recipes")
    s = sub.add_parser("show", help="one recipe's commands")
    s.add_argument("name")
    s.add_argument("--out", default="runs/<name>")
    s.add_argument("--hours", type=float, default=None)
    r = sub.add_parser("run", help="fetch, prepare and run one recipe, each timed")
    r.add_argument("name")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--hours", type=float, default=None, help="forecast hours (default: the recipe's)")
    r.add_argument("--fast", type=int, choices=(0, 1, 2), default=None,
                   help="NAMGPU_FAST_MATH for every stage (default: as set in the environment)")
    r.add_argument("--skip-fetch", action="store_true", help="the inputs are already in the case folder")
    p = sub.add_parser("report", help="the figures from a run's receipts")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for f in recipe_files():
            rr = load(f)
            print(f"{rr['name']:<16} {rr['title']}")
        return 0
    if a.cmd == "show":
        rr = load(a.name)
        out = a.out.replace("<name>", rr["name"])
        print(f"# {rr['title']}\n# card: {rr['card']}")
        for k, v in commands(rr, out, a.hours).items():
            if v:
                print(f"{k:<8} {shlex.join(v)}")
        print(f"report   woof-nam bench report {out}")
        return 0
    if a.cmd == "run":
        return run(a.name, a.out, a.hours, a.fast, a.skip_fetch)
    f = figures(receipts(a.run_dir))
    print(json.dumps(f, indent=1) if a.json else "\n".join(report_lines(f)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
