"""woof-nam adjoint-test: check the adjoint against the forecast it is the adjoint of.

Runs gates 1, 2, 3 and 4 and the checkpoint check (namgpu.ad.checks) on a small state and prints one line
per gate, then each field's finite-difference outcome. Exit status 0 when gates 1, 2 and 4 and the checkpoint
check hold and gate 3 has no gross fail (no three sizes in a row where the forecast's difference is within 5 %
of the summed terms of the adjoint's derivative: a derivative off by a steady fraction), the release gate's
rule; 1 otherwise; 2 when the run is outside the suite asked for (--suite: each scheme or step setting is
named) or its card or grid is refused, by name; 3 when a window runs out of card memory. Gate 3's other fails
(the forecast crossing its own switches) are printed; --strict counts them too.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from namgpu.ad.suite import CONFIG_SET_NAM_DEFAULT  # constants only: no card, no CuPy

EXAMPLES = f"""\
examples:
  woof-nam adjoint-test                                 the built-in 32x32x60 test state, windows of 1 and 6 steps
  woof-nam adjoint-test --steps 1 --directions smooth   a quicker run (one window, one direction set)
  woof-nam adjoint-test --case restart --run runs/realcloud --json receipt.json
                                                        from a real forecast's restart set (see docs/adjoint.md)
the experimental NAM default suite, on a restart set of a run made with the same setting:
  export NAMGPU_CONFIG_SET="{CONFIG_SET_NAM_DEFAULT}"
  woof-nam adjoint-test --suite nam-default --case restart --run runs/realcloud --steps 1
"""


#: the boundary-layer top in the derivative when --pbl-top is not given, per door and suite. adjoint-test proves
#: the adjoint is the derivative of the branch the forecast took, so it runs "exact". sensitivity answers what the
#: forecast does when its start is moved by a real amount, so it runs "auto": the plain forecast's boundary-layer
#: top over the window decides (namgpu.ad.regularised.choose_pbl_top). Held where the top grows through the
#: window (a clear daytime window: within about 10 % of the forecast's own differences at 2 hours, where exact
#: gave twice the forecast's response); exact where it does not (the 22Z window, where exact was within 3 % and
#: held 15 %). docs/adjoint.md. nam-default runs MYJ, not YSU.
def default_pbl_top(door: str, suite: str) -> str:
    return "auto" if door == "sensitivity" and suite == "covered" else "exact"


def state_options(ap: argparse.ArgumentParser, door: str = "adjoint-test") -> None:
    ap.add_argument("--case", choices=("synthetic", "restart"), default="synthetic",
                    help="synthetic: the built-in analytic test state (no download); restart: a restart set of a "
                         "finished `woof-nam nest --restart-every` run made in the --suite asked for, with "
                         "NAMGPU_CONFIG_SET set as for that run (docs/adjoint.md) (default synthetic)")
    ap.add_argument("--grid", default="32x32x60", help="synthetic state size IMxJMxLM; LM is the configfile's 60 levels (default 32x32x60)")
    ap.add_argument("--spinup", type=int, default=2, help="model steps run on the synthetic state first (default 2)")
    ap.add_argument("--run", help="the run folder (with --case restart)")
    ap.add_argument("--restart", help="which restart set of --run (default: the last)")
    ap.add_argument("--configfile", help="the run's configfile (default: found under --run)")
    ap.add_argument("--suite", choices=("covered", "nam-default"), default="covered",
                    help="covered (default): RRTMGP, YSU, sfclayrev, Noah, fer_hires, no convection; nam-default: "
                         "EXPERIMENTAL, the NAM default suite (RRTM, MYJ, its surface layer, Noah, fer_hires) with "
                         "convection off (BMJ is refused by name). Both run the step schedule every gate ran "
                         "with: physics, microphysics, radiation and tracer advection on every step. A --case "
                         "restart run is made, and checked, with NAMGPU_CONFIG_SET holding the suite's schemes "
                         "and nphs, nprecip, nrads, nradl, idtad and idtadt all 1 (the example below; "
                         "docs/adjoint.md gives the covered line); another schedule (a plain nest runs nphs 2, "
                         "nprecip 2, nrads and nradl 192) is refused, naming each setting")
    ap.add_argument("--cloud-fraction", choices=("held", "live"), default="held",
                    help="held (default): radiation's cloud fraction is held at the forecast's where it divides the "
                         "water path, like the McICA masks; live: that path is differentiated (docs/adjoint.md)")
    if door == "sensitivity":
        g = ap.add_argument_group("derivative-only options (the forecast is untouched; --pbl-top is auto by default "
                                  "in the covered suite, the experimental others are off)")
        which = ("auto (default in the covered suite): the plain forecast is run over the window first and the "
                 "YSU boundary-layer top is held where it grows through the window (it rose in more than half "
                 "of the measured columns' 15-minute reads), exact otherwise; the door prints which and why. "
                 "held: the top height is held at the forecast's value in the derivative, as its level always "
                 "is; on a clear daytime start this stayed within about 10 %% of the forecast's own differences "
                 "at 2 hours, where exact gave twice the forecast's response. exact: the height is "
                 "differentiated within the level the forecast diagnosed, the derivative of the branch taken; on "
                 "a late-afternoon start whose layer was not growing it was the closer one (docs/adjoint.md)")
    else:
        g = ap.add_argument_group("experimental derivative-only options (all off by default; the forecast is untouched)")
        which = ("exact (default): the YSU boundary-layer top height is differentiated within the level the "
                 "forecast diagnosed; held: an approximation that holds the height at the forecast's value, "
                 "as its level always is (docs/adjoint.md)")
    g.add_argument("--pbl-top", choices=("auto", "exact", "held") if door == "sensitivity" else ("exact", "held"),
                   default=None, help=which)
    g.add_argument("--microphysics-table-width", type=float, default=0.0, metavar="BINS",
                   help="interpolate Ferrier-Aligo's rain tables over this many bins in the derivative (0, the "
                        "default, is the exact derivative)")
    g.add_argument("--tracer-sqrt-floor", type=float, default=0.0, metavar="KG_KG",
                   help="floor on a tracer s in the derivative 1/(2 sqrt(max(s, floor))) of the tracer advection's "
                        "square-root transform (kg/kg; default 0, off, the exact derivative). 3e-5 kept a 30-minute "
                        "window on a cloudy 3 km start within about 10 %% of the forecast's own differences, where "
                        "the exact derivative held for 4 minutes; at 60 minutes it did not hold (docs/adjoint.md)")


def regularisation(a, door: str):
    """The options of ``a`` checked (namgpu.ad.regularised.Regularisation), or exit 2 naming the bad one."""
    from namgpu.ad.regularised import Regularisation
    if a.pbl_top is None:
        a.pbl_top = default_pbl_top(door, a.suite)
    if a.pbl_top == "auto" and a.suite != "covered":
        a.pbl_top = "exact"              # only the covered suite runs YSU
    # "auto" is decided by the sensitivity door once the state is built (choose_pbl_top); until then the
    # options are checked as "held", the stronger of the two for the suite checks
    try:
        return Regularisation(cloud_fraction=a.cloud_fraction, microphysics_table_width=a.microphysics_table_width,
                              pbl_top="held" if a.pbl_top == "auto" else a.pbl_top,
                              tracer_sqrt_floor=a.tracer_sqrt_floor)
    except ValueError as e:
        print(f"woof-nam {door}: {e}", file=sys.stderr)
        raise SystemExit(2)


def build_state(a):
    from namgpu.ad import cases
    if a.case == "synthetic":
        try:
            im, jm, lm = (int(x) for x in a.grid.lower().split("x"))
        except ValueError:
            raise SystemExit(f"--grid must look like 32x32x60, not {a.grid!r}")
        return cases.synthetic(im, jm, lm, spinup_steps=a.spinup, suite=a.suite), [
            "--case", "synthetic", "--grid", a.grid, "--spinup", str(a.spinup), "--suite", a.suite]
    if not a.run:
        raise SystemExit("--case restart needs --run RUN_FOLDER")
    ref = ["--case", "restart", "--run", str(Path(a.run).resolve()), "--suite", a.suite]
    if a.restart:
        ref += ["--restart", a.restart]
    if a.configfile:
        ref += ["--configfile", str(Path(a.configfile).resolve())]
    return cases.from_restart(a.run, restart=a.restart, configfile=a.configfile), ref


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] + " " + __doc__.split("\n\n")[1],
                                 epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    state_options(ap)
    ap.add_argument("--steps", default="1,6", help="window lengths in model steps, comma separated (default 1,6)")
    ap.add_argument("--directions", default="smooth,point",
                    help="direction sets for gate 3: smooth (waves), point (noise at every point) (default both)")
    ap.add_argument("--weights", choices=("smooth", "point"), default="smooth",
                    help="the response's weights on the output fields (default smooth)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--reference-python",
                    help="another install's python (e.g. a venv with the released wheel): gate 1 also compares "
                         "that install's forecast of each window, run in its own process")
    ap.add_argument("--json", help="write the receipt (every number, every size) to this file")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 on any gate 3 fail the classifier reports, not only a gross one")
    a = ap.parse_args(argv)
    reg = regularisation(a, "adjoint-test")
    os.environ.setdefault("NAMGPU_MEMORY_PATH", "full")
    try:
        import cupy  # noqa: F401
    except ImportError:
        print("woof-nam adjoint-test needs a CUDA card and CuPy (pip install recast-woof-nam brings cupy-cuda13x)",
              file=sys.stderr)
        return 2
    from namgpu.ad import checks, sizes, suite
    windows = tuple(int(x) for x in a.steps.split(","))
    kinds = tuple(x.strip() for x in a.directions.split(",") if x.strip())
    try:
        suite.check_options(a.suite, a.cloud_fraction, reg)
        if a.suite == "nam-default":
            import cupy as cp
            suite.check_card(a.suite, cp.cuda.Device().compute_capability)
        (ctx, drv), ref_args = build_state(a)
        suite.check(ctx, a.suite)
        sizes.check_window_ctx(ctx, a.suite, max(windows))
    except (suite.UnsupportedSuite, sizes.GridTooLarge) as e:
        print(f"woof-nam adjoint-test: {e}", file=sys.stderr)
        return 2
    print(f"state: {a.case} {ctx.cfg.im}x{ctx.cfg.jm}x{ctx.cfg.lm}, dt {ctx.cfg.dt} s, step {ctx.ntimestep}; "
          f"cloud fraction {a.cloud_fraction}; suite {a.suite}"
          + (" (EXPERIMENTAL: the NAM default suite's adjoint, convection off)" if a.suite == "nam-default" else "")
          + (f"; derivative-only options (experimental): {reg.as_dict()}" if reg.active else ""), flush=True)
    if a.suite == "nam-default":
        print(suite.shortwave_line(), flush=True)
    seen = {"running": None, "done": None}

    def log(s):
        print(s, flush=True)
        if s.startswith("window ") and " step(s) " in s:
            seen["running"] = s.split()[1]

    def window_done(part):
        seen["done"] = part
        if a.json:
            Path(a.json).write_text(json.dumps(part, indent=1, default=str))
        print(window_line(part, seen["running"]), flush=True)

    try:
        rec = checks.run(ctx, drv, case=a.case, windows=windows, seed=a.seed, cloud_fraction=a.cloud_fraction,
                         direction_kinds=kinds, weight_kind=a.weights, reference_python=a.reference_python,
                         reference_args=ref_args, log=log,
                         microphysics_table_width=reg.microphysics_table_width, pbl_top=reg.pbl_top,
                         tracer_sqrt_floor=reg.tracer_sqrt_floor, suite=a.suite, on_window=window_done)
    except (suite.UnsupportedSuite, sizes.GridTooLarge) as e:
        print(f"woof-nam adjoint-test: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001  (the card's out-of-memory error, whichever allocator raised it)
        if not is_out_of_memory(e):
            raise
        done = seen["done"]
        print(oom_line(seen["running"], e, done, a.json), file=sys.stderr)
        if done is not None:
            print(summary(done))
        return 3
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1, default=str))
    print(summary(rec))
    v = rec["verdict"]
    ok = (v["G1"] and v["G4"] and v["checkpoints"] and v.get("G1_reference_process", True)
          and v.get("G2") is True and v.get("G2_regularised") is not False
          and not v["G3_gross"] and not (a.strict and v["G3_fail"]))
    print(final_line(v, ok, a.strict))
    return 0 if ok else 1


def final_line(v: dict, ok: bool, strict: bool) -> str:
    """The last line: the exit status and what it means. A pass with gate 3 misses that are not gross names them as
    the documented limit (the forecast crossing its own switches; docs/adjoint.md "Branches are differentiated as
    the forward took them"), so a passing run never ends on a bare "fails" (walk of 0.3.2: "G3 fails: [...]" then
    "exit 0: pass" read as a failure)."""
    rule = "any gate 3 miss (--strict)" if strict else "a gross gate 3 miss"
    if not ok:
        return (f"  exit 1: FAIL (gates 1, 2, 4 and the checkpoints must hold, and the run fails on {rule}; "
                f"gross: {v.get('G3_gross') or 'none'})")
    miss = v.get("G3_fail") or []
    if miss:
        return (f"  exit 0: pass. Gates 1, 2, 4 and the checkpoints hold and gate 3 has no gross miss; its misses "
                f"{miss} are the documented limit, the forecast crossing its own switches inside the "
                f"finite-difference sizes (docs/adjoint.md), not a wrong adjoint; --strict fails on them")
    return "  exit 0: pass (gates 1, 2, 4 and the checkpoints hold; every gate 3 field within the band)"


def checks_band() -> str:
    from namgpu.ad.checks import GROSS_BAND
    return f"{GROSS_BAND:.0%}"


def is_out_of_memory(e: BaseException) -> bool:
    """CuPy's pool out-of-memory error, or the CUDA driver's (CUDA_ERROR_OUT_OF_MEMORY, e.g. a launch whose local
    memory the card cannot reserve: 87 x 101 nam-default, adj_vsound_col, 32 GB RTX 5090)."""
    return "OutOfMemory" in type(e).__name__ or "OUT_OF_MEMORY" in str(e)


def window_line(part: dict, n) -> str:
    """One line when a window ends: its gates as judged so far."""
    v = part["verdict"]
    ref = v.get("G1_reference_process")
    return (f"window {n} done: G1 {'holds' if v['G1'] else 'FAILS'}"
            + ("" if ref is None else f", against the other install's process {'holds' if ref else 'FAILS'}")
            + f"; G4 {'holds' if v['G4'] else 'FAILS'}; checkpoints {'hold' if v['checkpoints'] else 'FAIL'}; "
            + f"gate 3 fails {', '.join(v['G3_fail']) or 'none'}; gross {', '.join(v['G3_gross']) or 'none'}")


def oom_line(n, err, done, json_path) -> str:
    """The named exit when a window runs out of card memory."""
    kept = (f"the finished window(s) {', '.join(done['windows'])} are judged above"
            + (f" and their receipt is in {json_path}" if json_path else "")) if done else "no window finished"
    return (f"woof-nam adjoint-test: the {n}-step window ran out of card memory on this card ({err}); {kept}. "
            "A shorter window (--steps) or a card with more memory runs it; docs/adjoint.md, Memory and time, "
            "lists what each grid and window took.")


def summary(rec: dict) -> str:
    v = rec["verdict"]
    lines = [f"woof-nam adjoint-test: {rec['case']} {'x'.join(map(str, rec['grid']))}, "
             f"{rec['versions'].get('card')}, recast-woof-nam {rec['versions'].get('recast-woof-nam')}, "
             f"gpuwm {rec['versions'].get('gpuwm')}, {rec['seconds']} s"]
    for k, r in rec.get("G2", {}).items():
        lines.append(f"  G2 {k}: tangent-linear against adjoint, relative {r.get('relative', float('nan')):.2e} "
                     f"({'holds' if r.get('holds') else 'FAILS'}; generated TL vs hand-written adjoint, float64)")
    for k, r in rec.get("G2_regularised", {}).items():
        lines.append(f"  G2 regularised {k} ({r.get('option')} {r.get('width')}): tangent-linear against adjoint, "
                     f"relative {r.get('relative', float('nan')):.2e} ({'holds' if r.get('holds') else 'FAILS'}; one "
                     "source in two builds, float64, its inputs and outputs found by running the tangent-linear)")
    if rec.get("regularisation_active"):
        lines.append(f"  derivative-only options on (experimental): {rec['regularisation']}; G3 below is reported, "
                     "not judged")
    for n, w in rec["windows"].items():
        g1, g4 = w["G1"], w["G4"]
        lines.append(f"  {n}-step window: G1 recorded vs plain {g1['recorded_vs_plain_bytes_differing']} bytes, "
                     f"rerun {g1['rerun_bytes_differing']} bytes; G4 repeat {g4['repeat_bytes_differing']} bytes, "
                     f"zero in {g4['zero_in_nonzero_words']} nonzero words"
                     + (f"; checkpoints ({w['checkpoints']['slots']} slots) "
                        f"{w['checkpoints']['bytes_differing_vs_every_state_kept']} bytes" if "checkpoints" in w else ""))
        for kind, res in w["G3"].items():
            cells = []
            short = {"taylor": "T", "first-order": "1", "not-judgeable": "nj", "fail": "FAIL", "no-direction": "-",
                     "independent": "0"}
            for name, c in res.items():
                o = c.get("outcome", "?")
                cells.append(f"{name}:{short.get(o, o)}")
            lines.append(f"    G3 {kind}: " + " ".join(cells))
    lines.append("  (G3: T Taylor pass, 1 first-order agreement, nj not judgeable (the forecast is not smooth at "
                 "these sizes; the receipt counts the switches), 0 the response does not depend on the field within "
                 "the window and the adjoint is exactly zero, - no direction)")
    if "G1_reference_process" in v:
        lines.append(f"  G1 against the other install's process: {'holds' if v['G1_reference_process'] else 'DIFFERS'}")
    lines.append(f"  verdict: G1 {'holds' if v['G1'] else 'FAILS'}, G4 {'holds' if v['G4'] else 'FAILS'}, "
                 f"checkpoints {'hold' if v['checkpoints'] else 'FAIL'}, G3 misses outside the band: "
                 f"{v['G3_fail'] or 'none'}")
    lines.append(f"  G3 gross (no 3 sizes in a row within {checks_band()} of the summed terms): "
                 f"{v.get('G3_gross') or 'none'}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
