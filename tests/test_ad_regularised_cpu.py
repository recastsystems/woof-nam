"""namgpu.ad's derivative-only options without a card: off by default, refused by name when bad.

Breakage this prevents: an experimental option left on by default would change every gradient a user asks for
without saying so; the default of cloud fraction (held, as documented) moving without its docs and the release
gate moving with it; a negative or non-finite width would run a derivative nobody defined; a regularised kernel file
missing from the wheel would fail only on a card, at the first gradient with the option on.

Run: python tests/test_ad_regularised_cpu.py   (or pytest)
"""
from __future__ import annotations

import inspect
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(ROOT))

import namgpu  # noqa: E402
from namgpu.ad import checks, kernels as adk, regularised  # noqa: E402
from namgpu.ad.regularised import Regularisation  # noqa: E402

AD = Path(namgpu.__file__).resolve().parent / "ad"


def test_every_option_is_off_by_default():
    r = Regularisation()
    assert (r.cloud_fraction, r.microphysics_table_width, r.pbl_top, r.tracer_sqrt_floor) == ("held", 0.0, "exact", 0.0)
    assert not Regularisation(cloud_fraction="live").active      # judged like the default, not an experiment
    assert not r.active and r.widths() == {}
    assert regularised.adjoints(r) == {}


def test_the_session_and_the_gates_share_the_documented_defaults():
    from namgpu.ad.session import Adjoint, CLOUD_FRACTION_MODES
    sig = inspect.signature(Adjoint.__init__).parameters
    assert sig["cloud_fraction"].default == "held"
    assert sig["microphysics_table_width"].default == 0.0 and "pbl_top_width" not in sig
    assert sig["pbl_top"].default == "exact" and regularised.PBL_TOP_MODES[0] == "exact"
    assert sig["tracer_sqrt_floor"].default == 0.0
    assert CLOUD_FRACTION_MODES[0] == "held" == regularised.CLOUD_FRACTION_MODES[0]
    run = inspect.signature(checks.run).parameters
    assert run["cloud_fraction"].default == "held"
    assert run["microphysics_table_width"].default == 0.0 and "pbl_top_width" not in run
    assert run["pbl_top"].default == "exact"
    assert run["tracer_sqrt_floor"].default == 0.0


def test_bad_values_are_refused_by_name():
    for kw in ({"microphysics_table_width": -1.0}, {"microphysics_table_width": float("nan")},
               {"microphysics_table_width": float("inf")}, {"tracer_sqrt_floor": -1e-4},
               {"tracer_sqrt_floor": float("nan")}, {"cloud_fraction": "frozen"}, {"pbl_top": "smooth"}):
        try:
            Regularisation(**kw)
        except ValueError as e:
            assert next(iter(kw)) in str(e)
        else:
            raise AssertionError(f"{kw} was accepted")


def test_each_width_switches_one_kernel_that_has_an_adjoint():
    names = set(adk.kernel_names())
    assert set(regularised.KERNELS) <= names
    r = Regularisation(microphysics_table_width=1.0)
    assert r.widths() == {"fer_hires": 1.0}
    assert set(regularised.adjoints(r)) == set(regularised.tangent_linears(r)) == {"fer_hires"}
    r2 = Regularisation(tracer_sqrt_floor=1e-4)
    assert r2.active and r2.widths() == {"adv2_q2_mid_col": 1e-4}
    assert set(regularised.adjoints(r2)) == set(regularised.tangent_linears(r2)) == {"adv2_q2_mid_col"}


def test_boundary_layer_top_held_switches_the_ysu_adjoint_only():
    """pbl_top="held" is an option that is on (so gate 3 is printed, not judged), switches the YSU adjoint and
    nothing else, has no width and no dot test; it is a second build of the kernel file, so the default build's
    text and parameters are those without the option."""
    r = Regularisation(pbl_top="held")
    assert r.active and r.widths() == {} and regularised.tangent_linears(r) == {}
    assert set(regularised.adjoints(r)) == {"ysu_column"}
    both = Regularisation(pbl_top="held", microphysics_table_width=1.0)
    assert set(regularised.adjoints(both)) == {"ysu_column", "fer_hires"}
    cu = (AD / "kernels" / "boundary_layer" / "ysu_column_adj.cu").read_text()
    assert cu.count("#ifdef YSU_HOLD_HPBL\n    hpbl = RevVar(hpbl.v);\n#endif\n") == 2
    assert "hold_hpbl" not in cu
    py = (AD / "kernels" / "boundary_layer.py").read_text()
    assert "def ysu_column_adj(grid, block, orig_args, adj_args, hold_hpbl: int = 0):" in py
    assert '("-DYSU_HOLD_HPBL",) if hold_hpbl else ()' in py


def test_regularised_kernel_files_are_shipped_with_their_notice():
    d = AD / "kernels" / "regularised"
    assert not (d / "ysu_column_reg.cu").exists()      # not offered (docs/adjoint.md)
    for f in ("fer_hires_reg.cu", "adv2_q2_mid_reg.cu"):
        head = (d / f).read_text()[:2000]
        assert "Forward lineage:" in head and "NOTICE" in head and "off by default" in head, f
        assert '#include "reg_ad_shim.cuh"' in (d / f).read_text()
    shim = (d / "reg_ad_shim.cuh").read_text()
    assert '#include "ad_rev_tape.cuh"' in shim and "AD_TL_MODE" in shim
    assert "ad_dual_rev" not in shim


def _door(*args):
    env = dict(os.environ)
    if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-m", "namgpu.cli", *args], capture_output=True, text=True, env=env)


def test_the_doors_refuse_a_negative_width_in_one_line():
    for door in ("adjoint-test", "sensitivity"):
        extra = ["--steps", "1", "--measure", "T", "--out", "x"] if door == "sensitivity" else []
        out = _door(door, *extra, "--microphysics-table-width", "-1")
        assert out.returncode == 2, (door, out.stdout, out.stderr)
        assert "microphysics_table_width must be a finite number >= 0" in out.stderr
        out2 = _door(door, *extra, "--tracer-sqrt-floor", "-1")
        assert out2.returncode == 2, (door, out2.stdout, out2.stderr)
        assert "tracer_sqrt_floor must be a finite number >= 0" in out2.stderr
        assert "Traceback" not in out2.stderr
        assert "Traceback" not in out.stderr


def test_the_doors_list_the_options_as_experimental():
    for door in ("adjoint-test", "sensitivity"):
        out = _door(door, "--help")
        assert out.returncode == 0
        text = " ".join(out.stdout.split())
        if door == "adjoint-test":
            assert "experimental derivative-only options (all off by default" in text and "exact (default)" in text
        else:
            assert "--pbl-top is auto by default in the covered suite" in text
            assert "auto (default in the covered suite)" in text
        assert "--microphysics-table-width" in text and "--pbl-top-width" not in text
        assert "--tracer-sqrt-floor" in text
        assert ("--pbl-top {exact,held}" if door == "adjoint-test" else "--pbl-top {auto,exact,held}") in text
        assert "--cloud-fraction {held,live}" in text and "held (default)" in text


def test_sensitivity_chooses_the_boundary_layer_top_by_default_and_adjoint_test_does_not():
    """The door that answers what the forecast does over a window uses pbl_top="auto" in the covered suite (decided
    from the forecast once the state is built); the door that proves the derivative, the nam-default suite (MYJ) and
    the Python API keep "exact"."""
    import argparse
    import inspect

    from namgpu.ad import _door_test as dt
    from namgpu.ad import suite
    from namgpu.ad.session import Adjoint
    assert dt.default_pbl_top("sensitivity", "covered") == "auto"
    assert dt.default_pbl_top("sensitivity", "nam-default") == "exact"
    assert dt.default_pbl_top("adjoint-test", "covered") == "exact"
    assert inspect.signature(Adjoint.__init__).parameters["pbl_top"].default == "exact"
    for door, argv, want, opt in (("sensitivity", [], "held", "auto"),
                                  ("sensitivity", ["--pbl-top", "exact"], "exact", "exact"),
                                  ("sensitivity", ["--pbl-top", "held"], "held", "held"),
                                  ("sensitivity", ["--suite", "nam-default"], "exact", "exact"),
                                  ("sensitivity", ["--suite", "nam-default", "--pbl-top", "auto"], "exact", "exact"),
                                  ("adjoint-test", [], "exact", "exact"),
                                  ("adjoint-test", ["--pbl-top", "held"], "held", "held")):
        ap = argparse.ArgumentParser()
        dt.state_options(ap, door)
        a = ap.parse_args(argv)
        reg = dt.regularisation(a, door)
        assert (reg.pbl_top, a.pbl_top) == (want, opt), (door, argv, reg.pbl_top, a.pbl_top)
        suite.check_options(a.suite, a.cloud_fraction, reg)        # the default never asks nam-default for "held"
    ap = argparse.ArgumentParser()
    dt.state_options(ap, "adjoint-test")
    try:
        ap.parse_args(["--pbl-top", "auto"])                       # the gates' door has no auto
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("adjoint-test accepted --pbl-top auto")
    text = (Path(dt.__file__).parent / "_door_sensitivity.py").read_text()
    assert 'state_options(ap, "sensitivity")' in text and "boundary-layer top {reg.pbl_top} in the derivative" in text
    assert 'if a.pbl_top == "auto":' in text and "window_probe(ctx, drv, a.steps, w)" in text
    assert '"pbl_top_rule": rule' in text and '"upwind_reach": reach' in text


#: Every window measured on real 3 km starts (docs/adjoint.md, "How long a window can be trusted"): the share of
#: the measured columns whose boundary-layer top rose at each 15-minute read of the plain forecast (the door's
#: own reads, RTX 4090), and temperature along its gradient against the forecast's own central
#: differences at the largest move and 1/8 of it, with the top held and exact.
MEASURED_WINDOWS = (
    # start, minutes, rose per read, held, exact
    ("clear 19Z", 30, (0.5818, 0.8727), (1.013, 1.020), (0.921, 0.968)),
    ("clear 19Z", 60, (0.5818, 0.8727, 0.9273, 0.9364), (1.069, 1.060), (0.847, 0.912)),
    ("clear 19Z", 120, (0.5818, 0.8727, 0.9273, 0.9364, 0.9909, 0.9818, 0.9273, 0.9727), (1.094, 1.031),
     (0.605, 0.540)),
    ("clear 19Z", 180, (0.5818, 0.8727, 0.9273, 0.9364, 0.9909, 0.9818, 0.9273, 0.9727, 0.9909, 0.9091, 0.3818,
                        0.0), (0.840, 0.965), (0.36, 0.57)),
    ("cloudy 20Z, floor 3e-5", 30, (0.8727, 0.7909), (0.965, 1.002), (0.915, 0.945)),
    ("cloudy 20Z, floor 3e-5", 60, (0.8727, 0.7909, 0.9, 0.7545), (0.812, 0.924), (0.397, 0.411)),
    ("cloudy 22Z, floor 3e-5", 120, (0.1273, 0.0727, 0.0091, 0.0273, 0.1545, 0.7, 0.1091, 0.0), (0.904, 0.854),
     (0.977, 1.007)),
)


def test_the_door_says_when_the_wind_carries_the_box_past_the_nest_boundary():
    """The clear 19Z start of docs/adjoint.md: a 28 x 33 nest with a boundary zone of 5 rows, 17.5 m/s from the
    south over the box (u -0.6). The central box (rows 11-21) starts entering the zone after 17 minutes and is all
    in it after 49; the northern one (rows 21-30) after 74."""
    from namgpu.ad._door_sensitivity import parse_measure, upwind_reach
    shape = (60, 33, 28)
    _, centre = parse_measure("T:9:19,11:22,50:60", shape)
    _, north = parse_measure("T:9:19,21:31,50:60", shape)
    r = upwind_reach(centre, -0.6, 17.5, 1152 * 6.25, 3000.0, 3000.0, 5)
    assert r["past_the_edge"] and r["minutes_to_upwind_edge"] == 48.6 and r["minutes_to_first_contact"] == 17.1
    assert abs(r["reach_km"] - 126.1) < 0.1
    assert not upwind_reach(centre, -0.6, 17.5, 288 * 6.25, 3000.0, 3000.0, 5)["past_the_edge"]
    assert upwind_reach(centre, -0.6, 17.5, 576 * 6.25, 3000.0, 3000.0, 5)["past_the_edge"]
    assert not upwind_reach(north, -0.6, 17.5, 576 * 6.25, 3000.0, 3000.0, 5)["past_the_edge"]
    assert upwind_reach(north, 0.0, -17.5, 1152 * 6.25, 3000.0, 3000.0, 5)["minutes_to_upwind_edge"] == 20.0
    assert upwind_reach(centre, 0.0, 0.0, 7200.0, 3000.0, 3000.0, 5)["past_the_edge"] is False


def test_auto_is_never_the_worse_of_held_and_exact_on_a_measured_window():
    for start, minutes, rose, held, exact in MEASURED_WINDOWS:
        chosen, share = regularised.choose_pbl_top(rose)
        off = {"held": max(abs(1 - r) for r in held), "exact": max(abs(1 - r) for r in exact)}
        better = min(off, key=off.get)
        assert chosen == better, (start, minutes, chosen, round(share, 3), off)
    assert regularised.choose_pbl_top([]) == ("exact", 0.0)
    assert regularised.choose_pbl_top([0.5, 0.5])[0] == "exact"       # half is not "grows": the gates' derivative
    # the evening of the same clear start (reads 22:45Z to 23:45Z: the top fell, or jumped at the surface flux's change of
    # sign) keeps exact
    assert regularised.choose_pbl_top([0.0636, 0.7636, 0.1455, 0.0, 0.0])[0] == "exact"


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"test_ad_regularised_cpu: {n} passed")
