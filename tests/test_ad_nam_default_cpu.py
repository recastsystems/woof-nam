"""CPU tests of the NAM default suite's adjoint (namgpu.ad, suite "nam-default", experimental). No card needed."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import namgpu

ROOT = Path(__file__).resolve().parents[1]          # the repository (tools/)
# the package the tests import: the checkout's, or the installed wheel's (tools/card_tests.sh with
# WOOF_NAM_TEST_INSTALLED=1 runs them from a copy of the repository without namgpu/)
PKG = Path(namgpu.__file__).resolve().parents[1]
KDIR = PKG / "namgpu" / "ad" / "kernels" / "nam_default"
FWD = PKG / "namgpu" / "kernels"


def _cfg(**kw):
    base = dict(shortwave="rrtm", longwave="rrtm", turbulence="myj", sfc_layer="myj", land_surface="noah",
                microphysics="fer_hires", convection="bmj")
    base.update(kw)
    return SimpleNamespace(**base)


def test_every_kernel_file_names_a_forward_file_that_matches_its_sha256():
    """Each generated file pins its forward file (and inlined headers): a changed forward means a new adjoint."""
    files = sorted(KDIR.glob("*.cu"))
    assert len(files) == 124
    for f in files:
        head = f.read_text().split("\n", 8)[:6]
        m = re.match(r"// Generated from (namgpu/kernels/\S+)", head[0])
        assert m, f.name
        src = PKG / m.group(1)
        want = re.match(r"// Source SHA-256: ([0-9a-f]{64})", head[1]).group(1)
        # the text the compiler reads with NAMGPU_KERNEL_GUARDS off (namgpu.ad refuses to record with it on)
        assert _sha_default(src) == want, f"{f.name}: {src.name} changed"
        for line in head[2:]:
            mh = re.match(r"// Inlined header (namgpu/kernels/\S+) SHA-256: ([0-9a-f]{64})", line)
            if mh:
                assert _sha_default(PKG / mh.group(1)) == mh.group(2), f.name


def _sha_default(path):
    from namgpu.kernels import default_text
    return hashlib.sha256(default_text(path.read_bytes().decode("utf-8")).encode("utf-8")).hexdigest()


def test_the_thread_window_goes_into_every_reverse_kernel():
    from namgpu.ad.kernels.nam_default import windowed_source
    n = 0
    for f in sorted(KDIR.glob("*_ad.cu")):
        t = windowed_source(f.read_text(), f.name)
        assert "ad::ad_flat_tid()" not in t
        assert '#include "ad_tid_window.cuh"' in t
        n += t.count("if (!ad::ad_in_tid_window(_ad_tape_max_threads)) return;")
    assert n == 89


def test_a_reverse_kernel_of_another_shape_is_refused_by_name():
    from namgpu.ad.kernels.nam_default import windowed_source
    bad = '#include "ad_dual_rev_ext.cuh"\nextern "C" __global__ void k() { size_t t = ad::ad_flat_tid(); }\n'
    with pytest.raises(RuntimeError, match="k.cu"):
        windowed_source(bad, "k.cu")


def test_meta_files_give_every_kernel_its_argument_roles():
    names = set()
    for mp in KDIR.glob("*_ad_meta.json"):
        for k in json.loads(mp.read_text())["kernels"]:
            names.add(k["name"])
            assert k["ad_name"] and k["tl_name"]
            assert all(a["role"] in ("in", "out", "inout", "passive_scalar", "passive_ptr") for a in k["args"])
    assert len(names) == 89
    from namgpu.ad.kernels import kernel_names
    assert names <= set(kernel_names())


def test_the_default_suite_is_refused_naming_bmj_and_offered_without_convection():
    from namgpu.ad import suite
    bad = suite.problems(_cfg(), "nam-default")
    assert len(bad) == 1 and "BMJ" in bad[0] and "phys_bmj_bmjdrv_column" in bad[0]
    assert suite.problems(_cfg(convection="none"), "nam-default") == []
    assert suite.detect(_cfg(convection="none")) == "nam-default"
    covered = suite.problems(_cfg(convection="none"), "covered")
    assert {p.split("=")[0] for p in covered} == {"shortwave", "longwave", "turbulence", "sfc_layer"}


def test_the_covered_suite_is_unchanged():
    from namgpu.ad import suite
    cfg = _cfg(shortwave="rrtmgp", longwave="rrtmgp", turbulence="ysu", sfc_layer="sfclayrev", convection="none")
    assert suite.problems(cfg) == [] and suite.detect(cfg) == "covered"
    assert suite.problems(cfg, "nam-default")


def test_the_door_offers_the_suite_by_name_only():
    import argparse
    from namgpu.ad._door_test import state_options
    ap = argparse.ArgumentParser()
    state_options(ap)
    assert ap.parse_args([]).suite == "covered"
    assert ap.parse_args(["--suite", "nam-default"]).suite == "nam-default"
    with pytest.raises(SystemExit):
        ap.parse_args(["--suite", "nam"])


def test_glue_install_puts_every_function_back():
    pytest.importorskip("cupy")
    from namgpu.ad import rrtm_glue
    from namgpu.physics.rrtm import lw_core, phys_rrtm_sw_swrad, rrtm_chunk, sw_seam
    before = (rrtm_chunk.ChunkState.get, rrtm_chunk.ChunkState.writeback, lw_core.seam, lw_core._tautot_kernel,
              phys_rrtm_sw_swrad.run, sw_seam.spcvrtc, dict(sw_seam.ADAPTERS))
    rrtm_glue.install()
    try:
        assert rrtm_glue.installed() and lw_core.seam is not before[2]
    finally:
        rrtm_glue.uninstall()
    after = (rrtm_chunk.ChunkState.get, rrtm_chunk.ChunkState.writeback, lw_core.seam, lw_core._tautot_kernel,
             phys_rrtm_sw_swrad.run, sw_seam.spcvrtc, dict(sw_seam.ADAPTERS))
    assert after == before and not rrtm_glue.installed()


def _family_kernels():
    names = set()
    for mp in KDIR.glob("*_ad_meta.json"):
        names.update(k["name"] for k in json.loads(mp.read_text()).get("kernels", []))
    return names


def test_short_wave_path_is_live_unless_held_and_both_doors_say_which(monkeypatch):
    """The short-wave solver and band 20 are differentiated unless NAMGPU_AD_SHORTWAVE=held, and the doors print
    which."""
    from namgpu.ad import suite
    monkeypatch.delenv(suite.ENV_SHORTWAVE, raising=False)
    assert suite.shortwave_live() and suite.shortwave_line() == suite.LIVE_NAM_DEFAULT
    monkeypatch.setenv(suite.ENV_SHORTWAVE, "held")
    assert not suite.shortwave_live() and suite.shortwave_line() == suite.HOLDS_NAM_DEFAULT
    monkeypatch.setenv(suite.ENV_SHORTWAVE, "live")
    assert suite.shortwave_live()
    assert "unchecked" not in suite.LIVE_NAM_DEFAULT and "NAMGPU_AD_SHORTWAVE=held" in suite.LIVE_NAM_DEFAULT
    monkeypatch.setenv(suite.ENV_SHORTWAVE, "yes")
    with pytest.raises(ValueError, match="held or live"):
        suite.shortwave_live()
    monkeypatch.delenv(suite.ENV_SHORTWAVE, raising=False)
    assert suite.HELD_SHORTWAVE == ("phys_rrtm_sw_spcvrtc", "rrtm_sw_taumol20")
    assert set(suite.HELD_SHORTWAVE) <= _family_kernels()
    for k in suite.HELD_SHORTWAVE:
        assert k in suite.HOLDS_NAM_DEFAULT
    assert "holds its short-wave path" in suite.HOLDS_NAM_DEFAULT and "no gradient back" in suite.HOLDS_NAM_DEFAULT
    for door in ("_door_test.py", "_door_sensitivity.py"):
        assert "print(suite.shortwave_line()" in (PKG / "namgpu" / "ad" / door).read_text()
    text = (PKG / "namgpu" / "ad" / "kernels" / "nam_default.py").read_text()
    assert "if not suite_mod.shortwave_live():" in text
    assert "for k in suite_mod.HELD_SHORTWAVE:" in text and "clouds=False" in text


def test_kernels_no_checked_start_launched_are_refused_by_name():
    from namgpu.ad import suite
    assert len(suite.NOT_LAUNCHED) == 13 and set(suite.NOT_LAUNCHED) <= _family_kernels()
    assert sum(v == "BMJ convection" for v in suite.NOT_LAUNCHED.values()) == 4
    text = (PKG / "namgpu" / "ad" / "session.py").read_text()
    assert "suite_mod.NOT_LAUNCHED.get(kernel)" in text and "which no checked start" in text


def test_options_of_the_covered_suite_are_refused_by_name_in_nam_default():
    from namgpu.ad import suite
    from namgpu.ad.regularised import Regularisation
    with pytest.raises(suite.UnsupportedSuite, match="pbl_top='held' is refused"):
        suite.check_options("nam-default", "held", Regularisation(pbl_top="held"))
    with pytest.raises(suite.UnsupportedSuite, match="microphysics_table_width is refused"):
        suite.check_options("nam-default", "held", Regularisation(microphysics_table_width=1.0))
    with pytest.raises(suite.UnsupportedSuite, match="cloud_fraction='live' is refused"):
        suite.check_options("nam-default", "live", Regularisation(cloud_fraction="live"))
    suite.check_options("nam-default", "held", Regularisation())
    suite.check_options("covered", "live", Regularisation(cloud_fraction="live", pbl_top="held",
                                                          microphysics_table_width=1.0))


def test_a_grid_past_the_card_is_refused_with_its_numbers(monkeypatch):
    """namgpu.ad.sizes: the measured grids pass, the 12 km parent and nam-default at 256 x 256 are refused."""
    from namgpu.ad import sizes
    pro, sm = 97_887 * 2 ** 20, 188                      # an RTX PRO 6000
    monkeypatch.delenv(sizes.ENV_ALLOW, raising=False)
    assert sizes.check("covered", 256, 256, 60, 1, pro, sm) < pro
    assert sizes.check("covered", 87, 101, 60, 6, pro, sm, step_tapes=6) < pro
    assert sizes.check("covered", 28, 33, 60, 6, 24_564 * 2 ** 20, 128) < 24_564 * 2 ** 20
    assert sizes.check("nam-default", 28, 33, 60, 6, 32_607 * 2 ** 20, 170) < 32_607 * 2 ** 20
    with pytest.raises(sizes.GridTooLarge) as e:
        sizes.check("covered", 954, 835, 60, 1, pro, sm)
    msg = str(e.value)
    for part in ("954 x 835 x 60", "796,590 columns", "has 96 GiB", "509 x 509 x 60", sizes.ENV_ALLOW):
        assert part in msg, (part, msg)
    with pytest.raises(sizes.GridTooLarge, match="nam-default"):
        sizes.check("nam-default", 256, 256, 60, 1, pro, sm)
    monkeypatch.setenv(sizes.ENV_ALLOW, "1")
    said = []
    assert sizes.check("covered", 954, 835, 60, 1, pro, sm, log=said.append) > pro
    assert "running anyway" in said[0]


def test_nam_default_is_refused_below_compute_capability_8_9(monkeypatch, capsys):
    """The suite's whole step has passed on sm_120 and on sm_89 (an RTX 4090); below that it has not run: refused
    by name, saying so."""
    from namgpu.ad import suite
    monkeypatch.delenv("NAMGPU_AD_UNCHECKED_CARD", raising=False)
    with pytest.raises(suite.UnsupportedSuite) as e:
        suite.check_card("nam-default", "86")
    msg = str(e.value)
    for part in ("compute capability 8.6", "sm_86", "whole-step gates", "adjoint-test --suite nam-default",
                 "8.9 (sm_89, an RTX 4090)", "The covered suite runs on every card"):
        assert part in msg, (part, msg)
    suite.check_card("nam-default", "120")
    suite.check_card("nam-default", "89")
    assert capsys.readouterr().err == ""                       # offered there, not let through unchecked
    suite.check_card("covered", "86")
    monkeypatch.setenv("NAMGPU_AD_UNCHECKED_CARD", "1")
    suite.check_card("nam-default", "86")                      # the gate itself has to be runnable there
    assert "unchecked" in capsys.readouterr().err
    for door in ("_door_test.py", "_door_sensitivity.py", "session.py"):
        assert "check_card(" in (PKG / "namgpu" / "ad" / door).read_text()


def _check_tool():
    import importlib.util
    path = ROOT / "tools" / "ad_nam_default_check.py"
    if not path.exists():
        pytest.skip("tools/ is not beside the tests (an installed wheel)")
    spec = importlib.util.spec_from_file_location("ad_nam_default_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_tool_taylor_directions_keep_the_sign_of_every_input():
    """A Taylor step never moves an input across zero, and a zero stays zero: a negative absorber amount drives the
    binary-species long-wave bands' table index below the table (an illegal address on two cards)."""
    np = pytest.importorskip("numpy")
    chk = _check_tool()
    x = np.array([0.0, 1e-30, 1e-12, 1.0, -2.0, 1e22, -1e-20], dtype=np.float32)
    host = [("arr", (x, x.shape, x.strides, "float32", True))]
    h0 = 1e-3
    for seed in range(50):
        dx = chk.direction(host, [0], seed, keep_sign=h0)[0]
        moved = x.astype(np.float64) + h0 * dx
        assert np.all(np.sign(moved) == np.sign(x.astype(np.float64))), (seed, moved)
    free = chk.direction(host, [0], 3)[0]
    assert free[0] != 0.0          # the dot tests' directions are not held back


def test_check_tool_forward_passes_when_the_uncontracted_builds_are_equal():
    """The float32 forward of a generated kernel is judged on the two kernels compiled alike: a difference under
    fast numerics that vanishes with neither contracted is where the compiler fused, not a wrong kernel."""
    chk = _check_tool()
    ok = {"pass": True, "tl_side": 1.0, "adjoint_side": 1.0}
    base = {"dot64": ok, "dot32": ok, "repeat_zero": {"pass": True}, "taylor": {"pass": True}}
    fused = {"words_compared": 449988, "words_differing": 5980, "max_relative": 72.0}
    assert chk.verdict(dict(base, forward={"float": fused})) == "WRONG"
    assert chk.verdict(dict(base, forward={"float": fused, "float_no_contraction": {"words_differing": 0}})) == "CORRECT"
    assert chk.verdict(dict(base, forward={"float": fused, "float_no_contraction": {"words_differing": 3}})) == "WRONG"
    ulps = {"words_differing": 24452, "max_relative": 1.7e-7}      # a transcendental rounded differently
    assert chk.verdict(dict(base, forward={"float": fused, "float_no_contraction": ulps})) == "CORRECT"
    far = {"words_differing": 24452, "max_relative": 5e-4}
    assert chk.verdict(dict(base, forward={"float": fused, "float_no_contraction": far})) == "WRONG"
    assert chk.verdict(dict(base, forward={"float": fused, "float_no_contraction": {"error": "x"}})) == "WRONG"


def test_check_tool_reads_a_strided_view_through_its_strides():
    """A kept launch's strided view (short-wave band 20 writes 78 of 112 g-points of a wider buffer) is read back
    through its strides, and the check's own tangent and adjoint arrays take that layout (the function exists)."""
    np = pytest.importorskip("numpy")
    chk = _check_tool()
    wide = np.arange(4 * 3 * 7, dtype=np.float32).reshape(4, 3, 7)
    view = wide[:, :, :5]
    span = (4 - 1) * 21 + (3 - 1) * 7 + (5 - 1) + 1
    entry = (wide.ravel()[:span].copy(), view.shape, view.strides, "float32", False)
    got = chk.host_view(entry)
    assert got.shape == (4, 3, 5) and np.array_equal(got, view)
    packed = (view.copy(), view.shape, view.copy().strides, "float32", True)
    assert np.array_equal(chk.host_view(packed), view)
    src = (ROOT / "tools" / "ad_nam_default_check.py").read_text()
    assert "def zeros_laid_out_like" in src and "x.copy() if isinstance(x, cp.ndarray)" not in src


def test_short_wave_solver_keeps_the_released_layer_arithmetic():
    """phys_rrtm_sw_spcvrtc_{tl,ad}.cu differentiate the released swc_layer_rt: no form scaled by the table value
    (it made the kernel's own forward part from the released kernel's), and the branch's four clamps go through
    swc_clamp01, which gives an opaque layer the released kernel's constant and no derivative."""
    released = (PKG / "namgpu" / "kernels" / "phys_rrtm_sw_spcvrtc.cu").read_text()
    assert "const float zexp1 = 1.0f / zexm1;" in released and "const float zexp2 = 1.0f / zexm2;" in released
    for mode in ("tl", "ad"):
        text = (KDIR / f"phys_rrtm_sw_spcvrtc_{mode}.cu").read_text()
        assert "zexm1_sq" not in text and "ze1r45_s" not in text, mode
        assert "const ad_t zexp1 = 1.0f / zexm1;" in text and "const ad_t zexp2 = 1.0f / zexm2;" in text, mode
        assert text.count("= swc_clamp01(") == 4, (mode, text.count("= swc_clamp01("))
        assert "__device__ inline ad_t swc_clamp01(const ad_t& x)" in text, mode


def test_tracer_sqrt_floor_is_allowed_in_nam_default():
    from namgpu.ad import suite
    from namgpu.ad.regularised import Regularisation

    suite.check_options("covered", "held", Regularisation(tracer_sqrt_floor=3e-5))
    suite.check_options("nam-default", "held", Regularisation())
    suite.check_options("nam-default", "held", Regularisation(tracer_sqrt_floor=3e-5))
