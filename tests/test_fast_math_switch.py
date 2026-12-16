"""The fast switches. CPU only.

NAMGPU_FAST_KERNELS: on by default (the paths that write the released words); exactly "0" runs the released kernels.
NAMGPU_FAST_MATH: the binary32 physics, on by default from 0.3.3; "0" is the switch back to 0.3.2's default words. Not
asked for, it gives way to the proof mode (NAMGPU_FAST_KERNELS=0) and to namgpu.ad; asked for, both refuse it.

What it prevents: the switch back leaving a binary32 path on, the proof mode or an adjoint's forward steps quietly
running binary32 code, a binary32 kernel block compiled under the define of the identical paths, a Python
caller and its kernel taking different switches (a launch shape of 128 threads into a kernel bounded at 64), and a
recording that meets a kernel with no adjoint.
"""
from __future__ import annotations

import pathlib
import re

import pytest

from namgpu import kernels

PKG = pathlib.Path(kernels.__file__).resolve().parents[1]
KDIR = PKG / "kernels"

#: kernel files whose 0.3.2 blocks are binary32 physics: every conditional naming a fast define names FAST_MATH
FAST_MATH_KERNELS = (
    "phys_fer_condense.cu", "phys_fer_deposit.cu", "phys_gwd_col.cuh", "phys_gwd_col_blocking.cu",
    "phys_gwd_col_wave.cu", "phys_gwd_driver.cu",
    "phys_rrtm_driver_call.cu", "phys_rrtm_sw_spcvrtc.cu", "rrtm_lw_rtrnmr_bands.cu", "rrtm_sw_spcvrtc_bands.cuh",
    "phys_gf_gf.cu", "phys_sfclayrev.cu", "phys_ugwp_oro.cu", "phys_ysu_column.cu",
)

#: Python callers of a binary32 path: each takes it through fast_math(), never through fast_kernels()
FAST_MATH_USERS = (
    "dynamics/dyn_adv1_coriolis.py", "dynamics/dyn_adv1_horiz_uv.py", "physics/gwd/phys_gwd_driver.py",
    "physics/myj/phys_myj_myjpbl.py", "physics/rrtm/lw_rtrnmr_bands.py",
    "physics/rrtm/phys_rrtm_aer_property.py", "physics/rrtm/phys_rrtm_setaer.py",
    "physics/rrtm/sw_spcvrtc_bands.py",
)

_COND = re.compile(r"^\s*#\s*(?:ifdef|ifndef|if\s+defined)\s*\(?\s*(NAMGPU_FAST_\w+)", re.M)


@pytest.fixture
def env(monkeypatch):
    for k in ("NAMGPU_FAST_KERNELS", "NAMGPU_FAST_MATH", "NAMGPU_KERNEL_GUARDS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("NAMGPU_RANK", raising=False)
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", None)
    monkeypatch.setattr(kernels, "_RELEASED_PATH", False)
    return monkeypatch


def test_defaults(env):
    assert kernels.fast_kernels() is True
    assert kernels.fast_math() is True and kernels.fast_math_level_set() == 1 and kernels.fast_math_asked() is None
    assert kernels.fast_math_refusal() is None
    opts = kernels.options()
    assert "-DNAMGPU_FAST_KERNELS" in opts and "-DNAMGPU_FAST_MATH" in opts


def test_the_switch_back_is_the_released_arithmetic(env):
    """NAMGPU_FAST_MATH=0: 0.3.2's default, the fast kernels without the binary32 define."""
    env.setenv("NAMGPU_FAST_MATH", "0")
    assert kernels.fast_math() is False and kernels.fast_kernels() is True
    opts = kernels.options()
    assert "-DNAMGPU_FAST_KERNELS" in opts and "-DNAMGPU_FAST_MATH" not in opts


def test_the_proof_mode_takes_the_released_arithmetic_unasked(env):
    env.setenv("NAMGPU_FAST_KERNELS", "0")
    assert kernels.fast_math_level_set() == 0 and kernels.fast_math_refusal() is None
    kernels.check_fast_switches()


def test_a_rank_of_a_several_card_run_takes_the_default(env):
    """Every rank of --cards N runs the arithmetic of one card, so N cards give one card's words."""
    env.setenv("NAMGPU_RANK", "1")
    assert kernels.fast_math() is True and kernels.fast_math_level_set() == 1


def test_an_adjoint_door_takes_the_released_arithmetic_for_its_process(env):
    """Its forward steps between the recorded ones (no launch hook) must be the step the derivatives are of."""
    assert kernels.fast_math() is True
    kernels.select_released_path()
    assert kernels.fast_math() is False and not any("FAST_MATH" in o for o in kernels.options())


@pytest.mark.parametrize("name", ["synthetic", "from_restart"])
def test_the_adjoint_cases_select_it_before_they_step(name):
    """The cases the adjoint doors build (a synthetic state's spin-up steps, a restart set's) run before the suite
    check does."""
    import inspect

    from namgpu.ad import cases
    src = inspect.getsource(getattr(cases, name))
    assert src.index("select_released_path()") < src.index("Driver(ctx)")


@pytest.mark.parametrize("value,on", [("0", False), (" 0 ", False), ("1", True), ("", True), ("false", True)])
def test_fast_kernels_reader(env, value, on):
    env.setenv("NAMGPU_FAST_KERNELS", value)
    assert kernels.fast_kernels() is on


@pytest.mark.parametrize("value,on", [("1", True), (" 1", True), ("", True), ("0", False), ("true", False),
                                      ("yes", False)])
def test_fast_math_reader(env, value, on):
    env.setenv("NAMGPU_FAST_MATH", value)
    assert kernels.fast_math() is on
    assert ("-DNAMGPU_FAST_MATH" in kernels.options()) is on


def test_proof_mode_refuses_fast_math_by_name(env):
    env.setenv("NAMGPU_FAST_KERNELS", "0")
    env.setenv("NAMGPU_FAST_MATH", "1")
    assert kernels.fast_math() is False
    why = kernels.fast_math_refusal()
    assert why and "NAMGPU_FAST_MATH=1" in why and "NAMGPU_FAST_KERNELS=0" in why
    with pytest.raises(SystemExit, match="woof-nam: refused: NAMGPU_FAST_MATH=1"):
        kernels.check_fast_switches()
    assert "-DNAMGPU_FAST_KERNELS" not in kernels.options()


def test_the_first_compile_refuses_the_proof_mode_with_fast_math(env):
    """The refusal is reached by every forecast: check_compiler (the first kernel compile of a process) calls it before
    it looks at the card."""
    env.setenv("NAMGPU_FAST_KERNELS", "0")
    env.setenv("NAMGPU_FAST_MATH", "1")
    env.setattr(kernels, "_COMPILER_CHECKED", False)
    env.setattr(kernels, "card_pair", lambda index=None: ("", ()))
    with pytest.raises(SystemExit, match="woof-nam: refused: NAMGPU_FAST_MATH=1 with NAMGPU_FAST_KERNELS=0"):
        kernels.check_compiler()
    assert kernels._COMPILER_CHECKED is False
    env.delenv("NAMGPU_FAST_MATH")
    kernels.check_compiler()
    assert kernels._COMPILER_CHECKED is True


def test_recorded_step_compiles_without_fast_defines(env):
    env.setenv("NAMGPU_FAST_MATH", "1")
    env.setattr(kernels, "LAUNCH_HOOK", lambda *a: a[2])
    assert not any(o.startswith("-DNAMGPU_FAST") for o in kernels.options())


def test_adjoint_refuses_fast_math(env):
    from types import SimpleNamespace

    from namgpu.ad import suite
    env.setenv("NAMGPU_FAST_MATH", "1")
    env.setattr(suite, "problems", lambda cfg, name: [])
    env.setattr(suite, "step_problems", lambda cfg: [])
    env.setattr(suite, "gwd_problems", lambda cfg, st: [])
    from namgpu import state
    env.setattr(state, "fit_on", lambda: False)
    ctx = SimpleNamespace(cfg=SimpleNamespace(), st=None, parent_run=None, filter_active=False)
    with pytest.raises(suite.UnsupportedSuite, match="NAMGPU_FAST_MATH=1"):
        suite.check(ctx)
    # not asked for: no refusal, and the process is on the released arithmetic from here on
    env.delenv("NAMGPU_FAST_MATH")
    env.setattr(kernels, "_RELEASED_PATH", False)
    assert kernels.fast_math() is True
    suite.check(ctx)
    assert kernels.fast_math() is False


@pytest.mark.parametrize("name", FAST_MATH_KERNELS)
def test_binary32_blocks_name_fast_math(name):
    text = (KDIR / name).read_text()
    found = _COND.findall(text)
    assert found, f"{name}: no fast conditional"
    assert set(found) == {"NAMGPU_FAST_MATH"}, (name, sorted(set(found)))


@pytest.mark.parametrize("rel", FAST_MATH_USERS)
def test_binary32_callers_read_fast_math(rel):
    text = (PKG / rel).read_text()
    assert "kernels.fast_math() and kernels.LAUNCH_HOOK is None" in text, rel
    assert "fast_kernels()" not in text, rel


def test_only_the_kernels_module_reads_the_variables():
    readers = []
    for path in PKG.rglob("*.py"):
        text = path.read_text()
        if re.search(r"environ(\.get)?\s*[\(\[]\s*['\"]NAMGPU_FAST_(MATH|KERNELS)", text):
            readers.append(path.relative_to(PKG).as_posix())
    assert readers == [], readers


def test_binary32_copies_and_their_callers():
    """MYJ and BMJ fast are whole copies (the released files stay as 0.3.1 has them, the adjoint pins them), launched
    in 64-thread columns, the bound their text declares, never while namgpu.ad records. BMJ's runs with the fast
    kernels (its fast intrinsics sit in NAMGPU_FAST_MATH blocks; without the define it writes the released words).
    MYJ's runs under NAMGPU_FAST_MATH only: without its intrinsics it still moved the forecast on an RTX 4090."""
    for fm, py, released, unit, gate in (
            ("phys_myj_myjpbl_fm.cu", "physics/myj/phys_myj_myjpbl.py", "phys_myj_myjpbl.cu", "UNIT_FAST_MATH",
             "kernels.fast_math() and kernels.LAUNCH_HOOK is None"),
            ("phys_bmj_bmjdrv_fm.cu", "physics/bmj/phys_bmj_bmjdrv.py", "phys_bmj_bmjdrv.cu", "UNIT_FAST",
             "kernels.fast_kernels() and kernels.LAUNCH_HOOK is None")):
        text = (KDIR / fm).read_text()
        assert "__launch_bounds__(64, 1)" in text and "NAMGPU_FAST_MATH" in text.splitlines()[0], fm
        assert "__launch_bounds__" not in (KDIR / released).read_text(), released
        src = (PKG / py).read_text()
        assert f'{unit} = "{fm[:-3]}"' in src, py
        assert "_blk = (64, 1, 1) if _fast" in src and f"{unit} if" in src and gate in src, py
    assert '#include "phys_bmj_column_fm.cuh"' in (KDIR / "phys_bmj_bmjdrv_fm.cu").read_text()
    for name in ("phys_myj_myjpbl_fm.cu", "phys_bmj_column_fm.cuh", "phys_bmj_bmjdrv_fm.cu"):
        text = (KDIR / name).read_text()
        assert set(_COND.findall(text)) <= {"NAMGPU_FAST_MATH"}, name
        plain = kernels.default_text(text)                  # as compiled without NAMGPU_FAST_MATH
        for fast in ("__expf", "__log2f", "__fdividef", "exp2f", "__powf", "__logf"):
            assert fast not in plain, (name, fast)


def test_tqadjust_split_gates_fast_math_intrinsics():
    """drv_tqadjust carries a bit-exact early-exit fast path under NAMGPU_FAST_KERNELS (default on) and keeps its
    binary32 Exner power and streamed skip strictly under NAMGPU_FAST_MATH."""
    text = (KDIR / "drv_tqadjust.cu").read_text()
    assert set(_COND.findall(text)) == {"NAMGPU_FAST_MATH", "NAMGPU_FAST_KERNELS"}
    _, non_fm = text.split("#else  // NAMGPU_FAST_MATH\n", 1)
    fk_part, _ = non_fm.split("#else  // NAMGPU_FAST_KERNELS\n", 1)
    for fast in ("__expf", "__log2f", "__fdividef", "exp2f", "log2f", "__powf", "__logf"):
        assert fast not in fk_part, ("drv_tqadjust.cu NAMGPU_FAST_KERNELS", fast)
