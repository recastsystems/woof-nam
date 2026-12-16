"""NAMGPU_FAST_MATH and its level 2 (the long-step profile of the 12 km parent). CPU only.

What it prevents: a member of the fast switch that the README does not name (or a README member the code does not
have); level 2 reached without being asked, or reaching a run it was not measured on (a nest, another domain, other
physics, several cards, the filter) without a refusal; level 2 setting other configfile values than its own; the
coarse radiation taken outside level 2 or while namgpu.ad records; an interpolation back to the full grid that does
not return the coarse values at the coarse points; the coarse context written into a restart set; a set resumed at
another step length."""
from __future__ import annotations

import pathlib
import re
from types import SimpleNamespace

import numpy as np
import pytest

from namgpu import config, fast_profile, kernels, restart
from namgpu.physics.rrtm import coarse_rad, rrtm_call

PKG = pathlib.Path(kernels.__file__).resolve().parents[1]
README = PKG.parent / "README.md"


@pytest.fixture
def env(monkeypatch):
    for k in ("NAMGPU_FAST_KERNELS", "NAMGPU_FAST_MATH", "NAMGPU_CONFIGFILE", "NAMGPU_CONFIG_SET",
              *fast_profile.PHYSICS_ENVS):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("NAMGPU_RANK", raising=False)
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", None)
    monkeypatch.setattr(kernels, "_RELEASED_PATH", False)
    return monkeypatch


# --------------------------------------------------------------------------------------------- the members list
def _readme_members():
    text = README.read_text(encoding="utf-8")
    block = text.split("<!-- fast-members -->", 1)[1].split("<!-- /fast-members -->", 1)[0]
    return {(m[1], int(m[2])) for m in re.finditer(r"^- `([a-z0-9-]+)` \(level (\d)\):", block, re.M)}


def test_members_in_code_and_readme_are_the_same_both_ways():
    code = set(kernels.FAST_MATH_MEMBERS)
    doc = _readme_members()
    assert code - doc == set(), f"members the README does not name: {sorted(code - doc)}"
    assert doc - code == set(), f"README members the code does not have: {sorted(doc - code)}"
    assert len(code) == len(kernels.FAST_MATH_MEMBERS)          # no name twice
    assert {lv for _, lv in code} == set(kernels.FAST_MATH_LEVELS.values())


def test_level2_members_are_the_profile():
    names = {n for n, lv in kernels.FAST_MATH_MEMBERS if lv == 2}
    assert names == {"long-step", "physics-every-6", "advection-every-4", "radiation-40min", "radiation-coarse-2x2"}
    p = fast_profile.PROFILE
    assert p["dt_int"] + p["dt_num"] / p["dt_den"] == pytest.approx(3600.0 / 132)          # long-step
    assert (p["nphs"], p["nprecip"]) == (6, 6)                                              # physics-every-6
    assert (p["idtad"], p["idtadt"]) == (4, 4)                                              # advection-every-4
    assert p["nrads"] == p["nradl"] == 88 and p["nrads"] * 3600.0 / 132 == 2400.0         # radiation-40min
    assert fast_profile.COARSE == 2                                                         # radiation-coarse-2x2


# --------------------------------------------------------------------------------------------- the switch's levels
@pytest.mark.parametrize("value,level", [("", 1), ("0", 0), ("1", 1), (" 2 ", 2), ("3", 0), ("true", 0), ("max", 0)])
def test_levels(env, value, level):
    env.setenv("NAMGPU_FAST_MATH", value)
    assert kernels.fast_math_level_set() == level
    assert fast_profile.level() == level
    assert kernels.fast_math() is (level > 0)
    assert fast_profile.on() is (level == 2)
    assert fast_profile.rad_coarse() == (2 if level == 2 else 1)


def test_proof_mode_refuses_level2_by_name(env):
    env.setenv("NAMGPU_FAST_MATH", "2")
    env.setenv("NAMGPU_FAST_KERNELS", "0")
    assert fast_profile.level() == 0 and fast_profile.rad_coarse() == 1
    with pytest.raises(SystemExit, match="woof-nam: refused: NAMGPU_FAST_MATH=2 with NAMGPU_FAST_KERNELS=0"):
        kernels.check_fast_switches()


def test_adjoint_recording_takes_no_coarse_radiation(env):
    env.setenv("NAMGPU_FAST_MATH", "2")
    env.setattr(kernels, "LAUNCH_HOOK", lambda *a: a[2])
    assert fast_profile.rad_coarse() == 1


# --------------------------------------------------------------------------------------------- the configfile values
def test_default_and_level1_keep_the_nam_values(env):
    for v in ("", "0", "1"):
        env.setenv("NAMGPU_FAST_MATH", v)
        c = config.load()
        assert (c.dt, c.nphs, c.nprecip, c.idtad, c.idtadt, c.nrads, c.nradl) == (25.0, 2, 2, 2, 2, 48, 48)


def test_level2_sets_the_profile_on_the_parent(env):
    env.setenv("NAMGPU_FAST_MATH", "2")
    c = config.load()
    assert c.dt == pytest.approx(27 + 3 / 11)
    assert (c.nphs, c.nprecip, c.idtad, c.idtadt, c.nrads, c.nradl) == (6, 6, 4, 4, 88, 88)
    assert (c.im, c.jm, c.lm) == (954, 835, 60)
    assert round(3600.0 / c.dt) * c.dt == pytest.approx(3600.0)       # whole steps an hour (history, buckets)


def test_level2_refused_on_another_domain(env):
    env.setenv("NAMGPU_FAST_MATH", "2")
    env.setenv("NAMGPU_CONFIGFILE", str(config.PARM / "nam_configfile_4km"))
    with pytest.raises(SystemExit, match="woof-nam: refused: NAMGPU_FAST_MATH=2 .* conus12 row only"):
        config.load()


def test_level2_refused_with_a_config_set_of_its_keys(env):
    env.setenv("NAMGPU_FAST_MATH", "2")
    env.setenv("NAMGPU_CONFIG_SET", "nphs=4")
    with pytest.raises(SystemExit, match="changes nphs"):
        config.load()


@pytest.mark.parametrize("name,value", [("NAMGPU_RADIATION", "rrtmgp"), ("NAMGPU_CONVECTION", "gf"),
                                        ("NAMGPU_PHYSICS_SUITE", "x")])
def test_level2_refused_with_other_physics(env, name, value):
    env.setenv("NAMGPU_FAST_MATH", "2")
    env.setenv(name, value)
    with pytest.raises(SystemExit, match=f"{name} changes it"):
        fast_profile.apply({**fast_profile.PARENT}, config.DEFAULT_CONFIGFILE)


def test_run_refusals(env):
    env.setenv("NAMGPU_FAST_MATH", "2")
    assert fast_profile.refusal() is None
    assert "--cards 2" in fast_profile.refusal(cards=2)
    assert "spin-up" in fast_profile.refusal(start="spinup")
    assert "moves" in fast_profile.refusal(moving=True)
    assert "--filter off" in fast_profile.refusal(filter_method=3)
    env.setenv("NAMGPU_FAST_MATH", "1")
    assert fast_profile.refusal(cards=2, start="spinup", filter_method=3, moving=True) is None


def test_run_door_reads_the_refusals_and_checks_the_step_of_a_set():
    src = (PKG / "run_forecast.py").read_text(encoding="utf-8")
    assert "fast_profile.refusal(cards=a.cards, start=a.start," in src
    assert "fast_profile.refusal(filter_method=int(cfg.filter_method))" in src
    assert 'abs(float(resume_meta["dt"]) - float(cfg.dt)) > 1e-9' in src


# --------------------------------------------------------------------------------------------- the coarse radiation
def test_radiation_call_takes_the_coarse_grid_only_at_level2(env):
    seen = []
    env.setattr(rrtm_call, "_run_grid", lambda ctx, args, **k: seen.append("grid"))
    env.setattr(coarse_rad, "run_coarse", lambda ctx, args, inner, stride, **k: seen.append(("coarse", stride)))
    ctx = SimpleNamespace(st=SimpleNamespace())
    rrtm_call.run(ctx, {})
    env.setenv("NAMGPU_FAST_MATH", "1")
    rrtm_call.run(ctx, {})
    env.setenv("NAMGPU_FAST_MATH", "2")
    rrtm_call.run(ctx, {})
    rrtm_call.run(SimpleNamespace(st=SimpleNamespace(_is_coarse_rad=True)), {})   # the inner call: the grid
    assert seen == ["grid", "grid", ("coarse", 2), "grid"]


@pytest.mark.parametrize("jm,im", [(835, 954), (6, 7), (7, 6), (5, 5), (8, 8)])
def test_linear_back_to_the_full_grid(jm, im):
    rng = np.random.default_rng(jm * 100 + im)
    src = rng.standard_normal((3, (jm + 1) // 2, (im + 1) // 2)).astype(np.float32)
    dst = np.full((3, jm, im), np.nan, dtype=np.float32)
    coarse_rad.upsample2_linear(src, dst)
    assert np.isfinite(dst).all()
    assert np.array_equal(dst[..., ::2, ::2], src)                          # the coarse points themselves
    for i in range(1, im - 1, 2):                                            # odd columns: mean of the two beside
        np.testing.assert_allclose(dst[..., 0::2, i], 0.5 * (src[..., :, i // 2] + src[..., :, i // 2 + 1]), rtol=1e-6)
    for j in range(1, jm - 1, 2):                                            # odd rows: mean of the two rows
        np.testing.assert_allclose(dst[..., j, :], 0.5 * (dst[..., j - 1, :] + dst[..., j + 1, :]), rtol=1e-6)
    if im % 2 == 0:
        assert np.array_equal(dst[..., :, im - 1], dst[..., :, im - 2])
    if jm % 2 == 0:
        assert np.array_equal(dst[..., jm - 1, :], dst[..., jm - 2, :])


@pytest.mark.parametrize("jm,im", [(835, 954), (6, 7), (5, 5)])
def test_nearest_back_to_the_full_grid(jm, im):
    src = np.arange(((jm + 1) // 2) * ((im + 1) // 2), dtype=np.int32).reshape((jm + 1) // 2, (im + 1) // 2)
    dst = np.full((jm, im), -1, dtype=np.int32)
    coarse_rad.upsample2_nearest(src, dst)
    jj, ii = np.meshgrid(np.arange(jm) // 2, np.arange(im) // 2, indexing="ij")
    assert np.array_equal(dst, src[jj, ii])


def test_coarse_context_stays_out_of_a_restart_set():
    ctx = SimpleNamespace(tables={f"{coarse_rad.KEY}:2": object(), "rrtm_call:plan": {}}, driver=None)
    t = restart.transient(ctx)["tables"]
    assert f"{coarse_rad.KEY}:2" in t and "rrtm_call:plan" not in t


def test_outputs_written_back_are_what_the_radiation_post_step_writes():
    """Every state field phys-rrtm-driver-post writes goes back to the full grid (a field left out would keep the
    full grid's old value)."""
    src = (PKG / "physics" / "rrtm" / "phys_rrtm_driver_post.py").read_text(encoding="utf-8")
    block = src.split("cw, t, pd = f[", 1)[1].split("cosz_dg", 1)[0]
    written = set(re.findall(r'f\["([A-Z0-9]+)"\]', block)) - {"CW", "T", "PD", "DSG2", "SGML2"}
    back = set(coarse_rad.CONTINUOUS_OUTS) | set(coarse_rad.ACCUM_FLOAT_OUTS) | set(coarse_rad.ACCUM_INT_OUTS)
    assert written and written <= back, sorted(written - back)
    assert {"CSMID", "CCMID", "COSZDG"} <= back
