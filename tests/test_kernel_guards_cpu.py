# SPDX-License-Identifier: Apache-2.0
"""CPU tests of NAMGPU_KERNEL_GUARDS (the guarded BMJ and short-wave kernels; experimental, off by default).

What they prevent: a guard that leaks into the default forecast (the released text must be what the compiler reads
with the switch off), a switch that turns on for any value but "1", and an adjoint recording made with kernels its
generated derivative does not follow."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(ROOT))

import namgpu  # noqa: E402
from namgpu import kernels  # noqa: E402

KDIR = Path(namgpu.__file__).resolve().parent / "kernels"

#: sha256 of each guarded file as released in recast-woof-nam 0.3.0 (tag v0.3.0)
RELEASED = {
    "phys_bmj_ttblex.cu": "01dc6d7aa090c01e2dc78f4c9e989b46c3c7ccf5010507cf409f3101e30fb0e2",
    "phys_bmj_col_cloudtop.cu": "fc777ed5fe842ce05b539db0b350d6fdb0bd5d0354221ea40118751eebb4cfc5",
    "phys_bmj_col_deep_ref.cu": "ad84395cbfa625c37649604ca44af41114630fa315d517bd76ae587c39d03b87",
    "phys_rrtm_sw_spcvrtc.cu": "eadd8b60ca68a39b4613ac65e0bd6834c52ce1dbdda009cd83e1cdd645f52773",
}


def test_switch_off_reads_the_released_text():
    for name, want in RELEASED.items():
        text = (KDIR / name).read_bytes().decode("utf-8")
        assert kernels.KERNEL_GUARDS_DEFINE in text, f"{name}: no guarded block"
        got = hashlib.sha256(kernels.default_text(text).encode("utf-8")).hexdigest()
        assert got == want, f"{name}: with the switch off the compiler would read other text than 0.3.0's"


def test_only_these_files_carry_guards():
    marked = sorted(p.name for p in KDIR.glob("*.cu*")
                    if f"#ifdef {kernels.KERNEL_GUARDS_DEFINE}" in p.read_bytes().decode("utf-8"))
    # the binary32 per-band short-wave (NAMGPU_FAST_MATH=1) carries the guards of the spcvrtc routine it holds; its
    # released text (default_text) does not
    assert marked == sorted(set(RELEASED) | {"rrtm_sw_spcvrtc_bands.cuh"}), marked
    bands = (KDIR / "rrtm_sw_spcvrtc_bands.cuh").read_bytes().decode("utf-8")
    assert f"#ifdef {kernels.KERNEL_GUARDS_DEFINE}" not in kernels.default_text(bands)


def test_switch_is_exactly_one(monkeypatch):
    define = f"-D{kernels.KERNEL_GUARDS_DEFINE}"
    monkeypatch.delenv(kernels.KERNEL_GUARDS_ENV, raising=False)
    monkeypatch.setenv(kernels.FAST_KERNELS_ENV, "0")             # the released kernels: no fast define either
    assert not kernels.kernel_guards() and define not in kernels.options()
    # the released kernels with the always-on pins (NAMGPU_PINNED_FMA: the contractions NVRTC versions choose otherwise)
    assert kernels.options() == kernels.OPTIONS + (f"-D{kernels.PINNED_FMA_DEFINE}",)
    for val, on in (("1", True), (" 1 ", True), ("0", False), ("true", False), ("", False), ("yes", False)):
        monkeypatch.setenv(kernels.KERNEL_GUARDS_ENV, val)
        assert kernels.kernel_guards() is on, val
        assert (define in kernels.options()) is on, val


def test_unclosed_block_is_refused():
    import pytest
    with pytest.raises(ValueError):
        kernels.default_text(f"#ifdef {kernels.KERNEL_GUARDS_DEFINE}\nint a;\n")


def test_adjoint_refuses_to_record_with_the_guards_on(monkeypatch):
    from namgpu.ad import suite
    cfg = SimpleNamespace(shortwave="rrtmgp", longwave="rrtmgp", turbulence="ysu", sfc_layer="sfclayrev",
                          land_surface="noah", microphysics="fer_hires", convection="none", filter_method=0,
                          nphs=1, nprecip=1, nrads=1, nradl=1, idtad=1, idtadt=1, gwdflg=False)
    ctx = SimpleNamespace(cfg=cfg, st=None, parent_run=None, filter_active=False)
    monkeypatch.setenv("NAMGPU_MEMORY_PATH", "full")
    monkeypatch.setenv(kernels.KERNEL_GUARDS_ENV, "1")
    try:
        suite.check(ctx)
    except suite.UnsupportedSuite as e:
        assert kernels.KERNEL_GUARDS_ENV in str(e), str(e)
    else:
        raise AssertionError("suite.check accepted a run with NAMGPU_KERNEL_GUARDS=1")
    monkeypatch.delenv(kernels.KERNEL_GUARDS_ENV)
    try:
        suite.check(ctx)
    except suite.UnsupportedSuite as e:
        assert kernels.KERNEL_GUARDS_ENV not in str(e), str(e)


def test_every_shortwave_module_follows_the_switch(monkeypatch):
    """The one-launch short-wave (NAMGPU_FAST_KERNELS=1) compiles the guarded spcvrtc routine too: with the guards
    on it must get their define, as the default and per-band launches do, or the two switches together would run
    the unguarded routine in the fast path."""
    from namgpu.physics.rrtm import phys_rrtm_sw_spcvrtc as one, sw_spcvrtc_bands as many

    seen = []

    class RawModule:
        def __init__(self, code, options=(), **kw):
            seen.append(tuple(options))

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(RawModule=RawModule))
    define = f"-D{kernels.KERNEL_GUARDS_DEFINE}"
    for val, on in (("1", True), ("0", False)):
        monkeypatch.setenv(kernels.KERNEL_GUARDS_ENV, val)
        for build, clear in ((one._band_module, one._band_module.cache_clear), (many._module, many._module_opts.cache_clear)):
            clear()
            seen.clear()
            build()
            assert seen and (define in seen[-1]) is on, (build.__module__, val, seen)
            clear()
