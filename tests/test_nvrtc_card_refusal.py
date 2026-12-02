"""The card and NVRTC pair WOOF-NAM refuses (on by default), CPU only, no card needed.

What it prevents: a forecast on a compute capability 10.0 card (sm_100) compiled by NVRTC 13.0, where the kernels
are built wrong: the 12 km parent (North America) case left temperatures of -18,951 K in the turbulence stage at its first filter
step (namgpu.kernels.REFUSED_NVRTC_BELOW). Every other pair the forecast runs on must still run."""
from __future__ import annotations

import pytest

from namgpu import kernels


@pytest.mark.parametrize("cc, nv", [("100", (13, 0)), ("10.0", (13, 0)), (100, (13, 4)), ("103", (12, 9))])
def test_old_nvrtc_on_compute_capability_10_is_refused(cc, nv):
    why = kernels.compiler_refusal(cc, nv)
    assert why is not None
    assert f"NVRTC {nv[0]}.{nv[1]}" in why and "13.5" in why and "sm_10" in why
    assert "-18,951 K" in why and "nvidia-cuda-nvrtc>=13.5" in why


@pytest.mark.parametrize("cc, nv", [("100", (13, 5)), ("100", (14, 0)), ("120", (13, 0)), ("120", (13, 5)),
                                    ("89", (13, 0)), ("89", (12, 8)), ("90", (13, 0)), ("80", (12, 4))])
def test_every_other_pair_runs(cc, nv):
    assert kernels.compiler_refusal(cc, nv) is None


def test_the_first_compile_refuses_before_anything_is_built(monkeypatch):
    monkeypatch.setattr(kernels, "_COMPILER_CHECKED", False)
    monkeypatch.setattr(kernels, "card_pair", lambda index=None: ("100", (13, 0)))
    kernels.module.cache_clear()
    with pytest.raises(SystemExit) as e:
        kernels.module("no_such_unit_is_read")     # the refusal comes before the source is opened
    assert str(e.value).startswith("woof-nam: refused: NVRTC 13.0 on a compute capability 10.0 card (sm_100)")
    kernels.module.cache_clear()


def test_a_running_pair_is_checked_once(monkeypatch):
    calls = []
    monkeypatch.setattr(kernels, "_COMPILER_CHECKED", False)
    monkeypatch.setattr(kernels, "card_pair", lambda index=None: calls.append(1) or ("120", (13, 5)))
    kernels.check_compiler()
    kernels.check_compiler()
    assert calls == [1]


def test_no_card_reading_is_not_a_refusal(monkeypatch):
    monkeypatch.setattr(kernels, "_COMPILER_CHECKED", False)
    monkeypatch.setattr(kernels, "card_pair", lambda index=None: ("", (13, 0)))
    kernels.check_compiler()       # nvidia-smi gave nothing: the card check of the door says so, not this one
