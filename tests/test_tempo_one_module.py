"""CPU check: the TEMPO driver writes its constants into the module gpuwm-hex then runs (no GPU).

THE BREAKAGE THIS PREVENTS. gpuwm-hex caches its TEMPO module by the call's arguments. 0.8.0 went from four to six; the
driver still gave four, so the constants went into a second module that never ran, and every NAMGPU_MP=tempo forecast
turned NaN within 191 steps."""
from __future__ import annotations

import importlib
import inspect
from functools import lru_cache
from types import SimpleNamespace

import pytest

from namgpu.physics.driver import phys_tempo_driver as tempo


def _phase(modules):
    return SimpleNamespace(_modules=lru_cache(maxsize=None)(modules), inline_mode=lambda: "TM")


def test_older_gpuwm_hex_keeps_its_four():
    ph = _phase(lambda device, device_math_source, max_levels, inline="": object())
    assert tempo._module_key(ph, 0, "maths", 60) == (0, "maths", 60, "TM")


def test_an_argument_this_driver_does_not_know_is_refused():
    ph = _phase(lambda device, device_math_source, max_levels, inline="", novel=0: object())
    with pytest.raises(RuntimeError, match="'novel'.*update recast-woof-nam"):
        tempo._module_key(ph, 0, "maths", 60)


def test_a_second_module_at_the_launch_is_refused():
    ph = _phase(lambda *key: object())
    ph._modules(0, "maths", 60, "TM")
    built = ph._modules.cache_info().misses
    tempo._one_module(ph, built)
    ph._modules(0, "maths", 60, "TM", (), False)              # what launch_steps asked for in 0.8.0
    with pytest.raises(RuntimeError, match="other than the one"):
        tempo._one_module(ph, built)


@pytest.mark.parametrize("version", sorted(tempo.VERSIONS))
def test_the_installed_gpuwm_hex_asks_for_the_same_module(version):
    pytest.importorskip("hexcore")
    _, ph, _, _ = tempo._hexcore(version)
    key = tempo._module_key(ph, 0, "maths", 60)
    assert len(key) == len(inspect.signature(ph._modules).parameters)
    launch = inspect.getsource(getattr(ph, "_launch_steps", ph.launch_steps))
    if len(key) == 6:
        assert "_modules(device, device_math_source, nz, inline_mode(), tuple(corrections), _tempo_math.mixed_selected())" in launch
        assert key[4:] == ((), importlib.import_module("hexcore.mpasphys.rrfs.tempo_math").mixed_selected())
