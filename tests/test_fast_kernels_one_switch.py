"""NAMGPU_FAST_KERNELS (experimental, off by default) has one reader, namgpu.kernels.fast_kernels(). CPU only.

What it prevents: one of the five fast paths turning on or off by a rule of its own (a second variable, a reader
that skips the strip or takes "true"), so that the switch a user sets does not give the combination the identity
nests were run with."""
from __future__ import annotations

import pathlib
import re

from namgpu import kernels

PKG = pathlib.Path(kernels.__file__).resolve().parents[1]

#: Every module that takes a fast path; each must call fast_kernels() and none may read the variable itself.
USERS = (
    "dynamics/boundary_launch.py",
    "dynamics/dyn_vsound.py",
    "physics/rrtm/sw_seam.py",
    "physics/rrtm/phys_rrtm_sw_swrad.py",
    "physics/rrtm/lw_core.py",
    "boundary/bnd_bocoh_blend.py",
)


def test_only_the_kernels_module_reads_the_variable():
    readers = []
    for path in PKG.rglob("*.py"):
        text = path.read_text()
        if re.search(r"environ(\.get)?\s*[\(\[]\s*['\"]NAMGPU_FAST_KERNELS", text):
            readers.append(path.relative_to(PKG).as_posix())
        if "NAMGPU_LW_DIRECT_PLANES" in text:
            readers.append(path.relative_to(PKG).as_posix() + " (old long-wave switch)")
    assert readers == [], readers
    assert 'os.environ.get(FAST_KERNELS_ENV, "")' in (PKG / "kernels" / "__init__.py").read_text()


def test_every_fast_path_calls_the_one_reader():
    for rel in USERS:
        assert "fast_kernels()" in (PKG / rel).read_text(), rel


def test_boundary_launch_is_the_shared_reader():
    from namgpu.dynamics import boundary_launch
    assert boundary_launch.fast_kernels is kernels.fast_kernels
    assert boundary_launch.FAST_KERNELS_ENV == kernels.FAST_KERNELS_ENV == "NAMGPU_FAST_KERNELS"


def test_long_wave_direct_planes_stay_off_while_a_step_is_recorded():
    src = (PKG / "physics" / "rrtm" / "lw_core.py").read_text()
    assert "direct_planes = kernels.fast_kernels() and kernels.LAUNCH_HOOK is None" in src
