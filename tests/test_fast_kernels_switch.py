"""NAMGPU_FAST_KERNELS, CPU only: on by default from 0.3.2 (the paths that write the released words); exactly "0"
(surrounding spaces ignored) runs the released kernels, the proof mode.

What it prevents: the proof mode turning off for a value meant to select it, or the fast paths turning off for a value
that does not ask for the released kernels."""
from __future__ import annotations

import pytest

from namgpu import kernels


@pytest.mark.parametrize("value, on", [(None, True), ("1", True), ("0", False), (" 0 ", False), ("", True),
                                       ("true", True)])
def test_fast_kernels_switch(monkeypatch, value, on):
    if value is None:
        monkeypatch.delenv("NAMGPU_FAST_KERNELS", raising=False)
    else:
        monkeypatch.setenv("NAMGPU_FAST_KERNELS", value)
    assert kernels.fast_kernels() is on


def test_sw_transpose_kernel_ships():
    src = (kernels.HERE / "rrtm_sw_transpose.cu").read_text()
    assert "SPDX-License-Identifier: Apache-2.0" in src
    assert 'extern "C" __global__ void rrtm_sw_transpose(' in src
