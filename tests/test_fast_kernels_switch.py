"""NAMGPU_FAST_KERNELS (experimental, off by default), CPU only: unset or anything but "1" is the default path.

What it prevents: the experimental kernels turning on by default, or for a value meant to turn them off."""
from __future__ import annotations

import pytest

from namgpu import kernels


@pytest.mark.parametrize("value, on", [(None, False), ("1", True), ("0", False), ("", False), ("true", False)])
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
