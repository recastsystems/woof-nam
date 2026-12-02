"""NAMGPU_FAST_KERNELS gates the per-band short-wave spcvrtc launch (experimental, off by default). No card needed."""
from __future__ import annotations

from namgpu import kernels
from namgpu.physics.rrtm import sw_seam


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("NAMGPU_FAST_KERNELS", raising=False)
    assert sw_seam._packed_depths("tg", "tr") is None


def test_only_the_value_1_turns_it_on(monkeypatch):
    for v in ("0", "", "true", "yes"):
        monkeypatch.setenv("NAMGPU_FAST_KERNELS", v)
        assert sw_seam._packed_depths("tg", "tr") is None, v
    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "1")
    assert sw_seam._packed_depths("tg", "tr") == ("tg", "tr")


def test_never_while_a_launch_hook_records(monkeypatch):
    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "1")
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", lambda unit, kernel, fn, kind: fn)
    assert sw_seam._packed_depths("tg", "tr") is None


def test_band_kernel_file_ships():
    assert (kernels.HERE / "rrtm_sw_spcvrtc_band.cuh").is_file()
    src = (kernels.HERE / "phys_rrtm_sw_spcvrtc.cu").read_text()
    assert src.count('extern "C" __global__ void phys_rrtm_sw_spcvrtc(') == 1
