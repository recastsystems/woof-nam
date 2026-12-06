"""NAMGPU_FAST_KERNELS gates the per-band short-wave spcvrtc launch (on by default from 0.3.2; NAMGPU_FAST_KERNELS=0
runs the 112 one-g-point launches). No card needed."""
from __future__ import annotations

from namgpu import kernels
from namgpu.physics.rrtm import sw_seam


def test_on_by_default(monkeypatch):
    monkeypatch.delenv("NAMGPU_FAST_KERNELS", raising=False)
    assert sw_seam._packed_depths("tg", "tr") == ("tg", "tr")


def test_only_the_value_0_turns_it_off(monkeypatch):
    for v in ("1", "", "true", "yes"):
        monkeypatch.setenv("NAMGPU_FAST_KERNELS", v)
        assert sw_seam._packed_depths("tg", "tr") == ("tg", "tr"), v
    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "0")
    assert sw_seam._packed_depths("tg", "tr") is None


def test_never_while_a_launch_hook_records(monkeypatch):
    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "1")
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", lambda unit, kernel, fn, kind: fn)
    assert sw_seam._packed_depths("tg", "tr") is None


def test_band_kernel_file_ships():
    assert (kernels.HERE / "rrtm_sw_spcvrtc_band.cuh").is_file()
    src = (kernels.HERE / "phys_rrtm_sw_spcvrtc.cu").read_text()
    assert src.count('extern "C" __global__ void phys_rrtm_sw_spcvrtc(') == 1


def test_plane_order_path_only_on_the_full_memory_path(monkeypatch):
    """The plane-order short-wave path (swrad_prep_pm and its kept buffers) runs on the full memory path only: the fit
    path drops the chunk context between radiation calls and was measured with the released layout."""
    from namgpu import state
    monkeypatch.delenv("NAMGPU_FAST_KERNELS", raising=False)
    monkeypatch.setattr(kernels, "LAUNCH_HOOK", None)
    for path, want in (("full", True), ("fit", False)):
        monkeypatch.setattr(state, "_MEMORY_PATH", {"path": path})
        assert sw_seam._use_pm_fast() is want, path
    monkeypatch.setattr(state, "_MEMORY_PATH", {"path": "full"})
    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "0")
    assert sw_seam._use_pm_fast() is False
