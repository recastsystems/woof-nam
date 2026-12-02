"""Compile the adjoint kernels: NVRTC through CuPy, the forward kernels' own options.

Each family of hand-written adjoint kernels lives in ``namgpu/ad/kernels/<family>/``. A module is compiled
with ``namgpu.kernels.OPTIONS`` (the options every forward kernel is compiled with) plus include paths for
the forward headers (namgpu's kernel folder, gpuwm's for the radiation family) and the adjoint headers.
No nvcc, no compiled library: CuPy's NVRTC, which the forward already needs, is all it takes.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUDA_DIR = HERE / "cuda"
KERNEL_DIR = HERE / "kernels"

def gpuwm_kernel_dir() -> Path:
    """gpuwm's forward kernel folder (the radiation adjoints include its RRTMGP headers)."""
    import gpuwm.core.kernels as gk  # noqa: PLC0415
    return Path(gk.__file__).resolve().parent


def options(family: str, extra: tuple = ()) -> tuple:
    """The NVRTC options of family ``family``: the forward options, then the include folders."""
    from namgpu import kernels  # noqa: PLC0415
    inc = [f"-I{KERNEL_DIR / family}", f"-I{CUDA_DIR}"]
    if family == "radiation":
        inc.append(f"-I{gpuwm_kernel_dir()}")
    return tuple(kernels.OPTIONS) + tuple(inc) + tuple(extra)


def source(family: str, filename: str) -> str:
    path = KERNEL_DIR / family / filename
    if not path.is_file():
        raise FileNotFoundError(f"namgpu.ad: no adjoint kernel file {family}/{filename} in this install")
    return path.read_text()


@lru_cache(maxsize=None)
def module(family: str, filename: str, extra: tuple = ()):
    """The ``cupy.RawModule`` of ``family/filename`` (compiled on first use, cached for the process)."""
    import cupy as cp  # noqa: PLC0415
    return cp.RawModule(code=source(family, filename), options=options(family, tuple(extra)))
