"""The hand-written adjoint of every kernel the covered suite's step launches.

Six families, one module each, each with an ``ADJOINT_REGISTRY`` mapping a forward kernel's name to
``adjoint(grid, block, forward_args, adjoint_args)``: the forward arguments as launched (restored to
their values before the launch), and a float64 adjoint array for each floating-point argument. The
radiation family also gives ``phys_rad_driver_vjp``, the adjoint of the whole radiation unit.
"""
from __future__ import annotations

import importlib

FAMILIES = ("dynamics", "advection", "microphysics", "boundary_layer", "land_drag", "radiation", "nam_default")


def _no_effect(grid, block, forward_args, adjoint_args):
    return None


def load():
    """``(registry, radiation_vjp)``: every family's adjoints in one table, and the radiation unit's."""
    from namgpu.ad.session import NO_EFFECT  # noqa: PLC0415
    reg = {}
    for fam in FAMILIES:
        m = importlib.import_module(f"namgpu.ad.kernels.{fam}")
        for k, fn in m.ADJOINT_REGISTRY.items():
            if k in reg:
                raise RuntimeError(f"namgpu.ad: kernel {k!r} has two adjoints ({fam} and another family)")
            reg[k] = fn
    for k in NO_EFFECT:
        reg.setdefault(k, _no_effect)
    rad = importlib.import_module("namgpu.ad.kernels.radiation")
    return reg, rad.phys_rad_driver_vjp


def kernel_names() -> list[str]:
    """Names of the forward kernels with an adjoint (no GPU needed: reads the registries' source text)."""
    import re
    from pathlib import Path
    here = Path(__file__).resolve().parent
    names = set()
    for fam in FAMILIES:
        if fam == "nam_default":       # its registry is built from the kernels' meta files
            import json
            for mp in (here / fam).glob("*_ad_meta.json"):
                names.update(k["name"] for k in json.loads(mp.read_text()).get("kernels", []))
            continue
        text = (here / f"{fam}.py").read_text()
        start = text.find("ADJOINT_REGISTRY")
        block = text[start:text.find("\n}", start)]
        names.update(re.findall(r'^\s*"(\w+)"\s*:', block, flags=re.M))
    return sorted(names)
