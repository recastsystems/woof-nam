"""The forward kernels' parameters, read from the installed sources: which arguments each kernel writes, and
the pins that tie each hand-written adjoint to the forward kernel it was written for.

A recording copies, before each launch, every device array the launch is handed (not only the ones the
kernel writes: a write made from Python between two launches would otherwise reach an earlier kernel's
adjoint), so the written-argument table (:func:`table`, parsed from the kernels' own ``const``
qualifiers, never typed by hand) is not needed by the recorder; it is kept for tools and tests.
``signatures.json`` beside this file pins the parameter lists of every kernel the adjoint is written for;
``tests/test_ad_cpu.py`` fails when an installed kernel's parameters no longer match it, which means that
kernel's adjoint must be checked again.
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

SIGNATURES = Path(__file__).resolve().parent / "signatures.json"

#: kernels that write through a table of device pointers (the boundary strips): every boundary array is
#: copied before them, by the recorder, whatever their parameters say
POINTER_TABLE_KERNELS = frozenset({"bnd_read_bc_scatter", "bocoh_strip_2d", "bocoh_strip_3d", "bocov_sn_3d", "bocov_we_3d"})

#: the one elementwise kernel of the step (phys_fer_driver.py): ``acc += r * s`` writes argument 2
ELEMENTWISE = {"phys_fer_driver_snownc": (2,)}

_KERNEL_RE = re.compile(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)')


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def parse(text: str) -> dict[str, list[str]]:
    """``{kernel: [parameter, ...]}`` for every ``extern "C" __global__`` function in ``text``."""
    out = {}
    for m in _KERNEL_RE.finditer(_strip_comments(text)):
        params = [" ".join(p.split()) for p in m.group(2).split(",") if p.strip()]
        out[m.group(1)] = params
    return out


def written(params: list[str]) -> tuple[int, ...]:
    """Indices of the pointer parameters not declared ``const`` (what the kernel may write)."""
    idx = []
    for i, p in enumerate(params):
        if "*" in p and not re.search(r"\bconst\b", p.split("*")[0]):
            idx.append(i)
    return tuple(idx)


def kernel_dir() -> Path:
    import namgpu.kernels as nk  # noqa: PLC0415
    return Path(nk.__file__).resolve().parent


@lru_cache(maxsize=1)
def installed_signatures() -> dict[str, list[str]]:
    from namgpu.kernels import default_text  # noqa: PLC0415
    sigs: dict[str, list[str]] = {}
    texts = [cu.read_text() for cu in sorted(kernel_dir().glob("*.cu"))]
    for text in [default_text(t) for t in texts] + texts:       # a recorded step runs the text with the defines off
        for k, params in parse(text).items():
            sigs.setdefault(k, params)
    return sigs


@lru_cache(maxsize=1)
def table() -> dict[str, tuple[int, ...]]:
    """``{kernel: written argument indices}`` for every namgpu kernel, plus the elementwise one."""
    t = {k: written(p) for k, p in installed_signatures().items()}
    t.update(ELEMENTWISE)
    return t


def signature_digest(params: list[str]) -> str:
    return hashlib.sha256("\n".join(params).encode()).hexdigest()[:16]


def pinned() -> dict[str, str]:
    return json.loads(SIGNATURES.read_text())["kernels"]


def changed(names) -> dict[str, str]:
    """Kernels among ``names`` whose installed parameters differ from the pinned ones (name -> reason)."""
    pins = pinned()
    sigs = installed_signatures()
    out = {}
    for k in names:
        if k in ELEMENTWISE:
            continue
        if k not in sigs:
            if k in pins:
                out[k] = "no longer in namgpu/kernels"
            continue
        if k not in pins:
            out[k] = "not pinned"
        elif pins[k] != signature_digest(sigs[k]):
            out[k] = "parameters changed"
    return out
