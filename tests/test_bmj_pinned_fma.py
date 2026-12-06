# SPDX-License-Identifier: Apache-2.0
"""The proof mode's BMJ column leaves ptxas no contraction to choose in its efficiency slopes. NVRTC only, no card.

Under NVRTC 13.5.37, NAMGPU_FAST_KERNELS=0 no longer wrote the default's words on the 12 km parent (0.3.2 walk:
374,808,314 of 900,146,720 words at the first hour). Replaying NVRTC 13.4.92's compiled units into a 13.5 run one by
one put it on the released BMJ column (phys_bmj_bmjdrv) alone; its PTX was the same under both, and with ptxas's
contraction off the two builds agreed, so ptxas's choice of which product to fuse was the cause. In the six slope
lines `(x - x*f) / (1 - EFIMN)` both x and x*f are plain multiplies in the PTX; written out as fma(-x, f, x) (the
choice 13.4.92 made, NAMGPU_PINNED_FMA) the column wrote the published words under 13.4.92 and 13.5.37 on four real
BMJ calls of the 12 km parent and over the README's 12 km run.

This test reads the text the proof mode compiles: the six slopes as one fused multiply-add each. It fails on the 0.3.2
cut before the fix and passes with the pins; default_text() still reads the 0.3.1 file (test_fast_kernels_released_text),
which the adjoint's generated kernels pin. The words themselves: the card test test_fast_paths_real_state_gpu.py
(default against the proof mode from a 12 km BMJ restart set) under NVRTC 13.5.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(ROOT))

from namgpu import kernels  # noqa: E402

def test_the_proof_mode_compiles_the_pins():
    assert f"-D{kernels.PINNED_FMA_DEFINE}" in kernels.options()
    assert kernels.PINNED_FMA_DEFINE in kernels.MARKED_DEFINES


def _proof_text(text: str) -> str:
    """The file as the proof mode's compiler reads it: every marked block's first part when its define is in
    options() (NAMGPU_FAST_KERNELS=0: the pins and, with them, nothing fast), else its #else part."""
    on = {o[2:] for o in kernels.options() if o.startswith("-D")} - {kernels.FAST_KERNELS_DEFINE, kernels.FAST_MATH_DEFINE}
    out, stack = [], []
    for ln in text.splitlines(keepends=True):
        s = ln.strip()
        hit = False
        for d in kernels.MARKED_DEFINES:
            if s == f"#ifdef {d}":
                stack.append([d, "new"]); hit = True
            elif s == f"#else  // {d}" and stack and stack[-1][0] == d:
                stack[-1][1] = "old"; hit = True
            elif s == f"#endif  // {d}" and stack and stack[-1][0] == d:
                stack.pop(); hit = True
            if hit:
                break
        if not hit and all((m == "new") == (d in on) for d, m in stack):
            out.append(ln)
    return "".join(out)


def test_the_proof_mode_reads_the_slopes_as_one_fused_multiply_add(monkeypatch):
    """The six slopes as the proof mode compiles them for compute capability 12.x: x - x*f as __fmaf_rn(-x, f, x), the
    subtrahend's product fused (NVRTC 13.4.92's choice there, the published words), not a plain difference of two
    products for ptxas to fuse its way. Other compute capabilities read the released text (on 8.9 NVRTC 13.4.92 and
    13.5.37 write the same words with it, and fuse otherwise than this). default_text() reads the 0.3.1 text."""
    monkeypatch.setenv("NAMGPU_FAST_KERNELS", "0")
    text = (kernels.HERE / "phys_bmj_bmjdrv.cu").read_text()
    proof = _proof_text(text)
    assert "#if __CUDA_ARCH__ >= 1200" in proof
    pinned, other = proof.split("#if __CUDA_ARCH__ >= 1200", 1)[1].split("\n#else\n", 1)
    other = other.split("\n#endif\n", 1)[0]
    for n, (x, f) in {"slopbl": ("dspbfl", "fsl"), "slop0l": ("dsp0fl", "fsl"), "sloptl": ("dsptfl", "fsl"),
                      "slopbs": ("dspbfs", "fss"), "slop0s": ("dsp0fs", "fss"), "slopts": ("dsptfs", "fss")}.items():
        assert f"const float {n} = __fmaf_rn(-{x}, {f}, {x}) / (1.0f - BMJ_EFIMN);" in pinned, n
        assert f"const float {n} = ({x} - " not in pinned, n
        assert f"const float {n} = ({x} - " in other, n       # 8.9 and the rest: the released text, measured stable
        assert f"const float {n} = ({x} - " in kernels.default_text(text), n
