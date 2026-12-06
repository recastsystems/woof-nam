"""tools/card_tests.txt names every test file with a part that runs only on a card (CPU, no card).

Breakage it prevents: a card test that no gate runs. The 954 x 835 boundary-blend test
(tests/test_bnd_bocoh_blend_bitexact_gpu.py) came in with 0.3.2 in no list a release gate ran, while the CPU CI cannot
run it. Now a file that asks for WOOF_NAM_GPU_TESTS, a CUDA device or CuPy, and is in no group, fails here.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "tools" / "card_tests.txt"
GROUPS = {"kernels", "adjoint", "adjoint32", "realstate"}
CARD = re.compile(r'WOOF_NAM_GPU_TESTS|_has_cuda\(|importorskip\(\s*["\']cupy["\']')


def _listed():
    rows = [ln.split() for ln in LIST.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    return {r[1]: r[0] for r in rows}


def test_every_card_test_file_is_in_a_group():
    listed = _listed()
    mine = Path(__file__).name
    card = sorted(p.name for p in (ROOT / "tests").glob("test_*.py")
                  if p.name != mine and (p.name.endswith("_gpu.py") or CARD.search(p.read_text())))
    missing = [n for n in card if n not in listed]
    assert not missing, f"card tests in no group of tools/card_tests.txt: {missing}"


def test_every_listed_file_exists_in_a_known_group():
    for name, group in _listed().items():
        assert group in GROUPS, (name, group)
        assert (ROOT / "tests" / name).is_file(), name


def test_the_boundary_blend_test_is_a_kernel_card_test():
    assert _listed().get("test_bnd_bocoh_blend_bitexact_gpu.py") == "kernels"
