# SPDX-License-Identifier: Apache-2.0
"""Which compiled kernels hold 64-bit floating-point instructions (no card needed: NVRTC writes the PTX on the CPU).

    python tools/f64_count.py [--arch 120] [--released] [UNIT ...]      # every kernel file by default

One line per kernel that has any: its arithmetic (add, mul, fma, div, sqrt, ...), its conversions to or from 64 bits and
its comparisons, counted in the optimised PTX with the functions the kernel calls. A constant folded by the compiler is
not counted: it costs nothing on the card. namgpu.kernels.F64_KEPT names what the forecast keeps, and why;
tests/test_forecast_is_32bit.py uses the functions below."""
from __future__ import annotations

import re
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_OP = r"^\s*(?:@!?%\w+\s+)?"
ARITH = re.compile(_OP + r"(?:add|sub|mul|mad|fma|div|rcp|sqrt|rsqrt|neg|abs|min|max|copysign|testp|trunc)(?:\.\w+)*\.f64\b", re.M)
CVT = re.compile(_OP + r"cvt(?:\.\w+)*\.f64\b", re.M)
CMP = re.compile(_OP + r"(?:setp|selp|slct|set)(?:\.\w+)*\.f64\b", re.M)


def bodies(ptx: str) -> dict:
    """name -> (entry or func, text) of every function with a body."""
    out = {}
    for m in re.finditer(r"^\s*(?:\.\w+(?:\s+\"[^\"]*\")?\s+)*?\.(entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)", ptx, re.M):
        i, semi = ptx.find("{", m.end()), ptx.find(";", m.end())
        if i < 0 or 0 <= semi < i:
            continue                                  # a prototype
        depth, j = 0, i
        while True:
            a, b = ptx.find("{", j), ptx.find("}", j)
            if 0 <= a < b:
                depth, j = depth + 1, a + 1
            else:
                depth, j = depth - 1, b + 1
                if depth == 0:
                    break
        out[m[2]] = (m[1], ptx[i:j])
    return out


def counts(ptx: str) -> dict:
    """kernel -> (arithmetic, conversions, comparisons) in 64 bits, the functions it calls included."""
    b = bodies(ptx)
    own = {n: (len(ARITH.findall(t)), len(CVT.findall(t)), len(CMP.findall(t))) for n, (_, t) in b.items()}
    calls = {n: {f for f in b if f != n and b[f][0] == "func" and re.search(r"\b" + re.escape(f) + r"\b", t)}
             for n, (_, t) in b.items()}
    out = {}
    for n, (kind, _) in b.items():
        if kind != "entry":
            continue
        seen, todo = {n}, [n]
        while todo:
            for f in calls[todo.pop()] - seen:
                seen.add(f)
                todo.append(f)
        out[n] = tuple(sum(own[f][q] for f in seen) for q in range(3))
    return out


def compile_ptx(source: str, options: tuple, arch: str) -> str:
    """The optimised PTX of a kernel source under these options. A forecast compiles straight to the card's machine
    code (CuPy asks NVRTC for a cubin), in which nothing can be counted without a disassembler; this is the same
    compiler's step before it."""
    from cupy.cuda import compiler
    opts = tuple(options) + (f"-arch=compute_{arch}", "--device-as-default-execution-space")
    ptx, _ = compiler._NVRTCProgram(source, "kern.cu", method="ptx").compile(opts, None)
    ptx = ptx if isinstance(ptx, str) else bytes(ptx).decode("latin1")
    if ".version" not in ptx[:4000]:
        raise RuntimeError("NVRTC did not return PTX")
    return ptx.rstrip("\0")


def unit_counts(unit: str, options: tuple | None = None, arch: str = "120") -> dict:
    from namgpu import kernels
    return counts(compile_ptx((kernels.HERE / f"{unit}.cu").read_text(), options or kernels.options(), arch))


def _one(job):
    try:
        return job[0], unit_counts(*job), ""
    except Exception as e:  # noqa: BLE001
        return job[0], {}, f"{type(e).__name__}: {str(e)[:300]}"


def all_counts(units=None, options=None, arch: str = "120", workers: int | None = None) -> tuple:
    """({unit: {kernel: counts}}, {unit: error}) over every kernel file, on the host's cores."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    from namgpu import cores, kernels
    units = sorted(units or [p.stem for p in kernels.HERE.glob("*.cu")])
    options = options or kernels.options()
    with ProcessPoolExecutor(workers or min(cores.usable(), 16), mp_context=mp.get_context("spawn")) as ex:
        rows = list(ex.map(_one, [(u, options, arch) for u in units]))
    return {u: c for u, c, e in rows if not e}, {u: e for u, c, e in rows if e}


def main(argv=None) -> int:
    import argparse

    from namgpu import kernels
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("units", nargs="*")
    ap.add_argument("--arch", default="120")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--json", help="write {file:kernel: [arithmetic, conversions, comparisons]} here")
    ap.add_argument("--released", action="store_true", help="the released kernels (no fast defines)")
    a = ap.parse_args(argv)
    got, bad = all_counts(a.units, kernels.OPTIONS if a.released else None, a.arch, a.workers)
    if a.json:
        import json
        Path(a.json).write_text(json.dumps({f"{u}:{k}": list(v) for u, c in got.items() for k, v in c.items()}))
    n = 0
    for u, c in got.items():
        for k, (x, y, z) in sorted(c.items(), key=lambda q: -q[1][0]):
            if x or y or z:
                n += 1
                print(f"{x:6d} arithmetic {y:5d} conversions {z:4d} comparisons  {u}: {k}")
    print(f"{n} kernels with 64-bit instructions of {sum(map(len, got.values()))} in {len(got)} files; {len(bad)} files not compiled")
    for u, e in bad.items():
        print("  not compiled:", u, e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
