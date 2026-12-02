"""The plain forecast of an adjoint-test window, for gate 1 in another process and another install.

Run by file path with another Python (``python -I .../namgpu/ad/reference.py --case synthetic ...``):
it imports only that install's ``namgpu`` (which may be a release without ``namgpu.ad``), builds the
same state with the case builder of *this* file's folder (``cases.py``, loaded by path), runs each
window's forecast, and prints one JSON line of sha256 hashes per output field.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

FIELDS = sorted({"T", "U", "V", "W", "PD", "Q", "CW", "F_ICE", "F_RAIN", "F_RIMEF", "STC", "SMC", "SH2O", "THS",
                 "TSKIN", "QC", "QR", "QS"})


def _cases():
    spec = importlib.util.spec_from_file_location("_woofnam_ad_cases", Path(__file__).with_name("cases.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="synthetic")
    ap.add_argument("--grid", default="32x32x60")
    ap.add_argument("--spinup", type=int, default=2)
    ap.add_argument("--run")
    ap.add_argument("--restart")
    ap.add_argument("--configfile")
    ap.add_argument("--windows", default="1,6")
    ap.add_argument("--suite", default="covered")
    a = ap.parse_args(argv)
    os.environ.setdefault("NAMGPU_MEMORY_PATH", "full")
    import cupy as cp
    import numpy as np
    from importlib import metadata
    cases = _cases()
    if a.case == "synthetic":
        im, jm, lm = (int(x) for x in a.grid.split("x"))
        ctx, drv = cases.synthetic(im, jm, lm, spinup_steps=a.spinup, suite=a.suite)
    else:
        ctx, drv = cases.from_restart(a.run, restart=a.restart, configfile=a.configfile)
    # the start state, kept once, put back before each window (the same save/load the adjoint test uses)
    start = {k: v.copy() for k, v in ctx.st.fields.items() if isinstance(v, cp.ndarray)}
    bc = {k: v.copy() for k, v in ctx.bc.items()} if isinstance(getattr(ctx, "bc", None), dict) else {}
    scalars = dict(ctx.st.scalars)
    attrs = {k: getattr(ctx, k) for k in ("ntimestep", "first_step", "ntimestep_rad", "cdwdt_skip") if hasattr(ctx, k)}
    keep = {int(a.data.mem.ptr) for a in ctx.st.fields.values() if isinstance(a, cp.ndarray)}
    keep |= {int(a.data.mem.ptr) for a in ctx.bc.values() if isinstance(a, cp.ndarray)} if bc else set()

    def copy_tables(v):            # the same copy namgpu.ad.session.copy_tables makes (this file runs without it)
        if isinstance(v, cp.ndarray):
            return v if int(v.data.mem.ptr) in keep else v.copy()
        if isinstance(v, np.ndarray):
            return v.copy()
        if type(v) is dict:
            return {k: copy_tables(x) for k, x in v.items()}
        if type(v) is list:
            return [copy_tables(x) for x in v]
        if type(v) is tuple:
            return tuple(copy_tables(x) for x in v)
        return v
    tables = copy_tables(dict(ctx.tables))
    out = {}
    for n in (int(x) for x in a.windows.split(",")):
        for k, v in start.items():
            if ctx.st.fields.get(k) is not None and ctx.st.fields[k].shape == v.shape:
                ctx.st.fields[k][...] = v
        for k, v in bc.items():
            ctx.bc[k][...] = v
        ctx.st.scalars.clear()
        ctx.st.scalars.update(scalars)
        for k, v in attrs.items():
            setattr(ctx, k, v)
        ctx.tables.clear()
        ctx.tables.update(copy_tables(tables))
        with ctx.stream:
            for _ in range(n):
                drv.step()
        ctx.stream.synchronize()
        out[str(n)] = {f: hashlib.sha256(np.ascontiguousarray(cp.asnumpy(ctx.st.fields[f])).view(np.uint8)).hexdigest()
                       for f in FIELDS}
    vers = {d: metadata.version(d) for d in ("recast-woof-nam", "gpuwm")}
    vers["namgpu_file"] = sys.modules["namgpu"].__file__
    print(json.dumps({"sha256": out, "versions": vers}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
