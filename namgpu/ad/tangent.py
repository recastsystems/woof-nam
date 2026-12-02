"""Gate 2: the generated tangent-linear of a forward kernel against its hand-written adjoint.

For each kernel in ``tangent/MANIFEST.json`` (generated from the forward kernel file by gpuwm's cuda-ad-gen,
``tools/ad_regen.py``), one launch is captured from a real step of the state handed in (its arguments as
the step launched them), then with random directions ``dx`` on its floating-point inputs and random
weights ``w`` on its outputs:

    <TL(dx), w>   from the generated tangent-linear, run in float64 on the captured inputs
    <dx, AD(w)>   from the hand-written adjoint the session uses

must agree to 1e-12 relative (gpuwm.ad.gates.G2_TOLERANCE["float64"]), both sides non-zero. The two sides
come from different code (one generated from the forward source, one written by hand), so agreement checks
that the hand-written adjoint is the transpose of the forward kernel's derivative at that point.
There is no tangent-linear of the whole step.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TANGENT_DIR = Path(__file__).resolve().parent / "tangent"


def manifest() -> list[dict]:
    return json.loads((TANGENT_DIR / "MANIFEST.json").read_text())["entries"]


def capture(ctx, drv, kernels_wanted) -> dict:
    """The first launch of each wanted kernel in one step from the current state: ``{kernel: (grid, block, args)}``
    with device arrays copied before the launch. The state is put back afterwards."""
    import cupy as cp  # noqa: PLC0415
    from namgpu import kernels  # noqa: PLC0415
    from namgpu.ad.session import Adjoint  # noqa: PLC0415
    from namgpu.ad import suite as suite_mod  # noqa: PLC0415
    keep = Adjoint(ctx, drv, suite=suite_mod.detect(ctx.cfg) or "covered")   # only its state save and load
    start = keep.save_state()
    got: dict = {}

    def hook(unit, kernel, fn, kind="raw"):
        if kind != "raw" or kernel not in kernels_wanted or kernel in got:
            return fn

        def launch(grid, block, args, **kw):
            got[kernel] = (tuple(grid) if isinstance(grid, (tuple, list)) else (grid,),
                           tuple(block) if isinstance(block, (tuple, list)) else (block,),
                           [a.copy() if isinstance(a, cp.ndarray) else a for a in args])
            return fn(grid, block, args, **kw)
        return launch

    if kernels.LAUNCH_HOOK is not None:
        raise RuntimeError("namgpu.ad: a launch hook is already attached")
    kernels.LAUNCH_HOOK = hook
    try:
        with ctx.stream:
            drv.step()
        ctx.stream.synchronize()
    finally:
        kernels.LAUNCH_HOOK = None
        keep.load_state(start)
    return got


def dot_test(kernel: str, stem: str, launch, seed: int = 11) -> dict:
    """One kernel's G2 on one captured launch."""
    import cupy as cp  # noqa: PLC0415
    from gpuwm.ad import gates  # noqa: PLC0415
    from gpuwm.ad.kernels import DerivativeKernels  # noqa: PLC0415
    from namgpu import kernels as nk  # noqa: PLC0415
    from namgpu.ad.kernels import load  # noqa: PLC0415
    grid, block, args = launch
    dk = DerivativeKernels(stem, options=tuple(nk.OPTIONS), precision="float64", generated_dir=TANGENT_DIR,
                           route="rawmodule")
    spec = dk.args(kernel)
    if len(spec) != len(args):
        return {"holds": False, "reason": f"generated signature has {len(spec)} arguments, the launch {len(args)}"}
    rng = np.random.default_rng(seed)
    values, scalars, tangents = {}, {}, {}
    for a, v in zip(spec, args):
        if isinstance(v, cp.ndarray):
            values[a["name"]] = v
        else:
            scalars[a["name"]] = v.item() if hasattr(v, "item") else v
    for name in dk.active_inputs(kernel):
        x = values[name].astype(cp.float64)
        finite = cp.isfinite(x)
        if not bool(cp.all(finite)):
            # an input the step left unset (pool memory): no direction there, so it cannot blow up the test
            x = cp.where(finite, x, 0.0)
        scale = float(cp.sqrt(cp.mean(x * x))) or 1.0
        tangents[name] = cp.asarray(rng.standard_normal(x.shape)) * scale * 1e-3 * finite
    _, douts = dk.tangent(kernel, grid, block, values, tangents, scalars)
    w = {name: cp.asarray(rng.standard_normal(values[name].shape)) for name in dk.active_outputs(kernel)}
    lhs = float(sum(float(cp.sum(douts[n] * w[n])) for n in w))
    # the hand-written adjoint, as the session calls it: forward arguments, float64 adjoints per float argument
    reg, _ = load()
    adj = [cp.zeros(v.shape, cp.float64) if isinstance(v, cp.ndarray) and v.dtype.kind == "f" else None for v in args]
    by_name = {a["name"]: i for i, a in enumerate(spec)}
    for n, wn in w.items():
        adj[by_name[n]][...] = wn
    reg[kernel](grid, block, list(args), adj)
    cp.cuda.Stream.null.synchronize()
    rhs = 0.0
    for name in dk.active_inputs(kernel):
        g = adj[by_name[name]]
        if name in dk.active_outputs(kernel):
            # an in-out array: its adjoint now holds d(response)/d(input value)
            pass
        rhs += float(cp.sum(tangents[name] * g))
    r = gates.dot_test(lhs, rhs, "float64")
    r.update({"kernel": kernel, "inputs": dk.active_inputs(kernel), "outputs": dk.active_outputs(kernel),
              "grid": list(grid), "block": list(block)})
    return r


def run(ctx, drv) -> dict:
    entries = manifest()
    wanted = {k: e["stem"] for e in entries for k in e["kernels"]}
    got = capture(ctx, drv, set(wanted))
    out = {}
    for k, stem in wanted.items():
        if k not in got:
            out[k] = {"holds": False, "reason": "not launched in the captured step"}
            continue
        out[k] = dot_test(k, stem, got[k])
    return out
