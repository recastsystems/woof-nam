# SPDX-License-Identifier: Apache-2.0
"""Worked example: a parameter learned through WOOF-NAM with PyTorch (gpuwm's front, experimental, opt-in).

    python -m namgpu.ad.torch_example                       # the 48 x 48 x 60 analytic state
    python -m namgpu.ad.torch_example RUN_DIR --json out.json   # a covered nest's restart set (nprecip 1)

A planted warm offset (a profile over the lowest 20 levels, peak 0.5 K) is added to T at the start, and the target
is the engine's state one step later. One number per level is learned from zero with L-BFGS by back-propagating
the mean square difference of the end temperature through the engine: the forward is the engine's own step, the
backward ``namgpu.ad.Adjoint``. Held out: the same planted offset on the start three engine steps later, which the
training never saw; its loss is reported before (offset zero) and after training. The target is the engine's own,
so this tests the mechanics and how a learned term carries to another start, not forecast skill.
"""
from __future__ import annotations

import argparse
import json
import os
import time


def run(case: str = "synthetic-48", evaluations: int = 12, log=print) -> dict:
    os.environ.setdefault("NAMGPU_MEMORY_PATH", "full")
    import torch
    from gpuwm.ad.torch import EngineModel, get_engine
    from namgpu.ad import torch_adapter as TA

    ad = get_engine("woof-nam")
    if case in TA.CASES:
        s0, cfg = ad.build_case(case)
    else:
        ad.prepare()
        s0, cfg = TA.from_restart(case)
    model = EngineModel(ad, s0, cfg, inputs=("T",), outputs=("T",), steps=1)
    held = EngineModel(ad, ad.advance(ad.copy_state(s0), cfg, 3), cfg, inputs=("T",), outputs=("T",), steps=1)
    x0, h0 = model.initial()["T"], held.initial()["T"]
    nz = x0.shape[0]
    k = torch.arange(nz, dtype=torch.float64, device=x0.device)
    hidden = torch.where(k < 20, 0.5 * torch.sin(torch.pi * (k + 0.5) / 20), torch.zeros_like(k))

    def fc(m, base, prof):
        return m({"T": base + prof.view(-1, 1, 1)})["T"]

    with torch.no_grad():
        target, htarget = fc(model, x0, hidden), fc(held, h0, hidden)

    def held_loss(prof):
        with torch.no_grad():
            return float(((fc(held, h0, prof.detach()) - htarget) ** 2).mean())

    prof = torch.zeros(nz, dtype=torch.float64, device=x0.device, requires_grad=True)
    hist = []
    opt = torch.optim.LBFGS([prof], lr=1.0, max_iter=evaluations, max_eval=evaluations, history_size=10,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        loss = ((fc(model, x0, prof) - target) ** 2).mean()
        loss.backward()
        hist.append(loss.item())
        log(f"evaluation {len(hist) - 1}: loss {hist[-1]:.4e} K^2")
        return loss

    t0 = time.time()
    before = held_loss(torch.zeros_like(hidden))
    opt.step(closure)
    with torch.no_grad():
        final = float(((fc(model, x0, prof) - target) ** 2).mean())
    after = held_loss(prof)
    err = float(torch.linalg.norm(prof.detach() - hidden) / torch.linalg.norm(hidden))
    log(f"after {len(hist)} evaluations: loss {hist[0]:.4e} -> {final:.4e} K^2, profile error {err:.2e}; "
        f"held out (the start 3 steps later): {before:.4e} -> {after:.4e} K^2 ({time.time() - t0:.0f} s)")
    return {"case": case, "evaluations": len(hist), "history": hist, "loss_after": final, "heldout_loss_before": before,
            "heldout_loss_after": after, "profile_error": err, "compiler": model.compiler}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m namgpu.ad.torch_example", description=__doc__.split("\n\n")[0])
    p.add_argument("case", nargs="?", default="synthetic-48",
                   help="a built-in state (synthetic, synthetic-48) or a covered nest's run folder")
    p.add_argument("--evaluations", type=int, default=12)
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)
    r = run(a.case, a.evaluations)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
