# SPDX-License-Identifier: Apache-2.0
"""The PyTorch front's checks on a real forecast's restart set (gpuwm's front, experimental, opt-in).

    python -m namgpu.ad.torch_check RUN_DIR [--restart NAME] [--steps 1] [--slots 0] [--json receipt.json]

RUN_DIR is a run folder that ``woof-nam nest ... --restart-every`` wrote with ``NAMGPU_CONFIG_SET`` set to the
covered suite (docs/adjoint.md, "From PyTorch"). The checks are gpuwm's own (``gpuwm.ad.torch.check.adapter_check``,
what ``python -m gpuwm.ad.torch.check --engine woof-nam`` runs on the built-in state): the front's forward against
the engine's own steps from the same start (bytes), its gradient against ``namgpu.ad.Adjoint.gradient`` for the same
weights (bytes), two backward passes (bytes), zero weights (exactly zero), linearity in the weights, and the front's
own tensor checks. Exit status 0 when every check holds, 1 when one does not, 2 when the front or the run is refused.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m namgpu.ad.torch_check", description=__doc__.split("\n\n")[0])
    p.add_argument("run_dir", help="a covered nest's run folder with a restart set (woof-nam nest --restart-every)")
    p.add_argument("--restart", default=None, help="the restart set's name (default: the newest, restart/LATEST)")
    p.add_argument("--steps", default="1", help="windows, comma separated (default 1)")
    p.add_argument("--slots", type=int, default=0,
                   help="checkpoint slots of the gradient (default 0: the whole window is recorded)")
    p.add_argument("--json", default=None, help="write the receipt here")
    a = p.parse_args(argv)
    os.environ.setdefault("NAMGPU_MEMORY_PATH", "full")      # as the adjoint doors set it
    try:
        from gpuwm.ad.torch import EngineModel                # noqa: PLC0415
        from gpuwm.ad.torch.check import adapter_check        # noqa: PLC0415
    except ImportError as e:
        print("woof-nam torch check: refused: gpuwm's PyTorch front is not installed here "
              f"({e}); install it with: pip install \"recast-woof-nam[torch]\" (CUDA 13; see docs/adjoint.md, "
              "\"From PyTorch\")", file=sys.stderr)
        return 2
    from namgpu.ad import cases, suite                        # noqa: PLC0415
    from namgpu.ad.torch_adapter import from_restart          # noqa: PLC0415
    try:
        cases.restart_set(a.run_dir, a.restart)
    except FileNotFoundError as e:
        print(f"woof-nam torch check: refused: {e}", file=sys.stderr)
        return 2
    try:
        state, cfg = from_restart(a.run_dir, a.restart)
        model = EngineModel("woof-nam", state, cfg)
    except suite.UnsupportedSuite as e:
        print(f"woof-nam torch check: refused: {e}", file=sys.stderr)
        return 2
    steps = [int(s) for s in a.steps.split(",")]
    r = adapter_check("woof-nam", f"restart:{Path(a.run_dir).resolve().name}", steps,
                      slots=None if a.slots <= 0 else a.slots, model=model)
    r["run_dir"] = str(Path(a.run_dir).resolve())
    r["restart"] = str(cases.restart_set(a.run_dir, a.restart).name)
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
