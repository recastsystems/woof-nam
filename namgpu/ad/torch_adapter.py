"""WOOF-NAM for gpuwm's PyTorch front (``gpuwm.ad.torch``): experimental, opt-in.

Registered by an entry point (``gpuwm.ad.torch_engines``: ``woof-nam``), so

    from gpuwm.ad.torch import EngineModel
    model = EngineModel.from_case("woof-nam", "synthetic", inputs=("T",), steps=1)

drives the WOOF-NAM step with ``torch.autograd``: the forward is the engine's own steps, the backward
``namgpu.ad.Adjoint``.  Nothing here is imported unless the front asks for the ``woof-nam`` engine; it
needs PyTorch, which is not a dependency of woof-nam.

A WOOF-NAM run is one live context (``ctx``, ``driver``), not a state object that can be copied, so a
state here is a saved copy of the run (``Adjoint.save_state``): the front's copies, reads and writes act
on saved copies, and a step loads one into the run, steps it and saves it again.  The covered suite,
and what is refused, is ``namgpu.ad``'s (docs/adjoint.md).
"""
from __future__ import annotations

import os

__all__ = ["adapter", "CASES", "from_restart"]

#: built-in cases: name -> keyword arguments of ``namgpu.ad.cases.synthetic``
CASES = {"synthetic": {}, "synthetic-48": {"im": 48, "jm": 48}}

#: the fields the front's own finite-difference check may move by a tenth of their spread with the step still
#: running: temperature and wind (moisture, cloud and soil fields would leave their physical range)
FD_FIELDS = ("T", "U", "V")


class _Run:
    def __init__(self, ctx, driver):
        from namgpu.ad.session import Adjoint
        self.ctx, self.driver = ctx, driver
        self.keeper = Adjoint(ctx, driver)        # used only for save_state / load_state


class _State:
    """A saved copy of a run (``snap``) and the run it belongs to."""

    def __init__(self, run: _Run, snap: dict):
        self.run, self.snap = run, snap


def _sync_null():
    import cupy as cp
    cp.cuda.Stream.null.synchronize()


def _load(h: _State):
    h.run.keeper.load_state(h.snap)
    _sync_null()


def _view(h: _State, name: str):
    import cupy as cp
    own, alias = h.snap["own"], h.snap["alias"]
    if name in own:
        return own[name]
    if name in alias:
        o, off, shape, dt, strides = alias[name]
        return cp.ndarray(shape, dtype=dt, memptr=own[o].data + off, strides=strides)
    raise KeyError(f"{name} is not a state array of this run")


def adapter():
    from gpuwm.ad.torch.registry import EngineAdapter
    from namgpu.ad import session, suite

    def prepare():
        session.require_gpuwm_ad()

    def check(state, cfg):
        suite.check(state.run.ctx)

    def copy_state(h):
        _load(h)
        return _State(h.run, h.run.keeper.save_state())

    def get_field(h, name):
        return _view(h, name)

    def put_field(h, name, values):
        dst = _view(h, name)
        if tuple(values.shape) != tuple(dst.shape):
            raise ValueError(f"{name}: shape {tuple(values.shape)} given, the run holds {tuple(dst.shape)}")
        dst[...] = values.astype(dst.dtype, copy=False)
        _sync_null()

    def advance(h, cfg, steps):
        ctx = h.run.ctx
        _load(h)
        with ctx.stream:
            for _ in range(int(steps)):
                h.run.driver.step()
        ctx.stream.synchronize()
        h.snap = h.run.keeper.save_state()
        _sync_null()
        return h

    def gradient(h, cfg, steps, seeds, slots=None):
        import cupy as cp
        _load(h)
        adj = session.Adjoint(h.run.ctx, h.run.driver, checkpoints=slots)
        try:
            g = adj.gradient(int(steps), seeds)
        finally:
            adj.close()
        return {f: cp.asarray(v) for f, v in g.items()}

    def build_case(name):
        from namgpu.ad import cases
        os.environ.setdefault("NAMGPU_MEMORY_PATH", "full")   # as the adjoint doors set it
        prepare()
        ctx, driver = cases.synthetic(**CASES[name])
        run = _Run(ctx, driver)
        return _State(run, run.keeper.save_state()), None

    return EngineAdapter(
        name="woof-nam", fields=tuple(session.PROGNOSTIC), prepare=prepare, check=check, copy_state=copy_state,
        get_field=get_field, put_field=put_field, advance=advance, gradient=gradient, build_case=build_case,
        cases=tuple(CASES), precision="float32",
        # the fields gpuwm's front check moves by a tenth of their spread for its own finite differences
        # (gpuwm.ad.torch.check.front_extras): with none named it moved every input, the cloud water went
        # negative and the radiation refused the step
        fd_fields=FD_FIELDS,
        note="WOOF-NAM step, the covered physics suite (namgpu.ad, docs/adjoint.md); float32 forward, float64 adjoint")


def from_restart(run_dir, restart: str | None = None, configfile=None, work_dir=None):
    """``(state, None)`` at a real forecast's restart set, for ``EngineModel("woof-nam", state, None, ...)``.

    The restart set is one a ``woof-nam nest ... --restart-every`` run wrote, loaded as ``woof-nam run --resume``
    loads it (``namgpu.ad.cases.from_restart``). Run that forecast with ``NAMGPU_CONFIG_SET`` set to the covered
    suite (``namgpu.ad.suite.CONFIG_SET``); a run outside it is refused by name when the model is made.
    """
    from namgpu.ad import cases, session
    os.environ.setdefault("NAMGPU_MEMORY_PATH", "full")   # as the adjoint doors set it
    session.require_gpuwm_ad()
    ctx, driver = cases.from_restart(run_dir, restart, configfile, work_dir)
    run = _Run(ctx, driver)
    return _State(run, run.keeper.save_state()), None
