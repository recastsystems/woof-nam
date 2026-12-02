"""namgpu.ad: the adjoint of the WOOF-NAM step for the covered physics suite, and experimentally for the NAM
default suite without convection (suite "nam-default").

Doors:
  woof-nam adjoint-test     check the adjoint against finite differences of the forecast (docs/adjoint.md)
  woof-nam sensitivity      the gradient of a forecast quantity with respect to an earlier state

Python:
  namgpu.ad.Adjoint(ctx, driver).gradient(steps, {field: weights}) -> {field: gradient}
  namgpu.ad.adjoint_test(argv) and namgpu.ad.sensitivity(argv): the two doors as functions
  namgpu.ad.cases.synthetic() / from_restart(run_dir): states to start from

Cloud fraction in radiation is held by default (``cloud_fraction="live"`` differentiates it). Experimental
derivative-only options, every one off by default (namgpu.ad.regularised): the YSU boundary-layer top height
held, and Ferrier-Aligo's rain tables interpolated. None of them changes the forecast that is recorded.

Covered: RRTMGP radiation, YSU boundary layer, revised MM5 surface layer, Noah land surface,
Ferrier-Aligo microphysics, no convection, gravity-wave drag on or off. Experimental, asked for by name
(``suite="nam-default"``, ``--suite nam-default``): WOOF-NAM's default NAM suite (RRTM, MYJ, its surface
layer, Noah, Ferrier-Aligo) with convection off; BMJ convection is refused by name (namgpu.ad.suite). Both run
the step schedule every gate ran with (namgpu.ad.suite.STEP_CONFIG_SET). Nothing here runs unless one of the
doors (or ``Adjoint``) is called: a forecast never imports this package.
"""
from __future__ import annotations

__all__ = ["Adjoint", "Regularisation", "adjoint_test", "sensitivity", "cases", "SUPPORTED_SUITE"]

SUPPORTED_SUITE = ("rrtmgp", "ysu", "sfclayrev", "noah", "fer_hires", "convection=none", "gwd on or off")


def __getattr__(name):
    if name == "Adjoint":
        from namgpu.ad.session import Adjoint
        return Adjoint
    if name == "Regularisation":
        from namgpu.ad.regularised import Regularisation
        return Regularisation
    if name == "adjoint_test":
        from namgpu.ad._door_test import main
        return main
    if name == "sensitivity":
        from namgpu.ad._door_sensitivity import main
        return main
    if name == "cases":
        import importlib
        return importlib.import_module("namgpu.ad.cases")
    raise AttributeError(name)
