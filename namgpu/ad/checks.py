"""The four checks of the woof-nam adjoint, on a whole forecast window (``woof-nam adjoint-test``).

Judged by gpuwm's one definition (``gpuwm.ad.gates``), on the state handed in:

G1  The forecast with the adjoint present and recording is the forecast without it, byte for byte, in
    every prognostic field after the window; and the same forecast in a separate Python process that
    never imports ``namgpu.ad`` gives the same bytes (``reference_python`` runs it in another install).
G2  Tangent-linear against adjoint, kernel by kernel, where a generated tangent-linear exists
    (``namgpu.ad.tangent``); there is no tangent-linear of the whole step.
G3  Finite differences of the forecast without the adjoint against the adjoint's directional
    derivative, for the whole state (ALL) and each prognostic field alone, along two direction sets
    (smooth waves, and point noise), at fifteen sizes from 1 to 2**-14 of the direction, fixed in
    advance; each one classified Taylor / first-order / not judgeable / fail (gpuwm.ad.gates).
G4  Two adjoint runs give the same bytes; a zero response gives exactly zero.
Also: a window reversed from 3 checkpoints equals the window with every step's state kept, byte for byte.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from namgpu.ad.session import PROGNOSTIC, Adjoint

#: fifteen sizes, 1 down to 2**-14 of the direction (4.2 decades in halvings); fixed before any run
SIZES = tuple(2.0 ** -k for k in range(0, 15))
#: the response: a linear functional of these output fields
RESPONSE = ("T", "U", "V", "W", "PD", "Q", "CW", "QC", "QR", "QS", "STC", "SMC", "SH2O", "THS", "TSKIN")
#: physical weight scales of the response (one unit of J is about one kelvin, one m/s, one hPa of PD ...)
WEIGHT_SCALE = {"T": 1.0, "U": 1.0, "V": 1.0, "W": 0.1, "PD": 100.0, "Q": 1e-3, "CW": 1e-4, "QC": 1e-4,
                "QR": 1e-4, "QS": 1e-4, "STC": 1.0, "SMC": 0.01, "SH2O": 0.01, "THS": 1.0, "TSKIN": 1.0}
#: gate 3, gross: a "fail" with no GROSS_RUN consecutive sizes whose departure is within GROSS_BAND. The
#: departure of a size is (the forecast's central difference - g.d) over the summed terms of g.d: the products
#: g_i d_i are added up inside each column, over its fields and levels, and the absolute values of those column
#: sums are added up (``summed_terms``, GROSS_OVER). The net g.d is the same sum with no absolute value, and a
#: direction of waves or noise cancels in it: on the clear real start, surface potential temperature along
#: smooth waves has a net of 2.7 % of its summed column terms, so the 0.18 % by which the forecast parted from
#: the adjoint there read as 6.6 % of the net. As a ratio to the net the verdict followed how far a direction
#: cancels; over what is summed it follows the derivative.
#: It catches one field's derivative off by a steady 15 % or more: cloud fraction differentiated on a cloudy
#: start (as ratios T 1.15 to 1.16, the whole state 1.22 to 1.26, Q 1.8 to 2.0) needs a band of 7.8 % (T),
#: 10.1 % (whole state) and 11.4 % (Q) to pass. It has to pass the forecast crossing its own switches with the
#: derivative right: the largest band a "fail" of the default derivative needs is 2.2 % (rain fraction along
#: smooth waves on a real 256 x 256 start; 1.5 % on a real 87 x 101 one, both over 1 step; 1.1 % for Q on the
#: cloudy 28 x 33 start, 0.3 % on the clear one and on the built-in state, over 1 and 6 steps). Measured 26 Nov
#: 2026 on an RTX PRO 6000, float32 forecast, both direction sets. So the band, 5 %, lies between 2.2 % and
#: 7.8 %. (As ratios to the net the same two groups are 6.6 % and 15.8 %, and 5 % cut through the first; summed
#: point by point they are 2.1 % and 3.5 %. The column is the level of summing that tells them apart best.)
#: Measured since on an RTX 4090 (sm_89, gpuwm 3.0.7 and 3.0.8 alike): the cloudy 28 x 33 start's rain fraction
#: over 1 step needs 5.41 %, so the default derivative is a gross gate 3 fail there (docs/adjoint.md, Results).
GROSS_BAND = 0.05
GROSS_RUN = 3
#: the level of summing the departure is measured over (a key of ``summed_terms``)
GROSS_OVER = "columns"
#: perturbation amplitudes of the directions, physical units (moisture-like fields: a fraction of the value)
AMPLITUDE = {"T": 0.5, "U": 0.5, "V": 0.5, "W": 0.05, "PD": 50.0, "STC": 0.5, "THS": 0.5, "TSKIN": 0.5}


def _hash(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def outputs(ctx) -> dict:
    import cupy as cp  # noqa: PLC0415
    return {f: cp.asnumpy(ctx.st.fields[f]) for f in sorted(set(PROGNOSTIC) | set(RESPONSE))}


def run_steps(ctx, drv, n: int) -> None:
    with ctx.stream:
        for _ in range(n):
            drv.step()
    ctx.stream.synchronize()


def directions(ctx, kind: str, seed: int) -> dict:
    """Tangent directions on the prognostic inputs (host float64). ``kind``: "smooth" or "point".

    smooth: three random-phase waves times a vertical profile; point: independent noise at every point.
    Both are zero on the outer two rows (the boundary rows are reset from the boundary arrays). Moisture,
    cloud fractions and soil water are perturbed only where they are inside their valid range.

    Soil water stays a soil state: SMC is the total and SH2O its liquid part, and where the soil holds no ice
    (SH2O equals SMC) both get the same increment (liquid water added or taken), so the soil stays unfrozen.
    Moving one of them alone there leaves the valid state for one sign (liquid above the total: negative
    ice) and crosses Noah's frozen-soil switch for the other (``sh2o + 0.0005 < smc``), so the forecast's
    difference straddles two branches. Each alone is perturbed only where the soil holds more ice than that
    switch plus the largest increment (``soil_alone_mask``).
    """
    import cupy as cp  # noqa: PLC0415
    rng = np.random.default_rng(seed)

    def pattern(shape):
        jm, im = shape[-2:]
        if kind == "smooth":
            yy, xx = np.meshgrid(np.arange(jm) / jm, np.arange(im) / im, indexing="ij")
            h = np.zeros((jm, im))
            for _ in range(3):
                kx, ky = rng.integers(1, 4, size=2)
                h += rng.uniform(0.5, 1.0) * np.cos(2 * np.pi * (kx * xx + ky * yy) + rng.uniform(0, 2 * np.pi))
            h = h[None] * rng.uniform(0.3, 1.0, size=shape[0])[:, None, None] if len(shape) == 3 else h
        else:
            h = rng.standard_normal(shape)
        h = np.array(h, dtype=np.float64)
        h[..., :2, :] = 0.0
        h[..., -2:, :] = 0.0
        h[..., :, :2] = 0.0
        h[..., :, -2:] = 0.0
        return h

    dx = {}
    for f in PROGNOSTIC:
        x = cp.asnumpy(ctx.st.fields[f]).astype(np.float64)
        m = pattern(x.shape)
        if f in ("Q", "CW"):
            d = m * np.where(x > 1e-7, 0.1 * x, 0.0)
        elif f in ("F_ICE", "F_RAIN"):
            d = m * np.where((x > 0.05) & (x < 0.95), 0.02, 0.0)
        elif f == "F_RIMEF":
            d = m * np.where(x > 1.1, 0.05, 0.0)
        elif f in ("SMC", "SH2O"):
            d = m * np.where((x > 0.05) & (x < 0.45), 0.01, 0.0)
        else:
            d = m * AMPLITUDE[f]
        dx[f] = d
    smc = cp.asnumpy(ctx.st.fields["SMC"]).astype(np.float64)
    sh2o = cp.asnumpy(ctx.st.fields["SH2O"]).astype(np.float64)
    dx["SMC"], dx["SH2O"] = soil_directions(smc, sh2o, dx["SMC"], dx["SH2O"])
    return dx


def soil_directions(smc, sh2o, d_smc, d_sh2o):
    """(d SMC, d SH2O) that keep a soil state: where SH2O equals SMC (no ice) both take the SMC increment;
    where the soil holds ice past ``soil_alone_mask``'s margin each keeps its own; elsewhere zero."""
    liquid = (smc - sh2o) == 0.0
    alone = soil_alone_mask(smc, sh2o, {"SMC": d_smc, "SH2O": d_sh2o})
    return (np.where(liquid, d_smc, np.where(alone, d_smc, 0.0)),
            np.where(liquid, d_smc, np.where(alone, d_sh2o, 0.0)))


#: Noah's frozen-soil switch: thermal conductivity takes the frozen branch where sh2o + 0.0005 < smc
NOAH_ICE_SWITCH = 0.0005


def soil_alone_mask(smc, sh2o, dx) -> np.ndarray:
    """Where SMC or SH2O may be moved alone: the soil holds more ice than Noah's frozen-soil switch plus the
    largest increment either direction gives at size 1, so both signs keep a valid frozen soil."""
    step = np.maximum(np.abs(dx["SMC"]), np.abs(dx["SH2O"]))
    return (smc - sh2o) > NOAH_ICE_SWITCH + step


def subset_directions(ctx, dx: dict, flds) -> dict:
    """The direction of one subset: SMC or SH2O alone only where ``soil_alone_mask`` allows it (both together,
    and the whole state, move them as ``directions`` gives them)."""
    if len(flds) == 1 and flds[0] in ("SMC", "SH2O"):
        import cupy as cp  # noqa: PLC0415
        smc = cp.asnumpy(ctx.st.fields["SMC"]).astype(np.float64)
        sh2o = cp.asnumpy(ctx.st.fields["SH2O"]).astype(np.float64)
        f = flds[0]
        return {f: np.where(soil_alone_mask(smc, sh2o, dx), dx[f], 0.0)}
    return {f: dx[f] for f in flds}


def weights(ctx, kind: str, seed: int) -> dict:
    """Response weights on the output fields (host float64), over the fixed physical scales."""
    rng = np.random.default_rng(seed + 1000)
    w = {}
    for f in RESPONSE:
        shape = ctx.st.fields[f].shape
        if kind == "smooth":
            jm, im = shape[-2:]
            yy, xx = np.meshgrid(np.arange(jm) / jm, np.arange(im) / im, indexing="ij")
            h = np.zeros((jm, im))
            for _ in range(3):
                kx, ky = rng.integers(1, 4, size=2)
                h += rng.uniform(0.5, 1.0) * np.cos(2 * np.pi * (kx * xx + ky * yy) + rng.uniform(0, 2 * np.pi))
            h = h[None] * rng.uniform(0.3, 1.0, size=shape[0])[:, None, None] if len(shape) == 3 else h
        else:
            h = rng.standard_normal(shape)
        w[f] = np.asarray(h, dtype=np.float64) / WEIGHT_SCALE[f]
    return w


def J(ctx, w: dict) -> float:
    import cupy as cp  # noqa: PLC0415
    return float(sum(float(cp.sum(cp.asarray(w[f]) * ctx.st.fields[f].astype(cp.float64))) for f in w))


def perturb(ctx, dx: dict, fields, e: float) -> None:
    import cupy as cp  # noqa: PLC0415
    for f in fields:
        a = ctx.st.fields[f]
        a[...] = (a.astype(cp.float64) + e * cp.asarray(dx[f])).astype(a.dtype)


def subsets() -> dict:
    d = {"ALL": list(PROGNOSTIC)}
    d.update({f: [f] for f in PROGNOSTIC})
    d["SMC+SH2O"] = ["SMC", "SH2O"]
    return d


class Window:
    """One window: the state at its start, and the plain forecast's J at the twelve sizes."""

    def __init__(self, ctx, drv, steps: int, suite: str = "covered"):
        self.ctx, self.drv, self.steps = ctx, drv, int(steps)
        self.ad = Adjoint(ctx, drv, suite=suite)       # only for save/load of the state; no slot is filled until gradient()
        self.start = self.ad.save_state()

    def reset(self):
        self.ad.load_state(self.start)

    def forecast(self) -> dict:
        self.reset()
        run_steps(self.ctx, self.drv, self.steps)
        out = outputs(self.ctx)
        self.reset()
        return out

    def _switch_state(self) -> dict:
        """The forecast's integer fields (PBL top level and other flags) and its cloudy-point mask."""
        import cupy as cp  # noqa: PLC0415
        out = {k: cp.asnumpy(v) for k, v in self.ctx.st.fields.items()
               if isinstance(v, cp.ndarray) and v.dtype.kind in "iub"}
        cw = self.ctx.st.fields.get("CW")
        if cw is not None:
            out["cloudy(CW>0)"] = cp.asnumpy(cw > 0)
        f = self.ctx.st.fields
        # the NAM default suite's switches, each kept as a mask so a changed column can be counted per scheme
        for key, name, test in SCHEME_SWITCHES:
            a = f.get(name)
            if isinstance(a, cp.ndarray):
                out[key] = cp.asnumpy(test(a))
        if isinstance(f.get("SMC"), cp.ndarray) and isinstance(f.get("SH2O"), cp.ndarray):
            out["NOAH:frozen"] = cp.asnumpy(f["SH2O"] + NOAH_ICE_SWITCH < f["SMC"])
        return out

    def fd(self, dx: dict, w: dict, fields) -> dict:
        """J at x and at x +- e dx for every size; per size, the discrete switches that differ between the
        two perturbed forecasts (words of each integer field, and points changing cloudy/clear)."""
        self.reset()
        run_steps(self.ctx, self.drv, self.steps)
        j0 = J(self.ctx, w)
        jp, jm, switches = [], [], []
        for e in SIZES:
            sw = []
            for sgn, store in ((1.0, jp), (-1.0, jm)):
                self.reset()
                perturb(self.ctx, dx, fields, sgn * e)
                run_steps(self.ctx, self.drv, self.steps)
                store.append(J(self.ctx, w))
                sw.append(self._switch_state())
            diff = {k: int(np.count_nonzero(sw[0][k] != sw[1][k])) for k in sw[0] if k in sw[1]}
            cols = switching_columns(sw[0], sw[1], int(self.ctx.cfg.jm), int(self.ctx.cfg.im))
            diff.update({f"columns:{k}": v for k, v in cols.items()})
            switches.append({k: v for k, v in diff.items() if v})
        self.reset()
        return {"J0": j0, "Jplus": jp, "Jminus": jm, "switches": switches}


#: (switch name, state field, mask): where the NAM default suite's schemes take a discrete branch
SCHEME_SWITCHES = (
    ("RRTM:CLDFRA>0", "CLDFRA", lambda a: a > 0),
    ("FER:F_ICE>0", "F_ICE", lambda a: a > 0),
    ("FER:F_RAIN>0", "F_RAIN", lambda a: a > 0),
    ("BMJ:CUTOP", "CUTOP", lambda a: a),
    ("BMJ:CUBOT", "CUBOT", lambda a: a),
)

#: scheme of each switch key (columns are counted per scheme and for any scheme)
def _scheme(key: str) -> str:
    if key.startswith(("MYJ:", "JSFC:", "RRTM:", "FER:", "NOAH:", "BMJ:")):
        return key.split(":")[0]
    if key == "cloudy(CW>0)":
        return "FER"
    if key in ("LPBL", "YSU_KPBL", "KPBL", "KPBL2D"):
        return "PBL"
    return "other"


def switching_columns(a: dict, b: dict, jm: int, im: int) -> dict:
    """Columns (j, i) where any switch of a scheme differs between two forecasts, per scheme and for any."""
    any_c = np.zeros((jm, im), dtype=bool)
    per: dict = {}
    for k in a:
        if k not in b or a[k].shape != b[k].shape or a[k].ndim < 2 or a[k].shape[-2:] != (jm, im):
            continue
        d = (a[k] != b[k]).reshape(-1, jm, im).any(axis=0)
        s = _scheme(k)
        per[s] = per.get(s, np.zeros((jm, im), dtype=bool)) | d
        any_c |= d
    out = {s: int(np.count_nonzero(m)) for s, m in per.items()}
    out["any"] = int(np.count_nonzero(any_c))
    return out


def noise(ctx_out: dict, w: dict) -> float:
    from gpuwm.ad import gates  # noqa: PLC0415
    terms = np.concatenate([(w[f] * ctx_out[f].astype(np.float64)).ravel() for f in w])
    return gates.noise_floor(terms, np.float32)


def summed_terms(g: dict, d: dict, flds) -> dict:
    """The size of what g.d sums, at each level of summing: the sum of the absolute values of the terms when
    the products g_i d_i are first added up over nothing (``points``), over each field's levels in a column
    (``field_columns``), over each field's columns in a level (``field_levels``), over every field in a column
    (``columns``) and over each field (``fields``). The net g.d is the same sum with no absolute value; a
    direction of waves or noise cancels in it, so the net can be a few per cent of what was summed."""
    out = {"points": 0.0, "field_columns": 0.0, "field_levels": 0.0, "fields": 0.0}
    cols = None
    for f in flds:
        t = np.asarray(g[f], dtype=np.float64) * np.asarray(d[f], dtype=np.float64)
        out["points"] += float(np.sum(np.abs(t)))
        out["fields"] += abs(float(np.sum(t)))
        if t.ndim >= 2:
            c = t.reshape((-1,) + t.shape[-2:]).sum(axis=0)
            out["field_columns"] += float(np.sum(np.abs(c)))
            out["field_levels"] += float(np.sum(np.abs(t.reshape((-1,) + t.shape[-2:]).sum(axis=(1, 2)))))
            if cols is None:
                cols = c.copy()
            elif cols.shape == c.shape:
                cols += c
        else:
            out["field_columns"] += abs(float(np.sum(t)))
            out["field_levels"] += abs(float(np.sum(t)))
    out["columns"] = float(np.sum(np.abs(cols))) if cols is not None else out["fields"]
    return out


def classify(fd: dict, derivative: float, floor: float) -> dict:
    """gpuwm.ad.gates' outcome, with one more: "independent" when the forecast's J is exactly J(x) at every
    perturbed size (the field does not reach the response within the window) and the adjoint is exactly zero.
    That is the derivative being right, not a 0/0 counted as agreement, and it is reported under its own name."""
    from gpuwm.ad import gates  # noqa: PLC0415
    if derivative == 0.0 and all(v == fd["J0"] for v in fd["Jplus"] + fd["Jminus"]):
        return {"outcome": "independent", "passed": True, "derivative": 0.0,
                "reason": "J(x + e d) == J(x) exactly at every size and the adjoint is exactly zero",
                "sizes": list(SIZES), "central": [0.0] * len(SIZES), "remainders": [0.0] * len(SIZES),
                "ratios": [], "slopes": [], "switches": fd.get("switches")}
    r = gates.taylor_test(fd["J0"], fd["Jplus"], fd["Jminus"], list(SIZES), derivative, floor=floor,
                          switches=fd.get("switches"))
    return r.as_dict()


def gradient(ctx, drv, steps, w, **kw):
    ad = Adjoint(ctx, drv, **kw)
    try:
        g = ad.gradient(steps, w)
    finally:
        ad.close()
    return g, ad.stats


def run(ctx, drv, *, case: str, windows=(1, 6), seed: int = 7, cloud_fraction: str = "held",
        direction_kinds=("smooth", "point"), weight_kind: str = "smooth", reference_python: str | None = None,
        reference_args: list | None = None, log=print, microphysics_table_width: float = 0.0,
        pbl_top: str = "exact", suite: str = "covered", tracer_sqrt_floor: float = 0.0,
        on_window=None) -> dict:
    """Run G1, G3, G4 and the checkpoint check on ``ctx`` for each window; return the receipt.

    With an experimental derivative-only option on (``microphysics_table_width`` or ``pbl_top="held"``;
    namgpu.ad.regularised) every gate runs with it; G1, G2, G4 and the checkpoints
    are judged as on the exact path, the regularised kernels get their own dot test (``G2_regularised``), and
    G3 is reported but not judged: the derivative of a smoothed scheme is not the forecast's. ``suite`` is
    "covered" (default) or "nam-default" (experimental; it takes neither option). ``on_window``, when given, is
    called with the receipt so far (:func:`partial`: the finished windows, their reference-process comparison
    and verdict, ``complete`` False) as soon as each window ends, so a later window that stops (out of card
    memory) does not take the finished ones with it."""
    from namgpu.ad.regularised import Regularisation, dot_tests  # noqa: PLC0415
    reg = Regularisation(cloud_fraction=cloud_fraction, microphysics_table_width=microphysics_table_width,
                         pbl_top=pbl_top, tracer_sqrt_floor=tracer_sqrt_floor)
    opts = {"cloud_fraction": cloud_fraction, "microphysics_table_width": reg.microphysics_table_width,
            "pbl_top": reg.pbl_top, "tracer_sqrt_floor": reg.tracer_sqrt_floor, "suite": suite}
    import cupy as cp  # noqa: PLC0415
    import gpuwm  # noqa: PLC0415
    import namgpu  # noqa: PLC0415
    rec = {"case": case, "grid": [int(ctx.cfg.im), int(ctx.cfg.jm), int(ctx.cfg.lm)], "dt": float(ctx.cfg.dt),
           "start_step": int(ctx.ntimestep), "cloud_fraction": cloud_fraction, "regularisation": reg.as_dict(),
           "regularisation_active": reg.active, "sizes": list(SIZES),
           "versions": versions(), "windows": {}, "suite": suite}
    t_all = time.perf_counter()
    from namgpu.ad import tangent  # noqa: PLC0415
    ref_raw = _run_reference_process(reference_python, reference_args or [], windows) if reference_python else None
    rec["G2"] = tangent.run(ctx, drv)
    for k, r in rec["G2"].items():
        log(f"G2 {k}: <TL dx, w> {r.get('tl_side')} <dx, AD w> {r.get('adjoint_side')} relative {r.get('relative')}")
    if reg.widths():
        rec["G2_regularised"] = dot_tests(ctx, drv, reg)
        for k, r in rec["G2_regularised"].items():
            log(f"G2 regularised {k} ({r.get('option')} {r.get('width')}): relative {r.get('relative')} "
                f"{'holds' if r.get('holds') else 'FAILS'}")
    for n in windows:
        log(f"window {n} step(s) from step {ctx.ntimestep}")
        win = Window(ctx, drv, n, suite)
        r: dict = {}
        plain = win.forecast()
        plain2 = win.forecast()
        r["G1"] = {"rerun_bytes_differing": _bytes_diff(plain, plain2)}
        w = weights(ctx, weight_kind, seed)
        # every step of the window recorded on one tape: the end state against the plain forecast's
        ad = Adjoint(ctx, drv, **opts)
        recorded = ad.record_only(n, outputs)
        ad.close()
        win.reset()
        r["G1"]["recorded_vs_plain_bytes_differing"] = _bytes_diff({f: recorded[f] for f in plain}, plain)
        ad = Adjoint(ctx, drv, **opts)
        g1 = ad.gradient(n, w)
        stats = dict(ad.stats)
        ad.close()
        r["G1"]["fields"] = sorted(plain)
        r["G1"]["sha256"] = {f: _hash(plain[f]) for f in sorted(plain)}
        win.reset()
        g2, _ = gradient(ctx, drv, n, w, **opts)
        g0, _ = gradient(ctx, drv, n, {f: np.zeros_like(v) for f, v in w.items()}, **opts)
        r["G4"] = {"repeat_bytes_differing": _bytes_diff(g1, g2),
                   "zero_in_nonzero_words": int(sum(np.count_nonzero(v) for v in g0.values())),
                   "nonfinite_words": int(sum(np.count_nonzero(~np.isfinite(v)) for v in g1.values()))}
        if n > 1:
            gc, st_c = gradient(ctx, drv, n, w, **opts, checkpoints=min(3, n))
            r["checkpoints"] = {"slots": min(3, n), "forward_steps": st_c.get("forward_steps"),
                                "bytes_differing_vs_every_state_kept": _bytes_diff(g1, gc)}
        log(f"  G1 recorded vs plain {r['G1']['recorded_vs_plain_bytes_differing']} bytes, rerun "
            f"{r['G1']['rerun_bytes_differing']} bytes; G4 repeat {r['G4']['repeat_bytes_differing']} bytes, zero in "
            f"{r['G4']['zero_in_nonzero_words']} words, nonfinite {r['G4']['nonfinite_words']}"
            + (f"; checkpoints ({r['checkpoints']['slots']} slots) {r['checkpoints']['bytes_differing_vs_every_state_kept']}"
               " bytes" if "checkpoints" in r else ""))
        r["adjoint"] = {k: stats[k] for k in ("seconds", "tape_peak_bytes", "pool_peak_bytes", "forward_steps")
                        if k in stats}
        r["adjoint"]["launches"] = int(sum(stats.get("launches", {}).values()))
        r["adjoint"]["kernels"] = len(stats.get("launches", {}))
        floor = noise(plain, w)
        r["G3"] = {}
        for kind in direction_kinds:
            dx = directions(ctx, kind, seed)
            res = {}
            for name, flds in subsets().items():
                dsub = subset_directions(ctx, dx, flds)
                deriv = float(sum(float(np.sum(g1[f] * dsub[f])) for f in flds))
                if all(not np.any(dsub[f]) for f in flds):
                    res[name] = {"outcome": "no-direction", "reason": "the direction is zero (field outside its "
                                 "valid range everywhere, e.g. no cloud, or SMC or SH2O alone with no frozen soil)"}
                    continue
                try:
                    fd = win.fd(dsub, w, flds)
                except ValueError as e:
                    # the forecast refused a perturbed state (gpuwm's radiation checks its inputs: along the point
                    # direction on a 256 x 256 x 60 start one of 3.9 million cloud-water values was -4.2e-14): no
                    # finite difference along this direction, so it is not judged, and the receipt says why
                    win.reset()
                    res[name] = {"outcome": "not-judgeable", "passed": True, "derivative": deriv,
                                 "reason": f"the forecast refused a perturbed state: {e}"[:400]}
                    log(f"  G3 {kind:6s} {name:7s} not-judgeable the forecast refused a perturbed state: "
                        + str(e)[:160])
                    continue
                c = classify(fd, deriv, floor)
                c["J0"] = fd["J0"]
                c["summed_terms"] = summed_terms(g1, dsub, flds)
                c["departures"] = departures(c)
                res[name] = c
                log(f"  G3 {kind:6s} {name:7s} {c['outcome']:13s} ratios "
                    + " ".join(f"{x:.4g}" for x in c.get("ratios", [])[:8])
                    + " | departure over the summed terms, % "
                    + " ".join(f"{100 * x:+.2f}" for x in c["departures"][:8]))
            r["G3"][kind] = res
        rec["windows"][str(n)] = r
        win.reset()
        if on_window is not None:
            on_window(partial(rec, reference_python, ref_raw, time.perf_counter() - t_all))
    if reference_python:
        rec["G1_reference_process"] = _compare_reference(reference_python, ref_raw, rec)
    rec["seconds"] = round(time.perf_counter() - t_all, 1)
    rec["verdict"] = verdict(rec)
    return rec


def _bytes_diff(a: dict, b: dict) -> int:
    n = 0
    for f in a:
        x, y = np.ascontiguousarray(a[f]), np.ascontiguousarray(b[f])
        if x.shape != y.shape or x.dtype != y.dtype:
            return -1
        n += int(np.count_nonzero(x.view(np.uint8) != y.view(np.uint8)))
    return n


def partial(rec: dict, reference_python, ref_raw, seconds: float) -> dict:
    """The receipt of the windows finished so far, with their verdict, marked ``complete: False``."""
    out = dict(rec)
    out["windows"] = dict(rec["windows"])
    if reference_python:
        out["G1_reference_process"] = _compare_reference(reference_python, ref_raw, out)
    out["seconds"] = round(seconds, 1)
    out["verdict"] = verdict(out)
    out["complete"] = False
    return out


def _run_reference_process(python: str, args: list, windows) -> dict:
    """Run the reference install in its own process before adjoint kernels reserve card local memory."""
    from namgpu.ad import reference  # noqa: PLC0415
    win_arg = ",".join(str(int(w)) for w in windows)
    cmd = [python, "-I", reference.__file__, "--windows", win_arg, *args]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {"ran": False, "error": p.stderr[-2000:]}
    return {"ran": True, "other": json.loads(p.stdout.strip().splitlines()[-1])}


def _compare_reference(python: str, raw: dict | None, rec: dict) -> dict:
    if not raw or not raw.get("ran"):
        return raw or {"ran": False, "error": "reference process did not run"}
    other = raw["other"]
    out = {"ran": True, "python": python, "other_versions": other.get("versions")}
    for n, win in rec["windows"].items():
        mine = win["G1"]["sha256"]
        theirs = other["sha256"].get(n, {})
        out[n] = {"fields_compared": len(mine), "fields_differing": sorted(f for f in mine if theirs.get(f) != mine[f])}
    return out


def reference_identity(python: str, args: list, rec: dict) -> dict:
    """Run the same windows' plain forecast in another Python (another install, e.g. the released wheel)
    and compare hashes. The script is run by its file path, so the other install needs no namgpu.ad."""
    raw = _run_reference_process(python, args, list(rec["windows"]))
    return _compare_reference(python, raw, rec)


def departures(c: dict) -> list:
    """Size by size, (the forecast's central difference - g.d) over the summed terms of g.d (GROSS_OVER). A
    record with no summed terms (none is written by this package) is measured over the net, the ratio minus 1,
    which is never the smaller of the two."""
    st = (c.get("summed_terms") or {}).get(GROSS_OVER)
    if not st or not c.get("central"):
        return [x - 1.0 for x in (c.get("ratios") or [])]
    d = c["derivative"]
    return [(x - d) / st for x in c["central"]]


def is_gross(c: dict) -> bool:
    """No ``GROSS_RUN`` sizes in a row with the departure within ``GROSS_BAND`` (see the comment there)."""
    near = [math.isfinite(x) and abs(x) <= GROSS_BAND for x in departures(c)]
    return not any(all(near[i:i + GROSS_RUN]) for i in range(len(near) - GROSS_RUN + 1))


def gross_fails(rec: dict) -> list:
    """The gate-3 fails of a receipt that are gross (``is_gross``), by name, whether or not the receipt's own
    verdict judged gate 3 (it does not with an experimental option on). The release gate prints this for
    every leg."""
    out = []
    for n, w in rec["windows"].items():
        for kind, res in w["G3"].items():
            for name, c in res.items():
                if c.get("outcome") == "fail" and is_gross(c):
                    out.append(f"{n}-step {kind} {name}")
    return out


def verdict(rec: dict) -> dict:
    """One line per gate. G3 'holds' when every field is a Taylor or first-order pass, not judgeable, or
    has no direction; a 'fail' anywhere is reported by name. G3_gross names the fails with no three consecutive
    sizes whose departure, over the summed column terms of g.d, is within 5 % (GROSS_BAND, GROSS_RUN, GROSS_OVER):
    it catches one field's derivative off by a steady 15 % or more (7.8 % measured for the one known case) and
    passes the forecast crossing its own switches where they stay under the band (2.2 % at most measured on an RTX
    PRO 6000; on an RTX 4090 the cloudy 28 x 33 start's rain over 1 step needs 5.41 % and is a gross fail there:
    docs/adjoint.md, Results)."""
    v = {"G1": True, "G4": True, "checkpoints": True, "G3_fail": [], "G3_gross": [],
         "G2": all(r.get("holds") for r in rec.get("G2", {}).values()) if rec.get("G2") else None}
    if "G2_regularised" in rec:
        v["G2_regularised"] = all(r.get("holds") for r in rec["G2_regularised"].values())
    judged = not rec.get("regularisation_active")   # G3 of a regularised derivative is reported, not judged
    v["G3_judged"] = judged
    for n, w in rec["windows"].items():
        g1 = w["G1"]
        v["G1"] &= g1["rerun_bytes_differing"] == 0 and g1["recorded_vs_plain_bytes_differing"] == 0
        g4 = w["G4"]
        v["G4"] &= g4["repeat_bytes_differing"] == 0 and g4["zero_in_nonzero_words"] == 0 and g4["nonfinite_words"] == 0
        if "checkpoints" in w:
            v["checkpoints"] &= w["checkpoints"]["bytes_differing_vs_every_state_kept"] == 0
        for kind, res in w["G3"].items():
            for name, c in res.items():
                if c.get("outcome") == "fail" and judged:
                    v["G3_fail"].append(f"{n}-step {kind} {name}")
                    if is_gross(c):
                        v["G3_gross"].append(f"{n}-step {kind} {name}")
    ref = rec.get("G1_reference_process")
    if ref:
        v["G1_reference_process"] = bool(ref.get("ran")) and all(
            not x["fields_differing"] for k, x in ref.items() if isinstance(x, dict) and "fields_differing" in x)
    return v


def versions() -> dict:
    import cupy as cp  # noqa: PLC0415
    import gpuwm  # noqa: PLC0415
    from importlib import metadata  # noqa: PLC0415

    def ver(d):
        try:
            return metadata.version(d)
        except metadata.PackageNotFoundError:
            return None

    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    try:
        nvrtc = ".".join(str(x) for x in cp.cuda.nvrtc.getVersion())
    except Exception:  # noqa: BLE001
        nvrtc = None
    return {"recast-woof-nam": ver("recast-woof-nam"), "gpuwm": ver("gpuwm"), "cupy": cp.__version__,
            "numpy": np.__version__, "nvrtc": nvrtc, "python": platform.python_version(),
            "card": props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"]),
            "compute_capability": dev.compute_capability, "card_memory_gib": round(dev.mem_info[1] / 2 ** 30, 1),
            "driver": cp.cuda.runtime.driverGetVersion()}
