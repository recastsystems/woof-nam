"""woof-nam sensitivity: the gradient of a forecast quantity with respect to the state some steps earlier.

The quantity (the response) is the mean of one output field over a box at the end of the window; the
gradient of it with respect to every prognostic field at the start is written as float64 arrays
(gradient.npz), with a receipt (receipt.json) and a quick-look picture of the largest gradient fields at
the lowest model level (sensitivity.png).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from namgpu.ad._door_test import build_state, regularisation, state_options

EXAMPLES = """\
examples:
  woof-nam sensitivity --steps 6 --measure T --out sens          mean T over the whole built-in test state
  woof-nam sensitivity --steps 6 --measure 'Q:10:20,10:20,50:60' --out sens
                                                              mean Q over columns i 10-19, j 10-19, levels 50-59
  woof-nam sensitivity --case restart --run runs/realcloud --steps 36 --checkpoints 6 --measure T --out sens
"""


def parse_measure(text: str, shape):
    """``FIELD[:i0:i1,j0:j1[,k0:k1]]`` -> (field, weights) with weights 1/count inside the box."""
    field, _, box = text.partition(":")
    w = np.zeros(shape, dtype=np.float64)
    if not box:
        w[...] = 1.0
    else:
        parts = box.split(",")
        try:
            i0, i1 = (int(x) for x in parts[0].split(":"))
            j0, j1 = (int(x) for x in parts[1].split(":"))
            k = tuple(int(x) for x in parts[2].split(":")) if len(parts) > 2 else None
        except (ValueError, IndexError):
            raise SystemExit(f"--measure: expected FIELD[:i0:i1,j0:j1[,k0:k1]], got {text!r}")
        if len(shape) == 3:
            k0, k1 = k if k else (0, shape[0])
            w[k0:k1, j0:j1, i0:i1] = 1.0
        else:
            w[j0:j1, i0:i1] = 1.0
    n = int(np.count_nonzero(w))
    if n == 0:
        raise SystemExit(f"--measure {text!r} selects no point")
    return field, w / n


def quicklook(grads: dict, path: Path, fields=("T", "Q", "U", "V", "PD", "TSKIN")) -> list:
    """A row of panels, one per field, of the gradient at the lowest model level, blue-white-red scaled to
    each panel's largest magnitude. A look at the numbers, not a map (no coastlines or projection)."""
    from PIL import Image, ImageDraw
    panels, drawn = [], []
    for f in fields:
        g = grads.get(f)
        if g is None:
            continue
        a = g[-1] if g.ndim == 3 else g
        m = float(np.max(np.abs(a))) or 1.0
        x = np.clip(a / m, -1.0, 1.0)[::-1]           # north up
        r = np.where(x > 0, 1.0, 1.0 + x)
        b = np.where(x < 0, 1.0, 1.0 - x)
        gch = 1.0 - np.abs(x)
        rgb = (np.stack([r, gch, b], axis=-1) * 255).astype(np.uint8)
        scale = max(1, 256 // max(a.shape))
        img = Image.fromarray(rgb).resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST)
        canvas = Image.new("RGB", (img.width, img.height + 28), "white")
        canvas.paste(img, (0, 28))
        ImageDraw.Draw(canvas).text((4, 4), f"d/d{f} (lowest level), max |g| {m:.3g}", fill="black")
        panels.append(canvas)
        drawn.append(f)
    if not panels:
        return []
    out = Image.new("RGB", (sum(p.width for p in panels) + 8 * (len(panels) - 1), max(p.height for p in panels)),
                    "white")
    x0 = 0
    for p in panels:
        out.paste(p, (x0, 0))
        x0 += p.width + 8
    out.save(path)
    return drawn


def window_probe(ctx, drv, steps: int, w) -> dict:
    """Run the plain forecast over the window (nothing recorded) and put the state back. Every 15 minutes it reads,
    in the measured columns, the YSU boundary-layer top height (for ``--pbl-top auto``,
    namgpu.ad.regularised.choose_pbl_top) and the mean wind over the measured points (for :func:`upwind_reach`).
    A window that would read a boundary file not on disk is refused first."""
    import cupy as cp
    from namgpu.ad import checks
    from namgpu.ad.regularised import PBL_TOP_READ_SECONDS, choose_pbl_top
    from namgpu.ad.session import Adjoint, check_window
    check_window(ctx, steps)
    w = np.asarray(w)
    pts = w != 0
    cols = pts.reshape(-1, *w.shape[-2:]).any(axis=0)
    keep = Adjoint(ctx, drv)                 # its save_state/load_state only; it records nothing
    start = keep.save_state()
    every = max(1, int(round(PBL_TOP_READ_SECONDS / abs(float(ctx.cfg.dt)))))
    f = ctx.st.fields

    def read():
        top = cp.asnumpy(f["PBLH"])[cols].astype(np.float64) if "PBLH" in f else None
        wind = []
        for name in ("U", "V"):
            a = cp.asnumpy(f[name]).astype(np.float64)
            wind.append(float(a[pts].mean() if a.shape == pts.shape else a[cols].mean()))
        return top, wind

    rose, winds, n = [], [], 0
    t0 = time.perf_counter()
    try:
        h, uv = read()
        winds.append(uv)
        while n < steps:
            m = min(every, steps - n)
            checks.run_steps(ctx, drv, m)
            n += m
            h2, uv = read()
            winds.append(uv)
            if h is not None:
                rose.append(float((h2 > h + 1.0).mean()))
            h = h2
    finally:
        keep.load_state(start)
        del start
    chosen, share = choose_pbl_top(rose)
    u, v = (float(np.mean([x[i] for x in winds])) for i in (0, 1))
    return {"chosen": chosen, "rose_share": round(share, 4), "reads": len(rose), "read_steps": every,
            "rose_by_read": [round(x, 4) for x in rose], "columns": int(cols.sum()),
            "wind_u": round(u, 3), "wind_v": round(v, 3), "seconds": round(time.perf_counter() - t0, 2)}


def upwind_reach(w, u: float, v: float, seconds: float, dx: float, dy: float, edge: int) -> dict:
    """How long the measured box's mean wind (grid-relative u, v in m/s) takes to carry the whole box into the
    nest's boundary zone on the upwind side (``edge`` rows and columns, where every step blends the boundary
    file's values in), against the window. Past that time the box's air has come in through the boundary, whose
    values pass no gradient back in this adjoint: the large-scale part of the gradient has left the nest and what
    stays in the map is grid-scale. ``minutes_to_first_contact``: when the box's upwind side reaches the zone."""
    w = np.asarray(w)
    cols = (w != 0).reshape(-1, *w.shape[-2:]).any(axis=0)
    jj, ii = np.nonzero(cols)
    jm, im = cols.shape
    j0, j1, i0, i1 = int(jj.min()), int(jj.max()) + 1, int(ii.min()), int(ii.max()) + 1
    near, far = [], []
    if abs(u) > 0.1:        # wind towards +i: the upwind side is the low-i edge
        near.append(((i0 - edge) if u > 0 else (im - edge - i1)) * dx / abs(u))
        far.append(((i1 - edge) if u > 0 else (im - edge - i0)) * dx / abs(u))
    if abs(v) > 0.1:
        near.append(((j0 - edge) if v > 0 else (jm - edge - j1)) * dy / abs(v))
        far.append(((j1 - edge) if v > 0 else (jm - edge - j0)) * dy / abs(v))
    t_near = max(0.0, min(near)) if near else float("inf")
    t_far = max(0.0, min(far)) if far else float("inf")
    speed = math.hypot(u, v)
    mins = (lambda t: round(t / 60.0, 1) if math.isfinite(t) else None)
    return {"wind_m_s": round(speed, 2), "reach_km": round(speed * seconds / 1000.0, 1), "boundary_rows": int(edge),
            "minutes_to_first_contact": mins(t_near), "minutes_to_upwind_edge": mins(t_far),
            "past_the_edge": bool(seconds > t_far)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] + " " + __doc__.split("\n\n")[1],
                                 epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    state_options(ap, "sensitivity")
    ap.add_argument("--steps", type=int, required=True, help="window length in model steps")
    ap.add_argument("--measure", required=True, help="the response: FIELD[:i0:i1,j0:j1[,k0:k1]] (0-based, end "
                                                       "exclusive), its mean at the window end")
    ap.add_argument("--checkpoints", type=int, help="saved states for a long window (default: one per step)")
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args(argv)
    reg = regularisation(a, "sensitivity")
    os.environ.setdefault("NAMGPU_MEMORY_PATH", "full")
    from namgpu.ad import sizes, suite
    from namgpu.ad.checks import versions
    from namgpu.ad.session import RESPONSE_FIELDS, Adjoint, WindowCrossesBoundaryRead
    field = a.measure.partition(":")[0]
    if field not in RESPONSE_FIELDS:
        print(f"woof-nam sensitivity: --measure field {field!r} is not one of {', '.join(RESPONSE_FIELDS)}",
              file=sys.stderr)
        return 2
    try:
        suite.check_options(a.suite, a.cloud_fraction, reg)
        if a.suite == "nam-default":
            import cupy as cp
            suite.check_card(a.suite, cp.cuda.Device().compute_capability)
        (ctx, drv), _ = build_state(a)
        suite.check(ctx, a.suite)
        sizes.check_ctx(ctx, a.suite, 1)
    except (suite.UnsupportedSuite, sizes.GridTooLarge) as e:
        print(f"woof-nam sensitivity: {e}", file=sys.stderr)
        return 2
    field, w = parse_measure(a.measure, ctx.st.fields[field].shape)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rule = reach = None
    if a.suite == "covered":
        try:
            probe = window_probe(ctx, drv, a.steps, w)
        except WindowCrossesBoundaryRead as e:
            print(f"woof-nam sensitivity: {e}", file=sys.stderr)
            return 2
        reach = upwind_reach(w, probe["wind_u"], probe["wind_v"], a.steps * abs(float(ctx.cfg.dt)),
                             float(np.mean(ctx.grid.dxh)), float(ctx.grid.dyh), int(getattr(ctx.cfg, "lnsh", 0)))
        if a.pbl_top == "auto":
            import dataclasses
            rule = probe
            reg = dataclasses.replace(reg, pbl_top=rule["chosen"])
    if a.suite == "nam-default":
        print(suite.shortwave_line(), flush=True)
    elif rule is not None:
        print(f"woof-nam sensitivity: boundary-layer top {reg.pbl_top} in the derivative (--pbl-top auto, this "
              f"door's default: over the window the plain forecast's top rose in {100 * rule['rose_share']:.0f} % "
              f"of the measured columns' 15-minute reads; held above 50 %, where the layer grows, exact otherwise; "
              f"--pbl-top held or exact chooses)", flush=True)
    else:
        print(f"woof-nam sensitivity: boundary-layer top {reg.pbl_top} in the derivative (--pbl-top {reg.pbl_top}"
              + (", the derivative of the branch the forecast took)" if reg.pbl_top == "exact" else ")"), flush=True)
    if reach is not None and reach["past_the_edge"]:
        print(f"woof-nam sensitivity: the mean wind over the box ({reach['wind_m_s']:g} m/s, {reach['reach_km']:g} "
              f"km in this window) has carried all of it into the nest's upwind boundary zone after "
              f"{reach['minutes_to_upwind_edge']:g} minutes: from there the box's air comes from the boundary file, "
              f"which passes no gradient back, so the large-scale part of the gradient leaves the nest and the map "
              f"inside is mostly grid-scale; read the gradient along a direction, not as a map. A nest that reaches "
              f"farther upwind, or a window under {reach['minutes_to_upwind_edge']:g} minutes, keeps it inside",
              flush=True)
    ad = Adjoint(ctx, drv, cloud_fraction=a.cloud_fraction, checkpoints=a.checkpoints,
                 microphysics_table_width=reg.microphysics_table_width, pbl_top=reg.pbl_top,
                 tracer_sqrt_floor=reg.tracer_sqrt_floor, suite=a.suite)
    try:
        g = ad.gradient(a.steps, {field: w})
        stats = dict(ad.stats)
    except (suite.UnsupportedSuite, sizes.GridTooLarge, WindowCrossesBoundaryRead) as e:
        print(f"woof-nam sensitivity: {e}", file=sys.stderr)
        return 2
    finally:
        ad.close()
    np.savez(out / "gradient.npz", **g)
    drawn = quicklook(g, out / "sensitivity.png")
    receipt = {"measure": a.measure, "steps": a.steps, "dt": float(ctx.cfg.dt),
               "grid": [int(ctx.cfg.im), int(ctx.cfg.jm), int(ctx.cfg.lm)], "case": a.case,
               "start_step": int(ctx.ntimestep), "cloud_fraction": a.cloud_fraction,
               "regularisation": reg.as_dict(), "pbl_top_option": a.pbl_top, "pbl_top_rule": rule,
               "upwind_reach": reach,
               "checkpoints": stats.get("slots"), "forward_steps": stats.get("forward_steps"),
               "seconds": round(time.perf_counter() - t0, 2), "tape_peak_bytes": stats.get("tape_peak_bytes"),
               "pool_peak_bytes": stats.get("pool_peak_bytes"),
               "gradient_max_abs": {f: float(np.max(np.abs(v))) for f, v in g.items()},
               "picture_fields": drawn, "versions": versions()}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    print(f"woof-nam sensitivity: d(mean {a.measure})/d(state {a.steps} steps earlier) -> {out}/gradient.npz, "
          f"receipt.json, sensitivity.png ({receipt['seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
