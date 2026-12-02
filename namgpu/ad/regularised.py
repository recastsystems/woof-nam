"""Options of the WOOF-NAM adjoint's derivative.

With the defaults the adjoint is the one docs/adjoint.md describes, and nothing here runs. Each option changes
the derivative the adjoint computes, never the forward: the engine's own kernels run the forecast that is
recorded, byte for byte as with nothing attached.

``cloud_fraction`` ("held" default, or "live")
    "held", the default, is the one approximation that is on by default: cloud fraction is held at the
    forecast's where it divides the water path (as the McICA masks are held), so the sensitivity of radiation
    to cloud fraction is omitted; radiation's sensitivity to cloud water, ice, snow, temperature, moisture and
    pressure is kept. "live" differentiates the division: the exact derivative of the held-mask radiation,
    which on a cloudy start is far from the forecast's finite differences (docs/adjoint.md).

The two below are experimental and off by default:

``microphysics_table_width`` (table bins, default 0.0, off)
    Ferrier-Aligo reads its rain tables (mass, fall speed, accretion, ventilation) at an integer bin, a
    staircase in the rain mean diameter. With a width w > 0 the derivative interpolates linearly between
    the bins w apart around the continuous index, so it sees a slope across a bin.

``pbl_top`` ("exact" default, or "held")
    "held" is an approximation: the YSU boundary-layer top height is held at the forecast's value in the
    derivative, as its level always is, so the sensitivity of the mixing to the height of the boundary-layer
    top is omitted (and the gradient of a response that is that height is zero). "exact" differentiates the
    height within the level the forecast diagnosed. It is a second build of the YSU adjoint kernel
    (-DYSU_HOLD_HPBL); YSU has no tangent-linear in this package, so it has no dot test.

``tracer_sqrt_floor`` (kg/kg, default 0.0, off; experimental)
    The second advection pass carries each tracer as its square root. With a floor F > 0 the derivative of
    that square root uses 1 / (2 sqrt(max(s, F))): exact where the tracer is at least F, bounded where it is
    near zero (cloud water at a cloud's edge, where the exact derivative grows without bound over a window of
    minutes). A second kernel from one source in two builds, as below; accepted in both suites (the kernel is shared).

The width switches the adjoint of ``fer_hires`` to a second kernel, compiled from one source in two builds:
the adjoint and, with -DAD_TL_MODE, its tangent-linear, so the two are each other's transpose;
:func:`dot_tests` checks it on launches captured from a real step. With a width of 0 the session uses the
plain adjoint (namgpu/ad/kernels/microphysics), not this file.

Not offered: a smoothed YSU boundary-layer top. Its single-source tangent-linear and adjoint agreed to only
8.9e-12 relative on the built-in state (the dot test asks 1e-12 in float64), the same at width 0, where that
adjoint equals the plain YSU adjoint byte for byte; docs/adjoint.md has the numbers.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

__all__ = ["Regularisation", "CLOUD_FRACTION_MODES", "PBL_TOP_MODES", "adjoints", "tangent_linears", "dot_tests",
           "KERNELS", "choose_pbl_top", "PBL_TOP_RISING_SHARE", "PBL_TOP_READ_SECONDS"]

CLOUD_FRACTION_MODES = ("held", "live")
PBL_TOP_MODES = ("exact", "held")

#: ``woof-nam sensitivity --pbl-top auto`` (its default in the covered suite) reads the plain forecast's YSU
#: boundary-layer top height over the measured columns every PBL_TOP_READ_SECONDS of the window and holds the top
#: in the derivative when it rose in more than PBL_TOP_RISING_SHARE of those column-reads: a growing daytime layer,
#: whose top steps up through the levels, so the exact derivative (the steep slope inside one level) overshoots
#: what a real move of the start does. Otherwise (a steady, falling or night-time top) it keeps the exact
#: derivative. On the real 3 km starts of docs/adjoint.md ("How long a window can be trusted") the share was
#: 0.73 to 0.90 on every window where held was the closer of the two, and 0.06 and 0.15 on the two windows of the
#: 22Z start, where exact was.
PBL_TOP_RISING_SHARE = 0.5
PBL_TOP_READ_SECONDS = 900.0


def choose_pbl_top(rose: list) -> tuple:
    """``rose``: per read of the window, the share (0 to 1) of measured columns whose boundary-layer top height
    rose since the read before. Returns ``("held" | "exact", share of all column-reads that rose)``."""
    r = [float(x) for x in rose]
    if not r:
        return "exact", 0.0
    share = sum(r) / len(r)
    return ("held" if share > PBL_TOP_RISING_SHARE else "exact"), share
FAMILY = "regularised"
#: forward kernel -> the option that switches its adjoint to the regularised one
KERNELS = {"fer_hires": "microphysics_table_width", "adv2_q2_mid_col": "tracer_sqrt_floor"}

_FER_TBL_TOTAL = 24914


@dataclasses.dataclass(frozen=True)
class Regularisation:
    """Derivative-only options of the WOOF-NAM adjoint; the defaults are the adjoint of docs/adjoint.md."""

    cloud_fraction: str = "held"
    microphysics_table_width: float = 0.0
    pbl_top: str = "exact"
    tracer_sqrt_floor: float = 0.0

    def __post_init__(self):
        if self.cloud_fraction not in CLOUD_FRACTION_MODES:
            raise ValueError(f"cloud_fraction must be one of {CLOUD_FRACTION_MODES}, not {self.cloud_fraction!r}")
        if self.pbl_top not in PBL_TOP_MODES:
            raise ValueError(f"pbl_top must be one of {PBL_TOP_MODES}, not {self.pbl_top!r}")
        for name in ("microphysics_table_width", "tracer_sqrt_floor"):
            w = float(getattr(self, name))
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"{name} must be a finite number >= 0 (0 is off), not {w!r}")
            object.__setattr__(self, name, w)

    @property
    def active(self) -> bool:
        """An experimental option is on (gate 3 is then printed, not judged). Cloud fraction is not one:
        both of its values are judged, as before the options existed."""
        return self.microphysics_table_width > 0.0 or self.tracer_sqrt_floor > 0.0 or self.pbl_top != "exact"

    def widths(self) -> dict:
        """kernel -> width, for the kernels whose adjoint an option switches (width > 0 only)."""
        return {k: getattr(self, opt) for k, opt in KERNELS.items() if getattr(self, opt) > 0.0}

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


# ------------------------------------------------------------------ compile and launch
def _module(stem: str, mode: str):
    from namgpu.ad import _compile  # noqa: PLC0415
    extra = ("-DAD_TL_MODE",) if mode == "tl" else ()
    return _compile.module(FAMILY, f"{stem}.cu", extra)


def _ptr(arr):
    return arr if arr is not None else np.uint64(0)


def _total_threads(grid, block) -> int:
    g = 1
    for x in (grid if isinstance(grid, (tuple, list)) else (grid,)):
        g *= int(x)
    b = 1
    for x in (block if isinstance(block, (tuple, list)) else (block,)):
        b *= int(x)
    return g * b


_FER_SCRATCH: dict = {}


def _fer_scratch(n_threads: int):
    import cupy as cp  # noqa: PLC0415
    need = n_threads * _FER_TBL_TOTAL
    cur = _FER_SCRATCH.get("s")
    if cur is None or cur.size < need:
        cur = cp.zeros(need, dtype=cp.float64)
        _FER_SCRATCH["s"] = cur
    else:
        cur[:need].fill(0.0)
    return cur


def _launch_fer(mode: str, grid, block, orig_args, diff_args, width: float) -> None:
    from namgpu.ad._buffers import TAPE_NODE_BYTES, get_tape_buffers, tape_chunks  # noqa: PLC0415
    (dz8w, rho_phy, p_phy, pi_phy, th_phy, q, qt, qc, qr, qs, f_ice_phy, f_rain_phy, f_rimef_phy,
     refl_10cm, rainnc, rainncv, sr, lowlyr, mprates, d_ss, mp_state, tbpvs, tbpvs0, dt, rhgrd, im, jm, lm,
     its_b1, ite_b1, jts_b1, jte_b1, massi, vsnowi, accri, venti1, venti2, massr, vrain, accrr, ventr1,
     ventr2, vel_rf, growth, sc, nonconv, warn2) = orig_args
    n_threads = _total_threads(grid, block)
    tbl_indices = (21, 22, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44)
    track = 1 if (mode == "ad" and any(diff_args[i] is not None for i in tbl_indices)) else 0
    cap = 131072 if mode == "ad" else 16
    d = diff_args
    mod = _module("fer_hires_reg", mode)
    per_thread = cap * TAPE_NODE_BYTES + (_FER_TBL_TOTAL * 8 if track else 0)
    for tid_base, tid_count in tape_chunks(n_threads, per_thread):
        nodes, adjs, overflow = get_tape_buffers(tid_count, cap_per_thread=cap)
        scratch = _fer_scratch(tid_count) if track else None
        mod.get_function("fer_hires_adj")(grid, block, (
            dz8w, rho_phy, p_phy, pi_phy, th_phy, q, qt, f_ice_phy, f_rain_phy, f_rimef_phy, rainnc, lowlyr,
            tbpvs, tbpvs0, np.float32(dt), np.float32(rhgrd), np.int32(d_ss),
            np.int32(im), np.int32(jm), np.int32(lm),
            np.int32(its_b1), np.int32(ite_b1), np.int32(jts_b1), np.int32(jte_b1),
            massi, vsnowi, accri, venti1, venti2, massr, vrain, accrr, ventr1, ventr2, vel_rf, growth, sc,
            *(_ptr(d[i]) for i in range(17)), _ptr(d[18]),
            nodes, adjs, np.int32(cap), overflow, _ptr(scratch), np.int32(track),
            np.float32(width), np.int32(tid_base), np.int32(tid_count),
        ))
        if mode == "ad" and int(overflow[0].get()) != 0:
            raise RuntimeError(f"namgpu.ad: regularised fer_hires adjoint tape overflow (cap={cap})")
        if track:
            mod.get_function("fer_hires_reduce_tables")(
                ((_FER_TBL_TOTAL + 255) // 256, 1, 1), (256, 1, 1),
                (scratch, np.int32(tid_count), _ptr(d[21]), _ptr(d[22]),
                 *(_ptr(d[i]) for i in range(32, 45))))




def _launch_adv2_q2_mid(mode: str, grid, block, orig_args, diff_args, floor: float) -> None:
    import cupy as cp  # noqa: PLC0415
    IM, JM, LM = int(orig_args[0]), int(orig_args[1]), int(orig_args[2])
    kss, kse, indx_q2 = int(orig_args[3]), int(orig_args[4]), int(orig_args[5])
    epsq2, s_arr = orig_args[6], orig_args[7]
    d_epsq2, d_s, d_s1, d_pd, d_pdo, d_pdop = diff_args[6:12]
    mod = _module("adv2_q2_mid_reg", mode)
    kern = mod.get_function("adv2_q2_mid_col_reg")
    if mode == "ad":
        buf_epsq2 = cp.zeros((LM, JM, IM), dtype=cp.float64) if (kss <= indx_q2 <= kse and d_epsq2 is not None) else None
        kern(grid, block, (
            np.int32(IM), np.int32(JM), np.int32(LM),
            np.int32(kss), np.int32(kse), np.int32(indx_q2),
            epsq2, s_arr, _ptr(buf_epsq2), _ptr(d_s), _ptr(d_s1), _ptr(d_pd), _ptr(d_pdo), _ptr(d_pdop),
            np.float64(floor),
        ))
        if buf_epsq2 is not None:
            from namgpu.ad.kernels import advection as adv_mod  # noqa: PLC0415
            adv_mod._reduce_3d_to_l(IM, JM, LM, buf_epsq2, d_epsq2)
    else:
        kern(grid, block, (
            np.int32(IM), np.int32(JM), np.int32(LM),
            np.int32(kss), np.int32(kse), np.int32(indx_q2),
            epsq2, s_arr, _ptr(d_epsq2), _ptr(d_s), _ptr(d_s1), _ptr(d_pd), _ptr(d_pdo), _ptr(d_pdop),
            np.float64(floor),
        ))


_LAUNCH = {"fer_hires": _launch_fer, "adv2_q2_mid_col": _launch_adv2_q2_mid}


def adjoints(reg: Regularisation) -> dict:
    """kernel -> adjoint(grid, block, forward_args, adjoint_args) for each kernel an option switches."""
    out = {}
    if reg.pbl_top == "held":
        def ysu_held(grid, block, orig, adj):
            from namgpu.ad.kernels import boundary_layer  # noqa: PLC0415  (needs CuPy: only when it runs)
            return boundary_layer.ysu_column_adj(grid, block, orig, adj, hold_hpbl=1)
        out["ysu_column"] = ysu_held
    for kernel, w in reg.widths().items():
        launch = _LAUNCH[kernel]
        out[kernel] = (lambda grid, block, orig, adj, _l=launch, _w=w: _l("ad", grid, block, orig, adj, _w))
    return out


def tangent_linears(reg: Regularisation) -> dict:
    """kernel -> tangent_linear(grid, block, forward_args, tangent_args): reads the tangents of the inputs
    from ``tangent_args`` and writes those of the outputs into it (float64, one array per float argument)."""
    out = {}
    for kernel, w in reg.widths().items():
        launch = _LAUNCH[kernel]
        out[kernel] = (lambda grid, block, orig, tl, _l=launch, _w=w: _l("tl", grid, block, orig, tl, _w))
    return out


# ------------------------------------------------------------------ the dot test
def _dot_test_one(kernel: str, launch, tl_fn, ad_fn, seed: int) -> dict:
    """<TL t, w> against <t, AD w> on one captured launch.

    The tangent-linear's outputs (the float arguments it writes) and inputs (those whose tangent changes an
    output) are found by running it: first with a direction on every float argument, then on one argument
    at a time. The direction t is then drawn on the inputs only and the weights w on the outputs only, both
    buffers starting at zero elsewhere; <TL t, w> sums over the outputs after the tangent-linear and
    <t, AD w> over the inputs after the adjoint (an argument both read and written counts on both sides).
    Arguments the tangent-linear treats as constants (tables, work space) take no direction, so a gradient
    the adjoint keeps for them is not part of the test.
    """
    import cupy as cp  # noqa: PLC0415
    from gpuwm.ad import gates  # noqa: PLC0415
    grid, block, args = launch
    rng = np.random.default_rng(seed)
    idx = [i for i, a in enumerate(args) if isinstance(a, cp.ndarray) and a.dtype.kind == "f"]

    def fresh_args():
        return [a.copy() if isinstance(a, cp.ndarray) else a for a in args]

    def direction(i):
        x = args[i].astype(cp.float64)
        finite = cp.isfinite(x)
        x = cp.where(finite, x, 0.0)
        scale = float(cp.sqrt(cp.mean(x * x))) or 1.0
        return cp.asarray(rng.standard_normal(x.shape)) * scale * finite

    def run_tl(t):
        buf = [t[i].copy() if i in t else (cp.zeros(args[i].shape, cp.float64) if i in idx else None)
               for i in range(len(args))]
        tl_fn(grid, block, fresh_args(), buf)
        cp.cuda.Stream.null.synchronize()
        return buf

    zero = {i: cp.zeros(args[i].shape, cp.float64) for i in idx}
    probe = {i: direction(i) for i in idx}
    after = run_tl(probe)
    written = [i for i in idx if bool(cp.any(after[i] != probe[i]).item())]
    base = run_tl(zero)
    read = []
    for i in idx:
        one = dict(zero)
        one[i] = probe[i]
        got = run_tl(one)
        if any(bool(cp.any(got[o] != base[o]).item()) for o in written):
            read.append(i)
    if not written or not read:
        return {"holds": False, "kernel": kernel, "reason": f"tangent-linear writes {written}, reads {read}"}
    t = {i: (direction(i) if i in read else cp.zeros(args[i].shape, cp.float64)) for i in idx}
    tl = run_tl(t)
    w = {o: cp.asarray(rng.standard_normal(args[o].shape)) for o in written}
    ad = [w[i].copy() if i in w else (cp.zeros(args[i].shape, cp.float64) if i in idx else None)
          for i in range(len(args))]
    ad_fn(grid, block, fresh_args(), ad)
    cp.cuda.Stream.null.synchronize()
    lhs = float(sum(float(cp.sum(tl[o] * w[o])) for o in written))
    rhs = float(sum(float(cp.sum(t[i] * ad[i])) for i in read))
    # the size of the terms summed, for reading a miss against rounding (reported, not judged)
    mag = max(float(sum(float(cp.sum(cp.abs(tl[o] * w[o]))) for o in written)),
              float(sum(float(cp.sum(cp.abs(t[i] * ad[i]))) for i in read)), 1e-300)
    nonfinite = int(sum(int(cp.count_nonzero(~cp.isfinite(tl[i]))) + int(cp.count_nonzero(~cp.isfinite(ad[i])))
                        for i in idx))
    r = gates.dot_test(lhs, rhs, "float64")
    r.update({"kernel": kernel, "float_arguments": len(idx), "outputs": written, "inputs": read,
              "difference_over_sum_of_absolute_terms": abs(lhs - rhs) / mag,
              "nonfinite_words": nonfinite, "grid": list(grid), "block": list(block)})
    if nonfinite:
        r["holds"] = False
        r["reason"] = f"{nonfinite} non-finite words in the tangent-linear or adjoint"
    return r


def dot_tests(ctx, drv, reg: Regularisation, seeds=(11, 12)) -> dict:
    """The dot test of each switched kernel's regularised tangent-linear against its regularised adjoint, on
    its first launch in one step from the current state (the state is put back)."""
    from namgpu.ad import tangent  # noqa: PLC0415
    widths = reg.widths()
    if not widths:
        return {}
    got = tangent.capture(ctx, drv, set(widths))
    tls, ads = tangent_linears(reg), adjoints(reg)
    out = {}
    for kernel, wdt in widths.items():
        if kernel not in got:
            out[kernel] = {"holds": False, "reason": "not launched in the captured step"}
            continue
        runs = [_dot_test_one(kernel, got[kernel], tls[kernel], ads[kernel], s) for s in seeds]
        out[kernel] = {"holds": all(r.get("holds") for r in runs), "width": wdt, "option": KERNELS[kernel],
                       "runs": runs, "relative": max(float(r.get("relative", float("nan"))) for r in runs)}
    return out
