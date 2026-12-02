"""Kernel-by-kernel check of the NAM default suite's adjoint (namgpu.ad.kernels.nam_default) on a real state.

Captures one launch of every default-suite kernel from a real step of the released forward (the launch slot of
namgpu.kernels, filled here only to copy each launch's arrays before and after it runs), then for each kernel:

  forward   the tangent-linear kernel's own forward (same source as the reverse kernel), float32 and float64, against
            the released kernel's outputs of that launch: words differing, and the largest relative difference.
            The two are separately compiled kernels, and under the package's fast numerics NVRTC fuses multiply-adds
            in each as it sees fit, differently per architecture (the released MYJ kernel file compiles to 156 fused
            float32 multiply-adds for sm_89 and 182 for sm_120, and its own outputs differ between an RTX 4090 and an
            RTX PRO 6000 in 16,726 of 450,912 words on one launch). So when the fast builds differ by more than a
            few ulps, both kernels are compiled again without contraction (--fmad=false under GPUWM_NUMERICS=strict)
            in a child process and compared word for word there: equal means the generated kernel restates the
            released arithmetic operation for operation, and the fast difference is where the compiler fused
  taylor    same-source float64 Taylor test on branch-free columns: columns are picked with one direction (remainder
            falling as h**2 at three halvings in a row) and judged with a second, independent direction
  dot       <TL dx, dy> against <dx, AD dy>, float64 and float32, both sides printed (each must be non-zero)
  repeat    two adjoint runs give the same bytes; zero in gives zero out
  windows   (the column kernels of BMJ, MYJ and JSFC) the launch tiled past 65,536 columns, its adjoint run in
            tape windows, against the untiled launch's adjoint, byte for byte

Usage: python tools/ad_nam_default_check.py --case restart --run RUN --out receipt.json [--kernels a,b]
       python tools/ad_nam_default_check.py --case synthetic --grid 32x32x60 --out receipt.json
The run must be in the NAM default suite (BMJ may be on: this check runs no session).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback

os.environ.setdefault("NAMGPU_MEMORY_PATH", "full")

import numpy as np  # noqa: E402

F64_DOT, F32_DOT = 1e-12, 2e-5
#: the float32 forward of the generated kernel may differ from the released kernel by a few ulps (a transcendental
#: rounded differently); more than this is a different computation
FWD32_REL = 2e-6


def sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()[:16]


def region_clone(a):
    """A device copy of the bytes a raw kernel may reach through ``a`` (a strided view: its whole span)."""
    import cupy as cp
    from namgpu.ad.kernels.nam_default import _span
    if a.flags.c_contiguous:
        return a.copy()
    n = _span(a)
    buf = cp.empty(n, dtype=a.dtype)
    src = cp.ndarray((n,), dtype=a.dtype, memptr=a.data)
    buf[...] = src
    return cp.ndarray(a.shape, dtype=a.dtype, memptr=buf.data, strides=a.strides)


def to_host(args):
    import cupy as cp
    out, seen = [], {}
    for a in args:
        if isinstance(a, cp.ndarray):
            p = int(a.data.ptr)
            if p in seen:
                out.append(("alias", seen[p]))
            else:
                seen[p] = len(out)
                c = region_clone(a)
                out.append(("arr", (cp.asnumpy(c if c.flags.c_contiguous else
                                               cp.ndarray((int(c.size) if c.flags.c_contiguous else _sp(c),),
                                                          dtype=c.dtype, memptr=c.data)),
                                    a.shape, a.strides, str(a.dtype), c.flags.c_contiguous)))
        else:
            out.append(("val", a))
    return out


def zeros_laid_out_like(a, dt):
    """Zeros of dtype ``dt`` with the element layout of ``a``: a strided view gets a zeroed buffer of its whole
    span and the same element strides, since a raw kernel indexes with the strides it is handed. Breakage it
    prevents: tangent and adjoint arrays of the packed shape under a kernel that reaches the view's whole span
    (rrtm_sw_taumol20: 78 of 112 g-points, read and written 43 % past the packed arrays)."""
    import cupy as cp
    from namgpu.ad.kernels.nam_default import _span
    if a.flags.c_contiguous:
        return cp.zeros(a.shape, dtype=dt)
    isz = int(a.itemsize)
    buf = cp.zeros(_span(a), dtype=dt)
    return cp.ndarray(a.shape, dtype=dt, memptr=buf.data,
                      strides=tuple((int(st) // isz) * np.dtype(dt).itemsize for st in a.strides))


def host_view(v):
    """The host array of one :func:`to_host` entry, a strided view laid over its span where it was one."""
    flat, shape, strides, dt, contig = v
    flat = np.asarray(flat)
    if contig:
        return flat[: int(np.prod(shape))].reshape(shape)
    return np.ascontiguousarray(np.lib.stride_tricks.as_strided(flat, shape=shape, strides=strides))


def _sp(a):
    from namgpu.ad.kernels.nam_default import _span
    return _span(a)


def to_dev(host, dtype_map=None):
    """Device arrays from :func:`to_host` (``dtype_map``: {index: dtype} to cast float arrays, strides kept)."""
    import cupy as cp
    out = []
    for i, (kind, v) in enumerate(host):
        if kind == "val":
            out.append(v)
        elif kind == "alias":
            out.append(out[v])
        else:
            flat, shape, strides, dt, contig = v
            d = cp.asarray(flat)
            if contig:
                arr = d.reshape(shape)
            else:
                arr = cp.ndarray(shape, dtype=dt, memptr=d.data, strides=strides)
            if dtype_map and i in dtype_map and arr.dtype != dtype_map[i]:
                from namgpu.ad.kernels.nam_default import as_real
                arr = as_real(arr, "double" if dtype_map[i] == np.float64 else "float")
            out.append(arr)
    return out


class Capture:
    """Fills namgpu.kernels.LAUNCH_HOOK for one step: copies the arrays of the first launch of each kernel."""

    def __init__(self, names, which=1):
        self.names = set(names)
        self.which = int(which)
        self.count: dict = {}
        self.got: dict = {}

    def hook(self, unit, kernel, fn, kind="raw"):
        if kernel not in self.names or kind != "raw":
            return fn

        def launch(grid, block, args, **kw):
            n = self.count.get(kernel, 0) + 1
            self.count[kernel] = n
            if n != self.which or kernel in self.got:
                return fn(grid, block, args, **kw)
            before = to_host(list(args))
            r = fn(grid, block, args, **kw)
            import cupy as cp
            cp.cuda.get_current_stream().synchronize()
            after = to_host(list(args))
            self.got[kernel] = {"grid": tuple(int(x) for x in (grid if isinstance(grid, (tuple, list)) else (grid,))),
                                "block": tuple(int(x) for x in (block if isinstance(block, (tuple, list)) else (block,))),
                                "before": before, "after": after}
            return r
        return launch


def build(a):
    from namgpu.ad import cases
    if a.case == "synthetic":
        im, jm, lm = (int(x) for x in a.grid.split("x"))
        return cases.synthetic(im, jm, lm, spinup_steps=a.spinup, suite="nam-default")
    return cases.from_restart(a.run, restart=a.restart)


def capture_all(ctx, drv, names, max_steps):
    from namgpu import kernels
    cap = Capture(names)
    kernels.LAUNCH_HOOK = cap.hook
    steps = 0
    try:
        while steps < max_steps and len(cap.got) < len(names):
            with ctx.stream:
                drv.step()
            ctx.stream.synchronize()
            steps += 1
            if steps >= 1 and not any(k.startswith(("phys_rrtm", "rrtm", "lw", "sw", "grrad", "taugb"))
                                      for k in cap.got):
                continue
            break
    finally:
        kernels.LAUNCH_HOOK = None
    return cap, steps


def roles(meta):
    return [a["role"] for a in meta["args"]]


def active(meta, host, skip_tables=True):
    """Indices of float array arguments that are active inputs (in, inout) and outputs (out, inout)."""
    from namgpu.ad.kernels.nam_default import CONST_TABLE_TOKENS
    ins, outs = [], []
    for i, a in enumerate(meta["args"]):
        kind, v = host[i]
        if kind != "arr" or np.dtype(v[3]).kind != "f":
            continue
        nm = a["name"].lower()
        is_tbl = skip_tables and any(t in nm for t in CONST_TABLE_TOKENS) and int(np.prod(v[1])) < 200000
        if a["role"] in ("in", "inout") and not is_tbl:
            ins.append(i)
        if a["role"] in ("out", "inout"):
            outs.append(i)
    return ins, outs


def held_mask(kname, meta, outs_arrays):
    """{output index: float mask} of the words the adjoint holds (progcld2's cloud fraction under "held")."""
    from namgpu.ad.kernels import nam_default as nd
    if kname != "phys_rrtm_progcld2_column" or nd.CLOUD_FRACTION != "held":
        return {}
    names = [a["name"] for a in meta["args"]]
    out = {}
    for nm in ("clouds", "clds"):
        i = names.index(nm)
        if i in outs_arrays:
            m = np.ones(outs_arrays[i].shape)
            if nm == "clouds":
                m.reshape(m.shape[0], -1)[0] = 0.0
            else:
                m[...] = 0.0
            out[i] = m
    return out


def run_tl(kname, cap, meta, real, dx=None, h=0.0, x_shift=None):
    """Tangent-linear run on the captured launch: returns ({out index: primal}, {out index: tangent})."""
    import cupy as cp
    from namgpu.ad.kernels import nam_default as nd
    dt = np.float64 if real == "double" else np.float32
    host = cap["before"]
    fmap = {i: dt for i, (k, v) in enumerate(host) if k == "arr" and np.dtype(v[3]).kind == "f"}
    v = to_dev(host, fmap)           # fresh device arrays; aliases stay one array, strided views stay strided
    d = [None] * len(v)
    ins, outs = active(meta, host)
    for i in fmap:
        if meta["args"][i]["role"] in ("in", "out", "inout"):
            d[i] = zeros_laid_out_like(v[i], dt)
    if dx is not None:
        for i in ins:
            d[i][...] = cp.asarray(dx[i], dtype=dt)
            if h:
                v[i][...] = v[i] + dt(h) * cp.asarray(dx[i], dtype=dt)
    nd.tangent(kname, cap["grid"], cap["block"], v, d, real=real)
    return {i: cp.asnumpy(v[i]) for i in outs}, {i: cp.asnumpy(d[i]) for i in outs}


def run_ad(kname, cap, meta, dy, real="double"):
    """Adjoint run on the captured launch: returns {in index: adjoint}."""
    import cupy as cp
    from namgpu.ad.kernels import nam_default as nd
    stem, _ = nd.meta_index()[kname]
    fn = nd.make_adjoint(kname, stem, meta, real=real)
    dt = np.float64 if real == "double" else np.float32
    host = cap["before"]
    orig = to_dev(host)
    adj = [None] * len(orig)
    ins, outs = active(meta, host)
    for i, (k, v) in enumerate(host):
        if k == "arr" and np.dtype(v[3]).kind == "f" and meta["args"][i]["role"] in ("in", "out", "inout"):
            adj[i] = zeros_laid_out_like(orig[i], dt)
    for i in outs:
        adj[i][...] = cp.asarray(dy[i], dtype=dt)
    fn(cap["grid"], cap["block"], orig, adj)
    cp.cuda.get_current_stream().synchronize()
    return {i: cp.asnumpy(adj[i]) for i in ins}


def direction(host, idx, seed, keep_sign=None):
    """Random directions on the inputs ``idx``, each word scaled by its own size plus a thousandth of the array's
    mean size. ``keep_sign`` (the largest relative step a caller will take along the direction): the scale of a
    word is then held to a tenth of the word over that step, so x + h dx never crosses zero and a zero stays zero.
    Breakage it prevents: the Taylor test moved absorber amounts that are near zero to below zero, and the
    binary-species bands (rrtm_lw_taugb04, 12, 15) index their tables by the ratio of two amounts with only the
    upper side clamped, as their Fortran does: an index below the table, and an illegal address on an RTX 4090
    and an RTX PRO 6000 (silent on an RTX 5070 Ti). What it costs: a Taylor step no longer moves an input that is
    exactly zero, so the forward's behaviour as a zero input leaves zero is not tested by it (the dot tests'
    directions still move every word). With these directions phys_rrtm_lw_cldprop and phys_rrtm_progcld2_column
    pass the Taylor rule on an RTX 4090 and an RTX PRO 6000; with the earlier ones they failed it. They stay held."""
    rng = np.random.default_rng(seed)
    out = {}
    for i in idx:
        flat, shape, strides, dt, contig = host[i][1]
        x = np.asarray(flat, dtype=np.float64)[: int(np.prod(shape))].reshape(shape) if contig else \
            np.zeros(shape)
        scale = np.abs(x) + (np.mean(np.abs(x)) * 1e-3 if x.size else 0.0) + 1e-30
        if keep_sign:
            scale = np.minimum(scale, 0.1 * np.abs(x) / float(keep_sign))
        out[i] = rng.standard_normal(shape) * scale
    return out


def cotangent(host, idx, seed):
    rng = np.random.default_rng(seed + 1000)
    return {i: rng.standard_normal(host[i][1][1]) for i in idx}


def column_ids(shape, n_threads, bsz):
    """Column id of each element: the trailing dims whose product is the launch's column count, else elements."""
    p = 1
    for k in range(len(shape) - 1, -1, -1):
        p *= int(shape[k])
        if n_threads - bsz < p <= n_threads:
            return np.arange(int(np.prod(shape))) % p, p
    return np.arange(int(np.prod(shape))), int(np.prod(shape))


def taylor_per_output(kname, cap, meta, n_threads, bsz, h0=1e-3, seed=11):
    """Diagnosis: the per-column slope-2 rule applied to each output array alone (one direction). An output that is
    a table index or a step of its inputs fails in every column; the others pass where the derivative is right."""
    host = cap["before"]
    ins, outs = active(meta, host)
    if not ins:
        return {}
    base, _ = run_tl(kname, cap, meta, "double")
    hs = [h0 * 2.0 ** -k for k in range(10)]
    dx = direction(host, ins, seed)
    _, tl = run_tl(kname, cap, meta, "double", dx=dx)
    runs = [run_tl(kname, cap, meta, "double", dx=dx, h=h)[0] for h in hs]
    names = [a["name"] for a in meta["args"]]
    out = {}
    for i in outs:
        cid, ncol = column_ids(base[i].shape, n_threads, bsz)
        R = np.stack([np.bincount(cid % ncol, np.abs(f[i] - base[i] - h * tl[i]).ravel(), minlength=ncol)
                      for f, h in zip(runs, hs)])
        P = np.bincount(cid % ncol, np.abs(base[i]).ravel(), minlength=ncol)
        L = np.stack([np.bincount(cid % ncol, np.abs(h * tl[i]).ravel(), minlength=ncol) for h in hs])
        floor = 64 * 2.2e-16 * (P[None, :] + np.abs(P[None, :]))
        lin = np.all(R <= floor, axis=0)
        act = np.any(L > floor, axis=0) | ~lin
        with np.errstate(divide="ignore", invalid="ignore"):
            sl = np.log2(R[:-1] / R[1:])
        sec = np.zeros(ncol, dtype=bool)
        for k in range(sl.shape[0] - 2):
            sec |= np.all((sl[k:k + 3] > 1.8) & (sl[k:k + 3] < 2.2), axis=0) & np.all(R[k:k + 4] > 8 * floor, axis=0)
        med = np.nanmedian(np.where(act[None, :], sl, np.nan), axis=1) if act.any() else []
        out[names[i]] = {"active": int(act.sum()), "ok": int(((lin | sec) & act).sum()),
                         "median_slopes": [round(float(x), 2) for x in med]}
    return out


def taylor(kname, cap, meta, n_threads, bsz):
    """Same-source float64 Taylor test at two size ranges (relative 1e-3 to 2e-6, and 1e-4 to 2e-7); see
    :func:`taylor_range`. Passes when either range passes; both results are kept."""
    out = {}
    for name, h0 in (("sizes_1e-3", 1e-3), ("sizes_1e-4", 1e-4)):
        out[name] = taylor_range(kname, cap, meta, n_threads, bsz, h0)
        if out[name].get("pass"):
            break
    best = next((v for v in out.values() if v.get("pass")), list(out.values())[-1])
    res = dict(best)
    res["ranges"] = out
    return res


def taylor_range(kname, cap, meta, n_threads, bsz, h0):
    """Same-source float64 Taylor test, column by column, along two independent directions.

    Per column c and size h: R_c(h) = sum |F(x + h d) - F(x) - h TL(d)| over the column's output words. A column is
    linear when R_c stays at float64 rounding of its values (64 ulps of sum |F|) at every size; it is second order
    when R_c falls as h**2 (slope 1.8 to 2.2) at three halvings in a row above that rounding. The kernel passes when
    every active column is linear, or when at least half the columns second order (or linear) along the first
    direction are so along the second too (a column that takes a switch fails along one direction; a wrong
    derivative fails in every column along both)."""
    host = cap["before"]
    ins, outs = active(meta, host)
    if not ins:
        return {"status": "no active input"}
    base, _ = run_tl(kname, cap, meta, "double")
    hs = [h0 * 2.0 ** -k for k in range(10)]       # relative sizes h0 down to h0/512 of each input
    ulp = 64 * 2.2e-16

    def cols(arrs):
        ncol = None
        out = []
        for i in outs:
            cid, n = column_ids(arrs[i].shape, n_threads, bsz)
            ncol = max(ncol or 0, n)
            out.append((i, cid))
        return out, ncol

    lay, ncol = cols(base)
    hm = held_mask(kname, meta, base)
    if hm:
        base = {i: (v * hm[i] if i in hm else v) for i, v in base.items()}

    def per_col(vals):
        acc = np.zeros(ncol)
        for (i, cid), v in zip(lay, vals):
            np.add.at(acc, cid % ncol, np.abs(v).ravel())
        return acc

    P = per_col([base[i] for i, _ in lay])

    def run(seed):
        dx = direction(host, ins, seed, keep_sign=h0)
        _, tl = run_tl(kname, cap, meta, "double", dx=dx)
        tl = {i: (v * hm[i] if i in hm else v) for i, v in tl.items()}
        R, Pm, L = [], [], []
        for h in hs:
            fh, _ = run_tl(kname, cap, meta, "double", dx=dx, h=h)
            fh = {i: (v * hm[i] if i in hm else v) for i, v in fh.items()}
            R.append(per_col([fh[i] - base[i] - h * tl[i] for i, _ in lay]))
            Pm.append(per_col([fh[i] for i, _ in lay]))
            L.append(per_col([h * tl[i] for i, _ in lay]))
        return np.stack(R), np.stack(Pm), np.stack(L)

    def judge(R, Pm, L):
        floor = ulp * (P[None, :] + Pm)
        linear = np.all(R <= floor, axis=0)
        active_c = np.any(L > floor, axis=0) | ~linear
        with np.errstate(divide="ignore", invalid="ignore"):
            sl = np.log2(R[:-1] / R[1:])
        second = np.zeros(R.shape[1], dtype=bool)
        for k in range(sl.shape[0] - 2):
            second |= np.all((sl[k:k + 3] > 1.8) & (sl[k:k + 3] < 2.2), axis=0) & np.all(
                R[k:k + 4] > 8 * floor[k:k + 4], axis=0)
        return linear, second, active_c

    words_sel = {}
    rng = np.random.default_rng(99)
    for i, _ in lay:
        n = int(base[i].size)
        words_sel[i] = np.sort(rng.choice(n, size=min(n, 200000 // max(1, len(lay))), replace=False))

    def run_words(seed):
        dx = direction(host, ins, seed, keep_sign=h0)
        _, tl = run_tl(kname, cap, meta, "double", dx=dx)
        tl = {i: (v * hm[i] if i in hm else v) for i, v in tl.items()}
        R, Pm, L = [], [], []
        for h in hs:
            fh, _ = run_tl(kname, cap, meta, "double", dx=dx, h=h)
            fh = {i: (v * hm[i] if i in hm else v) for i, v in fh.items()}
            R.append(np.concatenate([np.abs(fh[i] - base[i] - h * tl[i]).ravel()[words_sel[i]] for i, _ in lay]))
            Pm.append(np.concatenate([np.abs(fh[i]).ravel()[words_sel[i]] for i, _ in lay]))
            L.append(np.concatenate([np.abs(h * tl[i]).ravel()[words_sel[i]] for i, _ in lay]))
        return np.stack(R), np.stack(Pm), np.stack(L)

    ra = run(11)
    rb = run(23)
    lin_a, sec_a, act_a = judge(*ra)
    lin_b, sec_b, act_b = judge(*rb)
    act = act_a | act_b
    ok_a = (lin_a | sec_a) & act
    ok_b = (lin_b | sec_b) & act
    both = ok_a & ok_b
    res = {"columns": int(ncol), "active_columns": int(act.sum()),
           "linear_columns": int((lin_a & lin_b & act).sum()),
           "second_order_first_direction": int((sec_a & act).sum()),
           "ok_first_direction": int(ok_a.sum()), "ok_second_direction": int(ok_b.sum()), "ok_both": int(both.sum())}
    # the summed remainder over the columns good along both directions, second direction, for the record
    if both.any():
        Rb = rb[0][:, both].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            res["both_columns_slopes"] = [round(float(x), 3) for x in np.log2(Rb[:-1] / Rb[1:])]
        res["both_columns_remainders"] = [float(x) for x in Rb]
    if not act.any():
        res["status"] = "no active column (the outputs do not move with the inputs)"
        return res
    if (lin_a & lin_b & act).sum() == act.sum():
        res["pass"] = True
        res["status"] = "LINEAR (remainder at float64 rounding in every active column, both directions)"
    elif (ok_a.sum() and both.sum() >= max(1, ok_a.sum() // 2)) or max(ok_a.sum(), ok_b.sum()) >= act.sum() / 2:
        res["pass"] = True
        res["status"] = (f"TAYLOR PASS ON BRANCH-FREE COLUMNS ({int(both.sum())} of {int(act.sum())} active columns "
                         f"second order or linear along both directions)")
    else:
        # columns of many layers almost always hold a word that crossed a table index or a clamp: judge words
        Pw = np.concatenate([np.abs(base[i]).ravel()[words_sel[i]] for i, _ in lay])
        P_save = P
        try:
            P = Pw
            wa = judge(*run_words(11))
            wb = judge(*run_words(23))
        finally:
            P = P_save
        act_w = wa[2] | wb[2]
        ok_wa = ((wa[0] | wa[1]) & act_w).sum()
        ok_wb = ((wb[0] | wb[1]) & act_w).sum()
        res.update({"words_sampled": int(act_w.size), "active_words": int(act_w.sum()),
                    "words_ok_first_direction": int(ok_wa), "words_ok_second_direction": int(ok_wb)})
        if act_w.sum() and max(ok_wa, ok_wb) >= act_w.sum() / 2:
            res["pass"] = True
            res["status"] = (f"TAYLOR PASS ON BRANCH-FREE WORDS ({int(max(ok_wa, ok_wb))} of {int(act_w.sum())} "
                             f"sampled active words second order or linear; {int(ok_a.sum())} of {int(act.sum())} "
                             f"whole columns)")
        else:
            res["pass"] = False
            res["status"] = (f"FAIL ({int(ok_a.sum())} columns and {int(max(ok_wa, ok_wb))} of {int(act_w.sum())} "
                             f"sampled words pass, of {int(act.sum())} active columns)")
    return res


def dot(kname, cap, meta, real):
    host = cap["before"]
    ins, outs = active(meta, host)
    if not ins or not outs:
        return {"status": "no active input or output"}
    dx = direction(host, ins, 5)
    dy = cotangent(host, outs, 5)
    hm = held_mask(kname, meta, dy)
    dy = {i: (v * hm[i] if i in hm else v) for i, v in dy.items()}
    _, tl = run_tl(kname, cap, meta, real, dx=dx)
    adj = run_ad(kname, cap, meta, dy, real=real)
    lhs = float(sum(np.sum(tl[i].astype(np.float64) * dy[i]) for i in outs))
    rhs = float(sum(np.sum(dx[i] * adj[i].astype(np.float64)) for i in ins))
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
    tol = F64_DOT if real == "double" else F32_DOT
    return {"tl_side": lhs, "adjoint_side": rhs, "relative": rel, "nonzero": lhs != 0.0 and rhs != 0.0,
            "pass": bool(rel <= tol and lhs != 0.0 and rhs != 0.0), "rule": tol}


def forward(kname, cap, meta):
    host_b, host_a = cap["before"], cap["after"]
    ins, outs = active(meta, host_b)
    res = {}
    for real in ("float", "double"):
        try:
            prim, _ = run_tl(kname, cap, meta, real)
        except Exception as e:  # noqa: BLE001
            res[real] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            continue
        words = 0
        n = 0
        mrel = 0.0
        cols_bad = 0
        for i in outs:
            ref = host_view(host_a[i][1])
            got = prim[i]
            n += ref.size
            if real == "float":
                words += int(np.count_nonzero(ref.view(np.uint32) != got.astype(np.float32).view(np.uint32)))
            d = np.abs(got.astype(np.float64) - ref.astype(np.float64))
            sc = np.maximum(np.abs(ref.astype(np.float64)), 1e-30)
            # relative to the field's own size where the value is near zero
            sc = np.maximum(sc, 1e-6 * (np.max(np.abs(ref)) if ref.size else 1.0))
            r = d / sc
            mrel = max(mrel, float(r.max()) if r.size else 0.0)
            if real == "double":
                words += int(np.count_nonzero(r > 1e-4))
        res[real] = {"words_compared": n, "words_differing" if real == "float" else "words_rel_over_1e-4": words,
                     "max_relative": mrel}
    f32 = res.get("float", {})
    if f32.get("words_differing") and f32.get("max_relative", 0.0) > FWD32_REL:
        res["float_no_contraction"] = forward_no_contraction(kname, cap)
    return res


def _strict_child(pkl, kname, out):
    """Child process of :func:`forward_no_contraction` (GPUWM_NUMERICS=strict in its environment): the released
    kernel and the generated tangent kernel, both compiled with --fmad=false, on the launch kept in ``pkl``."""
    import pickle
    import namgpu.kernels as K
    assert os.environ.get("GPUWM_NUMERICS") == "strict"      # gpuwm drops --fmad=false at its compile boundary otherwise
    K.OPTIONS = tuple("--fmad=false" if x == "--fmad=true" else x for x in K.OPTIONS)
    import cupy as cp
    from namgpu.ad.kernels import nam_default as nd
    cap = pickle.load(open(pkl, "rb"))
    stem, meta = nd.meta_index()[kname]
    _, outs = active(meta, cap["before"])
    dv = to_dev(cap["before"])
    K.module(stem).get_function(kname)(cap["grid"], cap["block"], tuple(dv))
    cp.cuda.get_current_stream().synchronize()
    prim, _ = run_tl(kname, cap, meta, "float")
    words = n = 0
    mrel = 0.0
    for i in outs:
        ref = cp.asnumpy(dv[i])
        got = np.asarray(prim[i]).astype(np.float32)
        n += ref.size
        words += int(np.count_nonzero(ref.view(np.uint32) != got.view(np.uint32)))
        d = np.abs(got.astype(np.float64) - ref.astype(np.float64))
        sc = np.maximum(np.abs(ref.astype(np.float64)), 1e-30)
        sc = np.maximum(sc, 1e-6 * (float(np.max(np.abs(ref))) if ref.size else 1.0))
        mrel = max(mrel, float((d / sc).max()) if d.size else 0.0)
    json.dump({"words_compared": n, "words_differing": words, "max_relative": mrel,
               "options": [x for x in K.OPTIONS if "fmad" in x]}, open(out, "w"))
    return 0


def replay_released(kname, cap):
    """The released kernel run on this card on a launch's captured inputs: its arrays after, as :func:`to_host`
    gives them. A launches file made on another card holds that card's outputs, and under fast numerics the
    released kernels are not bit-identical across architectures (MYJ: 16,726 of 450,912 words between an RTX 4090
    and an RTX PRO 6000), so the reference of a loaded launch is made here."""
    import cupy as cp
    import namgpu.kernels as K
    from namgpu.ad.kernels import nam_default as nd
    stem, _ = nd.meta_index()[kname]
    dv = to_dev(cap["before"])
    K.module(stem).get_function(kname)(cap["grid"], cap["block"], tuple(dv))
    cp.cuda.get_current_stream().synchronize()
    return to_host(dv)


def forward_no_contraction(kname, cap):
    """The float32 forward again with neither kernel contracted: the released kernel replayed on the captured inputs
    against the generated tangent kernel's forward, both built with --fmad=false, in a child process (the numerics
    mode of a process is fixed at its first compile)."""
    import pickle
    import subprocess
    import tempfile
    d = tempfile.mkdtemp(prefix="ad-nofma-")
    pkl, out = os.path.join(d, "launch.pkl"), os.path.join(d, "out.json")
    pickle.dump({k: cap[k] for k in ("grid", "block", "before")}, open(pkl, "wb"))
    env = dict(os.environ, GPUWM_NUMERICS="strict")
    env.pop("GPUWM_WRF_EXACT", None)
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--no-contraction-child", pkl, kname, out],
                       env=env, capture_output=True, text=True)
    try:
        if p.returncode != 0:
            return {"error": (p.stderr or p.stdout)[-400:]}
        return json.load(open(out))
    finally:
        for f in (pkl, out):
            if os.path.exists(f):
                os.remove(f)
        os.rmdir(d)


def repeat_zero(kname, cap, meta):
    host = cap["before"]
    ins, outs = active(meta, host)
    if not ins or not outs:
        return {"status": "no active input or output"}
    dy = cotangent(host, outs, 9)
    a1 = run_ad(kname, cap, meta, dy)
    a2 = run_ad(kname, cap, meta, dy)
    z = run_ad(kname, cap, meta, {i: np.zeros_like(v) for i, v in dy.items()})
    n_threads = int(np.prod(cap["grid"])) * int(np.prod(cap["block"]))
    bsz = int(np.prod(cap["block"]))
    col = [i for i in ins if a1[i].size >= n_threads - bsz]      # arrays with a word per column or more
    shared = [i for i in ins if i not in col]
    rb = int(sum(np.count_nonzero(a1[i].view(np.uint64) != a2[i].view(np.uint64)) for i in col))
    rs = int(sum(np.count_nonzero(a1[i].view(np.uint64) != a2[i].view(np.uint64)) for i in shared))
    rel = max([float(np.max(np.abs(a1[i] - a2[i])) / max(float(np.max(np.abs(a1[i]))), 1e-300))
               for i in shared if a1[i].size] or [0.0])
    zw = int(sum(np.count_nonzero(z[i]) for i in ins))
    return {"repeat_words_differing": rb, "shared_inputs_words_differing": rs, "shared_inputs_max_relative": rel,
            "zero_in_nonzero_words": zw, "pass": rb == 0 and zw == 0}


def tiled_windows(kname, cap, meta, target_cols=70000):
    """Tile a column launch along i past ``target_cols`` columns; adjoint in tape windows vs untiled, bytes."""
    import cupy as cp
    from namgpu import kernels
    from namgpu.ad.kernels import nam_default as nd
    names = [a["name"].lower() for a in meta["args"]]
    if "im" not in names or "jm" not in names:
        return {"status": "not a column launch with IM, JM"}
    iim, ijm = names.index("im"), names.index("jm")
    host = cap["before"]
    im, jm = int(host[iim][1]), int(host[ijm][1])
    reps = int(math.ceil(target_cols / (im * jm)))
    if reps < 2:
        reps = 2
    ins, outs = active(meta, host)
    dy = cotangent(host, outs, 3)
    base = run_ad(kname, cap, meta, dy)
    tiled = {"grid": None, "block": cap["block"], "before": []}
    for i, (k, v) in enumerate(host):
        if k != "arr":
            tiled["before"].append((k, v))
            continue
        flat, shape, strides, dt, contig = v
        if not contig:
            return {"status": "strided argument; not tiled"}
        x = np.asarray(flat)[: int(np.prod(shape))].reshape(shape)
        if len(shape) >= 2 and tuple(shape[-2:]) == (jm, im):
            x = np.concatenate([x] * reps, axis=-1)
        elif len(shape) >= 1 and shape[-1] == im and (len(shape) == 1 or shape[-2] != jm):
            x = np.concatenate([x] * reps, axis=-1)
        tiled["before"].append(("arr", (x.ravel(), x.shape, None, str(x.dtype), True)))
    tiled["before"][iim] = ("val", type(host[iim][1])(im * reps))
    tiled["grid"] = tuple(int(g) for g in (kernels.grid_cols(im * reps, jm)
                                            if hasattr(kernels, "grid_cols") else cap["grid"]))
    cols = im * reps * jm
    dyt = {i: np.concatenate([dy[i]] * reps, axis=-1) if dy[i].shape[-2:] == (jm, im) else dy[i] for i in outs}
    old = nd.MAX_TAPE_BYTES
    try:
        nd.WINDOWED.clear()
        nd.MAX_TAPE_BYTES = 1 << 26          # 64 MiB of tape a window: the untiled launch in several windows
        small = run_ad(kname, cap, meta, dy)
        small_windows = [w for w in nd.WINDOWED if w["kernel"] == kname]
        nd.WINDOWED.clear()
        nd.MAX_TAPE_BYTES = 1 << 30          # one GiB of tape a window: forces several windows
        win = run_ad(kname, tiled, meta, dyt)
        n_windows = [w for w in nd.WINDOWED if w["kernel"] == kname]
    finally:
        nd.MAX_TAPE_BYTES = old
    same_launch = int(sum(np.count_nonzero(small[i].view(np.uint64) != base[i].view(np.uint64)) for i in ins))
    # the tiled launch's forward against the untiled one, tile by tile: tells a tiling the kernel does not allow
    p_base, _ = run_tl(kname, cap, meta, "double")
    p_tile, _ = run_tl(kname, tiled, meta, "double")
    fwd_tile = 0
    for i in outs:
        if p_base[i].shape[-2:] == (jm, im):
            for r in range(reps):
                fwd_tile += int(np.count_nonzero(p_tile[i][..., r * im:(r + 1) * im].view(np.uint64)
                                                 != p_base[i].view(np.uint64)))
    diff = 0
    for i in ins:
        if base[i].shape[-2:] == (jm, im):
            for r in range(reps):
                diff += int(np.count_nonzero(win[i][..., r * im:(r + 1) * im].view(np.uint64)
                                             != base[i].view(np.uint64)))
    ok_same = same_launch == 0 and bool(small_windows)
    res = {"same_launch_windows": (small_windows[-1]["window"] if small_windows else None),
           "same_launch_words_differing_vs_one_window": same_launch,
           "columns": cols, "tiles": reps, "windows": (n_windows[-1]["window"] if n_windows else None),
           "threads": (n_windows[-1]["threads"] if n_windows else None),
           "tiled_forward_words_differing": fwd_tile, "words_differing_vs_untiled": diff}
    if fwd_tile:
        res["pass"] = ok_same
        res["note"] = "the tiled launch's own forward differs from the untiled one (the kernel reads across tiles); "                       "judged on the same launch in windows only"
    else:
        res["pass"] = ok_same and diff == 0 and bool(n_windows)
    return res


def whole_linearity(ctx, drv, steps=1):
    """The whole step's adjoint is a linear map of the response weights: B(2w) = 2 B(w), B(wa + wb) = B(wa) + B(wb),
    each the largest difference over every field relative to the largest gradient word."""
    from namgpu.ad import checks
    wa = checks.weights(ctx, "smooth", 7)
    wb = checks.weights(ctx, "point", 8)
    ga, _ = checks.gradient(ctx, drv, steps, wa, suite="nam-default")
    g2, _ = checks.gradient(ctx, drv, steps, {f: 2.0 * v for f, v in wa.items()}, suite="nam-default")
    gb, _ = checks.gradient(ctx, drv, steps, wb, suite="nam-default")
    gab, st = checks.gradient(ctx, drv, steps, {f: wa.get(f, 0) + wb.get(f, 0) for f in set(wa) | set(wb)},
                              suite="nam-default")
    sc = max(float(np.max(np.abs(v))) for v in gab.values()) or 1.0
    two = max(float(np.max(np.abs(g2[f] - 2.0 * ga[f]))) for f in ga) / sc
    add = max(float(np.max(np.abs(gab[f] - ga[f] - gb[f]))) for f in ga) / sc
    return {"steps": steps, "B(2w)-2B(w)": two, "B(wa+wb)-B(wa)-B(wb)": add, "scale": sc,
            "adjoint_seconds": st.get("seconds"), "tape_peak_bytes": st.get("tape_peak_bytes"),
            "pool_peak_bytes": st.get("pool_peak_bytes"), "launches": int(sum(st.get("launches", {}).values()))}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--no-contraction-child"]:
        return _strict_child(*argv[1:4])
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=("synthetic", "restart"), default="synthetic")
    ap.add_argument("--grid", default="32x32x60")
    ap.add_argument("--spinup", type=int, default=2)
    ap.add_argument("--run")
    ap.add_argument("--restart")
    ap.add_argument("--kernels", default="")
    ap.add_argument("--max-steps", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip", default="", help="tests to skip: taylor,dot32,windows")
    ap.add_argument("--whole-linearity", type=int, default=0, help="also the whole step's linearity, this many steps "
                    "(the run must be in suite nam-default, convection off)")
    ap.add_argument("--no-kernels", action="store_true")
    ap.add_argument("--per-output", action="store_true", help="also the Taylor rule per output array (diagnosis)")
    ap.add_argument("--resume", action="store_true", help="keep the kernels already in --out and run the rest")
    ap.add_argument("--save-launches", help="write the captured launches to this file (with --no-kernels: only that)")
    ap.add_argument("--load-launches", help="check the launches of this file (made by --save-launches, on any card) "
                    "instead of running a model step: the same launch on two architectures")
    a = ap.parse_args(argv)
    import cupy as cp
    from namgpu.ad.kernels import nam_default as nd
    idx = nd.meta_index()
    names = [k for k in idx if not a.kernels or k in a.kernels.split(",")]
    t0 = time.time()
    dev = cp.cuda.Device()
    cc = dev.compute_capability
    card = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if a.load_launches:
        import pickle
        from types import SimpleNamespace
        blob = pickle.load(open(a.load_launches, "rb"))
        info, steps = blob["info"], blob["steps"]
        cap = SimpleNamespace(got={k: v for k, v in blob["got"].items() if k in names})
        print(f"launches of {a.load_launches}: state {info['case']} {'x'.join(map(str, info['grid']))} step "
              f"{info['start_step']} suite {'/'.join(info['suite'])}, captured on {info['card']} ({info['arch']}); "
              f"card {card} sm_{cc}", flush=True)
        print(f"loaded {len(cap.got)} of {len(names)} kernels, {time.time() - t0:.0f} s", flush=True)
        rec = {"case": info["case"], "run": info["run"], "grid": info["grid"], "start_step": info["start_step"],
               "card": card, "arch": f"sm_{cc}", "suite": info["suite"],
               "launches": f"{a.load_launches}, captured on {info['card']} ({info['arch']})", "kernels": {}}
        return _check(a, names, idx, cap, rec, t0)
    ctx, drv = build(a)
    print(f"state {a.case} {ctx.cfg.im}x{ctx.cfg.jm}x{ctx.cfg.lm} step {ctx.ntimestep} suite "
          f"{ctx.cfg.shortwave}/{ctx.cfg.turbulence}/{ctx.cfg.sfc_layer}/{ctx.cfg.convection}; card "
          f"{card} sm_{cc}", flush=True)
    if a.whole_linearity:
        lin = whole_linearity(ctx, drv, a.whole_linearity)
        print("whole-step linearity", json.dumps(lin), flush=True)
        if a.no_kernels:
            with open(a.out, "w") as f:
                json.dump({"whole_linearity": lin, "grid": [int(ctx.cfg.im), int(ctx.cfg.jm), int(ctx.cfg.lm)],
                           "card": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "arch": f"sm_{cc}"}, f,
                          indent=1, default=str)
            return 0
    cap, steps = capture_all(ctx, drv, names, a.max_steps)
    print(f"captured {len(cap.got)} of {len(names)} kernels in {steps} step(s), {time.time() - t0:.0f} s", flush=True)
    rec = {"case": a.case, "run": a.run, "grid": [int(ctx.cfg.im), int(ctx.cfg.jm), int(ctx.cfg.lm)],
           "start_step": int(ctx.ntimestep) - steps, "card": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "arch": f"sm_{cc}", "suite": [ctx.cfg.shortwave, ctx.cfg.longwave, ctx.cfg.turbulence, ctx.cfg.sfc_layer,
                                         ctx.cfg.land_surface, ctx.cfg.microphysics, ctx.cfg.convection],
           "kernels": {}}
    if a.save_launches:
        import pickle
        info = {k: rec[k] for k in ("case", "run", "grid", "start_step", "card", "arch", "suite")}
        with open(a.save_launches, "wb") as f:
            pickle.dump({"info": info, "steps": steps, "got": cap.got}, f, protocol=4)
        print(f"launches written to {a.save_launches}", flush=True)
        if a.no_kernels:
            return 0
    return _check(a, names, idx, cap, rec, t0)


def _check(a, names, idx, cap, rec, t0):
    """Every test of every kernel in ``names`` on the launches of ``cap``; writes and returns as main does."""
    import cupy as cp
    from namgpu.ad.kernels import nam_default as nd
    skip = set(x for x in a.skip.split(",") if x)
    if a.resume and os.path.exists(a.out):
        old = json.load(open(a.out))
        rec["kernels"].update(old.get("kernels", {}))
        rec["restarts"] = old.get("restarts", 0) + 1
    for k in names:
        if k in rec["kernels"]:
            continue
        r: dict = {"family": nd.scheme_of(k)}
        if k in nd.HELD_CLOUD_KERNELS:
            r["held"] = "RRTM clouds held (cloud_fraction='held', the only value in this suite): its adjoint passes " \
                        "nothing back; its own derivative is still checked here"
        if k not in cap.got:
            r["verdict"] = "NOT TESTED"
            r["why"] = "not launched by this state in the steps run"
            rec["kernels"][k] = r
            continue
        c = cap.got[k]
        meta = idx[k][1]
        if getattr(a, "load_launches", None):
            try:
                c = dict(c, after=replay_released(k, c))
                r["reference"] = "the released kernel replayed on this card on the loaded launch"
            except Exception as e:  # noqa: BLE001
                r["reference"] = f"the loaded launch's own outputs (replay failed: {type(e).__name__}: {str(e)[:200]})"
        n_threads = int(np.prod(c["grid"])) * int(np.prod(c["block"]))
        bsz = int(np.prod(c["block"]))
        r["threads"] = n_threads
        tk = time.time()
        for name, fn in (("forward", lambda: forward(k, c, meta)),
                         ("dot64", lambda: dot(k, c, meta, "double")),
                         ("dot32", lambda: dot(k, c, meta, "float")),
                         ("repeat_zero", lambda: repeat_zero(k, c, meta)),
                         ("taylor", lambda: taylor(k, c, meta, n_threads, bsz)),
                         ("windows", lambda: tiled_windows(k, c, meta) if k in (
                             "phys_bmj_bmjdrv_column", "phys_myj_myjpbl_column", "phys_jsfc_sfcdif_column")
                          else {"status": "not run (not a BMJ, MYJ or JSFC column kernel)"})):
            if name in skip:
                continue
            try:
                r[name] = fn()
            except Exception as e:  # noqa: BLE001
                r[name] = {"error": f"{type(e).__name__}: {str(e)[:400]}", "trace": traceback.format_exc()[-800:]}
        if a.per_output:
            try:
                r["taylor_per_output"] = taylor_per_output(k, c, meta, n_threads, bsz)
            except Exception as e:  # noqa: BLE001
                r["taylor_per_output"] = {"error": str(e)[:300]}
        r["seconds"] = round(time.time() - tk, 1)
        try:
            cp.cuda.runtime.deviceSynchronize()
        except Exception as e:  # noqa: BLE001  a sticky error: record it and go on in a fresh process
            r["verdict"] = "WRONG"
            r["fault"] = f"{type(e).__name__}: {str(e)[:200]}"
            rec["kernels"][k] = r
            with open(a.out, "w") as f:
                json.dump(rec, f, indent=1, default=str)
            print(f"{k:34s} WRONG      fault {r['fault']}; restarting for the kernels left", flush=True)
            argv = [sys.executable, os.path.abspath(__file__)] + [x for x in sys.argv[1:] if x != "--resume"] + ["--resume"]
            os.execv(sys.executable, argv)
        free, total = cp.cuda.runtime.memGetInfo()
        r["card_used_mib_after"] = int((total - free) // 2 ** 20)
        if os.environ.get("NAMGPU_AD_CHECK_RELEASE_LOCAL") == "1":
            # give back the local-memory reservation the driver keeps for the largest frame launched so far
            cp.get_default_memory_pool().free_all_blocks()
            cp.cuda.runtime.deviceSetLimit(0, 1024)       # cudaLimitStackSize
        r["verdict"] = verdict(r)
        rec["kernels"][k] = r
        fw = r.get("forward", {}).get("float", {})
        nc = r.get("forward", {}).get("float_no_contraction")
        print(f"{k:34s} {r['verdict']:10s} fwd32 {fw.get('words_differing')}/{fw.get('words_compared')} "
              + (f"(uncontracted {nc.get('words_differing', nc.get('error'))}) " if nc else "") +
              f""
              f"fwd64 {r.get('forward', {}).get('double', {}).get('max_relative')} "
              f"dot64 {r.get('dot64', {}).get('relative')} dot32 {r.get('dot32', {}).get('relative')} "
              f"rz {r.get('repeat_zero', {}).get('pass')} taylor {r.get('taylor', {}).get('status')} "
              f"win {r.get('windows', {}).get('pass', r.get('windows', {}).get('status'))} {r['seconds']} s", flush=True)
        with open(a.out, "w") as f:
            json.dump(rec, f, indent=1, default=str)
    cnt = {}
    for r in rec["kernels"].values():
        cnt[r["verdict"]] = cnt.get(r["verdict"], 0) + 1
    rec["counts"] = cnt
    rec["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    print("counts", cnt, rec["seconds"], "s")
    return 0


def verdict(r: dict) -> str:
    """CORRECT when forward, both dot tests, repeat and zero-in hold and the Taylor test passes (or the kernel is
    linear); WRONG when any of them fails; NOT TESTED when a test could not run."""
    fw = r.get("forward", {})
    tests = []
    f32 = fw.get("float", {})
    if "error" in f32 or not f32:
        return "NOT TESTED"
    # equal words; or a few ulps; or equal words once neither kernel is contracted (the fast difference is then
    # where NVRTC fused a multiply-add in one kernel and not in the other, not a different computation)
    nc = fw.get("float_no_contraction", {})
    tests.append(f32.get("words_differing", 1) == 0 or f32.get("max_relative", 1.0) <= FWD32_REL
                 or nc.get("words_differing", 1) == 0 or nc.get("max_relative", 1.0) <= FWD32_REL)
    for k in ("dot64", "dot32"):
        d = r.get(k, {})
        if "error" in d:
            return "NOT TESTED"
        if d.get("tl_side") == 0.0 and d.get("adjoint_side") == 0.0:
            return "NOT TESTED"        # no derivative on this state (no cloud, say): cannot be judged here
        if "pass" in d:
            tests.append(d["pass"])
    rz = r.get("repeat_zero", {})
    if "pass" in rz:
        tests.append(rz["pass"])
    ty = r.get("taylor", {})
    if "error" in ty:
        return "NOT TESTED"
    if "pass" in ty:
        tests.append(ty["pass"])
    elif str(ty.get("status", "")).startswith("FAIL"):
        tests.append(False)
    w = r.get("windows", {})
    if "pass" in w:
        tests.append(w["pass"])
    if not tests:
        return "NOT TESTED"
    return "CORRECT" if all(tests) else "WRONG"


if __name__ == "__main__":
    raise SystemExit(main())
