# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# RRTMG radiation: Copyright (c) 2002-2020, Atmospheric and Environmental Research, Inc. (AER).
# BSD-3-Clause; see NOTICE. NCEP's modifications (NMMB RRTM package, NAM nam.v4.2.11) are US
# Government work (NOAA/NCEP/EMC). The WOOF-NAM port of this file is Apache-2.0.
"""sw-seam: the scheme calls inside swrad (cldprop, setcoef, taumol, taumol16..29, spcvrtc) on one chunk of
day columns, glued.

NOAA / NCEP NAM (nam.v4.2.11, 83df4e13c1), phys/radsw_main_nmmb.f:1003-1110 (the swrad call sequence),
3107-3383 (taumol: sfluxzen and the band dispatch) and 3384-4767 (taumol16..29). NCEP's modifications are US Government work, RRTMG code AER BSD-3-Clause (see NOTICE);
each unit's kernel keeps the NOAA/AER header as its notice. This module has no kernel of its own: it moves
arrays between the swrad chunk scratch and the layouts the band units were written in.

phys-rrtm-sw-swrad holds ONE canonical chunk scratch ch (phys_rrtm_sw_swrad.chunk_scratch): per day column
t (0..nc-1, column cstart + t of the device day list), radsw internal layer order (index 0 = the LOWEST
layer, CONTRACT section 1 SW exception):
    pavel .. forfrac [nc, nlay]; colamt [nc, nlay, 6]; taug, taur [nc, nlay, 112]; tauae, taucw .. [nc, nlay, 14];
    fxupc .. [nc, nlp1, 14]; laytrop, cosz1, zcf1, ftoauc .. [nc]; albbm, sfbmc .. [nc, 2]; sfluxzen [nc, 112].
The units that already read ch directly (setcoef, taumol16, 19, 20, 22: run_chunk, gated on the device
SW_NDAY) are called as they are. Every other unit takes the CONTRACT layout [.., NLAY, JM, IM]; here JM = 1
and IM = nc, so the per-chunk copies are layer-major [.., nlay, 1, nc] and the outputs are scattered back
to ch planes NSnn + g (Fortran taug(:, k, NSnn + g)).

Columns past the device day count (cstart + t >= SW_NDAY) are not written by swrad_post. The ungated units
still run over them, so their layer-major index inputs are made safe first (jp = jt = jt1 = indself =
indfor = 1, laytrop = nlay, so every index stays inside the k-tables and the per-chunk MINVAL(laytrop) of
taumol23/25/28 is the minimum over live columns only).

Declared divergence (as the band units' own headers state): MINVAL(laytrop) groups. The Fortran takes it
over each CHK = 8 day-column tile; taumol23 does that here, taumol25 and taumol28 take it over the chunk.
Not bitwise; the per-column result differs only in layers between the two minima.

Batched windows (rrtm_call.BATCH_KEY): rrtm-call may run B consecutive radiation row windows as one batch (one
launch set over all their rows, so the column kernels fill the card instead of 7,632-column grids). The groups
above stay those of each column's own window: window_kmins builds, per day column, the CHK-group minimum
(taumol19, taumol23) and the window minimum (taumol25, taumol28) over its owning window's day run, exactly what
a launch of that window alone computes (kernels/rrtm_sw_kmin_windows.cu). So the radiation output does not
depend on the batch size. Without a batch (B = 1) nothing here changes.
"""
from __future__ import annotations

import numpy as np

NGPTSW = 112
NBDSW = 14
MAXGAS = 6
CHK = 8
# NS16..NS29 (radsw_param_nmmb.f:170-177), 0-based first plane of each band.
NS = {16: 0, 17: 6, 18: 18, 19: 26, 20: 34, 21: 44, 22: 54, 23: 56, 24: 66, 25: 74, 26: 80, 27: 86,
      28: 94, 29: 100}
NG = {16: 6, 17: 12, 18: 8, 19: 8, 20: 10, 21: 10, 22: 2, 23: 10, 24: 8, 25: 6, 26: 6, 27: 8, 28: 6, 29: 12}

KMIN8_KEY = "sw_seam:kmin8"     # per day column: MINVAL(laytrop) of its CHK group in its own window (batched)
KMINW_KEY = "sw_seam:kminw"     # per day column: MINVAL(laytrop) over its own window's day columns (batched)
BATCH_KEY = "rrtm_call:batch"   # rrtm_call: the batch's window geometry (device arrays), batched calls only
_INT_MAX = int(np.iinfo(np.int32).max)

_F2 = ("colmol", "fac00", "fac01", "fac10", "fac11", "selffac", "selffrac", "forfac", "forfrac")
_I2 = ("jp", "jt", "jt1", "indself", "indfor")
KEY_L = "sw_seam:layer_major"

PM_KEY = "sw_seam:pm_fast"


def _use_pm_fast() -> bool:
    from namgpu import kernels
    from namgpu.state import fit_on
    return kernels.fast_kernels() and kernels.LAUNCH_HOOK is None and not fit_on()


def _pm_bufs(ctx, nlay: int, nc: int) -> dict:
    import cupy as cp
    buf = ctx.tables.get(PM_KEY)
    if buf is None or buf["nlay"] != nlay or buf["nc"] != nc:
        buf = {
            "nlay": nlay, "nc": nc,
            "tg": cp.zeros((NGPTSW, nlay, 1, nc), dtype=cp.float32),
            "tr": cp.zeros((NGPTSW, nlay, 1, nc), dtype=cp.float32),
            "taucw": cp.empty((NBDSW, nlay, 1, nc), dtype=cp.float32),
            "ssacw": cp.empty((NBDSW, nlay, 1, nc), dtype=cp.float32),
            "asycw": cp.empty((NBDSW, nlay, 1, nc), dtype=cp.float32),
            "tauae": cp.empty((NBDSW, nlay, 1, nc), dtype=cp.float32),
            "ssaae": cp.empty((NBDSW, nlay, 1, nc), dtype=cp.float32),
            "asyae": cp.empty((NBDSW, nlay, 1, nc), dtype=cp.float32),
            "cldfrc": cp.empty((nlay, 1, nc), dtype=cp.float32),
            "dummy": cp.empty((1,), dtype=cp.float32),
            "taur1": cp.empty((nlay, 1, nc), dtype=cp.float32),
            "kmin1": cp.zeros((1,), dtype=cp.int32),
            "gs": None,
            "spcvrtc_out": None,
            "L": {
                **{n: cp.empty((nlay, 1, nc), dtype=cp.float32) for n in _F2},
                **{n: cp.empty((nlay, 1, nc), dtype=cp.int32) for n in _I2},
                "colamt": cp.empty((MAXGAS, nlay, 1, nc), dtype=cp.float32),
                "laytrop": cp.empty((1, nc), dtype=cp.int32),
                "nlay": nlay, "nc": nc,
            },
        }
        ctx.tables[PM_KEY] = buf
    return buf



def _mod(name):
    import importlib
    return importlib.import_module(f"namgpu.physics.rrtm.{name}")


#: With the fast kernels (on by default from 0.3.2; NAMGPU_FAST_KERNELS=0 is off): launch spcvrtc once per spectral band (14 launches) in place of
#: once per g-point (112). Each column still visits its band's g-points in the original order through the same
#: single-g-point routine, so the fluxes are the same bits (tests/test_sw_band_gpu.py); off (the default) the launches
#: are the released ones. Never with a launch hook set (namgpu.ad recording a step): the band kernel is not seen by the hook, so a
#: recorded step keeps the per-g-point launches it records.
def _packed_depths(tg, tr):
    """(tg, tr) for the per-band spcvrtc launch with the fast kernels on and no launch hook set, else None."""
    from namgpu import kernels
    if not kernels.fast_kernels() or kernels.LAUNCH_HOOK is not None:
        return None
    return tg, tr


def _tab(ctx, key, loader):
    t = ctx.tables.get(key)
    if t is None:
        t = loader()
        ctx.tables[key] = t
    return t


def _live(ctx, cstart, nc):
    """[nc] bool, True for live day columns (device compare against SW_NDAY, no host read)."""
    import cupy as cp
    return (cp.arange(nc, dtype=cp.int32) + np.int32(cstart)) < ctx.st["SW_NDAY"][0]


def layer_major(ctx, ch, cstart, nc):
    """The setcoef outputs and gas columns of ch as [nlay, 1, nc] (colamt [6, nlay, 1, nc], laytrop [1, nc]),
    dead columns made safe. Built once per chunk, after setcoef."""
    import cupy as cp
    nlay = int(ch["pavel"].shape[1])
    if _use_pm_fast():
        from namgpu import kernels
        buf = _pm_bufs(ctx, nlay, nc)
        L = buf["L"]
        k = kernels.get("rrtm_sw_transpose", "rrtm_sw_layer_major_fused")
        grid = ((nc + 127) // 128, nlay, 1)
        with ctx.stream:
            k(grid, (128, 1, 1), (
                np.int32(nc), np.int32(nlay), np.int32(cstart), ctx.st["SW_NDAY"],
                *(ch[n] for n in _F2), *(ch[n] for n in _I2), ch["colamt"], ch["laytrop"],
                *(L[n] for n in _F2), *(L[n] for n in _I2), L["colamt"], L["laytrop"],
            ))
        ctx.tables[KEY_L] = L
        return L
    L = {}
    live = _live(ctx, cstart, nc)
    for n in _F2:
        L[n] = cp.ascontiguousarray(ch[n].T).reshape(nlay, 1, nc)
    for n in _I2:
        L[n] = cp.ascontiguousarray(cp.where(live[None, :], ch[n].T, cp.int32(1))).reshape(nlay, 1, nc)
    L["colamt"] = cp.ascontiguousarray(ch["colamt"].transpose(2, 1, 0)).reshape(MAXGAS, nlay, 1, nc)
    L["laytrop"] = cp.ascontiguousarray(cp.where(live, ch["laytrop"], cp.int32(nlay))).reshape(1, nc)
    L["nlay"], L["nc"], L["live"] = nlay, nc, live
    ctx.tables[KEY_L] = L
    return L


def _put(ch, band, taug, taur):
    """Scatter band planes taug [ng, nlay, 1, nc] (taur the same, or [nlay, 1, nc] shared by every g)."""
    ns, ng = NS[band], NG[band]
    nlay, nc = ch["taug"].shape[1], ch["taug"].shape[0]
    g = taug.reshape(ng, nlay, nc).transpose(2, 1, 0)
    ch["taug"][:, :, ns:ns + ng] = g
    if taur.size == nlay * nc:                                # one Rayleigh plane for the band
        ch["taur"][:, :, ns:ns + ng] = taur.reshape(nlay, nc).T[:, :, None]
    else:
        ch["taur"][:, :, ns:ns + ng] = taur.reshape(ng, nlay, nc).transpose(2, 1, 0)


# --- cldprop (radsw_main_nmmb.f:1003-1006, cloudy columns: the kernel gates zcf1 > 0) ----------------------
def cldprop(ctx, ch, cstart, nc):
    import cupy as cp
    from namgpu import kernels
    m = _mod("phys_rrtm_sw_cldprop")
    nlay = int(ch["pavel"].shape[1])
    tab = m.tables(ctx)
    lm = lambda n: cp.ascontiguousarray(ch[n].T).reshape(nlay, 1, nc)   # noqa: E731
    cf1 = cp.ascontiguousarray(ch["zcf1"]).reshape(1, nc)
    pm = _use_pm_fast()
    if pm:
        buf = _pm_bufs(ctx, nlay, nc)
        taucw, ssacw, asycw, cldfrc, dummy = buf["taucw"], buf["ssacw"], buf["asycw"], buf["cldfrc"], buf["dummy"]
    else:
        taucw = cp.empty((NBDSW, nlay, 1, nc), dtype=cp.float32)
        ssacw = cp.empty_like(taucw)
        asycw = cp.empty_like(taucw)
        cldfrc = cp.empty((nlay, 1, nc), dtype=cp.float32)
        dummy = cp.empty(1, dtype=cp.float32)
    k = kernels.get(m.UNIT, m.KERNEL)
    with ctx.stream:
        k(kernels.grid_cols(nc, 1), kernels.BLOCK_COL,
          (lm("cfrac"), lm("cliqp"), lm("reliq"), lm("cicep"), lm("reice"),
           lm("cdat1"), lm("cdat2"), lm("cdat3"), lm("cdat4"), cf1,
           tab["extliq1"], tab["ssaliq1"], tab["asyliq1"],
           tab["extice2"], tab["ssaice2"], tab["asyice2"],
           tab["extice3"], tab["ssaice3"], tab["asyice3"],
           taucw, ssacw, asycw, cldfrc, dummy,
           np.int32(nlay), np.int32(1), np.int32(3), np.int32(0), np.int32(nc), np.int32(1)))
        if not pm:
            for n, a in (("taucw", taucw), ("ssacw", ssacw), ("asycw", asycw)):
                ch[n][...] = a.reshape(NBDSW, nlay, nc).transpose(2, 1, 0)
            ch["cldfrc"][...] = cldfrc.reshape(nlay, nc).T


def window_kmins(ctx, ch, cstart, nc):
    """Batched windows only: KMIN8_KEY and KMINW_KEY per day column (see the module docstring). Device only."""
    import cupy as cp
    from namgpu import kernels
    geom = ctx.tables.get(BATCH_KEY)
    if geom is None:
        for k in (KMIN8_KEY, KMINW_KEY):
            if dict.__contains__(ctx.tables, k):
                dict.__delitem__(ctx.tables, k)
        return
    if cstart != 0:
        raise RuntimeError(f"sw-seam: batched windows need one SW chunk per batch (cstart {cstart})")
    nlay = int(ch["pavel"].shape[1])
    st = ctx.st
    im = int(ctx.grid.im)
    lt = ch["laytrop"][:nc]
    nwin = int(geom["nwin"])
    kwin = cp.full((nwin,), _INT_MAX, dtype=cp.int32)
    k8 = cp.empty((nc,), dtype=cp.int32)
    kw = cp.empty((nc,), dtype=cp.int32)
    grid = kernels.grid_cols(nc, 1)
    kernels.get("rrtm_sw_kmin_windows", "rrtm_sw_kmin_win")(grid, kernels.BLOCK_COL, (
        lt, st["SW_NDAY"], st["SW_CSUM"], geom["win_r0"], geom["win_r1"],
        np.int32(nwin), np.int32(im), np.int32(nc), kwin))
    kernels.get("rrtm_sw_kmin_windows", "rrtm_sw_kmin_cols")(grid, kernels.BLOCK_COL, (
        lt, st["SW_IDXDAY"], st["SW_NDAY"], st["SW_CSUM"], geom["win_r0"], geom["win_r1"],
        geom["row_owner"], kwin, np.int32(im), np.int32(nc), np.int32(nlay), np.int32(CHK), k8, kw))
    ctx.tables[KMIN8_KEY] = k8
    ctx.tables[KMINW_KEY] = kw


# --- taumol: sfluxzen (radsw_main_nmmb.f:3240-3330) ---------------------------------------------------------
def taumol(ctx, ch, cstart, nc):
    import cupy as cp
    with ctx.stream:
        L = layer_major(ctx, ch, cstart, nc)
        window_kmins(ctx, ch, cstart, nc)        # after setcoef (laytrop), before the band units read it
        sfl = _mod("phys_rrtm_sw_table_sflux")
        sfl.run(ctx)
        p = sfl.PREFIX
        tm = _mod("phys_rrtm_sw_taumol")
        sz = cp.empty((NGPTSW, 1, nc), dtype=cp.float32)
        tm.taumol_sfluxzen(L["colamt"], L["jp"], L["laytrop"], ctx.tables[p + "sfluxref01"],
                           ctx.tables[p + "sfluxref02"], ctx.tables[p + "sfluxref03"], sz, stream=ctx.stream)
        ch["sfluxzen"][...] = sz.reshape(NGPTSW, nc).T


def _inp(L, names):
    return {n: L[n] for n in names}


_ALL = ("colamt",) + _F2 + _I2 + ("laytrop",)


def band17(ctx, ch, cstart, nc):
    m = _mod("phys_rrtm_sw_taumol17")
    L = ctx.tables[KEY_L]
    if _use_pm_fast():
        buf = _pm_bufs(ctx, L["nlay"], nc)
        ns, ng = NS[17], NG[17]
        out = {"taug17": buf["tg"][ns:ns + ng], "taur17": buf["tr"][ns:ns + ng]}
        m.taumol17(_inp(L, _ALL), _tab(ctx, m.KGB_KEY, m.load_kgb17), out, L["nlay"], 1, nc, stream=ctx.stream)
        return
    out = m.alloc_outputs(L["nlay"], 1, nc)
    m.taumol17(_inp(L, _ALL), _tab(ctx, m.KGB_KEY, m.load_kgb17), out, L["nlay"], 1, nc, stream=ctx.stream)
    with ctx.stream:
        _put(ch, 17, out["taug17"], out["taur17"])


def band18(ctx, ch, cstart, nc):
    m = _mod("phys_rrtm_sw_taumol18")
    L = ctx.tables[KEY_L]
    if _use_pm_fast():
        buf = _pm_bufs(ctx, L["nlay"], nc)
        ns, ng = NS[18], NG[18]
        out = {"taug": buf["tg"][ns:ns + ng], "taur": buf["taur1"]}
        m.taumol18(_inp(L, _ALL), _tab(ctx, m.TAB_KEY, m.load_tables), out, stream=ctx.stream)
        with ctx.stream:
            buf["tr"][ns:ns + ng] = buf["taur1"][None]
        return
    out = m.alloc_outputs(L["nlay"], 1, nc)
    m.taumol18(_inp(L, _ALL), _tab(ctx, m.TAB_KEY, m.load_tables), out, stream=ctx.stream)
    with ctx.stream:
        _put(ch, 18, out["taug"], out["taur"])


def _band_plane0(b):
    def f(ctx, ch, cstart, nc):
        m = _mod(f"phys_rrtm_sw_taumol{b}")
        L = ctx.tables[KEY_L]
        if _use_pm_fast():
            buf = _pm_bufs(ctx, L["nlay"], nc)
            ns, ng = NS[b], NG[b]
            out = {"taug": buf["tg"][ns:ns + ng], "taur": buf["tr"][ns:ns + ng]}
            getattr(m, f"taumol{b}")(_inp(L, _ALL), out, _tab(ctx, m.TAB_KEY, m.load_tables), plane0=0,
                                     stream=ctx.stream)
            return
        out = m.alloc_outputs(L["nlay"], 1, nc)
        getattr(m, f"taumol{b}")(_inp(L, _ALL), out, _tab(ctx, m.TAB_KEY, m.load_tables), plane0=0,
                                 stream=ctx.stream)
        with ctx.stream:
            _put(ch, b, out["taug"], out["taur"])
    return f


def band23(ctx, ch, cstart, nc):
    import cupy as cp
    m = _mod("phys_rrtm_sw_taumol23")
    L = ctx.tables[KEY_L]
    nlay = L["nlay"]
    k8 = ctx.tables.get(KMIN8_KEY) if dict.__contains__(ctx.tables, KMIN8_KEY) else None
    pm = _use_pm_fast()
    with ctx.stream:
        if pm:
            buf = _pm_bufs(ctx, nlay, nc)
            ns, ng = NS[23], NG[23]
            out = {"taug": buf["tg"][ns:ns + ng].reshape(ng, nlay, nc),
                   "taur": buf["tr"][ns:ns + ng].reshape(ng, nlay, nc)}
            out["taug"].fill(0)
            out["taur"].fill(0)
        else:
            out = {"taug": cp.zeros((NG[23], nlay, nc), dtype=cp.float32),
                   "taur": cp.zeros((NG[23], nlay, nc), dtype=cp.float32)}
        if k8 is None:
            tpr = -(-nc // CHK)
            lt = cp.pad(L["laytrop"], ((0, 0), (0, tpr * CHK - nc)), constant_values=_INT_MAX)
            kmin = cp.ascontiguousarray(lt.reshape(1, tpr, CHK).min(axis=2).astype(cp.int32).ravel())
    if k8 is None:
        m.taumol23_chunk(_inp(L, _ALL), _tab(ctx, m.TAB_KEY, m.load_tables), kmin, out, 0, nc, nlay, 1, nc, tpr,
                         stream=ctx.stream)
    else:
        # batched windows: the same flat layout seen as nc rows of one column, so the kernel's tile of a column
        # (row * tiles_per_row + i / CHK with i = 0, tiles_per_row = 1) is the column itself: kmin = k8[column]
        m.taumol23_chunk(_inp(L, _ALL), _tab(ctx, m.TAB_KEY, m.load_tables), k8[:nc], out, 0, nc, nlay, nc, 1, 1,
                         stream=ctx.stream)
    if not pm:
        with ctx.stream:
            _put(ch, 23, out["taug"], out["taur"])


def band24(ctx, ch, cstart, nc):
    m = _mod("phys_rrtm_sw_taumol24")
    L = ctx.tables[KEY_L]
    nlay = L["nlay"]
    if _use_pm_fast():
        buf = _pm_bufs(ctx, nlay, nc)
        out = {"taug": buf["tg"], "taur": buf["tr"]}
        m.taumol24(_inp(L, _ALL), out, _tab(ctx, m.TAB_KEY, m.load_tables), stream=ctx.stream)
        return
    out = m.alloc_outputs(nlay, 1, nc)                        # all 112 planes; band 24 writes 66..73
    m.taumol24(_inp(L, _ALL), out, _tab(ctx, m.TAB_KEY, m.load_tables), stream=ctx.stream)
    ns, ng = NS[24], NG[24]
    with ctx.stream:
        _put(ch, 24, out["taug"][ns:ns + ng], out["taur"][ns:ns + ng])


def band25(ctx, ch, cstart, nc):
    import cupy as cp
    m = _mod("phys_rrtm_sw_taumol25")
    L = ctx.tables[KEY_L]
    kw = ctx.tables.get(KMINW_KEY) if dict.__contains__(ctx.tables, KMINW_KEY) else None
    if _use_pm_fast():
        buf = _pm_bufs(ctx, L["nlay"], nc)
        ns, ng = NS[25], NG[25]
        out = {"taug": buf["tg"][ns:ns + ng], "taur": buf["tr"][ns:ns + ng]}
        m.taumol25(_inp(L, _ALL), out, _tab(ctx, m.TAB_KEY, m.load_tables), buf["kmin1"], stream=ctx.stream,
                   kmin_col=None if kw is None else kw[:nc])
        return
    out = m.alloc_outputs(L["nlay"], 1, nc)
    kmin = cp.zeros((1,), dtype=cp.int32)
    m.taumol25(_inp(L, _ALL), out, _tab(ctx, m.TAB_KEY, m.load_tables), kmin, stream=ctx.stream,
               kmin_col=None if kw is None else kw[:nc])
    with ctx.stream:
        _put(ch, 25, out["taug"], out["taur"])


def band26(ctx, ch, cstart, nc):
    m = _mod("phys_rrtm_sw_taumol26")
    L = ctx.tables[KEY_L]
    if _use_pm_fast():
        buf = _pm_bufs(ctx, L["nlay"], nc)
        ns, ng = NS[26], NG[26]
        out = {"taug26": buf["tg"][ns:ns + ng], "taur26": buf["tr"][ns:ns + ng]}
        m.taumol26({"colmol": L["colmol"]}, _tab(ctx, m.TAB_KEY, m.load_tables), out, stream=ctx.stream)
        return
    out = m.alloc_outputs(L["nlay"], 1, nc)
    m.taumol26({"colmol": L["colmol"]}, _tab(ctx, m.TAB_KEY, m.load_tables), out, stream=ctx.stream)
    with ctx.stream:
        _put(ch, 26, out["taug26"], out["taur26"])


def band28(ctx, ch, cstart, nc):
    m = _mod("phys_rrtm_sw_taumol28")
    L = ctx.tables[KEY_L]
    kw = ctx.tables.get(KMINW_KEY) if dict.__contains__(ctx.tables, KMINW_KEY) else None
    if _use_pm_fast():
        buf = _pm_bufs(ctx, L["nlay"], nc)
        ns, ng = NS[28], NG[28]
        out = {"taug": buf["tg"][ns:ns + ng], "taur": buf["tr"][ns:ns + ng]}
        m.taumol28(_inp(L, _ALL), out, _tab(ctx, m.TAB_KEY, m.load_tables), stream=ctx.stream,
                   kmin_col=None if kw is None else kw[:nc])
        return
    out = m.alloc_outputs(L["nlay"], 1, nc)
    m.taumol28(_inp(L, _ALL), out, _tab(ctx, m.TAB_KEY, m.load_tables), stream=ctx.stream,
               kmin_col=None if kw is None else kw[:nc])
    with ctx.stream:
        _put(ch, 28, out["taug"], out["taur"])


def band29(ctx, ch, cstart, nc):
    """id0/id1 of band 29 (nspa = nspb = 1, radsw_main_nmmb.f:3246-3256) are built here, as the dispatcher."""
    import cupy as cp
    m = _mod("phys_rrtm_sw_taumol29")
    L = ctx.tables[KEY_L]
    nlay = L["nlay"]
    with ctx.stream:
        k1 = cp.arange(1, nlay + 1, dtype=cp.int32).reshape(nlay, 1, 1)
        low = k1 <= L["laytrop"][None]
        jp, jt, jt1 = L["jp"], L["jt"], L["jt1"]
        id0 = cp.where(low, (jp - 1) * 5 + (jt - 1), (jp - 13) * 5 + (jt - 1)).astype(cp.int32)
        id1 = cp.where(low, jp * 5 + (jt1 - 1), (jp - 12) * 5 + (jt1 - 1)).astype(cp.int32)
        inp = _inp(L, _ALL)
        inp["id0"], inp["id1"] = cp.ascontiguousarray(id0), cp.ascontiguousarray(id1)
    if _use_pm_fast():
        buf = _pm_bufs(ctx, nlay, nc)
        ns, ng = NS[29], NG[29]
        out = {"taug29": buf["tg"][ns:ns + ng], "taur29": buf["taur1"]}
        m.taumol29(inp, _tab(ctx, m.TAB_KEY, m.load_tables), out, stream=ctx.stream)
        with ctx.stream:
            buf["tr"][ns:ns + ng] = buf["taur1"][None]
        return
    out = m.alloc_outputs(nlay, 1, nc)
    m.taumol29(inp, _tab(ctx, m.TAB_KEY, m.load_tables), out, stream=ctx.stream)
    with ctx.stream:
        _put(ch, 29, out["taug29"], out["taur29"])


def _plane_major(a):
    """Return contiguous [plane, level, 1, column] optics from the SW chunk [column, level, plane].

    Default: CuPy's copy of the transposed view, as before. With the fast kernels (the default): one launch of
    kernels/rrtm_sw_transpose.cu, a 32 x 33 shared-memory tile that moves the raw 32-bit words, so the result is
    the same words. Strided, non-float32 or narrow (< 32 column) inputs, and namgpu.ad recordings, keep the copy."""
    import cupy as cp
    from namgpu import kernels

    nc, nlay, nplanes = a.shape
    shape = (nplanes, nlay, 1, nc)
    if (not kernels.fast_kernels() or kernels.LAUNCH_HOOK is not None or not a.flags.c_contiguous
            or a.dtype != cp.float32 or nc < 32 or (nc + 31) // 32 > 65535 or nlay > 65535):
        return cp.ascontiguousarray(a.transpose(2, 1, 0)).reshape(shape)
    out = cp.empty(shape, dtype=a.dtype)
    grid = ((nplanes + 31) // 32, (nc + 31) // 32, nlay)
    kernels.get("rrtm_sw_transpose", "rrtm_sw_transpose")(
        grid, (32, 8, 1), (a, out, np.int32(nc), np.int32(nlay), np.int32(nplanes)))
    return out


# --- spcvrtc (radsw_main_nmmb.f:1079-1085, isubcsw <= 0) ----------------------------------------------------
def spcvrtc(ctx, ch, cstart, nc):
    import cupy as cp
    from namgpu import kernels
    m = _mod("phys_rrtm_sw_spcvrtc")
    nlay = int(ch["pavel"].shape[1])
    nlp1 = nlay + 1
    pm = _use_pm_fast()
    with ctx.stream:
        v1 = lambda n: ch[n].reshape(1, nc) if ch[n].flags.c_contiguous else cp.ascontiguousarray(ch[n]).reshape(1, nc)  # noqa: E731
        exp_tbl = ctx.tables.get("rrtm_sw_exp_tbl")
        if exp_tbl is None:
            exp_tbl = cp.asarray(m.build_exp_tbl())
            ctx.tables["rrtm_sw_exp_tbl"] = exp_tbl
        if pm:
            buf = _pm_bufs(ctx, nlay, nc)
            inp = {"cosz": v1("cosz1"), "sntz": v1("sntz1"), "ssolar": v1("ssolar"), "cf1": v1("zcf1"),
                   "cf0": v1("zcf0"),
                   "albbm": cp.ascontiguousarray(ch["albbm"].T).reshape(2, 1, nc),
                   "albdf": cp.ascontiguousarray(ch["albdf"].T).reshape(2, 1, nc),
                   "cldfrc": buf["cldfrc"]}
            # bands 16, 19, 20, 22 write directly to buf["tg"]/buf["tr"] when _use_pm_fast().
            tg, tr = buf["tg"], buf["tr"]
            opt = {"tauae": buf["tauae"], "ssaae": buf["ssaae"],
                   "asyae": buf["asyae"],
                   "taucw": buf["taucw"], "ssacw": buf["ssacw"], "asycw": buf["asycw"]}
            sz = cp.ascontiguousarray(ch["sfluxzen"].T).reshape(NGPTSW, 1, nc)
            if buf["spcvrtc_out"] is None:
                buf["spcvrtc_out"] = m.alloc_outputs(nlay, 1, nc)
            out = buf["spcvrtc_out"]
            from namgpu.physics.rrtm import sw_spcvrtc_bands as swb
            need_gs = swb.scratch_floats(1, nc)
            if buf["gs"] is None or buf["gs"].size < need_gs:
                buf["gs"] = cp.empty((need_gs,), dtype=cp.float32)
            swb.run(inp, out, tg, tr, opt, exp_tbl, sz, gs=buf["gs"], stream=ctx.stream)
            kernels.get("rrtm_sw_transpose", "rrtm_sw_untranspose_flux4")(
                (1, (nc + 31) // 32, nlp1), (32, 8, 1),
                (out["fxupc"], out["fxdnc"], out["fxup0"], out["fxdn0"],
                 ch["fxupc"], ch["fxdnc"], ch["fxup0"], ch["fxdn0"],
                 np.int32(nc), np.int32(nlp1), np.int32(NBDSW)))
            for n in ("ftoauc", "ftoau0", "ftoadc", "fsfcuc", "fsfcu0", "fsfcdc", "fsfcd0", "suvbfc", "suvbf0"):
                ch[n][...] = out[n].reshape(nc)
            for n in ("sfbmc", "sfdfc", "sfbm0", "sfdf0"):
                ch[n][...] = out[n].reshape(2, nc).T
            return
        inp = {"cosz": v1("cosz1"), "sntz": v1("sntz1"), "ssolar": v1("ssolar"), "cf1": v1("zcf1"),
               "cf0": v1("zcf0"),
               "albbm": cp.ascontiguousarray(ch["albbm"].T).reshape(2, 1, nc),
               "albdf": cp.ascontiguousarray(ch["albdf"].T).reshape(2, 1, nc),
               "cldfrc": cp.ascontiguousarray(ch["cldfrc"].T).reshape(nlay, 1, nc)}
        tg = _plane_major(ch["taug"])
        tr = _plane_major(ch["taur"])
        opt = {n: _plane_major(ch[n])
               for n in ("tauae", "ssaae", "asyae", "taucw", "ssacw", "asycw")}
        sz = cp.ascontiguousarray(ch["sfluxzen"].T).reshape(NGPTSW, 1, nc)
        out = m.alloc_outputs(nlay, 1, nc)
    if _packed_depths(tg, tr) is not None:
        # the fast kernels (the default): the 14 bands side by side in one launch, the released words
        # (sw_spcvrtc_bands; tests/test_sw_spcvrtc_bands_gpu.py)
        from namgpu.physics.rrtm import sw_spcvrtc_bands as swb
        swb.run(inp, out, tg, tr, opt, exp_tbl, sz, stream=ctx.stream)
    else:
        m.spcvrtc(inp, out, lambda jg: (tg[jg - 1], tr[jg - 1]), lambda ib: {n: a[ib - 1] for n, a in opt.items()},
                  exp_tbl, sz, stream=ctx.stream)
    with ctx.stream:
        for n in ("fxupc", "fxdnc", "fxup0", "fxdn0"):
            ch[n][...] = out[n].reshape(NBDSW, nlp1, nc).transpose(2, 1, 0)
        for n in ("ftoauc", "ftoau0", "ftoadc", "fsfcuc", "fsfcu0", "fsfcdc", "fsfcd0", "suvbfc", "suvbf0"):
            ch[n][...] = out[n].reshape(nc)
        for n in ("sfbmc", "sfdfc", "sfbm0", "sfdf0"):
            ch[n][...] = out[n].reshape(2, nc).T


# Seam module -> adapter, for the units that take the CONTRACT layout (no run_chunk of their own).
ADAPTERS = {
    "namgpu.physics.rrtm.phys_rrtm_sw_cldprop": cldprop,
    "namgpu.physics.rrtm.phys_rrtm_sw_taumol": taumol,
    "namgpu.physics.rrtm.phys_rrtm_sw_taumol17": band17,
    "namgpu.physics.rrtm.phys_rrtm_sw_taumol18": band18,
    "namgpu.physics.rrtm.phys_rrtm_sw_taumol21": _band_plane0(21),
    "namgpu.physics.rrtm.phys_rrtm_sw_taumol23": band23,
    "namgpu.physics.rrtm.phys_rrtm_sw_taumol24": band24,
    "namgpu.physics.rrtm.phys_rrtm_sw_taumol25": band25,
    "namgpu.physics.rrtm.phys_rrtm_sw_taumol26": band26,
    "namgpu.physics.rrtm.phys_rrtm_sw_taumol27": _band_plane0(27),
    "namgpu.physics.rrtm.phys_rrtm_sw_taumol28": band28,
    "namgpu.physics.rrtm.phys_rrtm_sw_taumol29": band29,
    "namgpu.physics.rrtm.phys_rrtm_sw_spcvrtc": spcvrtc,
}
