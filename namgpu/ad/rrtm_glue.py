"""Recording the Python glue between the RRTM kernels of the NAM default suite (experimental; ``suite="nam-default"``).

The RRTM radiation unit moves data between its kernels from Python (chunk pulls and write-backs, the pressure
prologue, the long-wave band and seam copies, the short-wave layer-major copies). While a default-suite session
records a step, :func:`install` wraps those glue functions so that each copy is put on the session's launch tape,
with a copy of what it overwrites, and reversed in order with the kernels. :func:`uninstall` puts every wrapped
function back; the session calls it when it detaches. When no session records, each wrapper calls the released
function unchanged. A forecast that never imports ``namgpu.ad`` never sees any of this.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import cupy as cp
import numpy as np

#: filled by namgpu.ad.session while a default-suite session is attached
STATE: dict = {"recording": False, "tape": None, "mem_map": None, "kernel_counts": {}}
_UNDO: list = []


def _set(obj, name, value):
    _UNDO.append(("attr", obj, name, getattr(obj, name)))
    setattr(obj, name, value)


def _setitem(d, key, value):
    _UNDO.append(("item", d, key, d.get(key, _MISSING)))
    d[key] = value


class _Missing:
    pass


_MISSING = _Missing()


def uninstall() -> None:
    """Put back every function :func:`install` wrapped (last wrapped, first restored)."""
    while _UNDO:
        kind, obj, name, old = _UNDO.pop()
        if kind == "attr":
            setattr(obj, name, old)
        elif old is _MISSING:
            obj.pop(name, None)
        else:
            obj[name] = old


def installed() -> bool:
    return bool(_UNDO)


def _get_state():
    return STATE


def _snap_arrays(tape, mem_map, arrs) -> list[int]:
    """Snapshot GPU buffers prior to in-place CuPy overwrite (deduplicated by ptr)."""
    sids: list[int] = []
    seen: set[int] = set()
    for a in arrs:
        if not isinstance(a, cp.ndarray) or a.size == 0:
            continue
        if a.dtype.kind == "f":
            mem_map.ensure_base(a)
        else:
            mem_map._pinned_mems[int(a.data.mem.ptr)] = a.data.mem
        if a.flags.c_contiguous:
            ptr, nbytes = int(a.data.ptr), int(a.nbytes)
        else:
            ptr, nbytes = int(a.data.mem.ptr), int(a.data.mem.size)
        if ptr not in seen and nbytes > 0:
            seen.add(ptr)
            sids.append(tape.snapshot_before_write(ptr, nbytes))
    return sids


def _record_linear_copy(
    name: str,
    dst: cp.ndarray,
    src: cp.ndarray,
    inv_transform,
    snapshot_ids: list[int] | None = None,
):
    st = _get_state()
    if not st["recording"]:
        return
    if dst.dtype.kind != "f" or src.dtype.kind != "f":
        if snapshot_ids:
            st["tape"].record_op(name, lambda: None, snapshot_ids=snapshot_ids, auto_restore=True)
        return
    if (
        int(dst.data.ptr) == int(src.data.ptr)
        and dst.nbytes == src.nbytes
        and dst.flags.c_contiguous
        and src.flags.c_contiguous
    ):
        if snapshot_ids:
            st["tape"].record_op(name, lambda: None, snapshot_ids=snapshot_ids, auto_restore=True)
        return
    tape = st["tape"]
    mem_map = st["mem_map"]
    if hasattr(mem_map, "static_ptrs"):
        mem_map.static_ptrs.discard(int(dst.data.mem.ptr))
        mem_map.static_ptrs.discard(int(src.data.mem.ptr))
    mem_map.ensure_base(src)
    mem_map.ensure_base(dst)
    st["kernel_counts"][name] = st["kernel_counts"].get(name, 0) + 1
    refs = [dst, src]

    def _rev():
        try:
            d, s = refs[0], refs[1]
            adj_d = mem_map.get_adj_view(d)
            adj_s = mem_map.get_adj_view(s)
            if adj_d is None:
                return
            if adj_s is not None:
                adj_s[...] += inv_transform(adj_d)
            adj_d.fill(0.0)
        finally:
            refs.clear()

    sids = snapshot_ids or []
    tape.record_op(name, _rev, snapshot_ids=sids, auto_restore=bool(sids))


def _record_slice_copy(
    name: str,
    dst_parent: cp.ndarray,
    dst_slc,
    src_parent: cp.ndarray,
    src_slc,
    inv_transform=None,
    snapshot_ids: list[int] | None = None,
):
    st = _get_state()
    if not st["recording"]:
        return
    if dst_parent.dtype.kind != "f" or src_parent.dtype.kind != "f":
        if snapshot_ids:
            st["tape"].record_op(name, lambda: None, snapshot_ids=snapshot_ids, auto_restore=True)
        return
    tape = st["tape"]
    mem_map = st["mem_map"]
    if hasattr(mem_map, "static_ptrs"):
        mem_map.static_ptrs.discard(int(dst_parent.data.mem.ptr))
        mem_map.static_ptrs.discard(int(src_parent.data.mem.ptr))
    mem_map.ensure_base(dst_parent)
    mem_map.ensure_base(src_parent)
    st["kernel_counts"][name] = st["kernel_counts"].get(name, 0) + 1
    refs = [dst_parent, src_parent]

    def _rev():
        try:
            dp, sp = refs[0], refs[1]
            adj_d = mem_map.get_adj_view(dp)
            adj_s = mem_map.get_adj_view(sp)
            if adj_d is None:
                return
            g = adj_d[dst_slc]
            if adj_s is not None:
                g_s = inv_transform(g) if inv_transform is not None else g
                adj_s[src_slc] += g_s
            adj_d[dst_slc] = 0.0
        finally:
            refs.clear()

    sids = snapshot_ids or []
    tape.record_op(name, _rev, snapshot_ids=sids, auto_restore=bool(sids))


def install() -> None:
    """Install lightweight recording hooks on namgpu.physics.rrtm glue functions."""
    if _UNDO:
        return

    from namgpu.physics.rrtm import (
        lw_core,
        phys_rrtm_dayparts,
        phys_rrtm_grrad_clouds,
        phys_rrtm_grrad_setup,
        phys_rrtm_sw_swrad,
        rrtm_chunk,
        sw_seam,
    )

    _orig_cs_get = rrtm_chunk.ChunkState.get
    _orig_cs_wb = rrtm_chunk.ChunkState.writeback
    _orig_cs_begin = rrtm_chunk.ChunkState.begin

    def _hook_cs_get(self, name):
        st = _get_state()
        was_live = (name in self.local) or (name in self.live)
        sids: list[int] = []
        if st["recording"] and not was_live and name in self.bufs:
            sids = _snap_arrays(st["tape"], st["mem_map"], [self.bufs[name]])
        res = _orig_cs_get(self, name)
        if st["recording"] and not was_live and name in self.live and name in self.parent.fields:
            parent_a = self.parent.fields[name]
            if isinstance(parent_a, cp.ndarray):
                w0, w1 = int(self.w0), int(self.w1)
                _record_slice_copy(
                    "rrtm_chunk_pull",
                    res, (Ellipsis,),
                    parent_a, (Ellipsis, slice(w0, w1), slice(None)),
                    snapshot_ids=sids,
                )
        elif sids:
            st["tape"].record_op("rrtm_chunk_pull_restore", lambda: None, snapshot_ids=sids, auto_restore=True)
        return res

    _RRTM_WRITTEN_PARENT_FIELDS = frozenset({
        "RSWTT", "RLWTT", "RSWIN", "RSWOUT", "RSWINC", "RSWTOA",
        "RLWIN", "RLWTOA", "SIGT4", "CLDFRA", "CFRACL", "CFRACM", "CFRACH",
        "ACFRST", "ACFRCV", "CZMEAN", "CZEN", "NCFRST", "NCFRCV",
        "CLDS", "MTOP", "MBOT", "CLDCOV", "FLUXR", "P_PHY",
    })

    def _hook_cs_wb(self, a, b):
        st = _get_state()
        if not st["recording"]:
            return _orig_cs_wb(self, a, b)
        la, lb = int(a) - int(self.w0), int(b) - int(self.w0)
        a_i, b_i = int(a), int(b)
        live_names = list(self.live)
        bufs_snap = {n: self.bufs[n] for n in live_names if n in self.bufs}
        tape = st["tape"]
        mem_map = st["mem_map"]
        # Chunks write disjoint [a:b] slices of parent arrays. Only snapshot modified RRTM
        # outputs ONCE (at chunk 0, w0 == 0) so ops prior to rrtm_call see pre-RRTM parent state.
        per_name_sids: dict[str, list[int]] = {}
        if int(self.w0) == 0:
            seen_p: set[int] = set()
            for n in live_names:
                if n not in _RRTM_WRITTEN_PARENT_FIELDS:
                    continue
                p_arr = self.parent.fields.get(n)
                if isinstance(p_arr, cp.ndarray) and p_arr.size > 0:
                    bp = int(p_arr.data.ptr)
                    if bp not in seen_p:
                        seen_p.add(bp)
                        per_name_sids[n] = _snap_arrays(tape, mem_map, [p_arr])
        res = _orig_cs_wb(self, a, b)
        for n in live_names:
            p_arr = self.parent.fields.get(n)
            c_arr = bufs_snap.get(n)
            sids = per_name_sids.get(n, [])
            if isinstance(p_arr, cp.ndarray) and isinstance(c_arr, cp.ndarray):
                _record_slice_copy(
                    "rrtm_chunk_writeback",
                    p_arr, (Ellipsis, slice(a_i, b_i), slice(None)),
                    c_arr, (Ellipsis, slice(la, lb), slice(None)),
                    snapshot_ids=sids,
                )
        return res

    def _hook_cs_begin(self, w0, w1, grid):
        res = _orig_cs_begin(self, w0, w1, grid)
        st = _get_state()
        if st["recording"] and int(w0) == 0:
            pf = self.parent.fields
            if "P_PHY" in pf and "PD" in pf and "SGML2" in pf:
                ppy = pf["P_PHY"]
                pd = pf["PD"]
                sgml2 = pf["SGML2"]
                tape = st["tape"]
                mem_map = st["mem_map"]
                if hasattr(mem_map, "static_ptrs"):
                    mem_map.static_ptrs.discard(int(ppy.data.mem.ptr))
                    mem_map.static_ptrs.discard(int(pd.data.mem.ptr))
                mem_map.ensure_base(ppy)
                mem_map.ensure_base(pd)
                sg2_col = cp.asarray(sgml2, dtype=cp.float64).reshape(-1, 1, 1)
                st["kernel_counts"]["rrtm_call_pphy_prologue"] = st["kernel_counts"].get("rrtm_call_pphy_prologue", 0) + 1
                refs = [ppy, pd, sg2_col]

                def _rev_pphy():
                    try:
                        p_arr, pd_arr, sg2 = refs[0], refs[1], refs[2]
                        adj_ppy = mem_map.get_adj_view(p_arr)
                        adj_pd = mem_map.get_adj_view(pd_arr)
                        if adj_ppy is None:
                            return
                        if adj_pd is not None:
                            adj_pd[...] += cp.sum(adj_ppy * sg2, axis=0)
                        adj_ppy.fill(0.0)
                    finally:
                        refs.clear()

                tape.record_op("rrtm_call_pphy_prologue", _rev_pphy, snapshot_ids=[], auto_restore=False)
        return res

    _set(rrtm_chunk.ChunkState, "get", _hook_cs_get)
    _set(rrtm_chunk.ChunkState, "writeback", _hook_cs_wb)
    _set(rrtm_chunk.ChunkState, "begin", _hook_cs_begin)

    # Hook phys_rrtm_grrad_setup.run so chunk-local P_PHY and PRSLK CuPy computations
    # (lines 103-108 of phys_rrtm_grrad_setup.py) are snapshotted & differentiated into PD.
    _orig_grrad_setup_run = phys_rrtm_grrad_setup.run
    _orig_grrad_setup_gr1 = phys_rrtm_grrad_setup._gr1

    def _hook_grrad_setup_run(ctx, **kw):
        st = _get_state()
        if not st["recording"]:
            return _orig_grrad_setup_run(ctx, **kw)
        tape = st["tape"]
        mem_map = st["mem_map"]
        cst = ctx.st
        pre_arrs = []
        for nm in ("P_PHY", "PRSLK"):
            if nm in cst.local:
                pre_arrs.append(cst.local[nm])
            elif nm in cst.bufs:
                pre_arrs.append(cst.bufs[nm])
        pre_sids = _snap_arrays(tape, mem_map, pre_arrs)
        recorded = [False]

        def _gr1_interceptor(c, s_obj, lm, jm, im, ntoz):
            if not recorded[0]:
                recorded[0] = True
                ppy = s_obj["P_PHY"]
                prslk = s_obj["PRSLK"]
                pd = s_obj["PD"]
                sgml2 = s_obj["SGML2"]
                psgml1 = c.grid.psgml1
                if hasattr(mem_map, "static_ptrs"):
                    mem_map.static_ptrs.discard(int(ppy.data.mem.ptr))
                    mem_map.static_ptrs.discard(int(prslk.data.mem.ptr))
                    mem_map.static_ptrs.discard(int(pd.data.mem.ptr))
                mem_map.ensure_base(ppy)
                mem_map.ensure_base(prslk)
                mem_map.ensure_base(pd)
                sg2_col = cp.asarray(sgml2, dtype=cp.float64).reshape(int(lm), 1, 1)
                psg1_col = cp.asarray(psgml1, dtype=cp.float64).reshape(int(lm), 1, 1)
                kappa = float(phys_rrtm_grrad_setup.CON_R / phys_rrtm_grrad_setup.CON_CP)
                st["kernel_counts"]["grrad_setup_ppy_prslk"] = st["kernel_counts"].get("grrad_setup_ppy_prslk", 0) + 1
                refs = [ppy, prslk, pd, sg2_col, psg1_col]

                def _rev_setup_p():
                    try:
                        p_arr, pk_arr, pd_arr, sg2, psg1 = refs
                        adj_pk = mem_map.get_adj_view(pk_arr)
                        adj_ppy = mem_map.get_adj_view(p_arr)
                        adj_pd = mem_map.get_adj_view(pd_arr)
                        if adj_pk is not None:
                            if adj_ppy is not None:
                                ppy64 = sg2 * pd_arr.astype(cp.float64)[None] + psg1
                                adj_ppy[...] += adj_pk * (kappa / 1.0e5) * cp.power(ppy64 / 1.0e5, kappa - 1.0)
                            adj_pk.fill(0.0)
                        if adj_ppy is not None:
                            if adj_pd is not None:
                                adj_pd[...] += cp.sum(adj_ppy * sg2, axis=0)
                            adj_ppy.fill(0.0)
                    finally:
                        refs.clear()

                tape.record_op("grrad_setup_ppy_prslk", _rev_setup_p, snapshot_ids=pre_sids, auto_restore=bool(pre_sids))
            return _orig_grrad_setup_gr1(c, s_obj, lm, jm, im, ntoz)

        phys_rrtm_grrad_setup._gr1 = _gr1_interceptor
        try:
            return _orig_grrad_setup_run(ctx, **kw)
        finally:
            phys_rrtm_grrad_setup._gr1 = _orig_grrad_setup_gr1

    _set(phys_rrtm_grrad_setup, "run", _hook_grrad_setup_run)

    # Hook phys_rrtm_dayparts.dayparts so s["scan"] (int32 cumsum) is restored across chunks.
    _orig_dayparts = phys_rrtm_dayparts.dayparts

    def _hook_dayparts(xlon, sinlat, coslat, solhr, dtswav, nrads, sol, im):
        st = _get_state()
        if not st["recording"]:
            return _orig_dayparts(xlon, sinlat, coslat, solhr, dtswav, nrads, sol, im)
        n = int(xlon.shape[0])
        jm = n // im if im > 0 else 0
        s_pre = phys_rrtm_dayparts._scratch(n, jm) if n >= 1 and im >= 1 else None
        sids = _snap_arrays(st["tape"], st["mem_map"], [s_pre["scan"]]) if s_pre is not None else []
        if sids:
            st["tape"].record_op("dayparts_scan_restore", lambda: None, snapshot_ids=sids, auto_restore=True)
        return _orig_dayparts(xlon, sinlat, coslat, solhr, dtswav, nrads, sol, im)

    _set(phys_rrtm_dayparts, "dayparts", _hook_dayparts)

    # Hook phys_rrtm_grrad_clouds._dep with pre-overwrite snapshots on clouds/CLDS/MTOP/MBOT.
    _orig_gc_dep = phys_rrtm_grrad_clouds._dep

    def _hook_gc_dep(dep, name, ctx, key, cld_fraction, clouds, dims):
        st = _get_state()
        if not st["recording"]:
            return _orig_gc_dep(dep, name, ctx, key, cld_fraction, clouds, dims)
        tape = st["tape"]
        mem_map = st["mem_map"]
        pre_sids = _snap_arrays(
            tape,
            mem_map,
            [clouds] + [ctx.st.local[k] for k in ("CLDS", "MTOP", "MBOT") if k in ctx.st.local],
        )
        res = _orig_gc_dep(dep, name, ctx, key, cld_fraction, clouds, dims)
        if isinstance(res, dict):
            if "clouds" in res and isinstance(res["clouds"], cp.ndarray):
                _record_linear_copy("rrtm_gc_clouds_copy", clouds, res["clouds"], lambda g: g, snapshot_ids=pre_sids)
                pre_sids = []
            if "clds" in res and isinstance(res["clds"], cp.ndarray) and "CLDS" in ctx.st.fields:
                _record_linear_copy("rrtm_gc_clds_copy", ctx.st.fields["CLDS"], res["clds"], lambda g: g, snapshot_ids=pre_sids)
                pre_sids = []
        if pre_sids:
            tape.record_op("rrtm_gc_restore", lambda: None, snapshot_ids=pre_sids, auto_restore=True)
        return res

    _set(phys_rrtm_grrad_clouds, "_dep", _hook_gc_dep)

    # Hook phys_rrtm_sw_swrad.run to snapshot & isolate the shared workspace ws + SW output buffers
    # BEFORE swrad zeroes them (lines 336 & 378 of phys_rrtm_sw_swrad.py).
    _orig_swrad_run = phys_rrtm_sw_swrad.run

    def _hook_swrad_run(ctx, *args, **kwargs):
        st = _get_state()
        if not st["recording"]:
            return _orig_swrad_run(ctx, *args, **kwargs)
        tape = st["tape"]
        mem_map = st["mem_map"]
        ws = rrtm_chunk.workspace(ctx)
        barrier_arrs = []
        if isinstance(ws, cp.ndarray):
            barrier_arrs.append(ws)
        for nm in ("HTSWC", "TOPFLX", "SFCFLX", "HTSWB", "HSW0", "FLXPRF", "FDNCMP"):
            if nm in ctx.st.local and isinstance(ctx.st.local[nm], cp.ndarray):
                barrier_arrs.append(ctx.st.local[nm])
        sids = _snap_arrays(tape, mem_map, barrier_arrs)
        refs = list(barrier_arrs)
        st["kernel_counts"]["swrad_entry_barrier"] = st["kernel_counts"].get("swrad_entry_barrier", 0) + 1

        def _rev_swrad_barrier():
            try:
                for arr in refs:
                    if arr.dtype.kind == "f":
                        g = mem_map.get_adj_view(arr)
                        if g is not None:
                            g.fill(0.0)
            finally:
                refs.clear()

        tape.record_op("swrad_entry_barrier", _rev_swrad_barrier, snapshot_ids=sids, auto_restore=bool(sids))
        return _orig_swrad_run(ctx, *args, **kwargs)

    _set(phys_rrtm_sw_swrad, "run", _hook_swrad_run)

    _orig_lw_seam = lw_core.seam
    _orig_lw_bands = lw_core._bands
    _orig_tautot_getter = lw_core._tautot_kernel

    def _hook_tautot_getter():
        ek = _orig_tautot_getter()

        def _wrapped_tautot(tauaer, ngb, lp, taug):
            st = _get_state()
            if not st["recording"]:
                return ek(tauaer, ngb, lp, taug)
            tape = st["tape"]
            mem_map = st["mem_map"]
            sids = _snap_arrays(tape, mem_map, [taug])
            ek(tauaer, ngb, lp, taug)
            if hasattr(mem_map, "static_ptrs"):
                mem_map.static_ptrs.discard(int(taug.data.mem.ptr))
                mem_map.static_ptrs.discard(int(tauaer.data.mem.ptr))
            mem_map.ensure_base(taug)
            mem_map.ensure_base(tauaer)
            NS, NG = lw_core.NS, lw_core.NG
            st["kernel_counts"]["lw_core_tautot_inplace"] = st["kernel_counts"].get("lw_core_tautot_inplace", 0) + 1
            refs = [taug, tauaer]

            def _rev_tautot():
                try:
                    tg_arr, ta_arr = refs[0], refs[1]
                    gt = mem_map.get_adj_view(tg_arr)
                    ga = mem_map.get_adj_view(ta_arr)
                    if gt is not None and ga is not None:
                        for b in range(16):
                            s0 = NS[b]
                            e0 = s0 + NG[b]
                            ga[b] += cp.sum(gt[s0:e0], axis=0)
                finally:
                    refs.clear()

            tape.record_op("lw_core_tautot_inplace", _rev_tautot, snapshot_ids=sids, auto_restore=bool(sids))

        return _wrapped_tautot

    _set(lw_core, "_tautot_kernel", _hook_tautot_getter)

    def _hook_lw_bands(ctx, sin, sc, wx, taug, fracs, nlay, jc, im):
        st = _get_state()
        if not st["recording"]:
            return _orig_lw_bands(ctx, sin, sc, wx, taug, fracs, nlay, jc, im)
        from namgpu.physics.rrtm import (
            phys_rrtm_lw_taugb01 as b01, phys_rrtm_lw_taugb02 as b02,
            phys_rrtm_lw_taugb03 as b03, phys_rrtm_lw_taugb04 as b04,
            phys_rrtm_lw_taugb05 as b05, phys_rrtm_lw_taugb06 as b06,
            phys_rrtm_lw_taugb07 as b07, phys_rrtm_lw_taugb08 as b08,
            phys_rrtm_lw_taugb09 as b09, phys_rrtm_lw_taugb10 as b10,
            phys_rrtm_lw_taugb11 as b11, phys_rrtm_lw_taugb12 as b12,
            phys_rrtm_lw_taugb13 as b13, phys_rrtm_lw_taugb14 as b14,
            phys_rrtm_lw_taugb15 as b15, phys_rrtm_lw_taugb16 as b16,
        )
        NS, NG, NGPTLW = lw_core.NS, lw_core.NG, lw_core.NGPTLW
        _proxy = lw_core._proxy
        ncol = jc * im
        colamt6 = sin["colamt"]
        lay = {k: sc[k] for k in ("jp", "jt", "jt1", "indself", "indfor", "indminor", "fac00", "fac01",
                                  "fac10", "fac11", "selffac", "selffrac", "forfac", "forfrac",
                                  "minorfrac", "scaleminor", "scaleminorn2")}
        union = dict(lay, laytrop=sc["laytrop"], colamt=colamt6, coldry=sin["coldry"],
                     colbrd=sin["colbrd"], wx=wx, rfrate=sc["rfrate"], pavel=sin["pavel"])

        def planes(b):
            s = NS[b - 1]
            e = s + NG[b - 1]
            return taug[s:e], fracs[s:e]

        t = ctx.tables
        gc = (NGPTLW, nlay, ncol)
        pair = (taug, fracs)
        t["rrtm_lw_taugb08_taug"], t["rrtm_lw_taugb08_fracs"] = taug.reshape(gc), fracs.reshape(gc)
        t["rrtm_lw_taugb09_taug"], t["rrtm_lw_taugb09_fracs"] = taug.reshape(gc), fracs.reshape(gc)
        t[b12.OUT_KEY] = {"taug": taug, "fracs": fracs}
        t[b14.OUT_KEY + "_taug"], t[b14.OUT_KEY + "_fracs"] = taug.reshape(gc), fracs.reshape(gc)
        t[b16.OUT_KEY] = {"taug": taug, "fracs": fracs}
        tg6, fr6 = planes(6)
        t[b06.OUT_KEY] = {"taug6": tg6, "fracs6": fr6}
        tg15, fr15 = planes(15)
        t[b15.OUT_KEY] = {"taug15": tg15, "fracs15": fr15}
        t["rrtm_lw_setcoef_in"] = sin
        t["rrtm_lw_setcoef_out"] = sc
        t["rrtm_lw_taumol_in"] = union
        t["rrtm_lw_taugb10_in"] = union

        p = _proxy(ctx, dict(union, colamt=colamt6, laytrop=sc["laytrop"]))
        b01.run(p)
        tg1_raw, fr1_raw = p.st["taug_b01"], p.st["fracs_b01"]
        s1, e1 = NS[0], NS[0] + NG[0]
        taug[s1:e1] = tg1_raw.transpose(1, 0, 2, 3)
        fracs[s1:e1] = fr1_raw.transpose(1, 0, 2, 3)
        _record_slice_copy("lw_put_b01_tg", taug, (slice(s1, e1),), tg1_raw, (Ellipsis,), lambda g: g.transpose(1, 0, 2, 3))
        _record_slice_copy("lw_put_b01_fr", fracs, (slice(s1, e1),), fr1_raw, (Ellipsis,), lambda g: g.transpose(1, 0, 2, 3))

        up = {k.upper(): v for k, v in lay.items()}
        col_h2o = cp.ascontiguousarray(colamt6[0])
        _record_linear_copy("lw_b02_colamt", col_h2o, colamt6[0], lambda g: g)
        up.update(LAYTROP=sc["laytrop"], PAVEL=sin["pavel"], COLAMT=col_h2o)
        p = _proxy(ctx, up, lm=nlay)
        b02.init_tables(p)
        b02.run(p, out_gfirst=pair)

        rf = sc["rfrate"]
        lw_rf3 = cp.ascontiguousarray(rf[:, 0])
        _record_slice_copy("lw_b03_rfrate", lw_rf3, (Ellipsis,), rf, (slice(None), 0))
        lw = {"LW_" + k.upper(): v for k, v in lay.items()}
        lw.update(LW_LAYTROP=sc["laytrop"], LW_COLAMT=colamt6, LW_COLDRY=sin["coldry"], LW_RFRATE=lw_rf3)
        p = _proxy(ctx, lw, lm=nlay - 1)
        io = b03.run(p)
        s3, e3 = NS[2], NS[2] + NG[2]
        taug[s3:e3] = io["LW_TAUG_B3"]
        fracs[s3:e3] = io["LW_FRACS_B3"]
        _record_slice_copy("lw_put_b03_tg", taug, (slice(s3, e3),), io["LW_TAUG_B3"], (Ellipsis,))
        _record_slice_copy("lw_put_b03_fr", fracs, (slice(s3, e3),), io["LW_FRACS_B3"], (Ellipsis,))

        b04.run(ctx, out_gfirst=pair)

        rf5 = cp.ascontiguousarray(cp.stack([rf[0, 0], rf[1, 0], rf[0, 5], rf[1, 5]]))
        tape = st["tape"]
        mem_map = st["mem_map"]
        if hasattr(mem_map, "static_ptrs"):
            mem_map.static_ptrs.discard(int(rf5.data.mem.ptr))
            mem_map.static_ptrs.discard(int(rf.data.mem.ptr))
        mem_map.ensure_base(rf5)
        mem_map.ensure_base(rf)
        rf5_refs = [rf5, rf]

        def _rev_rf5():
            try:
                r5, r_all = rf5_refs[0], rf5_refs[1]
                g5 = mem_map.get_adj_view(r5)
                gr = mem_map.get_adj_view(r_all)
                if g5 is None:
                    return
                if gr is not None:
                    gr[0, 0] += g5[0]
                    gr[1, 0] += g5[1]
                    gr[0, 5] += g5[2]
                    gr[1, 5] += g5[3]
                g5.fill(0.0)
            finally:
                rf5_refs.clear()

        tape.record_op("lw_b05_rf_stack", _rev_rf5, snapshot_ids=[], auto_restore=False)
        col3 = cp.ascontiguousarray(colamt6[:3])
        _record_linear_copy("lw_b05_col3", col3, colamt6[:3], lambda g: g)
        wx0 = cp.ascontiguousarray(wx[0])
        _record_linear_copy("lw_b05_wx0", wx0, wx[0], lambda g: g)
        p = _proxy(ctx, dict(lay, laytrop=sc["laytrop"], colamt=col3, rfrate=rf5, wx_ccl4=wx0), lm=nlay)
        tg5, fr5 = b05.run(p)
        s5, e5 = NS[4], NS[4] + NG[4]
        taug[s5:e5] = tg5
        fracs[s5:e5] = fr5
        _record_slice_copy("lw_put_b05_tg", taug, (slice(s5, e5),), tg5, (Ellipsis,))
        _record_slice_copy("lw_put_b05_fr", fracs, (slice(s5, e5),), fr5, (Ellipsis,))

        b06.run(ctx, stream=ctx.stream)

        def cl_rec(a, tag):
            out_a = cp.ascontiguousarray(a.reshape(nlay, ncol).T)
            if a.dtype.kind == "f":
                _record_linear_copy(f"lw_b07_cl_{tag}", out_a, a, lambda g, _s=a.shape: g.T.reshape(_s))
            return out_a

        inp7 = {k: cl_rec(lay[k], k) for k in ("jp", "jt", "jt1", "indself", "indfor", "indminor", "selffac",
                                               "selffrac", "forfac", "forfrac", "minorfrac", "fac00", "fac01",
                                               "fac10", "fac11")}
        rf7 = cp.ascontiguousarray(rf[:, 1].reshape(2, nlay, ncol).transpose(2, 1, 0))
        _record_slice_copy(
            "lw_b07_rf", rf7, (Ellipsis,), rf, (slice(None), 1),
            lambda g, _nl=nlay, _jc=jc, _im=im: g.transpose(2, 1, 0).reshape(2, _nl, _jc, _im),
        )
        inp7.update(
            colamt_h2o=cl_rec(colamt6[0], "h2o"),
            colamt_co2=cl_rec(colamt6[1], "co2"),
            colamt_o3=cl_rec(colamt6[2], "o3"),
            coldry=cl_rec(sin["coldry"], "coldry"),
            rfrate_h2oo3=rf7,
            laytrop=cp.ascontiguousarray(sc["laytrop"].reshape(ncol)),
        )
        tg7, fr7 = b07.run(ctx, inp7, nlay)
        s7, e7 = NS[6], NS[6] + NG[6]
        taug[s7:e7] = tg7.transpose(2, 1, 0).reshape(NG[6], nlay, jc, im)
        fracs[s7:e7] = fr7.transpose(2, 1, 0).reshape(NG[6], nlay, jc, im)
        _record_slice_copy(
            "lw_put_b07_tg", taug, (slice(s7, e7),), tg7, (Ellipsis,),
            lambda g, _ng=NG[6], _nl=nlay, _nc=ncol: g.reshape(_ng, _nl, _nc).transpose(2, 1, 0),
        )
        _record_slice_copy(
            "lw_put_b07_fr", fracs, (slice(s7, e7),), fr7, (Ellipsis,),
            lambda g, _ng=NG[6], _nl=nlay, _nc=ncol: g.reshape(_ng, _nl, _nc).transpose(2, 1, 0),
        )

        b08.run(ctx, union)
        b09.run(ctx, union)
        b10.run(ctx, out_gfirst=pair)
        t[b11.OUT_KEY] = {"taug": taug, "fracs": fracs, "row0": NS[10]}
        b11.run(ctx)
        b12.run(ctx)
        colamt7 = sin["colamt7"]
        tg13, fr13 = planes(13)
        b13.taugb13(dict(union, colamt=colamt7), t["rrtm_lw_setcoef_tables"]["chi_mls"], b13.run(ctx),
                    {"taug13": tg13, "fracs13": fr13}, stream=ctx.stream)
        b14.run(ctx, stream=ctx.stream)
        b15.run(ctx, stream=ctx.stream)
        b16.run(ctx)

    def _hook_lw_seam(ctx, s, nlay, nlp1, jc, im, lhlw0=False, lhlwb=False):
        st = _get_state()
        if not st["recording"]:
            return _orig_lw_seam(ctx, s, nlay, nlp1, jc, im, lhlw0=lhlw0, lhlwb=lhlwb)
        from namgpu.physics.rrtm import phys_rrtm_lw_setcoef as setcoef
        tape = st["tape"]
        mem_map = st["mem_map"]

        # Snapshot & isolate the shared workspace ws BEFORE LW overwrites SW's chunk data in ws.
        ws = rrtm_chunk.workspace(ctx)
        ws_sids = _snap_arrays(tape, mem_map, [ws]) if isinstance(ws, cp.ndarray) else []
        ws_refs = [ws] if isinstance(ws, cp.ndarray) else []
        st["kernel_counts"]["lw_seam_ws_barrier"] = st["kernel_counts"].get("lw_seam_ws_barrier", 0) + 1

        def _rev_ws_barrier():
            try:
                for arr in ws_refs:
                    g = mem_map.get_adj_view(arr)
                    if g is not None:
                        g.fill(0.0)
            finally:
                ws_refs.clear()

        tape.record_op("lw_seam_ws_barrier", _rev_ws_barrier, snapshot_ids=ws_sids, auto_restore=bool(ws_sids))

        # Snapshot pre-existing h2ovmr BEFORE lw_core.seam overwrites it via cp.divide(..., out=h2ovmr).
        prev_h2o = ctx.tables.get("lw_core:h2ovmr")
        h2o_sids = _snap_arrays(tape, mem_map, [prev_h2o]) if isinstance(prev_h2o, cp.ndarray) else []

        _orig_sc_run = setcoef.run

        def _sc_with_h2ovmr(c):
            sin = c.tables["rrtm_lw_setcoef_in"]
            c0 = sin["colamt7"][0]
            coldry = sin["coldry"]
            h2ovmr = sin["h2ovmr"]
            if hasattr(mem_map, "static_ptrs"):
                mem_map.static_ptrs.discard(int(c0.data.mem.ptr))
                mem_map.static_ptrs.discard(int(coldry.data.mem.ptr))
                mem_map.static_ptrs.discard(int(h2ovmr.data.mem.ptr))
            mem_map.ensure_base(c0)
            mem_map.ensure_base(coldry)
            mem_map.ensure_base(h2ovmr)
            st["kernel_counts"]["lw_core_h2ovmr"] = st["kernel_counts"].get("lw_core_h2ovmr", 0) + 1
            refs = [c0, coldry, h2ovmr]

            def _rev_h2o():
                try:
                    c0_a, cd_a, h_a = refs
                    gh = mem_map.get_adj_view(h_a)
                    gc0 = mem_map.get_adj_view(c0_a)
                    gcd = mem_map.get_adj_view(cd_a)
                    if gh is None:
                        return
                    c0_64 = c0_a.astype(cp.float64)
                    cd_64 = cd_a.astype(cp.float64)
                    denom = cp.maximum(cd_64, 1e-30)
                    if gc0 is not None:
                        gc0[...] += gh / denom
                    if gcd is not None:
                        gcd[...] += cp.where(cd_64 > 1e-30, -gh * c0_64 / (denom * denom), 0.0)
                    gh.fill(0.0)
                finally:
                    refs.clear()

            tape.record_op("lw_core_h2ovmr", _rev_h2o, snapshot_ids=h2o_sids, auto_restore=bool(h2o_sids))
            return _orig_sc_run(c)

        setcoef.run = _sc_with_h2ovmr
        try:
            return _orig_lw_seam(ctx, s, nlay, nlp1, jc, im, lhlw0=lhlw0, lhlwb=lhlwb)
        finally:
            setcoef.run = _orig_sc_run

    _set(lw_core, "_bands", _hook_lw_bands)
    _set(lw_core, "seam", _hook_lw_seam)

    _orig_sw_lm = sw_seam.layer_major
    _orig_sw_put = sw_seam._put
    _orig_sw_cld = sw_seam.cldprop
    _orig_sw_tm = sw_seam.taumol
    _orig_sw_spc = sw_seam.spcvrtc

    def _hook_sw_lm(ctx, ch, cstart, nc):
        L = _orig_sw_lm(ctx, ch, cstart, nc)
        st = _get_state()
        if st["recording"]:
            nlay = L["nlay"]
            for n in sw_seam._F2:
                _record_linear_copy(f"sw_lm_{n}", L[n], ch[n], lambda g, _nl=nlay, _nc=nc: g.reshape(_nl, _nc).T)
            _record_linear_copy(
                "sw_lm_colamt", L["colamt"], ch["colamt"],
                lambda g, _mg=sw_seam.MAXGAS, _nl=nlay, _nc=nc: g.reshape(_mg, _nl, _nc).transpose(2, 1, 0),
            )
        return L

    def _hook_sw_put(ch, band, taug, taur):
        res = _orig_sw_put(ch, band, taug, taur)
        st = _get_state()
        if st["recording"]:
            ns, ng = sw_seam.NS[band], sw_seam.NG[band]
            nlay, nc = ch["taug"].shape[1], ch["taug"].shape[0]
            _record_slice_copy(
                f"sw_put_b{band}_tg", ch["taug"], (slice(None), slice(None), slice(ns, ns + ng)),
                taug, (Ellipsis,),
                lambda g, _sh=taug.shape: g.transpose(2, 1, 0).reshape(_sh),
            )
            if taur.size == nlay * nc:
                _record_slice_copy(
                    f"sw_put_b{band}_tr1", ch["taur"], (slice(None), slice(None), slice(ns, ns + ng)),
                    taur, (Ellipsis,),
                    lambda g, _sh=taur.shape: cp.sum(g, axis=2).T.reshape(_sh),
                )
            else:
                _record_slice_copy(
                    f"sw_put_b{band}_tr", ch["taur"], (slice(None), slice(None), slice(ns, ns + ng)),
                    taur, (Ellipsis,),
                    lambda g, _sh=taur.shape: g.transpose(2, 1, 0).reshape(_sh),
                )
        return res

    def _hook_sw_cld(ctx, ch, cstart, nc):
        st = _get_state()
        if not st["recording"]:
            return _orig_sw_cld(ctx, ch, cstart, nc)
        from namgpu import kernels
        m = sw_seam._mod("phys_rrtm_sw_cldprop")
        nlay = int(ch["pavel"].shape[1])
        tab = m.tables(ctx)

        def lm_rec(n):
            a = cp.ascontiguousarray(ch[n].T).reshape(nlay, 1, nc)
            _record_linear_copy(f"sw_cld_in_{n}", a, ch[n], lambda g, _nl=nlay, _nc=nc: g.reshape(_nl, _nc).T)
            return a

        cf1 = cp.ascontiguousarray(ch["zcf1"]).reshape(1, nc)
        _record_linear_copy("sw_cld_in_zcf1", cf1, ch["zcf1"], lambda g, _nc=nc: g.reshape(_nc))
        taucw = cp.empty((sw_seam.NBDSW, nlay, 1, nc), dtype=cp.float32)
        ssacw = cp.empty_like(taucw)
        asycw = cp.empty_like(taucw)
        cldfrc = cp.empty((nlay, 1, nc), dtype=cp.float32)
        dummy = cp.empty(1, dtype=cp.float32)
        k = kernels.get(m.UNIT, m.KERNEL)
        with ctx.stream:
            k(kernels.grid_cols(nc, 1), kernels.BLOCK_COL,
              (lm_rec("cfrac"), lm_rec("cliqp"), lm_rec("reliq"), lm_rec("cicep"), lm_rec("reice"),
               lm_rec("cdat1"), lm_rec("cdat2"), lm_rec("cdat3"), lm_rec("cdat4"), cf1,
               tab["extliq1"], tab["ssaliq1"], tab["asyliq1"],
               tab["extice2"], tab["ssaice2"], tab["asyice2"],
               tab["extice3"], tab["ssaice3"], tab["asyice3"],
               taucw, ssacw, asycw, cldfrc, dummy,
               np.int32(nlay), np.int32(1), np.int32(3), np.int32(0), np.int32(nc), np.int32(1)))
            for n, a in (("taucw", taucw), ("ssacw", ssacw), ("asycw", asycw)):
                ch[n][...] = a.reshape(sw_seam.NBDSW, nlay, nc).transpose(2, 1, 0)
                _record_linear_copy(f"sw_cld_out_{n}", ch[n], a, lambda g, _sh=a.shape: g.transpose(2, 1, 0).reshape(_sh))
            ch["cldfrc"][...] = cldfrc.reshape(nlay, nc).T
            _record_linear_copy("sw_cld_out_cldfrc", ch["cldfrc"], cldfrc, lambda g, _sh=cldfrc.shape: g.T.reshape(_sh))

    def _hook_sw_tm(ctx, ch, cstart, nc):
        st = _get_state()
        if not st["recording"]:
            return _orig_sw_tm(ctx, ch, cstart, nc)
        with ctx.stream:
            L = sw_seam.layer_major(ctx, ch, cstart, nc)
            sw_seam.window_kmins(ctx, ch, cstart, nc)
            sfl = sw_seam._mod("phys_rrtm_sw_table_sflux")
            sfl.run(ctx)
            p = sfl.PREFIX
            tm = sw_seam._mod("phys_rrtm_sw_taumol")
            sz = cp.empty((sw_seam.NGPTSW, 1, nc), dtype=cp.float32)
            tm.taumol_sfluxzen(L["colamt"], L["jp"], L["laytrop"], ctx.tables[p + "sfluxref01"],
                               ctx.tables[p + "sfluxref02"], ctx.tables[p + "sfluxref03"], sz, stream=ctx.stream)
            ch["sfluxzen"][...] = sz.reshape(sw_seam.NGPTSW, nc).T
            _record_linear_copy("sw_tm_sfluxzen", ch["sfluxzen"], sz, lambda g, _sh=sz.shape: g.T.reshape(_sh))

    def _hook_sw_spc(ctx, ch, cstart, nc):
        st = _get_state()
        if not st["recording"]:
            return _orig_sw_spc(ctx, ch, cstart, nc)
        m = sw_seam._mod("phys_rrtm_sw_spcvrtc")
        nlay = int(ch["pavel"].shape[1])
        nlp1 = nlay + 1
        with ctx.stream:
            def v1(n):
                a = cp.ascontiguousarray(ch[n]).reshape(1, nc)
                _record_linear_copy(f"sw_spc_in_{n}", a, ch[n], lambda g, _nc=nc: g.reshape(_nc))
                return a

            def t2(n, kdim):
                a = cp.ascontiguousarray(ch[n].T).reshape(kdim, 1, nc)
                _record_linear_copy(f"sw_spc_in_{n}", a, ch[n], lambda g, _k=kdim, _nc=nc: g.reshape(_k, _nc).T)
                return a

            def t3(n, kdim):
                a = cp.ascontiguousarray(ch[n].transpose(2, 1, 0)).reshape(kdim, nlay, 1, nc)
                _record_linear_copy(f"sw_spc_in_{n}", a, ch[n], lambda g, _k=kdim, _nl=nlay, _nc=nc: g.reshape(_k, _nl, _nc).transpose(2, 1, 0))
                return a

            inp = {
                "cosz": v1("cosz1"), "sntz": v1("sntz1"), "ssolar": v1("ssolar"),
                "cf1": v1("zcf1"), "cf0": v1("zcf0"),
                "albbm": t2("albbm", 2), "albdf": t2("albdf", 2), "cldfrc": t2("cldfrc", nlay),
            }
            tg = t3("taug", sw_seam.NGPTSW)
            tr = t3("taur", sw_seam.NGPTSW)
            opt = {n: t3(n, sw_seam.NBDSW) for n in ("tauae", "ssaae", "asyae", "taucw", "ssacw", "asycw")}
            sz = t2("sfluxzen", sw_seam.NGPTSW)
            exp_tbl = ctx.tables.get("rrtm_sw_exp_tbl")
            if exp_tbl is None:
                exp_tbl = cp.asarray(m.build_exp_tbl())
                ctx.tables["rrtm_sw_exp_tbl"] = exp_tbl
            out = m.alloc_outputs(nlay, 1, nc)
        m.spcvrtc(inp, out, lambda jg: (tg[jg - 1], tr[jg - 1]), lambda ib: {n: a[ib - 1] for n, a in opt.items()},
                  exp_tbl, sz, stream=ctx.stream)
        with ctx.stream:
            for n in ("fxupc", "fxdnc", "fxup0", "fxdn0"):
                ch[n][...] = out[n].reshape(sw_seam.NBDSW, nlp1, nc).transpose(2, 1, 0)
                _record_linear_copy(f"sw_spc_out_{n}", ch[n], out[n], lambda g, _sh=out[n].shape: g.transpose(2, 1, 0).reshape(_sh))
            for n in ("ftoauc", "ftoau0", "ftoadc", "fsfcuc", "fsfcu0", "fsfcdc", "fsfcd0", "suvbfc", "suvbf0"):
                ch[n][...] = out[n].reshape(nc)
                _record_linear_copy(f"sw_spc_out_{n}", ch[n], out[n], lambda g, _sh=out[n].shape: g.reshape(_sh))
            for n in ("sfbmc", "sfdfc", "sfbm0", "sfdf0"):
                ch[n][...] = out[n].reshape(2, nc).T
                _record_linear_copy(f"sw_spc_out_{n}", ch[n], out[n], lambda g, _sh=out[n].shape: g.T.reshape(_sh))

    _set(sw_seam, "layer_major", _hook_sw_lm)
    _set(sw_seam, "_put", _hook_sw_put)
    _set(sw_seam, "cldprop", _hook_sw_cld)
    _set(sw_seam, "taumol", _hook_sw_tm)
    _set(sw_seam, "spcvrtc", _hook_sw_spc)
    _setitem(sw_seam.ADAPTERS, "namgpu.physics.rrtm.phys_rrtm_sw_cldprop", _hook_sw_cld)
    _setitem(sw_seam.ADAPTERS, "namgpu.physics.rrtm.phys_rrtm_sw_taumol", _hook_sw_tm)
    _setitem(sw_seam.ADAPTERS, "namgpu.physics.rrtm.phys_rrtm_sw_spcvrtc", _hook_sw_spc)

