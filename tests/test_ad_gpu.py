"""namgpu.ad on a card, at a small size: the four gates through the front door.

Runs `woof-nam adjoint-test` on the built-in analytic state at 16x16x60 (about a minute on an RTX 5090) and
checks: gate 1 (the recorded forecast is the plain one, byte for byte, and reruns are byte-identical), gate 2
(generated tangent-linear against the hand-written adjoint, float64, 1e-12), gate 4 (two adjoint runs give
the same bytes, a zero response gives zero), the checkpointed window equals the stored one byte for byte,
and gate 3: no field along smooth directions is a gross "fail" (namgpu.ad.checks.is_gross: no three
consecutive sizes with the forecast's difference within GROSS_BAND of the summed terms of the adjoint's
derivative; it catches a derivative off by a steady fraction, as the 0.10 to 0.17 temperature ratio of a
cloudy-state defect fixed before release was). The classifier's own outcomes are in the
receipt: at this size several fields are not judgeable (boundary-layer-top and cloud switches flip at every
perturbation size) and some are "fail" at 2 to 3 %; docs/adjoint.md has the release-size results.

Skipped without a CUDA card. Run: WOOF_NAM_GPU_TESTS=1 python -m pytest tests/test_ad_gpu.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _card() -> bool:
    if os.environ.get("WOOF_NAM_GPU_TESTS") != "1":
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _card(), reason="needs a CUDA card and WOOF_NAM_GPU_TESTS=1")


def test_gates_small(tmp_path):
    env = dict(os.environ, NAMGPU_ROOT=str(tmp_path))
    if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    receipt = tmp_path / "receipt.json"
    p = subprocess.run([sys.executable, "-m", "namgpu.cli", "adjoint-test", "--grid", "16x16x60", "--steps", "1,3",
                        "--directions", "smooth", "--json", str(receipt)], capture_output=True, text=True, env=env,
                       cwd=tmp_path)
    assert receipt.exists(), p.stdout[-3000:] + p.stderr[-3000:]
    rec = json.loads(receipt.read_text())
    v = rec["verdict"]
    assert v["G1"], rec["windows"]
    assert v["G2"], rec["G2"]
    assert v["G4"] and v["checkpoints"], rec["windows"]
    assert not v["G3_gross"], {k: v[k] for k in ("G3_fail", "G3_gross")}
    assert p.returncode == 0, p.stdout[-3000:]          # the door exits on the release gate's rule
    one = rec["windows"]["1"]["G3"]["smooth"]["ALL"]
    assert one["outcome"] != "no-direction", one


def test_tape_table_gives_each_thread_its_own_tape():
    """Each thread gets its own tape back at any launch size, compiled as namgpu.ad compiles every module
    (namgpu.ad._compile.options): past the old 8,192 and 65,536 slots, past 2**20 threads, with blocks of 128
    and 1,024 threads and a two-dimensional block. The table is per block (ad_rev_tape.cuh)."""
    import cupy as cp
    from namgpu.ad import _compile
    src = r'''
#include "ad_rev_tape.cuh"
extern "C" __global__ void probe(int* ok, int n) {
    int tid = _ad_flat_tid();
    AdThreadTape tape;
    tape.init(nullptr, nullptr, 0);
    ad_bind_tape(&tape);
    __syncthreads();
    if (tid < n) ok[tid] = (ad_get_tape() == &tape) ? 1 : 0;
}
'''
    fn = cp.RawModule(code=src, options=_compile.options("dynamics")).get_function("probe")
    for n, block in ((8192, (128,)), (9216, (128,)), (65536, (128,)), (70000, (128,)), (300000, (1024,)),
                     (1200000, (1024,)), (1048576, (16, 16))):
        per = 1
        for b in block:
            per *= b
        grid = ((n + per - 1) // per,) if len(block) == 1 else (64, (n + 64 * per - 1) // (64 * per))
        ok = cp.zeros(n, dtype=cp.int32)
        fn(grid, block, (ok, cp.int32(n)))
        cp.cuda.runtime.deviceSynchronize()
        assert int(ok.sum()) == n, (n, block, n - int(ok.sum()))


def test_boundary_layer_top_held_is_off_by_default_and_acts(tmp_path):
    """pbl_top="exact" is the default (the same gradient bytes as an Adjoint built without naming it);
    pbl_top="held" changes the gradient and repeats byte for byte."""
    env = dict(os.environ, NAMGPU_ROOT=str(tmp_path), NAMGPU_MEMORY_PATH="full")
    if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    code = r'''
import hashlib, json
import numpy as np
from namgpu.ad import cases, checks
from namgpu.ad.session import Adjoint
ctx, drv = cases.synthetic(16, 16, 60, spinup_steps=2)
w = checks.weights(ctx, "smooth", 7)
keep = Adjoint(ctx, drv)
start = keep.save_state()
def grad(**kw):
    keep.load_state(start)
    ad = Adjoint(ctx, drv, **kw)
    try:
        g = ad.gradient(2, w)
    finally:
        ad.close()
    return hashlib.sha256(b"".join(np.ascontiguousarray(g[f]).tobytes() for f in sorted(g))).hexdigest()
out = {"plain": grad(), "exact": grad(pbl_top="exact"), "held": grad(pbl_top="held"), "held2": grad(pbl_top="held")}
print("RESULT " + json.dumps(out))
'''
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=tmp_path)
    line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, p.stdout[-2000:] + p.stderr[-3000:]
    r = json.loads(line[0][7:])
    assert r["plain"] == r["exact"], r
    assert r["held"] == r["held2"], r
    assert r["held"] != r["exact"], r


def test_default_suite_refused(tmp_path):
    env = dict(os.environ, NAMGPU_ROOT=str(tmp_path))
    if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    code = ("import os; os.environ['NAMGPU_MEMORY_PATH']='full'\n"
            "from namgpu.ad import cases, suite\n"
            "ctx, drv = cases.synthetic(16, 16, 60, spinup_steps=0)\n"
            "ctx.cfg.shortwave = 'rrtm'; ctx.cfg.turbulence = 'myj'; ctx.cfg.convection = 'bmj'\n"
            "from namgpu.ad import Adjoint\n"
            "try:\n    Adjoint(ctx, drv)\nexcept suite.UnsupportedSuite as e:\n    print('REFUSED', e)\n")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert "REFUSED" in p.stdout and "turbulence=myj" in p.stdout and "convection=bmj" in p.stdout, p.stdout + p.stderr


def test_bnd_read_bc_scatter_adj_dot():
    """Standalone float64 G2 dot test for bnd_read_bc_scatter_adj (3D, 2D, and slab-offset layouts)."""
    import cupy as cp
    import numpy as np
    from namgpu import kernels
    from namgpu.ad.kernels import dynamics as ad_dyn

    fwd = kernels.get("bnd_read_bc", "bnd_read_bc_scatter")
    adj_fn = ad_dyn.ADJOINT_REGISTRY["bnd_read_bc_scatter"]
    rng = np.random.default_rng(2026)

    cases = [
        ("single_card_3d", 16, 14, 2, 10, 2, 0, 14, 3),
        ("single_card_2d", 16, 14, 2,  1, 2, 0, 14, 2),
        ("slab_offset_3d", 16, 10, 2,  8, 2, 5, 22, 2),
    ]
    for label, im, jm, lnsh, nl, nt, joff, jmg, nent in cases:
        s_sz = im * lnsh * nl * nt
        w_sz = lnsh * jm * nl * nt
        wg_sz = lnsh * jmg * nl * nt
        payload = 2 * s_sz + 2 * wg_sz

        rec_f = cp.asarray(rng.standard_normal((nent, payload)).astype(np.float32))
        d_rec_in = rng.standard_normal((nent, payload)).astype(np.float64)

        def make_strips(dtype):
            return [
                (cp.zeros((nt, nl, lnsh, im), dtype=dtype),
                 cp.zeros((nt, nl, lnsh, im), dtype=dtype),
                 cp.zeros((nt, nl, jm, lnsh), dtype=dtype),
                 cp.zeros((nt, nl, jm, lnsh), dtype=dtype))
                for _ in range(nent)
            ]

        def ptr_tables(strips):
            return tuple(cp.asarray(np.array([s[k].data.ptr for s in strips], dtype=np.uint64)) for k in range(4))

        # Forward tangent-linear (linear operator: TL(d_rec) == fwd(d_rec) in float32, exact copy in float64)
        # Evaluate <TL d_rec, w> directly in float64 using forward scatter indices
        strips_f = make_strips(cp.float32)
        ptrs_f = ptr_tables(strips_f)
        mx = max(s_sz, w_sz)
        grid = ((mx + 255) // 256, 4, nent)
        block = (256, 1, 1)
        fwd(grid, block, (rec_f, ptrs_f[0], ptrs_f[1], ptrs_f[2], ptrs_f[3],
                          np.int32(im), np.int32(jm), np.int32(lnsh), np.int32(nl), np.int32(nt),
                          np.int64(payload), np.int32(joff), np.int32(jmg)))

        # the test's own statement of where a record's values go (the reshapes below, in float64) is the forward
        # kernel's: the strips the kernel just wrote are those reshapes of the record, value for value
        cp.cuda.runtime.deviceSynchronize()
        rec_h = rec_f.get()
        for e in range(nent):
            s_h, n_h, w_h, e_h = (a.get() for a in strips_f[e])
            r = rec_h[e]
            assert np.array_equal(s_h, r[:s_sz].reshape(s_h.shape)), label
            assert np.array_equal(n_h, r[s_sz:2 * s_sz].reshape(n_h.shape)), label
            assert np.array_equal(w_h, r[2 * s_sz:2 * s_sz + wg_sz].reshape(nt, nl, jmg, lnsh)[:, :, joff:joff + jm, :]), label
            assert np.array_equal(e_h, r[2 * s_sz + wg_sz:].reshape(nt, nl, jmg, lnsh)[:, :, joff:joff + jm, :]), label

        # Build adjoint strip weights w (float64) and run bnd_read_bc_scatter_adj
        w_strips = make_strips(cp.float64)
        w_init = []
        for s in w_strips:
            tup = []
            for arr in s:
                val = rng.standard_normal(arr.shape).astype(np.float64)
                arr[...] = cp.asarray(val)
                tup.append(val)
            w_init.append(tuple(tup))

        # Exact analytical TL in float64 for <TL dx, w>
        lhs = 0.0
        for e in range(nent):
            r = d_rec_in[e]
            ws, wn, ww, we = w_init[e]
            lhs += float(np.sum(r[:s_sz].reshape(ws.shape) * ws))
            lhs += float(np.sum(r[s_sz:2 * s_sz].reshape(wn.shape) * wn))
            wg_w = r[2 * s_sz:2 * s_sz + wg_sz].reshape(nt, nl, jmg, lnsh)[:, :, joff:joff + jm, :]
            wg_e = r[2 * s_sz + wg_sz:].reshape(nt, nl, jmg, lnsh)[:, :, joff:joff + jm, :]
            lhs += float(np.sum(wg_w * ww)) + float(np.sum(wg_e * we))

        d_rec_out = cp.zeros((nent, payload), dtype=cp.float64)
        adj_ptrs = ptr_tables(w_strips)
        orig_args = (rec_f, ptrs_f[0], ptrs_f[1], ptrs_f[2], ptrs_f[3],
                     np.int32(im), np.int32(jm), np.int32(lnsh), np.int32(nl), np.int32(nt),
                     np.int64(payload), np.int32(joff), np.int32(jmg))
        adj_args = [None] * len(orig_args)
        adj_args[0] = d_rec_out
        adj_args[1], adj_args[2], adj_args[3], adj_args[4] = adj_ptrs
        adj_fn(grid, block, orig_args, adj_args)
        cp.cuda.runtime.deviceSynchronize()

        rhs = float(np.sum(d_rec_in * d_rec_out.get()))
        rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
        nz = sum(int(cp.count_nonzero(arr).item()) for s in w_strips for arr in s)
        assert rel < 1e-13, f"{label}: lhs={lhs} rhs={rhs} rel={rel}"
        assert nz == 0, f"{label}: {nz} nonzero strip adjoints after reverse"
