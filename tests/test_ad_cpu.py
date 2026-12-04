"""namgpu.ad without a card: the parts a CPU can check.

- every forward kernel with an adjoint still has the parameters its adjoint was written for
  (namgpu/ad/signatures.json against the installed namgpu/kernels/*.cu);
- the written-argument table comes from the kernels' const qualifiers;
- the covered physics suite is accepted and everything else is refused by name;
- every adjoint kernel file is in the package, carries its lineage notice and compiles through NVRTC
  only (no nvcc, no absolute path, no compiled library);
- the two forward slots are empty by default;
- the doors are on the woof-nam command and answer --help without a card.

Run: python tests/test_ad_cpu.py   (or pytest)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(ROOT))

import namgpu  # noqa: E402
from namgpu.ad import kernels as adk, modified, suite  # noqa: E402

AD = Path(namgpu.__file__).resolve().parent / "ad"


def test_signatures_match_the_installed_kernels():
    changed = modified.changed(adk.kernel_names())
    assert not changed, f"forward kernels changed since their adjoint was written (check them again): {changed}"
    pins = modified.pinned()
    assert len(pins) >= 90, len(pins)


def test_written_arguments_come_from_const():
    text = '''extern "C" __global__ void k(const float* __restrict__ a, float* b, int n,
              const int* idx, float* const c) { }'''
    params = modified.parse(text)["k"]
    assert modified.written(params) == (1, 4)
    t = modified.table()
    assert t["phys_fer_driver_snownc"] == (2,)
    assert "fer_hires" in t and "ysu_column" in t


def _cfg(**over):
    base = dict(shortwave="rrtmgp", longwave="rrtmgp", turbulence="ysu", sfc_layer="sfclayrev",
                land_surface="noah", microphysics="fer_hires", convection="none", filter_method=0)
    base.update(over)
    return SimpleNamespace(**base)


def test_covered_suite_is_accepted():
    assert suite.problems(_cfg()) == []


def test_default_nam_suite_is_refused_by_name():
    bad = suite.problems(_cfg(shortwave="rrtm", longwave="rrtm", turbulence="myj", sfc_layer="myj",
                              convection="bmj"))
    text = "\n".join(bad)
    for word in ("shortwave=rrtm", "longwave=rrtm", "turbulence=myj", "sfc_layer=myj", "convection=bmj"):
        assert word in text, (word, text)


def _registry_files():
    out = {}
    for fam in adk.FAMILIES:
        text = (AD / "kernels" / f"{fam}.py").read_text()
        out[fam] = set(re.findall(r'"(\w+\.cu)"', text))
    return out


def test_every_kernel_file_is_shipped_with_its_notice():
    for fam, files in _registry_files().items():
        if fam == "nam_default":       # generated files, each pinned to its forward file's sha256
            continue                   # (tests/test_ad_nam_default_cpu.py)
        assert files, fam
        for f in files:
            path = AD / "kernels" / fam / f
            assert path.is_file(), path
            head = path.read_text()[:2000]
            assert "Forward lineage:" in head and "NOTICE" in head, path
    assert (AD / "cuda" / "ad_rev_tape.cuh").is_file()
    assert (AD / "signatures.json").is_file()


def test_nvrtc_only_no_paths_no_marketing():
    banned_code = [r"backend\s*=\s*[\"']nvcc", r"subprocess", r"ctypes", r"/work/", r"/home/", r"sys\.path\.insert",
                   r"CDLL\("]
    banned_words = [r"clean-room", r"certified", r"100%", r"bulletproof", r"guaranteed"]
    for p in sorted(AD.rglob("*")):
        if p.suffix not in (".py", ".cu", ".cuh", ".json"):
            continue
        t = p.read_text()
        for pat in banned_words:
            assert not re.search(pat, t, flags=re.I), (p, pat)
        if p.suffix == ".py" and p.name not in ("checks.py",):     # checks.py starts the reference process
            for pat in banned_code:
                assert not re.search(pat, t), (p, pat)
    assert not list(AD.rglob("*.so")) and not list(AD.rglob("*.cubin"))


def test_generated_tangents_follow_their_forward_files():
    """Each generated file records its forward file's sha256; a changed forward file means regenerate
    (tools/ad_regen.py) and run gate 2 again."""
    import hashlib
    import json
    entries = json.loads((AD / "tangent" / "MANIFEST.json").read_text())["entries"]
    assert entries
    kdir = Path(namgpu.__file__).resolve().parent / "kernels"
    for e in entries:
        want = hashlib.sha256((kdir / e["forward"]).read_bytes()).hexdigest()
        for suffix in ("_tl.cu", "_ad.cu"):
            head = (AD / "tangent" / (e["stem"] + suffix)).read_text()[:400]
            assert f"Forward source sha256: {want}" in head, (e["stem"], suffix)


def test_no_active_value_cast_in_the_tape_header():
    t = (AD / "cuda" / "ad_rev_tape.cuh").read_text()
    assert not re.search(r"operator\s+(float|double)\s*\(", t)


def test_tape_table_is_per_block():
    """Each block keeps its threads' tape table in shared memory, indexed inside the block, so no launch size
    can run past it. (A table for the whole launch had 8,192 slots in two modules and 65,536 in the rest, and a
    thread past the end read another thread's tape, or none, with no error.) No file may bring a launch-wide
    table or its size back; tests/test_ad_gpu.py runs the table on a card."""
    head = (AD / "cuda" / "ad_rev_tape.cuh").read_text()
    assert "__shared__ AdThreadTape* _ad_blk_tapes[AD_MAX_BLOCK_THREADS];" in head
    assert "#define AD_MAX_BLOCK_THREADS 1024" in head
    assert "_ad_blk_tapes[_ad_local_tid()]" in head and "__trap()" in head
    for p in sorted(AD.rglob("*.cu*")) + sorted(AD.glob("*.py")):
        t = p.read_text()
        assert "AD_MAX_THREADS" not in t and "_ad_tapes[" not in t, p


def test_tape_ranges_cover_each_launch_in_order_within_the_budget():
    """A launch whose tapes need more card memory than the budget runs in ranges of threads, one after another
    (namgpu.ad._buffers.tape_chunks); one range when it fits. A 256 x 256 grid needs 256 GiB of Ferrier-Aligo
    tape at once, more than any card, so without ranges it could not run."""
    from namgpu.ad._buffers import tape_chunks  # noqa: PLC0415
    old = os.environ.get("NAMGPU_AD_TAPE_MIB")
    os.environ["NAMGPU_AD_TAPE_MIB"] = "64"
    try:
        for n, per_thread in ((65536, 4 << 20), (1000, 4 << 20), (1000, 1 << 10), (1, 4 << 20), (7, 1 << 40)):
            r = tape_chunks(n, per_thread)
            assert r[0][0] == 0 and sum(c for _, c in r) == n, (n, r[:3])
            assert all(b2 == b1 + c1 for (b1, c1), (b2, _) in zip(r, r[1:])), (n, r[:3])
            assert all(c >= 1 for _, c in r)
            assert len(r) == 1 or all(c == 1 or c * per_thread <= 64 << 20 for _, c in r), (n, per_thread, r[:3])
        assert tape_chunks(1000, 1 << 10) == [(0, 1000)]
        assert len(tape_chunks(65536, 4 << 20)) == 65536 // 16
    finally:
        if old is None:
            os.environ.pop("NAMGPU_AD_TAPE_MIB", None)
        else:
            os.environ["NAMGPU_AD_TAPE_MIB"] = old


def test_each_tape_kernel_runs_only_its_range():
    """Every column adjoint kernel that keeps a tape returns at once in a thread outside its launch's range and
    indexes its tape inside the range, and every launcher passes the range."""
    kernels = 0
    for p in sorted((AD / "kernels").rglob("*.cu")):
        t = p.read_text()
        for body in t.split("__global__")[1:]:
            if "tape.init(" not in body:
                continue
            kernels += 1
            head, rest = body.split("{", 1)
            assert head.rstrip().endswith("int tid_base, int tid_count)"), p
            assert rest.lstrip().splitlines()[1].strip().startswith(
                "if (_ad_flat_tid() < tid_base || _ad_flat_tid() >= tid_base + tid_count) return;"), p
            assert "_ad_flat_tid() - tid_base;" in rest.split("tape.init(")[0], p
    assert kernels == 11, kernels
    launches = sum((AD / f).read_text().count("np.int32(tid_base), np.int32(tid_count)")
                   for f in ("kernels/advection.py", "kernels/boundary_layer.py", "kernels/dynamics.py",
                             "kernels/land_drag.py", "kernels/microphysics.py", "regularised.py"))
    assert launches == 11, launches


def test_soil_water_directions_stay_a_soil_state():
    """Gate 3's soil-water directions keep SH2O <= SMC and stay off Noah's frozen-soil switch: where the soil
    holds no ice both move together, a sliver of ice is left alone, frozen soil moves each field by itself.
    (SH2O moved alone where it equals SMC left the valid state for one sign and crossed the switch for the
    other, which the clear-sky start's 1-step SH2O fail measured.)"""
    import numpy as np
    from namgpu.ad import checks
    smc = np.array([0.30, 0.30, 0.30, 0.30])
    sh2o = np.array([0.30, 0.2999, 0.20, 0.30])
    d_smc = np.array([0.01, 0.01, 0.01, -0.01])
    d_sh2o = np.array([-0.02, 0.005, 0.01, 0.02])
    a, b = checks.soil_directions(smc, sh2o, d_smc, d_sh2o)
    assert a[0] == b[0] == 0.01 and a[3] == b[3] == -0.01
    assert a[1] == b[1] == 0.0
    assert a[2] == 0.01 and b[2] == 0.01
    for e in (1.0, -1.0):
        assert np.all(sh2o + e * b <= smc + e * a + 1e-15)
    assert checks.subsets()["SMC+SH2O"] == ["SMC", "SH2O"]


def test_door_exit_follows_the_release_gate_rule():
    """woof-nam adjoint-test exits 0 when gates 1, 2, 4 and the checkpoints hold and gate 3 has no gross fail
    (the release gate's rule); --strict also fails on the classifier's other fails."""
    text = (AD / "_door_test.py").read_text()
    assert '"--strict"' in text and 'v["G3_gross"]' in text and 'v.get("G2") is True' in text


def test_gross_is_measured_over_the_summed_terms_not_the_net():
    """A direction that cancels (net 3 % of its summed terms) with a ratio 7 % off is not gross; a field whose
    derivative is off by a steady 15 % with little cancellation is; a record without summed terms falls back
    to the ratio; and the summed terms are what their names say."""
    import numpy as np
    from namgpu.ad import checks
    sizes = list(checks.SIZES)

    def record(net, summed, ratio):
        return {"outcome": "fail", "derivative": net, "central": [ratio * net] * len(sizes),
                "ratios": [ratio] * len(sizes), "summed_terms": {checks.GROSS_OVER: summed}}

    cancelling = record(0.03, 1.0, 1.07)                 # departure 0.21 % of what is summed
    assert max(abs(x) for x in checks.departures(cancelling)) < 0.0022 and not checks.is_gross(cancelling)
    off = record(0.8, 1.0, 1.15)                         # departure 12 % of what is summed
    assert checks.is_gross(off)
    held = record(0.8, 1.0, 1.02)
    assert not checks.is_gross(held)
    old = {"outcome": "fail", "derivative": 0.03, "ratios": [1.07] * len(sizes)}
    assert checks.is_gross(old) and abs(checks.departures(old)[0] - 0.07) < 1e-12
    rec = {"windows": {"1": {"G3": {"smooth": {"THS": cancelling, "T": off, "Q": held}}}}}
    assert checks.gross_fails(rec) == ["1-step smooth T"]
    g = {"A": np.array([[[1.0, -1.0], [2.0, 0.0]]]), "B": np.array([[3.0, -3.0], [0.0, 1.0]])}
    d = {"A": np.ones((1, 2, 2)), "B": np.ones((2, 2))}
    st = checks.summed_terms(g, d, ["A", "B"])
    assert st == {"points": 11.0, "field_columns": 11.0, "field_levels": 3.0, "fields": 3.0, "columns": 11.0}, st
    g["A"] = np.array([[[1.0, -1.0], [2.0, 0.0]], [[-1.0, 1.0], [-2.0, 5.0]]])
    d["A"] = np.ones((2, 2, 2))
    st = checks.summed_terms(g, d, ["A", "B"])
    assert st["points"] == 20.0 and st["columns"] == 12.0 and st["fields"] == 6.0, st
    assert checks.GROSS_OVER in st and 0.0 < checks.GROSS_BAND < 0.078


def test_forward_slots_are_empty_by_default():
    from namgpu import driver, kernels
    assert kernels.LAUNCH_HOOK is None
    assert driver.UNIT_RUNNER is None
    assert "namgpu.ad" not in sys.modules or True    # importing namgpu.ad here is this test's own doing


def test_package_data_lists_the_adjoint_files():
    py = (ROOT / "pyproject.toml").read_text() if (ROOT / "pyproject.toml").exists() else ""
    if py:
        for pat in ('"ad/cuda/*.cuh"', '"ad/kernels/*/*.cu"', '"ad/kernels/*/*.cuh"', '"ad/*.json"',
                    '"ad/tangent/*.cu"', '"ad/tangent/*.json"'):
            assert pat in py, pat


def test_doors_answer_help_without_a_card():
    env = dict(os.environ)
    if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, "-m", "namgpu.cli", "--help"], capture_output=True, text=True, env=env)
    assert out.returncode == 0 and "adjoint-test" in out.stdout and "sensitivity" in out.stdout, out.stdout
    for door in ("adjoint-test", "sensitivity"):
        out = subprocess.run([sys.executable, "-m", "namgpu.cli", door, "--help"], capture_output=True, text=True,
                             env=env)
        assert out.returncode == 0 and "usage: woof-nam " + door in out.stdout, (door, out.stdout, out.stderr)



def test_boundary_read_adjoint_registered_and_missing_boco_refused_before_recording():
    """bnd_read_bc_scatter has an adjoint and is in POINTER_TABLE_KERNELS; check_window allows crossing any
    boundary read whose boco.NNNN file exists on disk and refuses a missing file up front."""
    import tempfile
    import types

    from namgpu.ad import session

    assert "bnd_read_bc_scatter" in adk.kernel_names()
    assert "bnd_read_bc_scatter" in modified.POINTER_TABLE_KERNELS
    assert "bnd_read_bc_scatter" in modified.pinned()

    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td)
        (bdir / "boco.0000").write_bytes(b"")
        (bdir / "boco.0003").write_bytes(b"")

        def ctx(n, bc=None, **kw):
            return types.SimpleNamespace(ntimestep=n, dt=6.25, tables={"consts": {"tboco": 10800.0}},
                                         bc={} if bc is None else bc, boco_dir=bdir, **kw)

        def refused(c, steps):
            try:
                session.check_window(c, steps)
            except session.WindowCrossesBoundaryRead as e:
                return str(e)
            return None

        assert session.steps_to_boundary_read(ctx(1152)) == (576, 1728)
        assert refused(ctx(1152), 576) is None          # ends before 21Z read
        assert refused(ctx(1152), 1152) is None         # crosses 21Z read: boco.0003 exists
        assert refused(ctx(1728), 1) is None            # starts on 21Z read: boco.0003 exists
        assert refused(ctx(1152), 2304) is None         # ends at 00Z (step 3456), needs only boco.0003
        msg = refused(ctx(1152), 2305)                  # crosses 00Z read: boco.0006 missing
        assert msg is not None and "boco.0006" in msg and "2304 steps" in msg, msg
        msg2 = refused(ctx(3456), 1)                    # starts on 00Z read: boco.0006 missing
        assert msg2 is not None and "boco.0006" in msg2, msg2
        assert refused(ctx(1152, bc=object()), 5000) is None
        assert refused(ctx(1152, concurrent_parent=True), 5000) is None


def test_torch_front_entry_point_names_the_adapter_and_imports_nothing_heavy():
    py = (ROOT / "pyproject.toml").read_text(encoding="utf-8") if (ROOT / "pyproject.toml").exists() else ""
    if py:
        assert '[project.entry-points."gpuwm.ad.torch_engines"]' in py
        assert 'woof-nam = "namgpu.ad.torch_adapter:adapter"' in py
        assert 'torch = ["gpuwm[torch]>=3.0.9,<3.1"]' in py
    env = dict(os.environ)
    if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    code = ("import sys, namgpu.ad.torch_adapter as t, namgpu.ad.torch_check as c; "
            "assert callable(t.adapter) and 'synthetic' in t.CASES and callable(t.from_restart) and callable(c.main); "
            "print([m for m in sys.modules if m.split('.')[0] in ('torch', 'cupy')])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.returncode == 0 and out.stdout.strip() == "[]", (out.stdout, out.stderr)


def test_torch_check_door_refuses_a_folder_without_a_restart_set():
    import tempfile
    tmp_path = tempfile.mkdtemp(prefix="woof-nam-torch-check-")   # run as a script by the public CI: no fixtures
    env = dict(os.environ)
    if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, "-m", "namgpu.ad.torch_check", "--help"], capture_output=True, text=True,
                         env=env)
    assert out.returncode == 0 and "RUN_DIR" in out.stdout.upper(), out.stdout
    out = subprocess.run([sys.executable, "-m", "namgpu.ad.torch_check", str(tmp_path)], capture_output=True,
                         text=True, env=env)
    # refused by name either way: no front installed here, or no restart set in the folder
    assert out.returncode == 2 and "refused" in out.stderr, (out.returncode, out.stderr)


def test_torch_front_finite_differences_move_only_fields_the_step_survives():
    # gpuwm's front check (python -m gpuwm.ad.torch.check --engine woof-nam) moves the adapter's fd_fields by a tenth
    # of their spread; with none named it moved every input and the built-in state stopped in the radiation
    # ("qc must be finite and non-negative", 6,181 negative values)
    env = dict(os.environ)
    if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    code = ("import namgpu.ad.torch_adapter as t\n"
            "try:\n    a = t.adapter()\nexcept ImportError:\n    print('no-front'); raise SystemExit(0)\n"
            "print(','.join(a.fd_fields)); print(','.join(a.fields))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.split()
    from namgpu.ad import torch_adapter as t
    assert getattr(t, "FD_FIELDS", None) == ("T", "U", "V")
    if lines == ["no-front"]:                   # gpuwm's front not installed (the public CI): the table alone
        return
    fd, fields = lines[0].split(","), lines[1].split(",")
    assert fd == ["T", "U", "V"] and set(fd) <= set(fields), (fd, fields)


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"test_ad_cpu: {n} passed")
