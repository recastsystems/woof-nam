"""The parity and receipt tools in tools/ (CPU only).

tools/parity_compare.py (native endpoint bit gate), tools/parity_history.py (raw hourly-history comparator),
tools/suite-compare.py and tools/suite-receipt.py (pytest JUnit receipts). The two comparators run their own
self-tests, which must reproduce the receipts committed beside them; the suite tools run on small receipts.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"

# tools/ is in a checkout, not in the sdist (which carries namgpu/ and tests/ only)
pytestmark = pytest.mark.skipif(not (TOOLS / "parity_compare.py").is_file(), reason="tools/ not beside tests/")


def run(args, cwd, env=None):
    return subprocess.run([sys.executable, *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True, check=False)


def test_parity_compare_selftest_reproduces_its_receipt(tmp_path):
    pytest.importorskip("numpy")
    proc = run([TOOLS / "parity_selftest.py"], tmp_path)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    want = json.loads((TOOLS / "parity_selftest_receipt.json").read_text(encoding="utf-8"))
    assert got == want
    assert got["pass"] is True and len(got["synthetic_comparator_tests"]) == 9


def test_parity_history_selftest_reproduces_its_receipt(tmp_path):
    pytest.importorskip("netCDF4")
    proc = run([TOOLS / "parity_history_selftest.py"], tmp_path)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    want = json.loads((TOOLS / "parity_history_selftest_receipt.json").read_text(encoding="utf-8"))
    assert got == want
    assert got["pass"] is True and len(got["tests"]) == 8


def junit(path, cases):
    rows = []
    for classname, name, status in cases:
        inner = "" if status == "pass" else f'<{status} message="{status} in {name}"/>'
        rows.append(f'<testcase classname="{classname}" name="{name}">{inner}</testcase>')
    path.write_text('<?xml version="1.0"?><testsuites><testsuite name="pytest">' + "".join(rows)
                    + "</testsuite></testsuites>", encoding="utf-8")
    return path


def test_suite_compare_sorts_new_and_persistent_failures(tmp_path):
    base = junit(tmp_path / "a.xml", [("tests.test_a", "keeps", "pass"), ("tests.test_a", "breaks", "pass"),
                                      ("tests.test_a", "stays_bad", "failure"), ("tests.test_a", "goes", "pass"),
                                      ("tests.test_a", "skips", "skipped")])
    other = junit(tmp_path / "b.xml", [("tests.test_a", "keeps", "pass"), ("tests.test_a", "breaks", "error"),
                                       ("tests.test_a", "stays_bad", "failure"), ("tests.test_a", "new", "pass"),
                                       ("tests.test_a", "skips", "skipped")])
    out = tmp_path / "cmp.json"
    proc = run([TOOLS / "suite-compare.py", base, other, "--output", out], tmp_path)
    assert proc.returncode == 0, proc.stderr
    r = json.loads(out.read_text(encoding="utf-8"))
    assert (r["baseline_tests"], r["other_tests"]) == (5, 5)
    assert [x["test"] for x in r["new_failures"]] == ["tests.test_a::breaks"]
    assert [x["test"] for x in r["persistent_failures"]] == ["tests.test_a::stays_bad"]
    assert [x["test"] for x in r["added"]] == ["tests.test_a::new"]
    assert [x["test"] for x in r["removed"]] == ["tests.test_a::goes"]
    assert {x["test"] for x in r["status_changes"]} == {"tests.test_a::breaks", "tests.test_a::new",
                                                        "tests.test_a::goes"}


def test_suite_compare_refuses_duplicate_and_empty_receipts(tmp_path):
    dup = junit(tmp_path / "dup.xml", [("tests.test_a", "x", "pass"), ("tests.test_a", "x", "pass")])
    empty = junit(tmp_path / "empty.xml", [])
    good = junit(tmp_path / "good.xml", [("tests.test_a", "x", "pass")])
    for bad in (dup, empty):
        proc = run([TOOLS / "suite-compare.py", bad, good, "--output", tmp_path / "o.json"], tmp_path)
        assert proc.returncode != 0 and "ValueError" in proc.stderr


def test_suite_receipt_merge_replay_and_environment(tmp_path):
    junit(tmp_path / "pytest-main.xml", [("tests.test_x", "ok", "pass"), ("tests.test_x", "bad", "failure"),
                                         ("tests.test_ad_nam_default_gpu", "isolated", "error")])
    junit(tmp_path / "pytest-no-card.xml", [("tests.test_products_no_card", "nc", "skipped")])
    junit(tmp_path / "pytest-ad-1.xml", [("tests.test_y.TestK", "slow", "skipped")])
    proc = run([TOOLS / "suite-receipt.py", "merge", tmp_path], tmp_path)
    assert proc.returncode == 0, proc.stderr
    import xml.etree.ElementTree as ET
    merged = ET.parse(tmp_path / "pytest.xml").getroot()
    assert [s.get("name") for s in merged.findall("testsuite")] == ["main", "no-card", "ad-1"]
    assert len(list(merged.iter("testcase"))) == 5

    proc = run([TOOLS / "suite-receipt.py", "replay", tmp_path / "pytest.xml"], tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["tests/test_x.py::bad", "tests/test_y.py::TestK::slow"]

    env = dict(os.environ, NAMGPU_FOLD_PROBE="1", NAMGPU_PROBE_TOKEN="not-recorded")
    proc = run([TOOLS / "suite-receipt.py", "environment", tmp_path], tmp_path, env=env)
    assert proc.returncode == 0, proc.stderr
    rec = json.loads((tmp_path / "suite-environment.json").read_text(encoding="utf-8"))
    assert rec["settings"]["NAMGPU_FOLD_PROBE"] == "1"
    assert "NAMGPU_PROBE_TOKEN" not in rec["settings"]
    assert "not-recorded" not in (tmp_path / "suite-environment.json").read_text(encoding="utf-8")
