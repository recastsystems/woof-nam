"""Exercise raw, bounded-size history comparisons on synthetic NetCDF4 frames."""

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import netCDF4
import numpy as np

from parity_history import compare, hyperslabs, STAMP


START = datetime(2025, 3, 14, 12)


def make(folder, offset, compressed):
    stamp = (START + timedelta(hours=offset)).strftime(STAMP)
    path = folder / ("wrfout_d01_" + (stamp.replace(":", "-") if os.name == "nt" else stamp))
    with netCDF4.Dataset(path, "w") as f:
        for dimension, length in [("Time", None), ("DateStrLen", 19), ("z", 5), ("y", 3), ("x", 7)]:
            f.createDimension(dimension, length)
        f.createVariable("Times", "S1", ("Time", "DateStrLen"))[0, :] = np.frombuffer(stamp.encode(), "S1")
        f.createVariable("XTIME", "f4", ("Time",))[0] = np.float32(offset * 60)
        a = f.createVariable("T", "f4", ("Time", "z", "y", "x"), zlib=compressed, fill_value=-9999.0)
        a.set_auto_maskandscale(False)
        values = np.arange(105, dtype=np.float32).reshape(5, 3, 7)
        values[1, 1, 2] = np.float32(-9999.0)
        values.view("u4")[2, 1, 4] = 0x7FC01234
        a[0, ...] = values
        b = f.createVariable("PACKED", "i2", ("z", "y", "x"), fill_value=-32768)
        b.missing_value = np.int16(-32767)
        b.scale_factor = np.float32(0.0)  # decoded ordinary values collide
        b.add_offset = np.float32(280.0)
        b.set_auto_maskandscale(False)
        terms = np.arange(105, dtype=np.int16).reshape(5, 3, 7)
        terms[3, 1, 5] = -32768
        b[:] = terms
        f.createGroup("nested").createVariable("scalar", "i8")[:] = 982451653
    return path


def main():
    results = []
    with tempfile.TemporaryDirectory() as base:
        root = Path(base)
        left, right = root / "baseline", root / "candidate"
        left.mkdir()
        right.mkdir()
        before = [make(left, h, False) for h in range(7)]
        after = [make(right, h, True) for h in range(7)]

        def check(label, expected):
            r = compare(left, right, start=START, chunk_bytes=28)
            assert r["pass"] is expected, (label, r)
            results.append({"case": label, "expected_pass": expected, "observed_pass": r["pass"],
                            "different_elements": r["different_elements"]})
            return r

        r = check("seven frames, different compression, equal raw fill and NaN payloads", True)
        assert r["elements_compared"] == (19 + 1 + 105 + 105 + 1) * 7
        seen = []
        for slices in hyperslabs((3, 5, 7), 9):
            ids = np.arange(105).reshape(3, 5, 7)[slices].ravel()
            assert len(ids) <= 9
            seen.extend(ids)
        assert seen == list(range(105))
        with netCDF4.Dataset(after[1], "r+") as f:
            f.set_auto_maskandscale(False)
            f["PACKED"][3, 1, 5] = np.int16(-32767)  # both words masked by conventional readers
            f["PACKED"][4, 2, 6] = np.int16(1)       # same conventional scaled value
            f["T"][0, 0, 0, 0] = np.float32(-0.0)
            f["T"][0, 2, 1, 4] = np.array(0x7FC01235, dtype="u4").view("f4")
            f["nested/scalar"].assignValue(982451654)
        r = check("raw fill, packed, signed zero, NaN payload and scalar bit changes", False)
        hour = r["frames"][(START + timedelta(hours=1)).strftime(STAMP)]
        assert hour["different_elements"] == 5 and r["different_elements"] == 5
        assert hour["fields"]["PACKED"]["first_difference"]["index_0based"] == [3, 1, 5]
        assert hour["fields"]["T"]["first_difference"]["index_0based"] == [0, 0, 0, 0]
        assert hour["fields"]["nested/scalar"]["first_difference"]["index_0based"] == []
        make(right, 1, True)
        with netCDF4.Dataset(after[2], "r+") as f:
            f["PACKED"].scale_factor = np.float32(2.0)
        r = check("raw encoding metadata changed", False)
        assert not r["different_elements"] and r["first_difference"]
        make(right, 2, True)
        with netCDF4.Dataset(after[3], "r+") as f:
            f.renameVariable("T", "different_name")
        r = check("missing and unexpected field", False)
        assert r["first_difference"]["detail"]["detail"]["kind"] == "missing_field"
        make(right, 3, True)
        after[4].unlink()
        r = check("missing candidate frame", False)
        assert r["first_difference"]["detail"]["kind"] == "missing_frame"
        before[4].unlink()
        check("same missing hour on both runs", False)
        make(right, 4, True)
        make(left, 4, False)
        extra = make(right, 7, False)
        r = check("unexpected additional hour", False)
        assert r["errors"][0]["kind"] == "unexpected_frame_times"
        extra.unlink()
        with netCDF4.Dataset(after[5], "r+") as f:
            f["Times"][0, :] = np.frombuffer(START.strftime(STAMP).encode(), "S1")
        r = check("frame filename disagrees with contained timestamp", False)
        assert any(e["kind"] == "frame_time_record" for e in r["frames"][(START+timedelta(hours=5)).strftime(STAMP)]["errors"])
        script = Path(__file__).with_name("parity_history.py")
        for expected in (1, 0):
            if expected == 0:
                make(right, 5, True)
            proc = subprocess.run([sys.executable, str(script), str(left), str(right), "--start", START.strftime(STAMP),
                                   "--output", str(root / "receipt.json")], capture_output=True, text=True)
            assert proc.returncode == expected, (proc.stdout, proc.stderr)
            assert json.loads((root / "receipt.json").read_text())["pass"] is (expected == 0)
    print(json.dumps({"fixture": "synthetic NetCDF4, seven hourly frames", "pass": True, "tests": results}, indent=2))


if __name__ == "__main__":
    main()
