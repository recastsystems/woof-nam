"""Compare the raw NetCDF words in consecutive hourly WOOF-NAM history frames."""

import argparse
from datetime import datetime, timedelta
from itertools import product
import json
from pathlib import Path
import re
import sys

import netCDF4
import numpy as np


STAMP = "%Y-%m-%d_%H:%M:%S"
# Portable copies on Windows use hyphens for the two timestamp colons.
FILENAME = re.compile(r"wrfout_d01_(\d{4}-\d\d-\d\d)_(\d\d)([:-])(\d\d)\3(\d\d)$")
DECODE_ATTRS = ("_FillValue", "missing_value", "scale_factor", "add_offset", "_Unsigned",
                "valid_min", "valid_max", "valid_range", "_Encoding")


def frames(folder):
    if not folder.is_dir():
        raise ValueError(f"directory missing: {folder}")
    result = {}
    for path in sorted(folder.glob("wrfout_d01_*")):
        match = FILENAME.fullmatch(path.name)
        if match is None or not path.is_file():
            raise ValueError(f"unexpected history entry: {path}")
        day, hour, _, minute, second = match.groups()
        stamp = datetime.strptime(f"{day}_{hour}:{minute}:{second}", STAMP)
        if stamp in result:
            raise ValueError(f"duplicate frame timestamp in {folder}: {stamp}")
        result[stamp] = path
    return result


def variables(group, prefix=""):
    out = {prefix + name: var for name, var in group.variables.items()}
    for name, subgroup in group.groups.items():
        out.update(variables(subgroup, prefix + name + "/"))
    return out


def hyperslabs(shape, capacity):
    """Cover in C order with at most capacity elements and no flattening or fancy indexing."""
    if any(n == 0 for n in shape):
        return
    total = 1
    for axis in reversed(range(len(shape))):
        length = shape[axis]
        if total * length > capacity:
            width = max(1, capacity // total)
            tail = tuple(slice(0, n) for n in shape[axis + 1:])
            for prefix in product(*(range(n) for n in shape[:axis])):
                leading = tuple(slice(i, i + 1) for i in prefix)
                for start in range(0, length, width):
                    yield leading + (slice(start, min(length, start + width)),) + tail
            return
        total *= length
    yield tuple(slice(0, n) for n in shape)


def exact_attribute(value_a, value_b):
    a, b = np.asarray(value_a), np.asarray(value_b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "O":
        return np.array_equal(a, b)
    return a.tobytes() == b.tobytes()


def scalar_bits(arr, flat):
    scalar = arr.reshape(-1)[flat]
    return {"value_repr": repr(scalar.item()), "raw_hex": arr.reshape(-1)[flat:flat+1].tobytes().hex()}


def field(a, b, chunk_bytes):
    dtype_a, dtype_b = np.dtype(a.dtype), np.dtype(b.dtype)
    rec = {
        "shape": list(a.shape), "dtype": dtype_a.str, "dimensions": list(a.dimensions),
        "elements_compared": 0, "different_elements": 0, "first_difference": None,
        "errors": [], "pass": False,
    }
    if a.dimensions != b.dimensions or a.shape != b.shape or dtype_a != dtype_b:
        rec["errors"].append({
            "kind": "field_schema", "candidate_shape": list(b.shape),
            "candidate_dtype": dtype_b.str, "candidate_dimensions": list(b.dimensions),
        })
        return rec
    if dtype_a.kind not in "biufcS" or dtype_a.itemsize == 0:
        rec["errors"].append({"kind": "unsupported_raw_field_type", "dtype": str(a.datatype)})
        return rec
    for name in DECODE_ATTRS:
        has_a, has_b = name in a.ncattrs(), name in b.ncattrs()
        if has_a != has_b or (has_a and not exact_attribute(a.getncattr(name), b.getncattr(name))):
            rec["errors"].append({"kind": "decode_attribute", "name": name,
                                  "baseline": repr(a.getncattr(name)) if has_a else None,
                                  "candidate": repr(b.getncattr(name)) if has_b else None})
    word = np.dtype(f"V{dtype_a.itemsize}")
    for selection in hyperslabs(a.shape, max(1, chunk_bytes // dtype_a.itemsize)):
        left = np.asarray(a[selection])
        right = np.asarray(b[selection])
        different = left.view(word) != right.view(word)
        count = int(np.count_nonzero(different))
        rec["elements_compared"] += int(left.size)
        rec["different_elements"] += count
        if count and rec["first_difference"] is None:
            flat = int(np.argmax(different.ravel()))
            local = np.unravel_index(flat, left.shape)
            coords = [sl.start + int(i) for sl, i in zip(selection, local)]
            rec["first_difference"] = {"index_0based": coords, "baseline": scalar_bits(left, flat),
                                       "candidate": scalar_bits(right, flat)}
    rec["pass"] = not rec["errors"] and rec["different_elements"] == 0
    return rec


def frame(before, after, valid, chunk_bytes):
    rec = {
        "baseline": str(before) if before else None, "candidate": str(after) if after else None,
        "fields": {}, "errors": [], "elements_compared": 0, "different_elements": 0,
        "first_difference": None, "pass": False,
    }
    if not before or not after:
        rec["errors"].append({"kind": "missing_frame"})
        return rec
    try:
        with netCDF4.Dataset(before) as da, netCDF4.Dataset(after) as db:
            for side, ds in (("baseline", da), ("candidate", db)):
                ds.set_auto_maskandscale(False)
                ds.set_auto_chartostring(False)
                times = ds.variables.get("Times")
                if times is None or times.shape != (1, 19) or np.asarray(times[:]).tobytes() != valid.encode("ascii"):
                    rec["errors"].append({"kind": "frame_time_record", "side": side, "expected": valid})
            av, bv = variables(da), variables(db)
            if not av and not bv:
                rec["errors"].append({"kind": "no_fields"})
            for name in sorted(av.keys() | bv.keys()):
                if name not in av or name not in bv:
                    fr = {"pass": False, "errors": [{"kind": "missing_field",
                          "baseline_present": name in av, "candidate_present": name in bv}]}
                else:
                    try:
                        fr = field(av[name], bv[name], chunk_bytes)
                    except (OSError, RuntimeError, ValueError, TypeError, IndexError) as exc:
                        fr = {"pass": False, "errors": [{"kind": "read_error", "detail": str(exc)}]}
                rec["fields"][name] = fr
                rec["elements_compared"] += fr.get("elements_compared", 0)
                rec["different_elements"] += fr.get("different_elements", 0)
                if not fr["pass"] and rec["first_difference"] is None:
                    rec["first_difference"] = {"field": name,
                        "detail": fr.get("first_difference") or fr["errors"][0]}
    except (OSError, RuntimeError, ValueError) as exc:
        rec["errors"].append({"kind": "frame_read_error", "detail": str(exc)})
    numeric_fields = any(f.get("elements_compared") and np.dtype(f["dtype"]).kind in "biufc"
                         for f in rec["fields"].values())
    if not numeric_fields:
        rec["errors"].append({"kind": "no_numeric_data_compared"})
    rec["pass"] = not rec["errors"] and all(f["pass"] for f in rec["fields"].values())
    return rec


def compare(baseline, candidate, count=7, start=None, chunk_bytes=16 << 20):
    result = {"baseline": str(baseline), "candidate": str(candidate), "expected_hourly_frames": count,
              "chunk_bytes_per_array": chunk_bytes, "read_mode": "raw words; auto mask/scale/chartostring disabled",
              "frames": {}, "errors": [], "elements_compared": 0, "different_elements": 0,
              "first_difference": None, "pass": False}
    try:
        av, bv = frames(baseline), frames(candidate)
        found = av.keys() | bv.keys()
        if not found and start is None:
            raise ValueError("no history frames in either run")
        first = start or min(found)
        expected = {first + timedelta(hours=h) for h in range(count)}
        result["initial_valid_time"] = first.strftime(STAMP)
        extra = sorted(found - expected)
        if extra:
            result["errors"].append({"kind": "unexpected_frame_times", "times": [t.strftime(STAMP) for t in extra]})
        for t in sorted(expected | found):
            tag = t.strftime(STAMP)
            fr = frame(av.get(t), bv.get(t), tag, chunk_bytes)
            result["frames"][tag] = fr
            result["elements_compared"] += fr["elements_compared"]
            result["different_elements"] += fr["different_elements"]
            if not fr["pass"] and result["first_difference"] is None:
                result["first_difference"] = {"valid_time": tag,
                                              "detail": fr["first_difference"] or fr["errors"][0]}
    except (OSError, ValueError) as exc:
        result["errors"].append({"kind": "inventory_error", "detail": str(exc)})
    result["pass"] = (len(result["frames"]) == count and not result["errors"]
                      and all(f["pass"] for f in result["frames"].values()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--start", type=lambda s: datetime.strptime(s, STAMP),
                        help="initial frame timestamp, e.g. 2025-03-14_12:00:00")
    parser.add_argument("--frames", type=int, default=7, help="number of consecutive hourly frames")
    parser.add_argument("--chunk-mib", type=int, default=16, help="per-array read size, in MiB")
    parser.add_argument("--output", type=Path, required=True, help="per-hour/per-field JSON receipt")
    args = parser.parse_args()
    if args.frames < 1 or args.chunk_mib < 1:
        parser.error("--frames and --chunk-mib must be positive")
    r = compare(args.baseline, args.candidate, args.frames, args.start, args.chunk_mib << 20)
    args.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: r[k] for k in ("pass", "elements_compared", "different_elements", "first_difference", "errors")}))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
