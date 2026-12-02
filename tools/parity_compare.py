"""Compare raw native NMMB endpoints saved as NAME.npy files or a NumPy .npz archive."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


@contextmanager
def snapshot(path):
    """Directory snapshots are memory-mapped. Archives decode one field per side."""
    if path.is_dir():
        members = {item.stem: item for item in path.glob("*.npy")}
        yield set(members), lambda name: np.load(members[name], mmap_mode="r", allow_pickle=False)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if len(set(archive.files)) != len(archive.files):
                raise ValueError(f"{path} contains duplicate array names")
            yield set(archive.files), archive.__getitem__
    else:
        raise ValueError(f"{path} must be a directory of .npy fields or a .npz archive")


def field_stats(before, after):
    result = {
        "baseline_shape": list(before.shape),
        "candidate_shape": list(after.shape),
        "baseline_dtype": before.dtype.str,
        "candidate_dtype": after.dtype.str,
        "pass": False,
    }
    if before.shape != after.shape or before.dtype != after.dtype:
        return dict(result, error="shape or dtype mismatch")
    if not before.size or before.dtype.kind != "f" or before.dtype.itemsize not in (2, 4, 8):
        return dict(result, error="expected a nonempty array of binary16, binary32, or binary64 floats")

    left_hash, right_hash = hashlib.sha256(), hashlib.sha256()
    nan_left = nan_right = inf_left = inf_right = different_bits = 0
    max_abs = np.longdouble(0)
    scaled_square_sum = np.longdouble(0)
    difference_overflow = False
    bit_dtype = np.dtype(f"u{before.dtype.itemsize}")

    # The canonical order is logical C order for both the hash and bit comparison.
    chunks = np.nditer(
        [before, after], flags=["external_loop", "buffered"],
        op_flags=[["readonly", "contig"], ["readonly", "contig"]],
        order="C", buffersize=262144,
    )
    for left, right in chunks:
        left_hash.update(memoryview(left.view(np.uint8)))
        right_hash.update(memoryview(right.view(np.uint8)))
        nan_left += int(np.count_nonzero(np.isnan(left)))
        nan_right += int(np.count_nonzero(np.isnan(right)))
        inf_left += int(np.count_nonzero(np.isinf(left)))
        inf_right += int(np.count_nonzero(np.isinf(right)))
        chunk_diff = int(np.count_nonzero(left.view(bit_dtype) != right.view(bit_dtype)))
        different_bits += chunk_diff
        if not chunk_diff or nan_left or nan_right or inf_left or inf_right:
            continue

        # Scale by the largest absolute difference, so squaring finite differences
        # cannot overflow even when input type is binary64.
        with np.errstate(over="ignore"):
            delta = np.abs(np.subtract(left, right, dtype=np.longdouble))
        scale = delta.max()
        if not np.isfinite(scale):
            difference_overflow = True
            continue
        if scale > 0:
            new_max = max(max_abs, scale)
            scaled_square_sum *= (max_abs / new_max) ** 2
            scaled_square_sum += np.square(delta / new_max).sum(dtype=np.longdouble)
            max_abs = new_max

    finite = (nan_left + nan_right + inf_left + inf_right) == 0
    result.update({
        "elements": int(before.size),
        "baseline_nan": nan_left, "candidate_nan": nan_right,
        "baseline_inf": inf_left, "candidate_inf": inf_right,
        "elements_with_different_bits": different_bits,
        "baseline_sha256_c_order": left_hash.hexdigest(),
        "candidate_sha256_c_order": right_hash.hexdigest(),
        "max_abs_diff": None, "rms_diff": None,
        "pass": finite and different_bits == 0,
    })
    if finite and not difference_overflow:
        rms = max_abs * np.sqrt(scaled_square_sum / before.size)
        # Exact magnitudes above binary64 range use decimal strings for valid JSON.
        for key, value in [("max_abs_diff", max_abs), ("rms_diff", rms)]:
            result[key] = float(value) if value <= np.finfo(np.float64).max else str(value)
    if difference_overflow:
        result["error"] = "difference exceeds the host long-double range"
    return result


def compare(before_path, after_path, extra):
    receipt = {
        "baseline": str(before_path), "candidate": str(after_path),
        "scope": "native endpoint arrays supplied by caller",
        "fields": {}, "errors": [], "pass": False,
    }
    try:
        with snapshot(before_path) as before, snapshot(after_path) as after:
            left, right = before[0], after[0]
            union = left | right
            fields = ["T", "U", "V", "W", "Q"]
            pressure = [name for name in ("PINT", "PD") if name in union]
            reflectivity = [name for name in ("REFL_10CM", "REFL") if name in union]
            if not pressure:
                receipt["errors"].append("missing both native pressure fields PINT and PD")
            if not reflectivity:
                receipt["errors"].append("missing full native reflectivity field REFL_10CM or REFL")
            fields += pressure + reflectivity + extra
            for name in dict.fromkeys(fields):
                if name not in left or name not in right:
                    receipt["fields"][name] = {
                        "pass": False, "error": "missing field",
                        "baseline_present": name in left, "candidate_present": name in right,
                    }
                    continue
                try:
                    receipt["fields"][name] = field_stats(before[1](name), after[1](name))
                except (OSError, TypeError, ValueError, EOFError, zipfile.BadZipFile) as exc:
                    receipt["fields"][name] = {"pass": False, "error": str(exc)}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        receipt["errors"].append(str(exc))
    receipt["pass"] = bool(receipt["fields"]) and not receipt["errors"] and all(
        field["pass"] for field in receipt["fields"].values()
    )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--extra", action="append", default=[], metavar="FIELD",
                        help="also require a named native float field (repeatable)")
    parser.add_argument("--output", type=Path, help="write an identical JSON receipt to this path")
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate, args.extra)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(payload, encoding="utf-8")
    sys.stdout.write(payload)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
