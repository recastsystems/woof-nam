"""Identify test-level changes between independent WOOF-NAM pytest JUnit receipts."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def read(path):
    result = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        name = f"{case.get('classname')}::{case.get('name')}"
        if name in result:
            raise ValueError(f"duplicate testcase {name} in {path}")
        status = {"status": "pass"}
        for tag in ("skipped", "error", "failure"):
            node = case.find(tag)
            if node is not None:
                status = {"status": tag, "reason": node.get("message", "")}
                break
        result[name] = status
    if not result:
        raise ValueError(f"no testcases in {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("other", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a, b = read(args.baseline), read(args.other)
    receipt = {"baseline": str(args.baseline), "other": str(args.other),
               "baseline_tests": len(a), "other_tests": len(b), "new_failures": [], "persistent_failures": [],
               "status_changes": [], "added": [], "removed": []}
    bad = {"failure", "error"}
    absent = {"status": "absent"}
    for name in sorted(a.keys() | b.keys()):
        x, y = a.get(name, absent), b.get(name, absent)
        row = {"test": name, "baseline": x["status"], "other": y["status"]}
        if x["status"] != y["status"]:
            receipt["status_changes"].append(row)
        if y["status"] in bad:
            receipt["persistent_failures" if x["status"] in bad else "new_failures"].append(
                {**row, "other_reason": y["reason"]})
        if x is absent:
            receipt["added"].append(row)
        if y is absent:
            receipt["removed"].append(row)
    args.output.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({k: len(v) for k, v in receipt.items() if isinstance(v, list)}))


if __name__ == "__main__":
    main()
