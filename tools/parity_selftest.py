"""Exercise the comparator CLI with small synthetic fixtures, including a failed parity gate."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def main():
    script = Path(__file__).with_name("parity_compare.py")
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        baseline = root / "before"
        baseline.mkdir()
        field_names = ["T", "U", "V", "W", "Q", "PINT", "PD", "REFL_10CM", "CW"]
        fields = {key: np.arange(24, dtype=np.float32).reshape(2, 3, 4) for key in field_names}
        fields["PD"] = fields["PD"][0].copy()
        for key, array in fields.items():
            np.save(baseline / (key + ".npy"), array)

        def run(label, candidate, expected, before=baseline):
            archive = root / "candidate.npz"
            receipt_path = root / "receipt.json"
            np.savez(archive, **candidate)
            proc = subprocess.run([sys.executable, str(script), str(before), str(archive),
                                   "--extra", "CW", "--output", str(receipt_path)],
                                  capture_output=True, text=True, check=False)
            assert proc.returncode == (0 if expected else 1), (label, proc.stderr)
            receipt = json.loads(proc.stdout)
            assert receipt == json.loads(receipt_path.read_text(encoding="utf-8"))
            assert receipt["pass"] is expected, (label, receipt)
            cases.append({"case": label, "expected_exit": 0 if expected else 1, "observed_exit": proc.returncode})
            return receipt

        matched = run("equal logical values across C and Fortran memory order",
                      {key: np.asfortranarray(value) for key, value in fields.items()}, True)
        assert all(stats["rms_diff"] == stats["max_abs_diff"] == 0 for stats in matched["fields"].values())
        assert all(stats["baseline_sha256_c_order"] == stats["candidate_sha256_c_order"]
                   for stats in matched["fields"].values())
        altered = fields["W"].copy()
        altered[0, 0, 0] += 3
        altered[1, 2, 3] += 4
        drift = run("two finite differences", dict(fields, W=altered), False)["fields"]["W"]
        assert drift["elements_with_different_bits"] == 2 and drift["max_abs_diff"] == 4
        assert np.isclose(drift["rms_diff"], 5 / np.sqrt(24))
        altered[0, 0, 0], altered[1, 2, 3] = np.nan, np.inf
        drift = run("NaN and infinity", dict(fields, W=altered), False)["fields"]["W"]
        assert drift["candidate_nan"] == drift["candidate_inf"] == 1 and drift["rms_diff"] is None
        altered = fields["W"].copy()
        altered[0, 0, 0] = -0.0
        drift = run("signed zero mismatch", dict(fields, W=altered), False)["fields"]["W"]
        assert drift["elements_with_different_bits"] == 1 and drift["max_abs_diff"] == drift["rms_diff"] == 0
        run("shape mismatch", dict(fields, U=fields["U"].ravel()), False)
        run("dtype mismatch", dict(fields, T=fields["T"].astype(np.float64)), False)
        no_pint = {name: arr for name, arr in fields.items() if name != "PINT"}
        run("one-sided missing pressure field", no_pint, False)
        pd_only = root / "pd_only.npz"
        np.savez(pd_only, **no_pint)
        run("PD available on both endpoints", no_pint, True, pd_only)
        no_refl = {name: arr for name, arr in fields.items() if name != "REFL_10CM"}
        composite = dict(no_refl, COMPOSITE=fields["REFL_10CM"].max(axis=0))
        only_composite = root / "composite.npz"
        np.savez(only_composite, **composite)
        drift = run("composite-only output lacks native REFL", composite, False, only_composite)
        assert drift["errors"]
    print(json.dumps({"synthetic_comparator_tests": cases, "pass": True}, indent=2))


if __name__ == "__main__":
    main()
