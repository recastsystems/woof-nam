"""Record reproducible suite settings and combine the two disjoint pytest collections."""
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def main():
    mode, result_path = sys.argv[1:]
    root = Path(result_path)
    if mode == "replay":
        for case in ET.parse(root).iter("testcase"):
            if not any(case.find(tag) is not None for tag in ("failure", "error", "skipped")):
                continue
            package, module, *classes = case.get("classname").split(".")
            if package != "tests":
                raise ValueError(f"unexpected pytest package {package}")
            if module in ("test_ad_nam_default_gpu", "test_products_no_card"):
                continue
            print("::".join([f"tests/{module}.py", *classes, case.get("name")]))
        return
    if mode == "environment":
        keys = sorted(k for k in os.environ if k.startswith(("NAMGPU_", "WOOF_NAM_", "CUPY_CACHE_"))
                      and not any(word in k for word in ("TOKEN", "KEY", "PASS")))
        keys += ["CUDA_VISIBLE_DEVICES", "PYTHONPATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                 "LD_PRELOAD", "LD_LIBRARY_PATH", "PYTEST_ADDOPTS"]
        data = {"source_tree": str(Path.cwd()), "python": sys.executable,
                "settings": {k: os.environ.get(k) for k in keys},
                "split_collection": "tests/test_products_no_card.py uses a separate pytest process",
                "isolated_nam_default_ad": os.environ.get("NAMGPU_SUITE_ISOLATE_AD_FAULTS") == "1"}
        (root / "suite-environment.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        return
    if mode != "merge":
        raise SystemExit(f"unknown receipt mode {mode}")
    suites = ET.Element("testsuites")
    legs = [root / "pytest-main.xml", root / "pytest-no-card.xml", *sorted(root.glob("pytest-ad-*.xml"))]
    for file in legs:
        node = ET.parse(file).getroot()
        for suite in ([node] if node.tag == "testsuite" else node.findall("testsuite")):
            suite.set("name", file.stem.removeprefix("pytest-"))
            suites.append(suite)
    ET.ElementTree(suites).write(root / "pytest.xml", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    main()
