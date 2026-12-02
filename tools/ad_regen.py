"""Regenerate the generated tangent-linear kernels of namgpu.ad (a developer and CI tool, never run by users).

    python tools/ad_regen.py --generator PATH/cuda-ad-gen            write namgpu/ad/tangent/
    python tools/ad_regen.py --gpuwm-src PATH                         build cuda-ad-gen from a gpuwm source tree
    python tools/ad_regen.py --check --generator PATH/cuda-ad-gen    fail on any byte that differs

The generator is gpuwm's cuda-ad-gen (tools/ad/cuda-ad-gen in the gpuwm repository: Rust, no external
crates). The entries are namgpu/ad/tangent/MANIFEST.json; the input of each is the forward kernel file as
this checkout ships it, and each generated header names that file, its sha256 and its notice. Nothing is
generated at run time: the outputs are committed, and tests/test_ad_cpu.py fails when an installed forward
file's sha256 no longer equals the one its generated header records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TANGENT = ROOT / "namgpu" / "ad" / "tangent"
MANIFEST = TANGENT / "MANIFEST.json"
KERNELS = ROOT / "namgpu" / "kernels"


def build(gpuwm_src: Path, target: Path) -> Path:
    cargo = shutil.which("cargo")
    if cargo is None:
        raise SystemExit("ad_regen: cargo is not on PATH; pass --generator PATH to a built cuda-ad-gen")
    crate = gpuwm_src / "tools" / "ad" / "cuda-ad-gen"
    subprocess.run([cargo, "build", "--release", "--locked", "--offline", "--quiet", "--manifest-path",
                    str(crate / "Cargo.toml")], check=True, env={**os.environ, "CARGO_TARGET_DIR": str(target)})
    return target / "release" / "cuda-ad-gen"


def generate(generator: Path, out: Path) -> list[str]:
    entries = json.loads(MANIFEST.read_text())["entries"]
    written = []
    for e in entries:
        src = KERNELS / e["forward"]
        text = src.read_bytes()
        cmd = [str(generator), "--input", str(src), "--out-dir", str(out), "--stem", e["stem"],
               "--source-label", f"namgpu/kernels/{e['forward']}", "--source-sha256", hashlib.sha256(text).hexdigest(),
               "--notice", e["notice"], "--strip-comments"]
        for k in e["kernels"]:
            cmd += ["--kernel", k]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        written += [f"{e['stem']}_tl.cu", f"{e['stem']}_ad.cu", f"{e['stem']}_ad_meta.json"]
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--generator", type=Path)
    ap.add_argument("--gpuwm-src", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="woofnam-ad-regen-") as tmp:
        gen = a.generator or (build(a.gpuwm_src, Path(tmp) / "target") if a.gpuwm_src else None)
        if gen is None:
            raise SystemExit("ad_regen: pass --generator or --gpuwm-src")
        out = Path(tmp) / "out" if a.check else TANGENT
        out.mkdir(parents=True, exist_ok=True)
        files = generate(gen, out)
        if not a.check:
            print(f"ad_regen: wrote {len(files)} files to {TANGENT}")
            return 0
        bad = [f for f in files if (out / f).read_bytes() != (TANGENT / f).read_bytes()]
        if bad:
            print("ad_regen --check: regenerating changes " + ", ".join(bad), file=sys.stderr)
            return 1
        print(f"ad_regen --check: {len(files)} files regenerate byte for byte")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
