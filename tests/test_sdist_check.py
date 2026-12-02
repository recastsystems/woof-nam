"""tools/sdist_check.py: the release check that fails when the built sdist lacks docs/ or CHANGELOG.md (CPU only).

The sdists are made here from the tree's own files: one laid out as the 0.2.2 sdist was (the package, tests,
README, LICENSE and NOTICE; no docs/, no CHANGELOG.md), which must fail naming what is missing, and one that also
carries what MANIFEST.in ships, which must pass. WOOF_NAM_SDIST=<a built sdist> also checks that file.
"""
import io
import os
import re
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "sdist_check.py"
VERSION = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)

# tools/ is in a checkout, not in the sdist (which carries namgpu/ and tests/ only)
pytestmark = pytest.mark.skipif(not TOOL.is_file(), reason="tools/ not beside tests/")


def make_sdist(path, files):
    """A gzipped tar like setuptools' sdist: every file under one top folder; folders get their own entries."""
    top = "recast_woof_nam-0.0.0"
    dirs = set()
    with tarfile.open(path, "w:gz") as tf:
        for rel, data in files.items():
            parts = rel.split("/")
            for i in range(1, len(parts)):
                d = "/".join(parts[:i])
                if d not in dirs:
                    dirs.add(d)
                    ti = tarfile.TarInfo(f"{top}/{d}")
                    ti.type = tarfile.DIRTYPE
                    tf.addfile(ti)
            ti = tarfile.TarInfo(f"{top}/{rel}")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return path


def base_files():
    """What the 0.2.2 sdist carried at the top (the README is the tree's own, so its links are the real ones)."""
    return {
        "PKG-INFO": f"Metadata-Version: 2.4\nName: recast-woof-nam\nVersion: {VERSION}\n".encode(),
        "README.md": (ROOT / "README.md").read_bytes(),
        "LICENSE": b"Apache-2.0\n",
        "NOTICE": b"notice\n",
        "pyproject.toml": b"[project]\n",
        "setup.cfg": b"",
        "namgpu/__init__.py": b"",
        "tests/test_cli.py": b"",
    }


def shipped_files():
    """base_files plus what MANIFEST.in and license-files add: the release notes, every file of docs/, the UGWP
    licence (contents left empty: the check reads names only, and the README)."""
    files = base_files()
    files["CHANGELOG.md"] = b""
    files["CONTRACT.md"] = b""
    files["LICENSE-UGWP-Apache-2.0.txt"] = b""
    for p in sorted((ROOT / "docs").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files[p.relative_to(ROOT).as_posix()] = b""
    return files


def run(sdist):
    return subprocess.run([sys.executable, str(TOOL), str(sdist)], capture_output=True, text=True, check=False)


def test_fails_on_an_sdist_without_docs_or_changelog(tmp_path):
    p = run(make_sdist(tmp_path / "old.tar.gz", base_files()))
    assert p.returncode == 1, p.stdout + p.stderr
    missing = [l.split("MISSING ", 1)[1] for l in p.stdout.splitlines() if "MISSING " in l]
    assert "CHANGELOG.md" in missing and "docs/adjoint.md" in missing
    assert "LICENSE-UGWP-Apache-2.0.txt" in missing
    # the README's own links into docs/ are named too
    assert "docs/evidence/" in missing and "docs/nests/RUNNING.md" in missing
    assert "FAIL" in p.stdout.splitlines()[-1]


def test_passes_with_what_the_manifest_ships(tmp_path):
    p = run(make_sdist(tmp_path / "new.tar.gz", shipped_files()))
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.startswith("sdist check: PASS")


@pytest.mark.parametrize("drop", ["CHANGELOG.md", "docs/adjoint.md", "docs/nests/ampil-follow-f48.png"])
def test_fails_when_one_file_is_missing(tmp_path, drop):
    files = shipped_files()
    del files[drop]
    p = run(make_sdist(tmp_path / "one.tar.gz", files))
    assert p.returncode == 1
    assert f"MISSING {drop}" in p.stdout


def test_reads_links_and_images_not_urls():
    sys.path.insert(0, str(TOOL.parent))
    try:
        import sdist_check
    finally:
        sys.path.pop(0)
    text = ('[a](docs/a.md) ![b](docs/b.png "t") [c](https://x.org/d.md) [e](#anchor) [f](docs/f.md#part) '
            "[g](ftp://x.org/g) [h](docs/)")
    assert sdist_check.readme_links(text) == ["docs/a.md", "docs/b.png", "docs/f.md", "docs/"]


def tool():
    sys.path.insert(0, str(TOOL.parent))
    try:
        import sdist_check
    finally:
        sys.path.pop(0)
    return sdist_check


def test_reads_release_tag_links():
    text = ("[a](https://github.com/recastsystems/woof-nam/blob/v9.9.9/docs/a.md#part) "
            "![b](https://raw.githubusercontent.com/recastsystems/woof-nam/v9.9.9/docs/b.png) "
            "[c](https://github.com/recastsystems/woof-nam/tree/v9.9.9/docs/evidence/) "
            "[d](https://github.com/recastsystems/arwen/blob/v9.9.9/docs/d.md) [e](https://x.org/e.md)")
    assert tool().release_links(text) == [("v9.9.9", "docs/a.md"), ("v9.9.9", "docs/b.png"),
                                          ("v9.9.9", "docs/evidence/")]


def test_the_readme_links_resolve_on_the_pypi_page():
    """The tree's own README: no relative link (the wheel PyPI shows it for has no docs/), and every link into the
    repository at this version's tag."""
    text = (ROOT / "README.md").read_text()
    sc = tool()
    assert sc.readme_links(text) == []
    tags = {t for t, _ in sc.release_links(text)}
    assert tags == {f"v{VERSION}"}, tags
    paths = [p for _, p in sc.release_links(text)]
    assert "docs/adjoint.md" in paths and "docs/nests/RUNNING.md" in paths and "docs/evidence/" in paths


def test_fails_on_a_link_to_another_tag(tmp_path):
    files = shipped_files()
    files["README.md"] = files["README.md"].replace(f"/v{VERSION}/docs/adjoint.md".encode(),
                                                    b"/v0.2.2/docs/adjoint.md")
    p = run(make_sdist(tmp_path / "tag.tar.gz", files))
    assert p.returncode == 1, p.stdout + p.stderr
    assert "WRONG TAG v0.2.2" in p.stdout


def test_fails_on_a_relative_link(tmp_path):
    files = shipped_files()
    files["README.md"] += b"\nSee [the nest notes](docs/nests/RUNNING.md).\n"
    p = run(make_sdist(tmp_path / "rel.tar.gz", files))
    assert p.returncode == 1, p.stdout + p.stderr
    assert "RELATIVE README link docs/nests/RUNNING.md" in p.stdout


@pytest.mark.skipif(not os.environ.get("WOOF_NAM_SDIST"), reason="WOOF_NAM_SDIST names no built sdist")
def test_a_built_sdist():
    p = run(os.environ["WOOF_NAM_SDIST"])
    assert p.returncode == 0, p.stdout + p.stderr


if __name__ == "__main__":
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", __file__]))
