"""Check that a built sdist carries the release notes and every file its README links to.

  python tools/sdist_check.py dist/recast_woof_nam-X.Y.Z.tar.gz

The README is the PyPI page, and the wheel PyPI shows it for carries no docs/, so a relative link on that page leads
nowhere. Its links into the package's own files are therefore absolute, to the public repository at the release
tag: https://github.com/recastsystems/woof-nam/blob/vX.Y.Z/PATH (tree/vX.Y.Z/PATH for a folder,
https://raw.githubusercontent.com/recastsystems/woof-nam/vX.Y.Z/PATH for an image).

Exit 1, with one line per defect, when the sdist lacks CHANGELOG.md, docs/adjoint.md or a licence file NOTICE
names; when a file or folder a README link names at the release tag is not in the sdist (that tag is made from
the same tree, so the link would lead nowhere on GitHub too); when such a link names another tag than v<the
sdist's version> (the PyPI page of one release pointing at another release's documents); or when a README link
is relative (it leads nowhere on the PyPI page). Exit 0 prints how many links resolved. Nothing is fetched.
The published 0.2.2 sdist had no docs/ and no CHANGELOG.md; MANIFEST.in ships them, and the public CI job and the
publish workflow run this check on the sdist they build.
"""
from __future__ import annotations

import re
import sys
import tarfile
from pathlib import PurePosixPath

# Always required, whatever the README links to: the release notes, the adjoint's document (the woof-nam
# adjoint-test and sensitivity doors name it in their help and refusals), and the licence files.
REQUIRED = ("README.md", "CHANGELOG.md", "docs/adjoint.md", "LICENSE", "NOTICE", "LICENSE-UGWP-Apache-2.0.txt")

#: the public repository the README's links point into
REPO = "recastsystems/woof-nam"

# [text](target) and ![alt](target), with an optional "title"
LINK = re.compile(r'!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)')
# a link into the public repository at a tag: (tag, path)
RELEASE = re.compile(r"^https://(?:github\.com/" + re.escape(REPO) + r"/(?:blob|tree|raw)/"
                     r"|raw\.githubusercontent\.com/" + re.escape(REPO) + r"/)([^/]+)/(.*)$")


def _strip(t: str) -> str:
    return t.split("#", 1)[0].split("?", 1)[0]


def readme_links(text: str) -> list[str]:
    """Relative link targets of a Markdown text, without #fragments or ?queries; URLs and anchors left out."""
    out = []
    for t in LINK.findall(text):
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", t) or t.startswith(("#", "/")):
            continue
        t = _strip(t)
        if t and t not in out:
            out.append(t)
    return out


def release_links(text: str) -> list[tuple[str, str]]:
    """(tag, path) of every link of a Markdown text into the public repository at a tag, without #fragments."""
    out = []
    for t in LINK.findall(text):
        m = RELEASE.match(t)
        if m:
            tp = (m.group(1), _strip(m.group(2)))
            if tp[1] and tp not in out:
                out.append(tp)
    return out


def members(sdist: str) -> tuple[set[str], dict[str, bytes]]:
    """Member paths of the sdist below its top folder, and the bytes of its README and PKG-INFO."""
    names, files = set(), {}
    with tarfile.open(sdist, "r:*") as tf:
        for m in tf.getmembers():
            parts = PurePosixPath(m.name).parts
            if len(parts) < 2:
                continue
            rel = "/".join(parts[1:])
            names.add(rel + ("/" if m.isdir() else ""))
            if rel in ("README.md", "PKG-INFO") and m.isfile():
                files[rel] = tf.extractfile(m).read()
    return names, files


def version_of(pkg_info: bytes) -> str | None:
    m = re.search(rb"^Version:\s*(\S+)\s*$", pkg_info, re.M)
    return m.group(1).decode() if m else None


def check(sdist: str) -> tuple[list[str], list[str]]:
    """(defects, paths): one line per defect (``MISSING path``, ``WRONG TAG ...``, ``RELATIVE ...``), and the
    README link paths that were checked."""
    names, files = members(sdist)
    text = files.get("README.md", b"").decode("utf-8", "replace")
    version = version_of(files.get("PKG-INFO", b""))
    relative = readme_links(text)
    tagged = release_links(text)
    paths = []
    for p in [p for _, p in tagged] + relative:
        if p not in paths:
            paths.append(p)
    defects = []
    for want in (*REQUIRED, *paths):
        p = want[2:] if want.startswith("./") else want
        if p.endswith("/"):      # a folder: something must be in it
            here = any(n.startswith(p) and n != p for n in names)
        else:                    # a file, or a folder named without its slash
            here = p in names or any(n.startswith(p + "/") for n in names)
        if not here and f"MISSING {want}" not in defects:
            defects.append(f"MISSING {want}")
    if tagged and version is None:
        defects.append("NO VERSION in PKG-INFO: the README's release-tag links cannot be checked against it")
    for tag in sorted({t for t, _ in tagged}):
        if version is not None and tag != f"v{version}":
            n = sum(1 for t, _ in tagged if t == tag)
            defects.append(f"WRONG TAG {tag} in {n} README link(s): this sdist is version {version}, its tag v{version}")
    for r in relative:
        defects.append(f"RELATIVE README link {r}: it leads nowhere on the PyPI page; link "
                       f"https://github.com/{REPO}/blob/v{version or 'X.Y.Z'}/{r}")
    return defects, paths


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    sdist = argv[0]
    defects, paths = check(sdist)
    if defects:
        for d in defects:
            print(f"sdist check: {d}")
        print(f"sdist check: FAIL, {len(defects)} defect(s) in {sdist} ({len(paths)} README links checked)")
        return 1
    print(f"sdist check: PASS, {len(REQUIRED)} required files and {len(paths)} README links resolve in {sdist}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
