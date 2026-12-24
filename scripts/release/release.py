#!/usr/bin/env python3
"""Set the FastVideo version and check release tags.

  release.py bump 0.3.0            set the version in every file that holds it
  release.py check v0.3.0rc1       check a tag against the repository
  release.py check v0.3.0rc1 --stamp   also write the tag's version into the files

A release candidate is tagged from a tree whose version is the final one, so the
build stamps the rc suffix. That way one version PR covers every candidate.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    ROOT / "pyproject.toml": re.compile(r'^version = "([^"]+)"$', re.MULTILINE),
    ROOT / "pyproject_other.toml": re.compile(r'^version = "([^"]+)"$', re.MULTILINE),
    ROOT / "fastvideo" / "version.py": re.compile(r'^__version__ = "([^"]+)"$', re.MULTILINE),
}
TAG = re.compile(r"v(\d+\.\d+\.\d+(?:\.post\d+)?)(rc\d+)?")
KERNEL_PIN = re.compile(r'^\s*"fastvideo-kernel==([^;"\s]+)', re.MULTILINE)


def read_versions() -> dict[str, str]:
    found = {}
    for path, pattern in FILES.items():
        matches = pattern.findall(path.read_text(encoding="utf-8"))
        if len(matches) != 1:
            raise SystemExit(f"{path.relative_to(ROOT)}: expected one version line, found {len(matches)}")
        found[str(path.relative_to(ROOT))] = matches[0]
    return found


def read_version() -> str:
    found = read_versions()
    if len(set(found.values())) != 1:
        raise SystemExit(f"Versions disagree: {found}. Run scripts/release/release.py bump <version>.")
    return next(iter(found.values()))


def write_version(version: str) -> None:
    for path, pattern in FILES.items():
        text = path.read_text(encoding="utf-8")
        start, end = pattern.search(text).span(1)
        path.write_text(text[:start] + version + text[end:], encoding="utf-8")
    print(f"Version set to {version}")


def on_pypi(package: str, version: str) -> bool:
    try:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=30) as response:
            return any(not file["yanked"] for file in json.load(response)["urls"])
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise


def check(tag: str, stamp: bool, final_only: bool) -> None:
    match = TAG.fullmatch(tag)
    if not match:
        raise SystemExit(f"{tag}: tags look like v0.3.0, v0.3.0rc1 or v0.3.0.post1")
    final, candidate = match.group(1), match.group(2) or ""
    if final_only and candidate:
        raise SystemExit(f"{tag} is a release candidate. Only final releases are published here.")
    if read_version() != final:
        raise SystemExit(f"{tag} needs version {final}, but the repository has {read_version()}")
    pins = set(KERNEL_PIN.findall((ROOT / "pyproject.toml").read_text(encoding="utf-8")))
    for pin in sorted(pins):
        if not on_pypi("fastvideo-kernel", pin):
            raise SystemExit(f"fastvideo-kernel {pin} is pinned but not on PyPI. Release the kernel first.")
    if stamp:
        write_version(final + candidate)
    print(f"{tag} is ready to build (fastvideo-kernel {', '.join(sorted(pins)) or 'not pinned'})")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"version={final + candidate}\nprerelease={str(bool(candidate)).lower()}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    bump = commands.add_parser("bump")
    bump.add_argument("version")
    checker = commands.add_parser("check")
    checker.add_argument("tag")
    checker.add_argument("--stamp", action="store_true")
    checker.add_argument("--final", action="store_true", help="reject release candidates")
    args = parser.parse_args()
    if args.command == "check":
        check(args.tag, args.stamp, args.final)
        return
    match = TAG.fullmatch("v" + args.version)
    if not match or match.group(2):
        raise SystemExit("Use the final version, such as 0.3.0. Candidates are made by tagging v0.3.0rc1.")
    read_versions()  # Every file must have exactly one version line before either is written.
    write_version(args.version)


if __name__ == "__main__":
    main()
