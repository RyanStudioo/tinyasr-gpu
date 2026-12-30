#!/usr/bin/env python3
"""Check that the base and CUDA variant Python distributions share one version."""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = (
    ROOT / "pyproject.toml",
    ROOT / "variants/cu12/pyproject.toml",
    ROOT / "variants/cu13/pyproject.toml",
)


def _version(path: Path) -> str:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected",
        help="expected version (for example a release tag); a leading 'v' is ignored",
    )
    args = parser.parse_args(argv)

    versions = {str(path.relative_to(ROOT)): _version(path) for path in FILES}
    distinct = set(versions.values())
    if len(distinct) != 1:
        print("Python distribution version mismatch:", file=sys.stderr)
        for path, version in versions.items():
            print(f"  {path}: {version}", file=sys.stderr)
        return 1

    version = distinct.pop()
    if args.expected:
        expected = args.expected.removeprefix("v")
        if version != expected:
            print(
                f"release version {expected!r} does not match project version {version!r}",
                file=sys.stderr,
            )
            return 1
    print(version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
