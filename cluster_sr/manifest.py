#!/usr/bin/env python3
"""Hash generated config directories and compare them for byte-identical inputs.

Use this whenever refactoring generator/config code. If a generated directory differs
from the one used for a cluster run, cached outputs should not be mixed with it unless
the difference is understood and documented.

Examples
--------
  python3 manifest.py data_sr --out data_sr.manifest
  python3 manifest.py /tmp/regenerated_data_sr --compare data_sr.manifest
  python3 manifest.py data_sr --compare-dir /tmp/regenerated_data_sr
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HASHED_SUFFIXES = {".json", ".csv", ".txt"}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def directory_manifest(root: Path) -> dict[str, str]:
    """Return ``{relative_path: sha256}`` for generated-config text files."""
    root = Path(root)
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in HASHED_SUFFIXES:
            out[str(path.relative_to(root))] = file_sha256(path)
    return out


def manifest_text(manifest: dict[str, str]) -> str:
    return "\n".join(f"{digest}  {rel}" for rel, digest in sorted(manifest.items())) + "\n"


def read_manifest(path: Path) -> dict[str, str]:
    out = {}
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            digest, rel = line.split(None, 1)
        except ValueError as exc:
            raise ValueError(f"bad manifest line {lineno}: {line!r}") from exc
        out[rel.strip()] = digest
    return out


def diff_manifests(a: dict[str, str], b: dict[str, str]):
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])
    return only_a, only_b, changed


def print_diff(only_a, only_b, changed, max_examples=20):
    if only_a:
        print(f"only in reference ({len(only_a)}): {only_a[:max_examples]}")
    if only_b:
        print(f"only in candidate ({len(only_b)}): {only_b[:max_examples]}")
    if changed:
        print(f"content changed ({len(changed)}): {changed[:max_examples]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", help="generated data directory to hash")
    ap.add_argument("--out", help="write manifest to this file")
    ap.add_argument("--compare", help="compare data_dir against an existing manifest file")
    ap.add_argument("--compare-dir", help="compare data_dir against another generated data directory")
    args = ap.parse_args()

    candidate = directory_manifest(Path(args.data_dir))
    text = manifest_text(candidate)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out} ({len(candidate)} files)")

    if args.compare or args.compare_dir:
        reference = (read_manifest(Path(args.compare)) if args.compare
                     else directory_manifest(Path(args.compare_dir)))
        only_ref, only_cand, changed = diff_manifests(reference, candidate)
        if only_ref or only_cand or changed:
            print_diff(only_ref, only_cand, changed)
            print("MANIFEST: DIFFERENT")
            sys.exit(1)
        print(f"MANIFEST: IDENTICAL ({len(candidate)} files)")
    elif not args.out:
        print(text, end="")


if __name__ == "__main__":
    main()
