"""Checks that bundle/ is exactly what the adapter built from the monorepo checkout.

    python playground/adapter/check_bundle.py [--strict]

Fails (exit 1) when a file was added, removed or changed after the build, or when the bundle was built from a
different commit than HEAD. Pass `--strict` to also fail if upstream folders (`models/`, `mujoco/`, `tendons/`)
had uncommitted changes when the bundle was built. Needs only the Python standard library.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # adapter modules, also under python -I

import argparse
import json
import sys

from manifest import SCHEMA, file_hashes
from sources import BUNDLE, pinned


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true", help="also fail if built from a dirty checkout or override")
    args = ap.parse_args()

    mpath = BUNDLE / "manifest.json"
    if not mpath.exists():
        print("bundle/manifest.json missing: build the bundle first (`python playground/adapter/build_bundle.py`).")
        return 1
    m = json.loads(mpath.read_text())
    errors, notes = [], []
    if m.get("schema") != SCHEMA:
        errors.append(f"schema {m.get('schema')!r}, expected {SCHEMA!r}")
    have, want = file_hashes(BUNDLE), m.get("files", {})
    for p in sorted(set(want) - set(have)):
        errors.append(f"missing file: {p}")
    for p in sorted(set(have) - set(want)):
        errors.append(f"file not produced by the adapter: {p}")
    for p in sorted(set(have) & set(want)):
        if have[p] != want[p]:
            errors.append(f"changed after the build: {p}")

    src, pins = m.get("sources", {}), pinned()
    mono = src.get("monorepo") or {}
    built = mono.get("commit")
    if pins.get("monorepo") is None:
        notes.append(f"monorepo HEAD not readable; built from {str(built)[:7]}")
    elif built != pins["monorepo"]:
        errors.append(f"monorepo: built from {str(built)[:7]}, but checkout is at {pins['monorepo'][:7]}")
    if mono.get("dirty"):
        msg = "monorepo: built with uncommitted changes in models/, mujoco/, or tendons/"
        (errors if args.strict else notes).append(msg)
    if src.get("mode", "").startswith("override"):
        msg = "built from a FORREST_SOURCE override rather than this monorepo checkout"
        (errors if args.strict else notes).append(msg)

    for n in notes:
        print("note:", n)
    if errors:
        print("Bundle check FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print(f"Bundle OK: {len(have)} files, built {m.get('built_at')} from monorepo {str(built)[:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
