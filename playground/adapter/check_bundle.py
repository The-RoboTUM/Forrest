"""Checks that bundle/ is exactly what the adapter built from the pinned sources.

    python adapter/check_bundle.py

Fails (exit 1) when a file was added, removed or changed after the build, when the bundle was built from other
commits than this repository pins, or from a source checkout with uncommitted changes. Needs no Python packages
beyond the standard library and works without the sources checked out (then only the outer pin is compared).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # adapter modules, also under python -I

import json
import sys

from manifest import SCHEMA, file_hashes
from sources import BUNDLE, pinned


def main() -> int:
    mpath = BUNDLE / "manifest.json"
    if not mpath.exists():
        print("bundle/manifest.json missing: build the bundle first (README, 'Updating the data').")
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
    for name in ("forrest", "forrest-mujoco"):
        built = (src.get(name) or {}).get("commit")
        if pins.get(name) is None:
            notes.append(f"{name}: pin not readable here (submodule not checked out); built from {str(built)[:7]}")
        elif built != pins[name]:
            errors.append(f"{name}: built from {str(built)[:7]}, but this repository pins {pins[name][:7]}")
        if (src.get(name) or {}).get("dirty"):
            errors.append(f"{name}: built from a checkout with uncommitted changes")
    if src.get("mode", "").startswith("override"):
        errors.append("built from a FORREST_SOURCE override, not from the pinned submodule")
    for n in notes:
        print("note:", n)
    if errors:
        print("Bundle check FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print(f"Bundle OK: {len(have)} files, built {m.get('built_at')} from forrest {src['forrest']['commit'][:7]} "
          f"/ forrest-mujoco {src['forrest-mujoco']['commit'][:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
