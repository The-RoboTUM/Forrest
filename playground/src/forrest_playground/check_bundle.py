"""Check that `playground/bundle/` matches what was built from the current upstream `models/` and `mujoco/` trees.

forrest-playground-check [--strict]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from forrest_playground.manifest import SCHEMA, file_hashes
from forrest_playground.sources import BUNDLE, REPO, UPSTREAM_DIRS, builder_state, upstream_dirty, upstream_trees


def check_bundle(
    bundle: Path = BUNDLE, repo: Path = REPO, *, strict: bool = False
) -> tuple[list[str], list[str], dict]:
    """Return `(errors, notes, manifest)` for `bundle`."""
    mpath = bundle / "manifest.json"
    if not mpath.exists():
        return ["bundle/manifest.json missing: build the bundle first (`forrest-playground-build`)."], [], {}
    m = json.loads(mpath.read_text(encoding="utf-8"))
    errors: list[str] = []
    notes: list[str] = []
    if m.get("schema") != SCHEMA:
        errors.append(f"schema {m.get('schema')!r}, expected {SCHEMA!r}")
    have, want = file_hashes(bundle), m.get("files", {})
    for p in sorted(set(want) - set(have)):
        errors.append(f"missing file: {p}")
    for p in sorted(set(have) - set(want)):
        errors.append(f"file not produced by the adapter: {p}")
    for p in sorted(set(have) & set(want)):
        if have[p] != want[p]:
            errors.append(f"changed after the build: {p}")

    src = m.get("sources") or {}
    built_trees = src.get("trees") or {}
    cur_trees = upstream_trees(repo)
    for d in UPSTREAM_DIRS:
        if d not in cur_trees and d not in built_trees:
            continue
        cur, built = cur_trees.get(d), built_trees.get(d)
        if cur is None:
            notes.append(f"{d}/: git tree not readable; built from {str(built)[:7]}")
        elif built != cur:
            errors.append(f"{d}/: built from tree {str(built)[:7]}, but checkout is at {cur[:7]}")
    if src.get("dirty"):
        msg = f"built with uncommitted changes in upstream folders ({', '.join(UPSTREAM_DIRS)})"
        (errors if strict else notes).append(msg)
    if upstream_dirty(repo):
        msg = f"uncommitted changes currently present in upstream folders ({', '.join(UPSTREAM_DIRS)})"
        (errors if strict else notes).append(msg)
    partial = (m.get("notes") or {}).get("partial_build")
    if partial:
        msg = f"partial bundle build ({partial}); rebuild without --skip-* flags for full verification"
        (errors if strict else notes).append(msg)
    built_builder = (m.get("builder") or {}).get("tree")
    cur_builder = builder_state(repo).get("tree")
    if built_builder and cur_builder and built_builder != cur_builder:
        notes.append(f"playground/src/: built from tree {str(built_builder)[:7]}, checkout is at {cur_builder[:7]}")
    return errors, notes, m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true", help="also fail if built from dirty upstream folders")
    args = ap.parse_args()

    errors, notes, m = check_bundle(BUNDLE, REPO, strict=args.strict)
    for n in notes:
        print("note:", n)
    if errors:
        print("Bundle check FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    trees = ", ".join(f"{k}:{str(v)[:7]}" for k, v in (m.get("sources", {}).get("trees") or {}).items())
    print(f"Bundle OK: {len(m.get('files', {}))} files, built {m.get('built_at')} ({trees})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
