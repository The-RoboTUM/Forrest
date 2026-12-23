"""Bundle manifest: upstream git tree hashes, package versions, and SHA-256 of every file in `bundle/`.

`forrest-playground-check` recomputes the file hashes and compares `sources.trees` against the current
git trees of `models/` and `mujoco/`, so unrelated commits elsewhere in the monorepo never invalidate
the bundle while any upstream robot/physics change is caught immediately.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path

from forrest_playground.sources import REPO, Sources, describe, git

SCHEMA = "forrest-playground-bundle/2"
PACKAGES = ("mujoco", "mujoco-warp", "warp-lang", "numpy", "torch")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_hashes(bundle: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(bundle.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(bundle).as_posix()
        if rel.startswith("_tmp/") or p.name.startswith("_"):
            continue
        out[rel] = sha256_file(p)
    return out


def stamp(bundle: Path, src: Sources, notes: dict[str, str] | None = None) -> dict:
    """Write a fresh `manifest.json` for a full `forrest-playground-build` build."""
    try:
        builder = {
            "tree": git(REPO, "rev-parse", "HEAD:playground/src"),
            "dirty": bool(git(REPO, "status", "--porcelain", "--", "playground/src")),
        }
    except Exception:  # noqa: BLE001 - fresh checkout without commits
        builder = {"tree": None, "dirty": True}
    env: dict[str, str | None] = {}
    for pkg in PACKAGES:
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    m = {
        "schema": SCHEMA,
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "builder": builder,
        "sources": describe(src),
        "environment": env,
        "notes": notes or {},
        "files": file_hashes(bundle),
    }
    (bundle / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m


def update_manifest_files(bundle: Path, paths: list[Path], notes: dict[str, str] | None = None) -> dict:
    """Incrementally update hashes for newly added/updated recording files without overwriting the
    original build's `sources` trees or `built_at`."""
    mpath = bundle / "manifest.json"
    if not mpath.is_file():
        sys.exit("bundle/manifest.json missing: run `forrest-playground-build` first.")
    m = json.loads(mpath.read_text(encoding="utf-8"))
    files = dict(m.get("files") or {})
    for p in paths:
        if p.is_file():
            files[p.resolve().relative_to(bundle.resolve()).as_posix()] = sha256_file(p)
    m["files"] = dict(sorted(files.items()))
    if notes:
        m["notes"] = {**(m.get("notes") or {}), **notes}
    mpath.write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m
