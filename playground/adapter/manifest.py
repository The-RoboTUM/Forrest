"""Bundle manifest: what the bundle was built from, and a hash of every file in it.

bundle/manifest.json
    schema           "forrest-playground-bundle/1"
    built_at         UTC time of the build
    builder          monorepo commit and whether playground/ had uncommitted changes
    sources          monorepo commit and whether upstream folders had uncommitted changes
    environment      Python package versions used to read the sources
    files            {relative path: sha256}

`python playground/adapter/check_bundle.py` recomputes the hashes and compares `sources` with the current
monorepo HEAD commit, so a stale, hand-edited, or partially rebuilt bundle is caught.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path

from sources import REPO, Sources, describe, git

SCHEMA = "forrest-playground-bundle/1"
PACKAGES = ("mujoco", "mujoco-warp", "warp-lang", "numpy", "torch")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_hashes(bundle: Path) -> dict:
    out = {}
    for p in sorted(bundle.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(bundle).as_posix()
        if rel.startswith("_tmp/") or p.name.startswith("_"):
            continue
        out[rel] = sha256_file(p)
    return out


def stamp(bundle: Path, src: Sources, notes: dict | None = None) -> dict:
    """Write a fresh `manifest.json` for a full `build_bundle.py` build."""
    try:
        builder = {
            "commit": git(REPO, "rev-parse", "HEAD"),
            "dirty": bool(git(REPO, "status", "--porcelain", "--", "playground/adapter", "playground/web")),
        }
    except Exception:  # noqa: BLE001 - a fresh checkout without commits
        builder = {"commit": None, "dirty": True}
    env = {}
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
    (bundle / "manifest.json").write_text(json.dumps(m, indent=1))
    return m


def update_manifest_files(bundle: Path, paths: list[Path], notes: dict[str, str] | None = None) -> dict:
    """Incrementally update hashes for newly added/updated recording files without overwriting the
    original build's `sources` commit or `built_at` (so adding a recording never masks a stale bundle)."""
    mpath = bundle / "manifest.json"
    if not mpath.is_file():
        sys.exit("bundle/manifest.json missing: run `python playground/adapter/build_bundle.py` first.")
    m = json.loads(mpath.read_text(encoding="utf-8"))
    files = dict(m.get("files") or {})
    for p in paths:
        if p.is_file():
            files[p.resolve().relative_to(bundle.resolve()).as_posix()] = sha256_file(p)
    m["files"] = dict(sorted(files.items()))
    if notes:
        m["notes"] = {**(m.get("notes") or {}), **notes}
    mpath.write_text(json.dumps(m, indent=1))
    return m
