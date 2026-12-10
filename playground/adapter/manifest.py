"""Bundle manifest: what the bundle was built from, and a hash of every file in it.

bundle/manifest.json
    schema           "forrest-playground-bundle/1"
    built_at         UTC time of the build
    builder          monorepo commit and whether playground/ had uncommitted changes
    sources          monorepo commit and whether models/ / mujoco/ / tendons/ had uncommitted changes
    environment      Python package versions used to read the sources
    files            {relative path: sha256}

`python playground/adapter/check_bundle.py` recomputes the hashes and compares `sources` with the current
monorepo HEAD commit, so a stale, hand-edited, or partially rebuilt bundle is caught.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from importlib import metadata
from pathlib import Path

from sources import REPO, Sources, _git, describe

SCHEMA = "forrest-playground-bundle/1"
PACKAGES = ("mujoco", "mujoco-warp", "warp-lang", "numpy", "torch")


def file_hashes(bundle: Path) -> dict:
    out = {}
    for p in sorted(bundle.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(bundle).as_posix()
        # Skip transient scratch files written by WarpSim helpers
        if rel.startswith("_tmp/") or p.name.startswith("_"):
            continue
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def stamp(bundle: Path, src: Sources, notes: dict | None = None) -> dict:
    try:
        builder = {
            "commit": _git(REPO, "rev-parse", "HEAD"),
            "dirty": bool(_git(REPO, "status", "--porcelain", "--", "playground/adapter", "playground/web")),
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
        "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "builder": builder,
        "sources": describe(src),
        "environment": env,
        "notes": notes or {},
        "files": file_hashes(bundle),
    }
    (bundle / "manifest.json").write_text(json.dumps(m, indent=1))
    return m
