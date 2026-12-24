"""Bundle manifest: upstream git tree hashes, package versions, and SHA-256 of every file in `bundle/`.

`forrest-playground-check` recomputes the file hashes and compares `sources.trees` against the current
git trees of `models/` and `mujoco/`, so unrelated commits elsewhere in the monorepo never invalidate
the bundle while any upstream robot/physics change is caught immediately.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from importlib import metadata
from pathlib import Path

from forrest_playground.sources import REPO, Sources, builder_state, describe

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
        if p.name.startswith("_"):
            continue
        out[rel] = sha256_file(p)
    return out


def stamp(bundle: Path, src: Sources, notes: dict[str, str] | None = None) -> dict:
    """Write a fresh `manifest.json` for a full `forrest-playground-build` build."""
    env: dict[str, str | None] = {}
    for pkg in PACKAGES:
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    m = {
        "schema": SCHEMA,
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "builder": builder_state(REPO),
        "sources": describe(src),
        "environment": env,
        "notes": notes or {},
        "files": file_hashes(bundle),
    }
    (bundle / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m
