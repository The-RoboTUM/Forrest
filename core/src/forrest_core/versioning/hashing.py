"""Deterministic ids: `sim_id` (physics + model files + engine versions), config hashes, git state."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import yaml

from forrest_core.paths import FORREST_ROOT, MODEL_DIRS
from forrest_core.yamlio import to_plain


def pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_yaml(data: Any) -> str:
    return yaml.safe_dump(to_plain(data), sort_keys=True)


def model_dir_hash(model_version: str) -> str:
    mdir = MODEL_DIRS.get(model_version)
    if mdir is None or not mdir.is_dir():
        return "none"
    h = hashlib.sha256()
    for p in sorted(mdir.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(mdir)).encode("utf-8"))
            h.update(sha256_file(p).encode("utf-8"))
    return h.hexdigest()[:16]


def git_info() -> dict[str, Any]:
    def _run(*args: str) -> str | None:
        try:
            out = subprocess.check_output(["git", *args], cwd=FORREST_ROOT, stderr=subprocess.DEVNULL, text=True)
            return out.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    commit = _run("rev-parse", "HEAD")
    dirty = bool(_run("status", "--porcelain"))
    describe = _run("describe", "--tags", "--match", "sim/*", "--always")
    return {"git_commit": commit, "dirty": dirty, "git_describe": describe}


def docker_image() -> str | None:
    if Path("/.dockerenv").exists():
        return os.environ.get("IMAGE_NAME", "forrest:dev")
    return None


def compute_sim_id(cfg: Any, model_xml: Path | str | None = None) -> tuple[str, dict[str, Any]]:
    """Compute deterministic `sim_id` from the physical config, model XML, model dir and engine versions.

    `cfg` is a `ModelSpec` or anything with `sim_dict()` and `.robot.model_version` (e.g. `ForrestCfg`).
    """
    sim_yaml = canonical_yaml(cfg.sim_dict())
    model_hash = model_dir_hash(cfg.robot.model_version)
    versions = {
        "mujoco": pkg_version("mujoco"),
        "mujoco_warp": pkg_version("mujoco-warp"),
        "warp": pkg_version("warp-lang"),
        "forrest_tendons": pkg_version("forrest-tendons"),
    }
    h = hashlib.sha256()
    h.update(sim_yaml.encode("utf-8"))
    h.update(model_hash.encode("utf-8"))
    if model_xml is not None:
        xml_path = Path(model_xml)
        if xml_path.is_file():
            h.update(sha256_file(xml_path).encode("utf-8"))
    h.update(json.dumps(versions, sort_keys=True).encode("utf-8"))
    sim_id = f"sim-{h.hexdigest()[:10]}"
    meta = {
        "sim_id": sim_id,
        "model_version": cfg.robot.model_version,
        "model_hash": f"sha256:{model_hash}",
        "versions": versions,
    }
    return sim_id, meta


def compute_hash(data: Any) -> str:
    return hashlib.sha256(canonical_yaml(data).encode("utf-8")).hexdigest()[:12]
