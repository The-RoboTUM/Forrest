"""Makes IsaacNext's analytic tendon model importable without Isaac Lab.

Used by: The tendon tools (`builder.py`, `forrest-derive-rest-lengths`), tests, `analysis/`.
How: Registers `isaaclab` as a bare namespace on the IsaacNext checkout, or on a `git archive` export of its feature/full-model branch.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from forrest_mujoco.paths import ISAACNEXT, REPO

REQUIRED_BRANCH = "feature/full-model"
TENDONS_IN_REPO = "source/isaaclab/isaaclab/tendons"
CACHE = REPO / ".cache" / "isaacnext"


class AnalyticModelNotFound(ImportError):
    pass


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ISAACNEXT), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


# configs/ needs feature/full-model's parameter loader (main rejects it); temporary until merged.
def _branch_export() -> Path | None:
    try:
        if _git("rev-parse", "--abbrev-ref", "HEAD") == REQUIRED_BRANCH:
            return None
        commit = ""
        for ref in (f"origin/{REQUIRED_BRANCH}", REQUIRED_BRANCH):
            try:
                commit = _git("rev-parse", "--short", ref)
                break
            except subprocess.CalledProcessError:
                continue
        if not commit:
            return None
    except (OSError, subprocess.CalledProcessError):
        return None
    out = CACHE / commit
    target = out / "source" / "isaaclab" / "isaaclab"
    if not (target / "tendons").is_dir():
        out.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(
            ["git", "-C", str(ISAACNEXT), "archive", commit, TENDONS_IN_REPO], capture_output=True, check=True
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(out)], input=archive, check=True)
    return target


def isaaclab_source() -> Path:
    export = _branch_export()
    return export if export is not None else ISAACNEXT / "source" / "isaaclab" / "isaaclab"


def available() -> bool:
    return (isaaclab_source() / "tendons" / "models" / "analytic").is_dir()


def isaaclab_tendons() -> types.ModuleType:
    src = isaaclab_source()
    if not available():
        raise AnalyticModelNotFound(
            f"analytic tendon model not found at {src / 'tendons'}.\n"
            f"Clone IsaacNext next to this repository (branch {REQUIRED_BRANCH}) or set ISAACNEXT_DIR."
        )
    pkg = sys.modules.get("isaaclab")
    if pkg is None:
        # A bare namespace skips isaaclab/__init__, which needs the Omniverse install.
        pkg = types.ModuleType("isaaclab")
        pkg.__path__ = [str(src)]
        sys.modules["isaaclab"] = pkg
    elif str(src) not in list(getattr(pkg, "__path__", [])):
        pkg.__path__ = [str(src), *pkg.__path__]
    # Imported by the parameter loader, not needed here.
    for name in ("isaaclab.curriculums", "isaaclab.curriculums.command_bins"):
        sys.modules.setdefault(name, MagicMock())
    import isaaclab.tendons as tendons

    return tendons


def load_parameters(profile: str | Path) -> Any:
    isaaclab_tendons()
    from dataclasses import fields

    from isaaclab.tendons.parameter_loader import ForrestParameterConfig, _merge_dataclass

    from forrest_mujoco.config import load_profile

    # Our loader reads any file layout (configs/current is split by topic); IsaacNext's only reads its own file
    # names, so its typed config is filled from our merged result instead, minus the sections it doesn't know.
    merged = load_profile(profile)
    config = ForrestParameterConfig()
    known = {f.name for f in fields(config)}
    try:
        _merge_dataclass(config, {k: v for k, v in merged.items() if k in known}, path="forrest")
    except ValueError as e:
        if "Unknown Forrest parameter" in str(e):
            raise AnalyticModelNotFound(
                f"{e}\nThe IsaacNext tendon code at {isaaclab_source()} doesn't match the profiles: it must come "
                f"from IsaacNext's {REQUIRED_BRANCH} branch."
            ) from e
        raise
    return config
