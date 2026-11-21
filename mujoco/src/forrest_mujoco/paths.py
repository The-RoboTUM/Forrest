"""Locations of the repository folders and the sibling checkouts, and path resolution for run configs.

Used by: Every module that touches a file; `repo_path` by training, playing and checkpoint loading.
How: Folders are derived from this file's location; `repo_path` maps relative, foreign-machine and pre-rename paths onto this checkout.
"""

from __future__ import annotations

import os
from pathlib import Path

# Correct only for an editable install (pip install -e).
REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "models"
CONFIGS = REPO / "configs"
POLICIES = REPO / "policies"
OUTPUTS = REPO / "outputs"
LOGS = REPO / "logs"

ROBOT_MODELS = Path(os.environ.get("FORREST_ROBOT_MODELS", REPO.parent / "humanoid_robot_models"))
ISAACNEXT = Path(os.environ.get("ISAACNEXT_DIR", REPO.parent / "IsaacNext"))

PROFILE_DIRS = {
    "proposed": CONFIGS / "current",
    "hardware": CONFIGS / "legacy" / "hardware",
    "isaac": CONFIGS / "legacy" / "isaac",
}
PROFILE_MODELS = {name: MODELS / f"{name}.xml" for name in PROFILE_DIRS}
DEFAULT_PROFILE = PROFILE_DIRS["proposed"]
DEFAULT_MODEL = PROFILE_MODELS["proposed"]
DEFAULT_TRAINING = CONFIGS / "current" / "training.yaml"

# So run configs written before the renames still resolve.
_LEGACY_NAMES = {
    "src/configs/forrest/": "configs/",
    "configs/default": "configs/legacy/isaac",
    "configs/figure1": "configs/legacy/hardware",
    "configs/j5_20mm": "configs/current",
    "configs/proposed": "configs/current",
    "configs/hardware": "configs/legacy/hardware",
    "configs/isaac": "configs/legacy/isaac",
    "configs/training/": "configs/legacy/training/",
    "scene_forrest_native_tendons_j5_20mm_sym.xml": "proposed_sym.xml",
    "scene_forrest_native_tendons_j5_20mm.xml": "proposed.xml",
    "scene_forrest_native_tendons_figure1.xml": "hardware.xml",
    "scene_forrest_native_tendons.xml": "isaac.xml",
}


def repo_path(p: str | Path) -> Path:
    s = str(p)
    if "src/configs/forrest/" in s:
        s = s[s.index("src/configs/forrest/") :]
    for old, new in _LEGACY_NAMES.items():
        s = s.replace(old, new)
    p = Path(s).expanduser()
    if not p.is_absolute():
        return REPO / p
    if p.exists():
        return p
    parts = p.parts
    for marker in (REPO.name, "forrest-mujoco"):
        if marker in parts:
            return REPO.joinpath(*parts[len(parts) - parts[::-1].index(marker) :])
    return p


def to_repo_relative(p: str | Path) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)
