"""Locations of the repository's data and of the sibling checkouts it works with.

The package is installed in editable mode (``pip install -e .``) from the repository, so the data folders
(``models/``, ``configs/``, ``policies/``) are found relative to this file.

Sibling checkouts, next to this repository in the workspace (override with environment variables):
    ../humanoid_robot_models   robot description (URDF, meshes), only needed to rebuild models  FORREST_ROBOT_MODELS
    ../IsaacNext               analytic tendon model, only needed by the tendon tools            ISAACNEXT_DIR
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "models"
CONFIGS = REPO / "configs"
POLICIES = REPO / "policies"
OUTPUTS = REPO / "outputs"
LOGS = REPO / "logs"

ROBOT_MODELS = Path(os.environ.get("FORREST_ROBOT_MODELS", REPO.parent / "humanoid_robot_models"))
ISAACNEXT = Path(os.environ.get("ISAACNEXT_DIR", REPO.parent / "IsaacNext"))

# Parameter profiles (configs/<name>) and the native-tendon model built from each (models/<name>.xml):
#   isaac      IsaacNext's values: j5 pulley 40 mm, 26 mm GST preload, IsaacNext attachment points
#   hardware   the robot as built: CAD pulley radii (j5 40 mm), attachment points from the hardware drawing
#              (Figure 1 of the tendon notes), BirdBot tendon calibration
#   proposed   hardware + the proposed 20 mm j5 pulley (design study; the leg holds its stance). Trained on.
PROFILE_MODELS = {name: MODELS / f"{name}.xml" for name in ("isaac", "hardware", "proposed")}
DEFAULT_PROFILE = CONFIGS / "proposed"
DEFAULT_MODEL = PROFILE_MODELS["proposed"]

# Paths written by older versions of this repository -> current location (old run logs keep working)
_LEGACY_NAMES = {
    "src/configs/forrest/": "configs/",
    "configs/default": "configs/isaac",
    "configs/figure1": "configs/hardware",
    "configs/j5_20mm": "configs/proposed",
    "scene_forrest_native_tendons_j5_20mm_sym.xml": "proposed_sym.xml",
    "scene_forrest_native_tendons_j5_20mm.xml": "proposed.xml",
    "scene_forrest_native_tendons_figure1.xml": "hardware.xml",
    "scene_forrest_native_tendons.xml": "isaac.xml",
}


def repo_path(p: str | Path) -> Path:
    """Resolve a path from a config file.

    Relative paths are taken relative to the repository. Absolute paths written on another machine
    (e.g. ``/workspace/.../forrest-mujoco/models/x.xml``) are mapped onto this checkout.
    """
    s = str(p)
    if "src/configs/forrest/" in s:  # old profile location: keep only the repo-relative part
        s = s[s.index("src/configs/forrest/"):]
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
            return REPO.joinpath(*parts[len(parts) - parts[::-1].index(marker):])
    return p


def to_repo_relative(p: str | Path) -> str:
    """Path inside the repository -> repository-relative string (for configs other machines read)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)
