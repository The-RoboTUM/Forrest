"""Shared pytest fixtures, and skipping of tests whose sibling checkouts are missing.

Used by: Collected by pytest for every test file; CI relies on the skips (no meshes there).
How: Adds skip markers at collection time when the robot meshes or IsaacNext aren't found.
"""

from __future__ import annotations

import mujoco
import pytest

from forrest_mujoco.paths import PROFILE_MODELS, ROBOT_MODELS
from forrest_mujoco.tendons import analytic

MESHES = ROBOT_MODELS / "forrest_urdf" / "meshes_decimated"


def meshes_available() -> bool:
    return MESHES.is_dir() and any(MESHES.glob("*.stl"))


def pytest_collection_modifyitems(config, items):
    skips = {}
    if not meshes_available():
        skips["meshes"] = pytest.mark.skip(reason=f"robot meshes not found ({MESHES}); see docs/getting-started.md")
    if "meshes" in skips or not analytic.available():
        skips["analytic"] = pytest.mark.skip(reason="analytic tendon model (IsaacNext) or robot meshes not found")
    if "meshes" in skips:
        skips["slow"] = skips["meshes"]
    for item in items:
        for marker, skip in skips.items():
            if marker in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def training_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(PROFILE_MODELS["proposed"]))


@pytest.fixture(scope="session")
def cpu_env():
    from forrest_mujoco.rl.env import EnvCfg, ForrestEnv

    cfg = EnvCfg(num_envs=2, curriculum=False)
    return ForrestEnv(cfg, device="cpu")
