"""Paths from other machines and from older repo versions resolve to this checkout.

Used by: `pytest`, CI.
How: Feeds `repo_path` absolute, relative and pre-rename paths.
"""

from forrest_mujoco.paths import CONFIGS, MODELS, repo_path, to_repo_relative


def test_relative_paths_are_repo_relative():
    assert repo_path("models/proposed.xml") == MODELS / "proposed.xml"


def test_absolute_path_from_another_machine():
    p = repo_path("/workspace/humanoid_workspace/forrest-mujoco/models/proposed.xml")
    assert p == MODELS / "proposed.xml"


def test_legacy_names():
    assert repo_path("src/configs/forrest/j5_20mm") == CONFIGS / "current"
    assert repo_path("/workspace/x/forrest-mujoco/src/configs/forrest/figure1") == CONFIGS / "legacy" / "hardware"
    assert repo_path("configs/proposed") == CONFIGS / "current"
    assert repo_path("configs/training/baseline.yaml") == CONFIGS / "legacy" / "training" / "baseline.yaml"
    assert repo_path("models/scene_forrest_native_tendons_j5_20mm.xml") == MODELS / "proposed.xml"
    assert repo_path("models/scene_forrest_native_tendons.xml") == MODELS / "isaac.xml"


def test_round_trip():
    assert repo_path(to_repo_relative(CONFIGS / "legacy" / "isaac")) == CONFIGS / "legacy" / "isaac"
