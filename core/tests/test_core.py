"""forrest_core: model discovery, ModelSpec, sim_id, policy lookup, and the no-simulator rule."""

import ast
from pathlib import Path

import forrest_core
from forrest_core.paths import MODEL_DIRS, POLICIES_ROOT, find_policy
from forrest_core.spec import ModelSpec
from forrest_core.versioning import compute_sim_id, diff_configs


def test_models_discovered():
    assert "v1" in MODEL_DIRS and (MODEL_DIRS["v1"] / "tendons.yaml").is_file()


def test_model_spec_v1():
    spec = ModelSpec.load("v1")
    assert spec.robot.model_version == "v1"
    assert spec.tendons.baseline.pulley_radii["gst_5"] == 0.02
    assert set(spec.sim_dict()) == {"robot", "tendons", "actuators", "sim2real"}


def test_sim_id_is_deterministic_and_sensitive():
    a, b = ModelSpec.load("v1"), ModelSpec.load("v1")
    assert compute_sim_id(a)[0] == compute_sim_id(b)[0]
    b.robot.substeps += 1
    assert compute_sim_id(a)[0] != compute_sim_id(b)[0]
    assert diff_configs(a.sim_dict(), b.sim_dict())[0][0] == "robot.substeps"


def test_find_policy_by_short_name_or_folder():
    folders = [d for d in POLICIES_ROOT.iterdir() if d.is_dir()]
    assert folders
    for d in folders:
        assert find_policy(d.name) == d
        assert find_policy(d) == d.resolve()
    assert find_policy("no_such_policy") is None


def test_no_simulator_imports():
    banned = {"mujoco", "mujoco_warp", "warp", "isaaclab", "rsl_rl", "forrest_mujoco"}
    for f in Path(forrest_core.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            mods = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            assert not {m.split(".")[0] for m in mods} & banned, f
