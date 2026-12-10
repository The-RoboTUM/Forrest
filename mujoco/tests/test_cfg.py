"""Tests for the typed config tree (`forrest_mujoco.cfg`) and `models/v1/`."""

import json

import pytest
import tyro

from forrest_mujoco.cfg import ForrestCfg, from_yaml, to_yaml
from forrest_mujoco.paths import DEFAULT_TRAINING, MODEL_DIRS, PROFILE_DIRS


def test_from_model_v1_matches_proposed_profile():
    by_model = ForrestCfg.from_model("v1")
    by_profile = ForrestCfg.from_profile(PROFILE_DIRS["proposed"], training=DEFAULT_TRAINING)
    assert by_model == by_profile
    assert by_model.robot.model_version == "v1"
    assert by_model.robot.control_dt == pytest.approx(0.02)
    assert by_model.tendons.baseline.pulley_radii["gst_5"] == pytest.approx(0.02)
    assert by_model.actuators.hip_roll.effort_limit_sim == pytest.approx(140.0)
    assert by_model.env.num_envs == 16384
    assert by_model.ppo.runner.max_iterations == 3000


@pytest.mark.parametrize("name", ["proposed", "hardware", "isaac"])
def test_from_profile_loads_all(name):
    cfg = ForrestCfg.from_profile(PROFILE_DIRS[name])
    assert cfg.tendons.baseline.stiffness["gst"] == pytest.approx(38100.0)
    assert cfg.actuators.knee_flex.joint_names_expr == ["r8_knee_flexor", "l8_knee_flexor"]
    assert cfg.ppo.runner.num_steps_per_env > 0


def test_yaml_round_trip_and_strict_reload():
    cfg = ForrestCfg.from_model("v1")
    raw = to_yaml(cfg)
    assert "!!python/" not in raw
    reloaded = from_yaml(raw)
    assert reloaded == cfg

    with pytest.raises(ValueError, match="Unknown keys"):
        from_yaml(raw + "\nbogus_top_level: 1\n")


def test_tyro_overrides():
    base = ForrestCfg.from_model("v1")
    overridden = tyro.cli(
        ForrestCfg,
        default=base,
        args=[
            "--tendons.baseline.stiffness.gst",
            "40000.0",
            "--robot.substeps",
            "8",
            "--env.weights.push_off",
            "0.5",
        ],
    )
    assert overridden.tendons.baseline.stiffness["gst"] == pytest.approx(40000.0)
    assert overridden.robot.substeps == 8
    assert overridden.robot.control_dt == pytest.approx(0.016)
    assert overridden.env.weights["push_off"] == pytest.approx(0.5)
    # Unchanged fields stay at their defaults
    assert overridden.actuators == base.actuators


def test_v1_sensors_json_valid():
    data = json.loads((MODEL_DIRS["v1"] / "sensors.json").read_text(encoding="utf-8"))
    assert data["namespace"] == "/forrest"
    names = {s["name"] for s in data["sensors"]}
    assert {"imu", "joint_encoders", "base_state_estimator", "foot_contacts"} <= names
    assert data["actuators"]["ros"]["topic"] == "/forrest/joint_commands"
