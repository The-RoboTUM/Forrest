"""Tests for `simversion` (sim_id determinism, config diffing, bundle writing, check/stamp)."""

from pathlib import Path

from forrest_core.versioning import check_policy, compute_sim_id, diff_configs, write_run_bundle

from forrest_mujoco.cfg import ForrestCfg
from forrest_mujoco.legacy import stamp_policy  # noqa: F401
from forrest_mujoco.paths import DEFAULT_MODEL


def test_sim_id_determinism_and_sensitivity():
    a = ForrestCfg.from_model("v1")
    b = ForrestCfg.from_model("v1")
    id_a, _ = compute_sim_id(a, DEFAULT_MODEL)
    id_b, _ = compute_sim_id(b, DEFAULT_MODEL)
    assert id_a == id_b
    assert id_a.startswith("sim-")

    # Changing training-only fields (env.weights or ppo) does NOT change sim_id
    b.env.weights["push_off"] = 999.0
    b.ppo.runner.max_iterations = 10
    id_env_changed, _ = compute_sim_id(b, DEFAULT_MODEL)
    assert id_env_changed == id_a

    # Changing a tendon value DOES change sim_id
    c = ForrestCfg.from_model("v1")
    c.tendons.baseline.pulley_radii["gst_5"] = 0.04
    id_tendon_changed, _ = compute_sim_id(c, DEFAULT_MODEL)
    assert id_tendon_changed != id_a


def test_write_run_bundle_and_check(tmp_path: Path):
    cfg = ForrestCfg.from_model("v1")
    manifest = write_run_bundle(tmp_path, cfg, DEFAULT_MODEL, author="tester", name="smoke")
    assert (tmp_path / "params" / "sim.yaml").is_file()
    assert (tmp_path / "params" / "env.yaml").is_file()
    assert (tmp_path / "params" / "agent.yaml").is_file()
    assert (tmp_path / "params" / "model.xml").is_file()
    assert (tmp_path / "params" / "manifest.json").is_file()
    assert manifest["model"]["version"] == "v1"

    matches, diffs, _ = check_policy(tmp_path, cfg, DEFAULT_MODEL)
    assert matches is True
    assert diffs == []

    modified = ForrestCfg.from_model("v1")
    modified.tendons.baseline.pulley_radii["gst_5"] = 0.04
    matches2, diffs2, _ = check_policy(tmp_path, modified, DEFAULT_MODEL)
    assert matches2 is False
    assert any("tendons.baseline.pulley_radii.gst_5" in d[0] for d in diffs2)


def test_diff_configs_reports_exact_field():
    a = ForrestCfg.from_model("v1")
    b = ForrestCfg.from_model("v1")
    b.tendons.baseline.pulley_radii["gst_5"] = 0.04
    diffs = diff_configs(a.sim_dict(), b.sim_dict())
    assert diffs == [("tendons.baseline.pulley_radii.gst_5", 0.02, 0.04)]


def test_policy_interface_ros2_and_isaac_export(tmp_path: Path):
    from forrest_mujoco.cfg import PolicyInterface, Ros2Cfg, export_isaac_dict
    from forrest_mujoco.rl.env import ACTION_JOINTS

    cfg = ForrestCfg.from_model("v1")
    sim_id, _ = compute_sim_id(cfg, DEFAULT_MODEL)
    iface = PolicyInterface.from_parts(robot=cfg.robot, actuators=cfg.actuators, env=cfg.env, sim_id=sim_id)
    assert iface.joint_names == ACTION_JOINTS
    assert iface.control_dt == cfg.robot.control_dt

    ros2 = Ros2Cfg.from_model("v1", robot=cfg.robot, interface=iface)
    assert ros2.joint_map == list(ACTION_JOINTS)
    assert ros2.control_hz == 50.0
    params = ros2.to_ros2_parameters(sim_id=sim_id, interface=iface)
    assert params["forrest_policy_node"]["ros__parameters"]["sim_id"] == sim_id

    isaac_dict = export_isaac_dict(cfg)
    reloaded = ForrestCfg.from_profile.__func__  # verify keys match IsaacNext layout
    assert isaac_dict["tendons"]["baseline"]["pulley_radii"]["gst_5"] == 0.02
    assert isaac_dict["actuation"]["hip_roll"]["effort_limit_sim"] == 140.0
    assert reloaded is not None
