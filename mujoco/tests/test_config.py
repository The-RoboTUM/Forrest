"""Profiles load, and `includes` merge key by key.

Used by: `pytest`, CI.
How: Loads the three profiles and compares values that each one overrides or inherits.
"""

import pytest

from forrest_mujoco.config import load_profile
from forrest_mujoco.paths import CONFIGS, PROFILE_DIRS


@pytest.mark.parametrize("name", ["isaac", "hardware", "proposed"])
def test_profiles_load(name):
    p = load_profile(PROFILE_DIRS[name])
    assert p.tendons.baseline.stiffness.gst == 38100.0
    assert p.actuation.knee_flex.joint_names_expr == ["r8_knee_flexor", "l8_knee_flexor"]
    if name != "proposed":  # models/v1/ holds physics only; the PPO settings are in configs/current/ppo.yaml
        assert p.agent.runner.num_steps_per_env > 0


def test_includes_override_key_by_key():
    isaac, hardware, proposed = (load_profile(PROFILE_DIRS[n]) for n in ("isaac", "hardware", "proposed"))
    radii = proposed.tendons.baseline.pulley_radii
    assert radii.gst_5 == pytest.approx(0.020)
    assert radii.gst_6 == isaac.tendons.baseline.pulley_radii.gst_6
    assert hardware.tendons.baseline.pulley_radii.gst_5 == pytest.approx(0.040)
    ppo = load_profile(CONFIGS / "current" / "ppo.yaml").agent
    for part in ("policy", "algorithm"):  # current/ppo.yaml omits IsaacNext's logging-only runner settings
        assert ppo[part] == hardware.agent[part] == isaac.agent[part]


def test_missing_entry_is_a_clear_error():
    p = load_profile(PROFILE_DIRS["isaac"])
    with pytest.raises(AttributeError, match="no entry 'not_a_section'"):
        _ = p.not_a_section
