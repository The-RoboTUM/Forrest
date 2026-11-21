"""Parameter profiles: includes, overrides, attribute access."""

import pytest

from forrest_mujoco.config import load_profile


@pytest.mark.parametrize("name", ["isaac", "hardware", "proposed"])
def test_profiles_load(name):
    p = load_profile(f"configs/{name}")
    assert p.tendons.baseline.stiffness.gst == 38100.0
    assert p.actuation.knee_flex.joint_names_expr == ["r8_knee_flexor", "l8_knee_flexor"]
    assert p.agent.runner.num_steps_per_env > 0


def test_includes_override_key_by_key():
    isaac, hardware, proposed = (load_profile(f"configs/{n}") for n in ("isaac", "hardware", "proposed"))
    radii = proposed.tendons.baseline.pulley_radii
    assert radii.gst_5 == pytest.approx(0.020)  # proposed overrides the j5 ring ...
    assert radii.gst_6 == isaac.tendons.baseline.pulley_radii.gst_6  # ... and inherits the rest
    assert hardware.tendons.baseline.pulley_radii.gst_5 == pytest.approx(0.040)  # hardware: CAD radius
    assert proposed.agent == hardware.agent == isaac.agent  # sections a profile doesn't touch come from its includes


def test_missing_entry_is_a_clear_error():
    p = load_profile("configs/isaac")
    with pytest.raises(AttributeError, match="no entry 'not_a_section'"):
        _ = p.not_a_section
