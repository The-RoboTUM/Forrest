"""Training presets resolve, command-line overrides win, unknown names are rejected.

Used by: `pytest`, CI.
How: Calls `cli/train.build_cfg` directly, so no GPU or RSL-RL is needed.
"""

import argparse

import pytest
import yaml

from forrest_mujoco.cli.train import build_cfg
from forrest_mujoco.paths import CONFIGS

PRESETS = [CONFIGS / "current" / "training.yaml", *sorted((CONFIGS / "legacy" / "training").glob("*.yaml"))]


def _args(**kw):
    base = dict(num_envs=8, no_curriculum=False, seed=0, model=None, profile=None, weight=[], env=[], gait_weight=None)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p.stem)
def test_preset_resolves(preset):
    data = yaml.safe_load(preset.read_text())
    cfg = build_cfg(_args(), data)
    for name, value in data.get("weights", {}).items():
        assert cfg.weights[name] == value
    assert cfg.profile.endswith("configs/current")


def test_command_line_overrides_preset():
    data = yaml.safe_load((CONFIGS / "legacy" / "training" / "baseline.yaml").read_text())
    cfg = build_cfg(_args(weight=["gait_clock=7"], env=["lin_vel_x=0,3", "obs_contacts=true"]), data)
    assert cfg.weights["gait_clock"] == 7.0
    assert cfg.lin_vel_x == (0.0, 3.0) and cfg.obs_contacts is True


def test_unknown_names_are_rejected():
    with pytest.raises(SystemExit):
        build_cfg(_args(weight=["no_such_reward=1"]), {})
    with pytest.raises(SystemExit):
        build_cfg(_args(), {"env": {"no_such_field": 1}})
