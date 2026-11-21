"""Every policy in `policies/` loads with the settings it was trained with.

Used by: `pytest`, CI.
How: Loads each folder's `env_cfg.json` and actor and runs one forward pass.
"""

import pytest
import torch

from forrest_mujoco.paths import POLICIES
from forrest_mujoco.rl.checkpoint import find_checkpoint, load_actor, load_env_cfg

POLICY_DIRS = sorted(p for p in POLICIES.iterdir() if p.is_dir())


@pytest.mark.parametrize("run", POLICY_DIRS, ids=lambda p: p.name)
def test_policy_folder(run):
    ckpt = find_checkpoint(run)
    assert ckpt.name == "policy.pt"
    cfg, _ = load_env_cfg(run)
    assert cfg.model.endswith(".xml") and __import__("os").path.exists(cfg.model)
    assert __import__("os").path.isdir(cfg.profile)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    n_obs = sd["mlp.0.weight"].shape[1]
    net = load_actor(ckpt, n_obs, 8)
    assert net(torch.zeros(1, n_obs)).shape == (1, 8)
