"""The training environment on the CPU (slow: compiles Warp kernels on first use)."""

import numpy as np
import pytest
import torch

from forrest_mujoco.rl.symmetry import mirror_actions, mirror_obs

pytestmark = pytest.mark.slow


def test_reset_and_step(cpu_env):
    env = cpu_env
    obs = env.get_observations()["policy"]
    assert obs.shape == (2, obs.shape[1]) and torch.isfinite(obs).all()
    for _ in range(25):
        obs, rew, done, _ = env.step(torch.zeros(2, env.num_actions))
    assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()


def test_mirror_is_an_involution(cpu_env):
    maps = cpu_env.mirror_maps
    obs = cpu_env.get_observations()["policy"]
    act = torch.randn(4, cpu_env.num_actions)
    assert torch.allclose(mirror_obs(mirror_obs(obs, maps), maps), obs)
    assert torch.allclose(mirror_actions(mirror_actions(act, maps), maps), act)


def test_baseline_policy_walks():
    """v3b at 2 m/s for 4 s on the CPU: no falls, forward progress (reference: 1.78 m/s mean over 6 s)."""
    from forrest_mujoco.rl.checkpoint import find_checkpoint, load_actor, load_env_cfg
    from forrest_mujoco.rl.env import ForrestEnv

    ckpt = find_checkpoint("policies/baseline_v2")
    cfg, _ = load_env_cfg(ckpt.parent)
    cfg.num_envs, cfg.obs_noise, cfg.curriculum = 1, False, False
    cfg.base_com_range = (0.0, 0.0, 0.0)
    cfg.lin_vel_x, cfg.lin_vel_y, cfg.rel_standing_envs = (2.0, 2.0), (0.0, 0.0), 0.0
    env = ForrestEnv(cfg, device="cpu")
    obs = env.get_observations()["policy"]
    net = load_actor(ckpt, obs.shape[1], env.num_actions)
    x0, falls = float(env.sim.qpos[0, 0]), 0
    for _ in range(int(4.0 / env.dt)):
        with torch.no_grad():
            obs, _, done, _ = env.step(net(obs["policy"] if hasattr(obs, "keys") else obs))
        falls += int(done[0])
    dist = np.hypot(float(env.sim.qpos[0, 0]) - x0, float(env.sim.qpos[0, 1]))
    assert falls == 0
    assert dist > 4.0  # > 1 m/s on average
