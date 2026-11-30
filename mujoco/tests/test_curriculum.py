"""The speed curriculum raises vmax only when the robots commanded near it keep up and don't fall.

Used by: `pytest` (fast, no simulator: `_curriculum` runs on a stand-in env).
"""

from types import SimpleNamespace

import torch

from forrest_mujoco.rl.env import EnvCfg, ForrestEnv


def _env(cmd_x, vx, vmax=4.0):
    n = len(cmd_x)
    qpos = torch.zeros(n, 7)
    qpos[:, 3] = 1.0  # identity quaternion: yaw 0
    qvel = torch.zeros(n, 6)
    qvel[:, 0] = torch.tensor(vx)
    commands = torch.zeros(n, 3)
    commands[:, 0] = torch.tensor(cmd_x)
    cfg = EnvCfg(curriculum_interval=1, lin_vel_x=(0.0, 7.0), curriculum_step=0.5)
    return SimpleNamespace(
        c=cfg,
        commands=commands,
        sim=SimpleNamespace(qpos=qpos, qvel=qvel),
        vmax=vmax,
        steps=1,
        cur_speed=torch.zeros(3),
        cur_ratio=0.0,
        cur_falls=0.0,
    )


def _run(env, terminated=None):
    terminated = torch.zeros(len(env.commands), dtype=torch.bool) if terminated is None else terminated
    ForrestEnv._curriculum(env, terminated)
    return env.vmax


def test_raises_when_the_top_band_keeps_up():
    env = _env(cmd_x=[3.8, 4.0, 1.0], vx=[3.6, 3.7, 0.0])
    assert _run(env) == 4.5
    assert abs(env.cur_ratio - (3.6 / 3.8 + 3.7 / 4.0) / 2) < 1e-6


def test_slow_commands_do_not_carry_a_robot_that_cannot_reach_vmax():
    # The old check averaged tracking over all commands in [0, vmax], so easy low commands passed it.
    env = _env(cmd_x=[0.5, 1.0, 1.5, 3.9], vx=[0.5, 1.0, 1.5, 2.8])
    assert _run(env) == 4.0


def test_falls_in_the_top_band_block_the_raise():
    env = _env(cmd_x=[3.8, 4.0], vx=[3.8, 4.0])
    assert _run(env, terminated=torch.tensor([True, False])) == 4.0


def test_no_robot_in_the_top_band_keeps_vmax():
    env = _env(cmd_x=[1.0, 2.0], vx=[1.0, 2.0])
    assert _run(env) == 4.0
