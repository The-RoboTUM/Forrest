"""Parameter distributions from sim2real.yaml: parsing, sampling and per-robot resampling.

Used by: `pytest`; the environment test needs the meshes (slow).
How: samples `Dist` directly, and builds a small CPU environment with `sim2real` on.
"""

import pytest
import torch

from forrest_mujoco.config import load_profile
from forrest_mujoco.sim.sim2real import Dist


def _sample(spec, n=20000, spread=1.0):
    return Dist(spec, spread, "test").sample((n,), torch.Generator().manual_seed(0), "cpu")


def test_distributions():
    assert torch.all(_sample(2.5) == 2.5)
    x = _sample({"mean": 1.0, "std": 0.1, "min": 0.9})
    assert abs(float(x.mean()) - 1.008) < 0.005 and float(x.min()) == pytest.approx(0.9)
    u = _sample({"uniform": [0.6, 1.4]})
    assert 0.6 <= float(u.min()) and float(u.max()) <= 1.4 and abs(float(u.mean()) - 1.0) < 0.01
    assert torch.all(_sample({"mean": 3.0, "std": 1.0}, spread=0.0) == 3.0)
    assert _sample({"std": [0.1, 0.2, 0.3]}, n=5).shape == (5, 3)


def test_typos_are_rejected():
    with pytest.raises(ValueError, match="unknown"):
        Dist({"mean": 1.0, "stdev": 0.1}, 1.0, "test")


def test_current_setup_has_the_distributions():
    spec = load_profile("configs/current").sim2real
    assert spec.motors.ak10_9.peak.mean == 53.0
    assert "tendons" in spec and "sensors" in spec


@pytest.mark.slow
@pytest.mark.meshes
def test_env_draws_per_robot_and_resamples_on_reset():
    from forrest_mujoco.rl.env import EnvCfg, ForrestEnv

    env = ForrestEnv(EnvCfg(num_envs=4, curriculum=False, sim2real=True, motor_model="hardware_v1"), device="cpu")
    mass = env.sim.view("body_mass")[:, 1]
    assert len(set(mass.tolist())) == 4
    before = mass.clone()
    env._reset(torch.tensor([1]))
    assert (mass != before).tolist() == [False, True, False, False]
    obs, rew, _, _ = env.step(torch.zeros(4, env.num_actions))
    assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()


def test_sim2real_and_legacy_randomization_exclude_each_other():
    from forrest_mujoco.rl.env import EnvCfg, ForrestEnv

    with pytest.raises(ValueError, match="replaces rand_"):
        ForrestEnv._sim2real_spec(EnvCfg(sim2real=True, rand_mass=0.1))


def test_settings_read_back_from_json_count_as_off():
    from forrest_mujoco.rl.env import EnvCfg, ForrestEnv

    cfg = EnvCfg(sim2real=True, rand_foot_friction=[0.0, 0.0])  # as loaded from a run's env_cfg.json
    assert ForrestEnv._sim2real_spec(cfg) is not None
