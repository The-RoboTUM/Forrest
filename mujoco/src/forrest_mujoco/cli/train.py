"""Train a Forrest locomotion policy with PPO (RSL-RL) on MuJoCo Warp.

Used by: `forrest-train`; tests use `build_cfg`.

The PPO settings come from the profile's ppo.yaml (configs/current; the same values Isaac Lab uses: actor/critic
MLP 512-256-128 ELU, init noise std 1.6, lr 1e-4 adaptive, gamma 0.99, lambda 0.95, clip 0.2, entropy 0.008,
5 epochs x 4 mini-batches, 24 steps per env). The task is forrest_mujoco/rl/env.py.

Logs and checkpoints: logs/rsl_rl/forrest_mujoco/<date>_<run-name>/ (TensorBoard + model_<it>.pt + config).

A training run is described by a preset: configs/current/training.yaml by default (reward weights, EnvCfg
fields, PPO options); older ones are in configs/legacy/training/. Command-line options override the preset.

Usage (GPU machine):
    forrest-train                                                                # the current setup
    forrest-train --num-envs 4096 --run-name test
    forrest-train --weight track_lin_vel_xy_exp=6.0 --env lin_vel_std=1.0        # single overrides (repeatable)
    forrest-train --config configs/legacy/training/baseline.yaml                 # the recipe of baseline_v2
    forrest-train --resume logs/rsl_rl/forrest_mujoco/<run>/model_500.pt

Preset format (YAML; every key optional):
    num_envs: 16384
    max_iterations: 3000
    symmetry: true          # left-right data augmentation (forrest_mujoco/rl/symmetry.py)
    mirror_loss: 0.1        # penalizes pi(mirror(s)) != mirror(pi(s))
    weights: {gait_clock: 4.0, push_off: 3.0}          # reward weights (EnvCfg.weights)
    env: {motor_model: hardware_v1, lin_vel_x: [0, 5]}  # any other EnvCfg field
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from typing import Any

import torch

from forrest_mujoco.config import load_profile
from forrest_mujoco.paths import DEFAULT_TRAINING, LOGS, repo_path, to_repo_relative
from forrest_mujoco.rl.env import EnvCfg, ForrestEnv


def runner_cfg(profile: str, experiment: str, run_name: str, max_iterations: int, save_interval: int) -> dict:
    a = load_profile(profile).agent
    alg, pol, run = a.algorithm, a.policy, a.runner
    return {
        "num_steps_per_env": int(run.num_steps_per_env),
        "max_iterations": max_iterations,
        "save_interval": save_interval,
        "experiment_name": experiment,
        "run_name": run_name,
        "logger": "tensorboard",
        "check_for_nan": True,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": float(alg.value_loss_coef),
            "use_clipped_value_loss": bool(alg.use_clipped_value_loss),
            "clip_param": float(alg.clip_param),
            "entropy_coef": float(alg.entropy_coef),
            "num_learning_epochs": int(alg.num_learning_epochs),
            "num_mini_batches": int(alg.num_mini_batches),
            "learning_rate": float(alg.learning_rate),
            "schedule": str(alg.schedule),
            "gamma": float(alg.gamma),
            "lam": float(alg.lam),
            "desired_kl": float(alg.desired_kl),
            "max_grad_norm": float(alg.max_grad_norm),
            "optimizer": str(alg.optimizer),
            "normalize_advantage_per_mini_batch": bool(alg.normalize_advantage_per_mini_batch),
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": list(pol.actor_hidden_dims),
            "activation": str(pol.activation),
            "obs_normalization": bool(pol.actor_obs_normalization),
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": float(pol.init_noise_std),
                "std_type": str(pol.noise_std_type),
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": list(pol.critic_hidden_dims),
            "activation": str(pol.activation),
            "obs_normalization": bool(pol.critic_obs_normalization),
        },
    }


def _parse_value(old: Any, value: str) -> Any:
    if isinstance(old, bool):
        return value.lower() in ("1", "true", "yes")
    if isinstance(old, tuple):
        return tuple(float(x) for x in value.split(","))
    return type(old)(value)


def build_cfg(args: argparse.Namespace, preset: dict) -> EnvCfg:
    cfg = EnvCfg(num_envs=args.num_envs, curriculum=not args.no_curriculum, seed=args.seed)
    for key in ("model", "profile"):
        value = getattr(args, key) or preset.get(key)
        if value:
            setattr(cfg, key, str(repo_path(value)))
    weights = dict(preset.get("weights", {}))
    for item in args.weight:
        name, value = item.split("=", 1)
        weights[name] = float(value)
    if args.gait_weight is not None:
        weights["gait_clock"] = args.gait_weight
    for name, value in weights.items():
        if name not in cfg.weights:
            raise SystemExit(f"unknown reward '{name}', choose from {sorted(cfg.weights)}")
        cfg.weights[name] = float(value)
    fields_ = dict(preset.get("env", {}))
    for item in args.env:
        name, value = item.split("=", 1)
        fields_[name] = _parse_value(getattr(cfg, name, None), value) if hasattr(cfg, name) else value
    for name, value in fields_.items():
        if name in ("weights", "num_envs") or not hasattr(cfg, name):
            raise SystemExit(f"unknown/unsupported EnvCfg field '{name}'")
        old = getattr(cfg, name)
        setattr(cfg, name, tuple(value) if isinstance(old, tuple) else type(old)(value) if old is not None else value)
    ForrestEnv._sim2real_spec(cfg)  # so --dry-run and the saved env_cfg.json show the profile's sensor values
    return cfg


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(DEFAULT_TRAINING))
    known, _ = pre.parse_known_args()
    preset = {}
    if known.config:
        import yaml

        preset = yaml.safe_load(repo_path(known.config).read_text()) or {}

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--config", default=str(DEFAULT_TRAINING), help="training preset (YAML); default: the current setup"
    )
    ap.add_argument("--num-envs", type=int, default=preset.get("num_envs", 4096))
    ap.add_argument("--max-iterations", type=int, default=preset.get("max_iterations", 1500))
    ap.add_argument("--save-interval", type=int, default=preset.get("save_interval", 50))
    ap.add_argument("--run-name", default=preset.get("run_name", ""))
    ap.add_argument("--experiment", default=preset.get("experiment", "forrest_mujoco"))
    ap.add_argument("--model", default=None, help="native-tendon scene (default: preset, else the training model)")
    ap.add_argument("--profile", default=None, help="parameter profile folder (default: preset, else configs/current)")
    ap.add_argument(
        "--no-curriculum",
        action="store_true",
        default=not preset.get("curriculum", True),
        help="Isaac's fixed command range instead of the speed curriculum",
    )
    ap.add_argument("--gait-weight", type=float, default=None, help="weight of the gait-clock reward (0 disables)")
    ap.add_argument(
        "--weight",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override a reward weight, e.g. track_lin_vel_xy_exp=6.0 (see EnvCfg.weights)",
    )
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override an EnvCfg field, e.g. lin_vel_std=1.0 (see forrest_mujoco/rl/env.py)",
    )
    ap.add_argument(
        "--symmetry",
        action="store_true",
        default=bool(preset.get("symmetry", False)),
        help="left-right symmetry data augmentation in PPO",
    )
    ap.add_argument(
        "--mirror-loss",
        type=float,
        default=float(preset.get("mirror_loss", 0.0)),
        help="weight of the symmetry (mirror) loss, 0 = off",
    )
    ap.add_argument("--seed", type=int, default=preset.get("seed", 0))
    ap.add_argument("--resume", default=None, help="checkpoint to continue from")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved settings and exit")
    args = ap.parse_args()

    cfg = build_cfg(args, preset)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "env_cfg": asdict(cfg),
                    "symmetry": args.symmetry,
                    "mirror_loss": args.mirror_loss,
                    "num_envs": args.num_envs,
                    "max_iterations": args.max_iterations,
                },
                indent=2,
                default=str,
            )
        )
        return
    from rsl_rl.runners import OnPolicyRunner  # train extra only; --dry-run works without it

    torch.manual_seed(args.seed)

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = LOGS / "rsl_rl" / args.experiment / (stamp + (f"_{args.run_name}" if args.run_name else ""))
    log_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = runner_cfg(cfg.profile, args.experiment, args.run_name, args.max_iterations, args.save_interval)
    if cfg.critic_obs:
        train_cfg["obs_groups"]["critic"] = ["critic"]
    if args.symmetry or args.mirror_loss > 0:
        train_cfg["algorithm"]["symmetry_cfg"] = {
            "use_data_augmentation": bool(args.symmetry),
            "use_mirror_loss": args.mirror_loss > 0,
            "mirror_loss_coeff": args.mirror_loss,
            "data_augmentation_func": "forrest_mujoco.rl.symmetry:mirror_obs_actions",
        }
    saved_cfg = asdict(cfg)
    saved_cfg["model"], saved_cfg["profile"] = to_repo_relative(cfg.model), to_repo_relative(cfg.profile)
    (log_dir / "env_cfg.json").write_text(json.dumps(saved_cfg, indent=2))
    (log_dir / "train_cfg.json").write_text(json.dumps(train_cfg, indent=2))

    print(f"Creating {cfg.num_envs} environments (first run compiles GPU kernels, ~1-2 min) ...")
    env = ForrestEnv(cfg)
    print(
        f"obs dim {env.get_observations()['policy'].shape[1]}, actions {env.num_actions}, "
        f"episode {env.max_episode_length} steps, control dt {env.dt * 1000:.0f} ms. Logging to {log_dir}"
    )
    runner = OnPolicyRunner(env, train_cfg, log_dir=str(log_dir), device="cuda:0")
    if args.resume:
        runner.load(args.resume)
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
