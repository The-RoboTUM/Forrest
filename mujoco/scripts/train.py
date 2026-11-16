#!/usr/bin/env python3
"""Train a Forrest locomotion policy with PPO (RSL-RL) on MuJoCo Warp.

The PPO settings come from the parameter profile's agent.yaml (the same values Isaac Lab uses: actor/critic
MLP 512-256-128 ELU, init noise std 1.6, lr 1e-4 adaptive, gamma 0.99, lambda 0.95, clip 0.2, entropy 0.008,
5 epochs x 4 mini-batches, 24 steps per env). The task is forrest_rl/env.py.

Logs and checkpoints: logs/rsl_rl/forrest_mujoco/<date>_<run-name>/ (TensorBoard + model_<it>.pt + config).

Usage (GPU machine):
    python scripts/train.py --num-envs 4096 --max-iterations 1500
    python scripts/train.py --no-curriculum                      # Isaac's fixed 3.2 m/s command
    python scripts/train.py --gait-weight 0                      # without the gait-clock reward
    python scripts/train.py --weight track_lin_vel_xy_exp=6.0    # change any reward weight (repeatable)
    python scripts/train.py --symmetry                           # left-right symmetry augmentation (forrest_rl/symmetry.py)
    python scripts/train.py --env lin_vel_std=1.0                # change any other EnvCfg field (repeatable)
    python scripts/train.py --symmetry --mirror-loss 0.1         # + mirror loss: penalizes pi(mirror(s)) != mirror(pi(s))
    python scripts/train.py --resume logs/rsl_rl/forrest_mujoco/<run>/model_500.pt
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from forrest_rl.env import EnvCfg, ForrestEnv  # noqa: E402
from forrest_rl.warp_sim import load_forrest_parameter_config  # noqa: E402
from forrest_rl.policy import repo_path, to_repo_relative  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402


def runner_cfg(profile, experiment, run_name, max_iterations, save_interval) -> dict:
    """RSL-RL 5 runner config built from the profile's agent.yaml (Isaac's PPO settings)."""
    a = load_forrest_parameter_config(profile).agent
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--max-iterations", type=int, default=1500)
    ap.add_argument("--save-interval", type=int, default=50)
    ap.add_argument("--run-name", default="")
    ap.add_argument("--experiment", default="forrest_mujoco")
    ap.add_argument("--model", default=None, help="native-tendon scene (default: recommended model)")
    ap.add_argument("--profile", default=None, help="parameter profile (default: figure1)")
    ap.add_argument("--no-curriculum", action="store_true", help="Isaac's fixed command range instead of the speed curriculum")
    ap.add_argument("--gait-weight", type=float, default=None, help="weight of the gait-clock reward (0 disables)")
    ap.add_argument(
        "--weight", action="append", default=[], metavar="NAME=VALUE",
        help="override a reward weight, e.g. track_lin_vel_xy_exp=6.0 (see EnvCfg.weights)",
    )
    ap.add_argument(
        "--env", action="append", default=[], metavar="NAME=VALUE",
        help="override an EnvCfg field, e.g. lin_vel_std=1.0 or swing_height=0.1 (see forrest_rl/env.py)",
    )
    ap.add_argument("--symmetry", action="store_true", help="left-right symmetry data augmentation in PPO")
    ap.add_argument("--mirror-loss", type=float, default=0.0, help="weight of the symmetry (mirror) loss, 0 = off")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="checkpoint to continue from")
    args = ap.parse_args()

    cfg = EnvCfg(num_envs=args.num_envs, curriculum=not args.no_curriculum, seed=args.seed)
    if args.model:
        cfg.model = str(repo_path(args.model))
    if args.profile:
        cfg.profile = str(repo_path(args.profile))
    if args.gait_weight is not None:
        cfg.weights["gait_clock"] = args.gait_weight
    for item in args.weight:
        name, value = item.split("=", 1)
        if name not in cfg.weights:
            raise SystemExit(f"unknown reward '{name}', choose from {sorted(cfg.weights)}")
        cfg.weights[name] = float(value)
    for item in args.env:
        name, value = item.split("=", 1)
        if name in ("weights", "num_envs") or not hasattr(cfg, name):
            raise SystemExit(f"unknown/unsupported EnvCfg field '{name}'")
        old = getattr(cfg, name)
        if isinstance(old, bool):
            new = value.lower() in ("1", "true", "yes")
        elif isinstance(old, tuple):  # e.g. --env lin_vel_x=0,4.0
            new = tuple(float(x) for x in value.split(","))
        else:
            new = type(old)(value)
        setattr(cfg, name, new)
    torch.manual_seed(args.seed)

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = REPO / "logs" / "rsl_rl" / args.experiment / (stamp + (f"_{args.run_name}" if args.run_name else ""))
    log_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = runner_cfg(cfg.profile, args.experiment, args.run_name, args.max_iterations, args.save_interval)
    if args.symmetry or args.mirror_loss > 0:
        train_cfg["algorithm"]["symmetry_cfg"] = {
            "use_data_augmentation": bool(args.symmetry),
            "use_mirror_loss": args.mirror_loss > 0,
            "mirror_loss_coeff": args.mirror_loss,
            "data_augmentation_func": "forrest_rl.symmetry:mirror_obs_actions",
        }
    saved_cfg = asdict(cfg)
    saved_cfg["model"], saved_cfg["profile"] = to_repo_relative(cfg.model), to_repo_relative(cfg.profile)  # portable
    (log_dir / "env_cfg.json").write_text(json.dumps(saved_cfg, indent=2))
    (log_dir / "train_cfg.json").write_text(json.dumps(train_cfg, indent=2))

    print(f"Creating {cfg.num_envs} environments (first run compiles GPU kernels, ~1-2 min) ...")
    env = ForrestEnv(cfg)
    print(f"obs dim {env.get_observations()['policy'].shape[1]}, actions {env.num_actions}, "
          f"episode {env.max_episode_length} steps, control dt {env.dt * 1000:.0f} ms. Logging to {log_dir}")
    runner = OnPolicyRunner(env, train_cfg, log_dir=str(log_dir), device="cuda:0")
    if args.resume:
        runner.load(args.resume)
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
