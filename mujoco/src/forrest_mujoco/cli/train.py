"""Train a Forrest locomotion policy with PPO (RSL-RL) on MuJoCo Warp.

Used by: `forrest-train`; tests use `build_cfg` and `parse_train_cli`.

Usage (GPU machine):
    forrest-train                                                                # models/v1 + current training
    forrest-train --env.num-envs 4096 --run-name test
    forrest-train --tendons.baseline.stiffness.gst 40000 --robot.substeps 8 --env.weights.push_off 0.5
    forrest-train --config configs/legacy/training/baseline.yaml                 # the recipe of baseline_v2
    forrest-train --resume logs/rsl_rl/forrest_mujoco/<run>/model_500.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import tyro
import yaml

from forrest_mujoco.cfg import ForrestCfg, PpoCfg
from forrest_mujoco.config import load_profile
from forrest_mujoco.paths import (
    DEFAULT_MODEL_VERSION,
    DEFAULT_TRAINING,
    FORREST_ROOT,
    LOGS,
    MODEL_DIRS,
    PROFILE_DIRS,
    repo_path,
    to_repo_relative,
)
from forrest_mujoco.rl.env import EnvCfg, ForrestEnv


def runner_cfg(
    ppo_or_profile: PpoCfg | str | Path,
    experiment: str,
    run_name: str,
    max_iterations: int,
    save_interval: int,
) -> dict:
    if isinstance(ppo_or_profile, PpoCfg):
        alg, pol, run = ppo_or_profile.algorithm, ppo_or_profile.policy, ppo_or_profile.runner
    else:
        a = load_profile(ppo_or_profile).agent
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
    """Legacy preset/override builder kept for backwards compatibility and tests."""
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


@dataclass
class TrainCfg(ForrestCfg):
    """Full training CLI config: ForrestCfg + run control options."""

    model: str = DEFAULT_MODEL_VERSION
    config: str = str(DEFAULT_TRAINING)
    run_name: str = ""
    experiment: str = "forrest_mujoco"
    save_interval: int = 50
    symmetry: bool = True
    mirror_loss: float = 0.1
    resume: str | None = None
    dry_run: bool = False


def parse_train_cli(argv: list[str] | None = None) -> TrainCfg:
    """Parse `forrest-train` CLI via tyro, loading `--model` and `--config` defaults first."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model", default=DEFAULT_MODEL_VERSION)
    pre.add_argument("--config", default=str(DEFAULT_TRAINING))
    known, _ = pre.parse_known_args(argv)

    training_path = repo_path(known.config) if known.config else None
    preset = (
        yaml.safe_load(training_path.read_text(encoding="utf-8")) or {}
        if training_path and training_path.exists()
        else {}
    )
    if known.model in MODEL_DIRS:
        base = ForrestCfg.from_model(known.model, training=training_path)
    elif known.model in PROFILE_DIRS:
        base = ForrestCfg.from_profile(PROFILE_DIRS[known.model], training=training_path, model_version=known.model)
    else:
        base = ForrestCfg.from_model(Path(known.model), training=training_path)

    default = TrainCfg(
        robot=base.robot,
        tendons=base.tendons,
        actuators=base.actuators,
        sim2real=base.sim2real,
        env=base.env,
        ppo=base.ppo,
        model=known.model,
        config=str(training_path or ""),
        run_name=str(preset.get("run_name", "")),
        experiment=str(preset.get("experiment", "forrest_mujoco")),
        save_interval=int(preset.get("save_interval", 50)),
        symmetry=bool(preset.get("symmetry", True)),
        mirror_loss=float(preset.get("mirror_loss", 0.1)),
    )
    return tyro.cli(TrainCfg, default=default, args=argv)


def main(argv: list[str] | None = None) -> None:
    cfg = parse_train_cli(argv if argv is not None else sys.argv[1:])
    ForrestEnv._sim2real_spec(cfg.env, sim2real=cfg.sim2real)
    if cfg.dry_run:
        print(
            json.dumps(
                {
                    "model_version": cfg.robot.model_version,
                    "env_cfg": asdict(cfg.env),
                    "symmetry": cfg.symmetry,
                    "mirror_loss": cfg.mirror_loss,
                    "num_envs": cfg.env.num_envs,
                    "max_iterations": cfg.ppo.runner.max_iterations,
                },
                indent=2,
                default=str,
            )
        )
        return
    from rsl_rl.runners import OnPolicyRunner  # train extra only; --dry-run works without it

    torch.manual_seed(cfg.env.seed)

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = LOGS / "rsl_rl" / cfg.experiment / (stamp + (f"_{cfg.run_name}" if cfg.run_name else ""))
    log_dir.mkdir(parents=True, exist_ok=True)

    # Build the MuJoCo XML from the resolved config into the run dir so XML and params cannot drift.
    from forrest_mujoco.tendons.builder import build

    params_dir = log_dir / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    built_xml = params_dir / "model.xml"
    scene_path = FORREST_ROOT / cfg.robot.scene_path
    build(scene_path, built_xml, tendons=cfg.tendons, robot=cfg.robot)
    cfg.env.model = str(built_xml)

    from forrest_core.versioning import write_run_bundle

    write_run_bundle(log_dir, cfg, built_xml, name=cfg.run_name or log_dir.name)

    train_cfg = runner_cfg(cfg.ppo, cfg.experiment, cfg.run_name, cfg.ppo.runner.max_iterations, cfg.save_interval)
    if cfg.env.critic_obs:
        train_cfg["obs_groups"]["critic"] = ["critic"]
    if cfg.symmetry or cfg.mirror_loss > 0:
        train_cfg["algorithm"]["symmetry_cfg"] = {
            "use_data_augmentation": bool(cfg.symmetry),
            "use_mirror_loss": cfg.mirror_loss > 0,
            "mirror_loss_coeff": cfg.mirror_loss,
            "data_augmentation_func": "forrest_mujoco.rl.symmetry:mirror_obs_actions",
        }
    saved_cfg = asdict(cfg.env)
    saved_cfg["model"], saved_cfg["profile"] = to_repo_relative(cfg.env.model), to_repo_relative(cfg.env.profile)
    (log_dir / "env_cfg.json").write_text(json.dumps(saved_cfg, indent=2))
    (log_dir / "train_cfg.json").write_text(json.dumps(train_cfg, indent=2))

    print(f"Creating {cfg.env.num_envs} environments (first run compiles GPU kernels, ~1-2 min) ...")
    env = ForrestEnv(cfg.env, actuators=cfg.actuators, robot=cfg.robot, sim2real=cfg.sim2real)
    print(
        f"obs dim {env.get_observations()['policy'].shape[1]}, actions {env.num_actions}, "
        f"episode {env.max_episode_length} steps, control dt {env.dt * 1000:.0f} ms. Logging to {log_dir}"
    )
    runner = OnPolicyRunner(env, train_cfg, log_dir=str(log_dir), device="cuda:0")
    if cfg.resume:
        runner.load(cfg.resume)
    runner.learn(num_learning_iterations=cfg.ppo.runner.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
