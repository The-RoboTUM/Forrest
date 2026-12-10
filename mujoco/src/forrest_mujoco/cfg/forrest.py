"""`ForrestCfg`: the physical model (`forrest_core.ModelSpec`) plus the training environment and PPO settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml
from forrest_core.cfg import ActuatorsCfg, RobotCfg, Sim2RealCfg
from forrest_core.paths import DEFAULT_MODEL_VERSION, MODEL_DIRS
from forrest_core.spec import ModelSpec
from forrest_core.yamlio import coerce, load_merged, merge
from forrest_core.yamlio import from_yaml as _from_yaml
from forrest_tendons.parameter_loader import TendonParameters

from forrest_mujoco.cfg.ppo import PpoCfg
from forrest_mujoco.paths import CONFIGS, DEFAULT_TRAINING, repo_path
from forrest_mujoco.rl.env import EnvCfg

DEFAULT_PPO = CONFIGS / "current" / "ppo.yaml"


def _apply_training_preset(env: EnvCfg, training_path: Path | None) -> tuple[EnvCfg, dict[str, Any]]:
    if training_path is None or not training_path.exists():
        return env, {}
    preset = yaml.safe_load(training_path.read_text(encoding="utf-8")) or {}
    if "num_envs" in preset:
        env.num_envs = int(preset["num_envs"])
    if "weights" in preset:
        env.weights = {**env.weights, **{k: float(v) for k, v in preset["weights"].items()}}
    env_hints = get_type_hints(EnvCfg)
    for k, v in preset.get("env", {}).items():
        if not hasattr(env, k):
            raise ValueError(f"Unknown key in training.yaml env: '{k}'")
        setattr(env, k, coerce(v, env_hints.get(k, Any), f"env.{k}"))
    return env, preset


def from_yaml(raw: str | Path, cls: type | None = None) -> Any:
    """Parse YAML text or file into `cls` (default `ForrestCfg`) strictly (unknown keys raise ValueError)."""
    return _from_yaml(raw, ForrestCfg if cls is None else cls)


@dataclass
class ForrestCfg:
    """Single typed config tree: physical model + training environment + PPO."""

    robot: RobotCfg = field(default_factory=RobotCfg)
    tendons: TendonParameters = field(default_factory=TendonParameters)
    actuators: ActuatorsCfg = field(default_factory=ActuatorsCfg)
    sim2real: Sim2RealCfg = field(default_factory=Sim2RealCfg)
    env: EnvCfg = field(default_factory=EnvCfg)
    ppo: PpoCfg = field(default_factory=PpoCfg)

    @property
    def spec(self) -> ModelSpec:
        """The physical part (what `sim_id` hashes)."""
        return ModelSpec(robot=self.robot, tendons=self.tendons, actuators=self.actuators, sim2real=self.sim2real)

    def sim_dict(self) -> dict[str, Any]:
        """The simulation-defining subset (changes to these change `sim_id`)."""
        return self.spec.sim_dict()

    @classmethod
    def _build(
        cls,
        merged: dict[str, Any],
        *,
        model_version: str,
        training: str | Path | None,
        ppo_path: str | Path | None,
    ) -> ForrestCfg:
        if "agent" not in merged:  # models/<v>/ holds physics only; the PPO settings live in configs/
            ppo_file = repo_path(ppo_path) if ppo_path is not None else DEFAULT_PPO
            if ppo_file.exists():
                merge(merged, load_merged(ppo_file))
        env, preset = _apply_training_preset(EnvCfg(), repo_path(training) if training else None)
        ppo = PpoCfg.from_profile_dict(merged)
        if "max_iterations" in preset:
            ppo.runner.max_iterations = int(preset["max_iterations"])
        spec = ModelSpec.from_merged(merged, model_version=model_version, motor_model=env.motor_model)
        return cls(
            robot=spec.robot,
            tendons=spec.tendons,
            actuators=spec.actuators,
            sim2real=spec.sim2real,
            env=env,
            ppo=ppo,
        )

    @classmethod
    def from_model(
        cls,
        version: str | Path = DEFAULT_MODEL_VERSION,
        *,
        training: str | Path | None = DEFAULT_TRAINING,
        ppo_path: str | Path | None = None,
    ) -> ForrestCfg:
        """Load physical parameters from `models/<version>/` and training/PPO from `mujoco/configs/`."""
        model_dir = MODEL_DIRS[version] if isinstance(version, str) and version in MODEL_DIRS else Path(version)
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        return cls._build(load_merged(model_dir), model_version=model_dir.name, training=training, ppo_path=ppo_path)

    @classmethod
    def from_profile(
        cls,
        profile_path: str | Path,
        *,
        training: str | Path | None = None,
        model_version: str = DEFAULT_MODEL_VERSION,
    ) -> ForrestCfg:
        """Load from a profile directory (a `models/<v>/` folder or a legacy one under `configs/legacy/`)."""
        return cls._build(
            load_merged(repo_path(profile_path)), model_version=model_version, training=training, ppo_path=None
        )
