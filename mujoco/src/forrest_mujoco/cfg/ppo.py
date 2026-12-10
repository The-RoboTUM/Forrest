"""PPO algorithm and runner configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any


@dataclass
class PpoRunnerCfg:
    seed: int = 42
    device: str = "cuda:0"
    num_steps_per_env: int = 24
    max_iterations: int = 1500
    save_interval: int = 50
    experiment_name: str = "forrest_rough"
    flat_experiment_name: str = "forrest_flat"
    run_name: str = ""
    logger: str = "tensorboard"
    neptune_project: str = "isaaclab"
    wandb_project: str = "isaaclab"
    empirical_normalization: bool = False
    obs_groups: dict[str, list[str]] | None = None
    clip_actions: float | None = None
    check_for_nan: bool = True
    resume: bool = False
    load_run: str = ".*"
    load_checkpoint: str = "model_.*.pt"
    log_interval: int = 10
    tracking_extra_metrics_interval: int = 10
    tracking_raw_reward_interval: int = 0
    tracking_tendon_metrics_interval: int = 0
    tracking_checkpoint_alias_interval: int = 0
    tracking_checkpoint_artifact_interval: int = 0


@dataclass
class PpoPolicyCfg:
    init_noise_std: float = 1.6
    noise_std_type: str = "scalar"
    state_dependent_std: bool = False
    actor_obs_normalization: bool = False
    critic_obs_normalization: bool = False
    actor_hidden_dims: list[int] = field(default_factory=lambda: [512, 256, 128])
    critic_hidden_dims: list[int] = field(default_factory=lambda: [512, 256, 128])
    activation: str = "elu"


@dataclass
class PpoAlgorithmCfg:
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.008
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1.0e-4
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    optimizer: str = "adam"
    normalize_advantage_per_mini_batch: bool = False


def _from_dict_strict(cls: type, data: dict[str, Any], section: str) -> Any:
    valid = {f.name for f in fields(cls)}
    unknown = set(data.keys()) - valid
    if unknown:
        raise ValueError(f"Unknown keys in {section}: {sorted(unknown)}")
    return cls(**data)


@dataclass
class PpoCfg:
    """PPO configuration (from ppo.yaml `agent:` section)."""

    runner: PpoRunnerCfg = field(default_factory=PpoRunnerCfg)
    policy: PpoPolicyCfg = field(default_factory=PpoPolicyCfg)
    algorithm: PpoAlgorithmCfg = field(default_factory=PpoAlgorithmCfg)

    @classmethod
    def from_profile_dict(cls, data: dict[str, Any]) -> PpoCfg:
        """Build from a merged profile dictionary (`agent:` section)."""
        agent = data.get("agent", {})
        if not agent:
            return cls()
        valid = {"runner", "policy", "algorithm"}
        unknown = set(agent.keys()) - valid
        if unknown:
            raise ValueError(f"Unknown keys in agent: {sorted(unknown)}")
        return cls(
            runner=_from_dict_strict(PpoRunnerCfg, agent.get("runner", {}), "agent.runner"),
            policy=_from_dict_strict(PpoPolicyCfg, agent.get("policy", {}), "agent.policy"),
            algorithm=_from_dict_strict(PpoAlgorithmCfg, agent.get("algorithm", {}), "agent.algorithm"),
        )
