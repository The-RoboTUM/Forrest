"""`ModelSpec`: the physical parameters of one ground-truth model version (`models/<version>/`).

Used by: `forrest_mujoco.cfg.ForrestCfg` (adds the training env and PPO on top), the Isaac adapter, `versioning`.
How: Merges the YAML files of the model folder (robot, tendons, actuators, sim2real) into typed dataclasses.
`sim_dict()` is exactly what the `sim_id` hashes, so anything that changes the physics changes the id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forrest_tendons.parameter_loader import TendonParameters

from forrest_core.cfg import ActuatorsCfg, RobotCfg, Sim2RealCfg
from forrest_core.paths import DEFAULT_MODEL_VERSION, MODEL_DIRS
from forrest_core.yamlio import load_merged, merge, to_plain


@dataclass
class ModelSpec:
    robot: RobotCfg = field(default_factory=RobotCfg)
    tendons: TendonParameters = field(default_factory=TendonParameters)
    actuators: ActuatorsCfg = field(default_factory=ActuatorsCfg)
    sim2real: Sim2RealCfg = field(default_factory=Sim2RealCfg)

    def sim_dict(self) -> dict[str, Any]:
        """The simulation-defining parameters (changes to these change `sim_id`)."""
        return to_plain(
            {"robot": self.robot, "tendons": self.tendons, "actuators": self.actuators, "sim2real": self.sim2real}
        )

    @classmethod
    def from_merged(
        cls, merged: dict[str, Any], *, model_version: str = DEFAULT_MODEL_VERSION, motor_model: str | None = None
    ) -> ModelSpec:
        motor = {} if motor_model is None else {"motor_model": motor_model}
        return cls(
            robot=RobotCfg.from_profile_dict(merged, model_version=model_version),
            tendons=TendonParameters.from_dict(merged.get("tendons")),
            actuators=ActuatorsCfg.from_profile_dict(merged, **motor),
            sim2real=Sim2RealCfg.from_profile_dict(merged),
        )

    @classmethod
    def load(
        cls,
        version: str | Path = DEFAULT_MODEL_VERSION,
        *,
        motor_model: str | None = None,
        model_version: str | None = None,
    ) -> ModelSpec:
        """Load `models/<version>/` (or any folder of parameter YAML files, e.g. a legacy profile)."""
        model_dir = MODEL_DIRS[version] if isinstance(version, str) and version in MODEL_DIRS else Path(version)
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        return cls.from_merged(
            load_merged(model_dir), model_version=model_version or model_dir.name, motor_model=motor_model
        )


def load_model_params(version: str | Path = DEFAULT_MODEL_VERSION, *extra: Path) -> dict[str, Any]:
    """The raw merged parameter dict of a model folder, optionally overlaid with extra YAML files/folders."""
    model_dir = MODEL_DIRS[version] if isinstance(version, str) and version in MODEL_DIRS else Path(version)
    merged = load_merged(model_dir)
    for e in extra:
        if e.exists():
            merge(merged, load_merged(e))
    return merged
