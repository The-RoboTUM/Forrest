"""Robot and physics configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RobotCfg:
    """Ground-truth robot asset and MuJoCo physics settings."""

    model_version: str = "v1"
    scene_path: str = "models/complex/mjcf/scene_forrest_isaac.xml"
    urdf_path: str = "models/complex/urdf/forrest_isaac.urdf"
    meshes_dir: str = "models/complex/meshes"
    timestep: float = 0.002
    substeps: int = 10
    integrator: str = "implicitfast"
    njmax: int = 512
    nconmax: int | None = None
    foot_friction: float = 1.1
    initial_base_position: tuple[float, float, float] = (0.0, 0.0, 1.32)
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)

    @property
    def control_dt(self) -> float:
        """Policy control period in seconds."""
        return self.timestep * self.substeps

    @classmethod
    def from_profile_dict(cls, data: dict[str, Any], *, model_version: str = "v1") -> RobotCfg:
        """Build from a merged profile dictionary (robot.yaml)."""
        robot = data.get("robot", {})
        physics = data.get("physics", {})
        training_events = data.get("training", {}).get("events", {})
        foot_range = training_events.get("foot_dynamic_friction_range")
        foot_friction = float(foot_range[1]) if foot_range else cls.foot_friction
        pos = robot.get("initial_base_position")
        grav = physics.get("gravity")
        return cls(
            model_version=model_version,
            foot_friction=foot_friction,
            initial_base_position=(float(pos[0]), float(pos[1]), float(pos[2])) if pos else cls.initial_base_position,
            gravity=(float(grav[0]), float(grav[1]), float(grav[2])) if grav else cls.gravity,
        )
