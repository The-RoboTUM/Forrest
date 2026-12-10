"""Simulator-agnostic PolicyInterface contract (obs/action layout, scales, PD gains, dt)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from forrest_core.cfg.actuators import ActuatorsCfg
from forrest_core.cfg.robot import RobotCfg

ACTION_JOINTS = (  # Isaac's actuated_joint_names order
    "l0_acetabulofemoral_roll",
    "l1_acetabulofemoral_lateral",
    "l2_pseudo_acetabulofemoral_flexion",
    "r0_acetabulofemoral_roll",
    "r1_acetabulofemoral_lateral",
    "r2_pseudo_acetabulofemoral_flexion",
    "l8_knee_flexor",
    "r8_knee_flexor",
)

_ACTION_SCALE_DEG = {"roll": 15.0, "lateral": 10.0, "flexion": 45.0, "flexor": 203.0}


@dataclass(frozen=True)
class ObsTerm:
    """Single observation block in the flattened policy observation vector."""

    name: str
    dim: int
    scale: float = 1.0
    noise: float = 0.0
    source: str = ""


@dataclass(frozen=True)
class PolicyInterface:
    """Contract between a trained policy and any runtime (MuJoCo, Isaac, ROS 2)."""

    joint_names: tuple[str, ...]
    obs_joint_names: tuple[str, ...]
    default_joint_pos: tuple[float, ...]
    action_scale: tuple[float, ...]
    action_clip: float
    pd_gains: dict[str, tuple[float, float]]
    motor_model: str
    obs_terms: tuple[ObsTerm, ...]
    control_dt: float
    sim_dt: float
    sim_id: str

    @property
    def obs_dim(self) -> int:
        return sum(t.dim for t in self.obs_terms)

    @property
    def action_dim(self) -> int:
        return len(self.joint_names)

    @classmethod
    def from_parts(
        cls,
        *,
        robot: RobotCfg,
        actuators: ActuatorsCfg,
        env: Any,  # the training env config: lin_vel_noise, ang_vel_noise, ..., obs_contacts (forrest_mujoco.rl.env.EnvCfg)
        sim_id: str = "",
        obs_joint_names: Sequence[str] = (),
        default_joint_pos: Sequence[float] = (),
        action_clip: float = 100.0,
    ) -> PolicyInterface:
        scales = tuple(
            math.radians(next(v for k, v in _ACTION_SCALE_DEG.items() if n.endswith(k))) for n in ACTION_JOINTS
        )
        pd_gains = {
            g: (float(getattr(actuators, g).stiffness), float(getattr(actuators, g).damping))
            for g in ("pantograph", "hip_swing", "hip_roll", "hip_lateral", "knee_flex")
        }
        n_obs_j = len(obs_joint_names)
        terms: list[ObsTerm] = [
            ObsTerm("base_lin_vel", 3, 1.0, float(env.lin_vel_noise), "base_state_estimator"),
            ObsTerm("base_ang_vel", 3, 1.0, float(env.ang_vel_noise), "imu"),
            ObsTerm("projected_gravity", 3, 1.0, float(env.gravity_noise), "imu"),
            ObsTerm("commands", 3, 1.0, 0.0, "command"),
            ObsTerm("joint_pos", n_obs_j, 1.0, float(env.joint_pos_noise), "joint_encoders"),
            ObsTerm("joint_vel", n_obs_j, 1.0, float(env.joint_vel_noise), "joint_encoders"),
            ObsTerm("last_action", len(ACTION_JOINTS), 1.0, 0.0, "policy"),
            ObsTerm("gait_clock", 2, 1.0, 0.0, "gait_clock"),
        ]
        if env.obs_contacts:
            terms.append(ObsTerm("foot_contacts", 2, 1.0, float(env.contact_flip_prob), "foot_contacts"))
        return cls(
            joint_names=tuple(ACTION_JOINTS),
            obs_joint_names=tuple(obs_joint_names),
            default_joint_pos=tuple(float(x) for x in default_joint_pos),
            action_scale=scales,
            action_clip=float(action_clip),
            pd_gains=pd_gains,
            motor_model=actuators.motor_model,
            obs_terms=tuple(terms),
            control_dt=float(robot.control_dt),
            sim_dt=float(robot.timestep),
            sim_id=sim_id,
        )
