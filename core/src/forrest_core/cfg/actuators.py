"""Actuator group and motor model configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any


@dataclass
class ActuatorGroupCfg:
    """PD gains and effort/velocity limits for one joint group."""

    joint_names_expr: list[str] = field(default_factory=list)
    effort_limit_sim: float = 0.0
    velocity_limit_sim: float = 0.0
    stiffness: float = 0.0
    damping: float = 0.0


@dataclass
class ActuatorsCfg:
    """Actuator configuration (from actuators.yaml + motor_model)."""

    motor_model: str = "hardware_v1"
    flexor_angle_deg: float = 0.0
    pantograph: ActuatorGroupCfg = field(
        default_factory=lambda: ActuatorGroupCfg(
            joint_names_expr=["rp1_pantograph", "lp1_pantograph"],
            effort_limit_sim=10000000000.0,
            velocity_limit_sim=10000.0,
            stiffness=128000.0,
            damping=480.0,
        )
    )
    hip_swing: ActuatorGroupCfg = field(
        default_factory=lambda: ActuatorGroupCfg(
            joint_names_expr=["r2_pseudo_acetabulofemoral_flexion", "l2_pseudo_acetabulofemoral_flexion"],
            effort_limit_sim=100.0,
            velocity_limit_sim=28.0,
            stiffness=400.0,
            damping=2.0,
        )
    )
    hip_roll: ActuatorGroupCfg = field(
        default_factory=lambda: ActuatorGroupCfg(
            joint_names_expr=["r0_acetabulofemoral_roll", "l0_acetabulofemoral_roll"],
            effort_limit_sim=140.0,
            velocity_limit_sim=13.0,
            stiffness=400.0,
            damping=2.0,
        )
    )
    hip_lateral: ActuatorGroupCfg = field(
        default_factory=lambda: ActuatorGroupCfg(
            joint_names_expr=["r1_acetabulofemoral_lateral", "l1_acetabulofemoral_lateral"],
            effort_limit_sim=100.0,
            velocity_limit_sim=28.0,
            stiffness=400.0,
            damping=2.0,
        )
    )
    knee_flex: ActuatorGroupCfg = field(
        default_factory=lambda: ActuatorGroupCfg(
            joint_names_expr=["r8_knee_flexor", "l8_knee_flexor"],
            effort_limit_sim=140.0,
            velocity_limit_sim=13.0,
            stiffness=400.0,
            damping=2.0,
        )
    )
    passive_tendon_chain: ActuatorGroupCfg = field(
        default_factory=lambda: ActuatorGroupCfg(
            joint_names_expr=[
                "l3b_femorotibial_back",
                "l4b_intertarsal_back",
                "l3f_femorotibial_front",
                "l4f_intertarsal_front",
                "l4p_intertarsal_pulley",
                "l5_metatarsophalangeal",
                "l6_interphalangeal",
                "r3b_femorotibial_back",
                "r4b_intertarsal_back",
                "r3f_femorotibial_front",
                "r4f_intertarsal_front",
                "r4p_intertarsal_pulley",
                "r5_metatarsophalangeal",
                "r6_interphalangeal",
            ],
            effort_limit_sim=10000000.0,
            velocity_limit_sim=10000000.0,
            stiffness=0.0,
            damping=0.1,
        )
    )

    @classmethod
    def from_profile_dict(cls, data: dict[str, Any], *, motor_model: str = "hardware_v1") -> ActuatorsCfg:
        """Build from a merged profile dictionary (`actuation:` section)."""
        act = data.get("actuation", {})
        if not act:
            return cls(motor_model=motor_model)
        group_names = {"pantograph", "hip_swing", "hip_roll", "hip_lateral", "knee_flex", "passive_tendon_chain"}
        valid_keys = {f.name for f in fields(cls)} - {"motor_model"}
        unknown = set(act.keys()) - valid_keys
        if unknown:
            raise ValueError(f"Unknown keys in actuation: {sorted(unknown)}")
        kwargs: dict[str, Any] = {"motor_model": motor_model}
        if "flexor_angle_deg" in act:
            kwargs["flexor_angle_deg"] = float(act["flexor_angle_deg"])
        for gname in group_names:
            if gname in act:
                g = act[gname]
                kwargs[gname] = ActuatorGroupCfg(
                    joint_names_expr=list(g["joint_names_expr"]),
                    effort_limit_sim=float(g["effort_limit_sim"]),
                    velocity_limit_sim=float(g["velocity_limit_sim"]),
                    stiffness=float(g["stiffness"]),
                    damping=float(g["damping"]),
                )
        return cls(**kwargs)
