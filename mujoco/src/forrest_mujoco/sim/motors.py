"""Datasheet data of the real actuators (HEJ 90, HEJ 70, AK10-9) and their layout per leg.

Used by: `sim/warp_sim.py` and `rl/env.py` when `motor_model="hardware_v1"`.
How: `MotorType` records plus `hardware_v1_units`, which lists the single motors and differential pairs in kernel order.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MotorType:
    name: str
    peak: float
    cont: float
    curve: tuple  # ((speed rad/s, torque N*m), ...) motoring envelope, speeds ascending
    armature: float
    friction: float
    tau_th: float


# maxon HEJ 90-48-140 datasheet rev 2.3, at 48 V (the robot's supply). The 4-point envelope follows the
# datasheet's 48 V operating points (140 N*m to 5 rad/s, 135 at 6, 100 at 8, 25 at 10) slightly conservatively;
# backdrive "< 1.5 N*m" is taken as 1.5.
HEJ90 = MotorType(
    "HEJ 90-48-140", 140.0, 75.0, ((0.0, 140.0), (6.0, 135.0), (8.0, 100.0), (10.4, 0.0)), 0.045, 1.5, 21.0
)
# maxon HEJ 70-48-60 datasheet rev 1.2, at 48 V.
HEJ70 = MotorType("HEJ 70-48-60", 63.0, 27.0, ((0.0, 63.0), (10.0, 50.0), (15.0, 30.0), (17.8, 0.0)), 0.0112, 1.0, 12.0)
# CubeMars AK10-9 V3.0 KV60 at 48 V. Backdrive 0.5 N*m and tau_th 20 s are assumptions (not published).
AK10_9 = MotorType(
    "AK10-9 V3.0 KV60", 53.0, 18.0, ((0.0, 53.0), (28.1, 53.0), (30.8, 26.5), (33.5, 0.0)), 0.0081, 0.5, 20.0
)

# Names used for these motors in sim2real.yaml.
MOTOR_TYPES = {"hej90": HEJ90, "hej70": HEJ70, "ak10_9": AK10_9}

SINGLE = {"0_acetabulofemoral_roll": HEJ90, "8_knee_flexor": AK10_9}
DIFFERENTIAL = (("2_pseudo_acetabulofemoral_flexion", "1_acetabulofemoral_lateral"), HEJ70)


def hardware_v1_units(legs: tuple[str, ...] = ("l", "r")) -> tuple[list[tuple], list[MotorType]]:
    units, motors = [], []
    for s in legs:
        for suffix in ("0_acetabulofemoral_roll", "8_knee_flexor"):
            units.append((0, f"{s}{suffix}", None, len(motors), -1))
            motors.append(SINGLE[suffix])
        (swing, lateral), typ = DIFFERENTIAL
        # hw_motors relies on motor_2 == motor_1 + 1.
        units.append((1, f"{s}{swing}", f"{s}{lateral}", len(motors), len(motors) + 1))
        motors += [typ, typ]
    return units, motors
