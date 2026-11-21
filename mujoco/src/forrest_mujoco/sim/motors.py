"""Motor models of the real Forrest actuators, used by forrest_mujoco.sim.warp_sim when ``motor_model="hardware_v1"``.

Every value here comes from a datasheet or is a marked assumption; change them here, not in the kernel.

Actuators (per leg):
  hip roll      CubeMars AK10-9 V3.0 KV60, direct drive              (assumption: no extra reduction)
  knee flexor   CubeMars AK10-9 V3.0 KV60, direct drive on the winch (assumption: no extra reduction)
  hip swing + hip lateral   two maxon HEJ 70-48-60 through a 1:1 differential (assumption: HEJ 70, ratio 1:1):
      motor 1 speed = swing + lateral, motor 2 speed = swing - lateral
      swing torque = tau1 + tau2,     lateral torque = tau1 - tau2
Supply: 48 V (assumption).

Torque-speed envelope: the most torque a motor can push *in the direction it is moving* at |speed| (piecewise
linear through ``curve`` = 4 (speed rad/s, torque N*m) points, 0 beyond the last). Braking (torque against the
motion) is limited by ``peak`` only.
Heat: ``h`` follows the squared motor torque with the winding time constant ``tau_th``; while sqrt(h) is above the
continuous torque ``cont`` the available peak torque falls linearly to ``cont`` (reached at 1.1 x ``cont``),
like the drives' i2t protection. With these constants a cold HEJ 70 at 63 N*m hits it after about 2 s
(datasheet: 1-2 s).

Sources: maxon HEJ 70-48-60 datasheet rev 1.2 (Jun 2026); CubeMars AK10-9 V3.0 KV60 product page.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MotorType:
    name: str
    peak: float  # N*m, short-time maximum
    cont: float  # N*m, continuous
    curve: tuple  # 4 (speed rad/s, torque N*m) points of the motoring envelope at 48 V
    armature: float  # kg*m^2, rotor + gear inertia reflected to the output
    friction: float  # N*m, output friction (backdrive torque)
    tau_th: float  # s, winding thermal time constant


# HEJ 70 @ 48 V: 63 N*m peak (1-2 s), 27 N*m continuous, 17.8 rad/s max; operating points 50 N*m @ 10 rad/s and
# 30 N*m @ 15 rad/s; 112 kg*cm^2 at the joint; backdrive < 1.0 N*m; winding time constant 12 s.
HEJ70 = MotorType("HEJ 70-48-60", 63.0, 27.0, ((0.0, 63.0), (10.0, 50.0), (15.0, 30.0), (17.8, 0.0)), 0.0112, 1.0, 12.0)
# AK10-9 @ 48 V: 53 N*m peak, 18 N*m rated, 320 rpm = 33.5 rad/s no-load; full torque up to ~84 % of no-load
# (peak current 31.9 A x 0.248 ohm leaves 40.1 of 48 V for back-EMF); rotor 1002 g*cm^2 x 9^2.
# Backdrive and thermal time constant not published: 0.5 N*m and 20 s assumed.
AK10_9 = MotorType("AK10-9 V3.0 KV60", 53.0, 18.0, ((0.0, 53.0), (28.1, 53.0), (30.8, 26.5), (33.5, 0.0)), 0.0081, 0.5, 20.0)

# layout per leg: single motors (joint suffix -> type) and the differential pair (swing, lateral) -> type
SINGLE = {"0_acetabulofemoral_roll": AK10_9, "8_knee_flexor": AK10_9}
DIFFERENTIAL = (("2_pseudo_acetabulofemoral_flexion", "1_acetabulofemoral_lateral"), HEJ70)


def hardware_v1_units(legs=("l", "r")):
    """Motor units in a fixed order: per leg (roll, knee flexor, differential).

    Returns (units, motors): units = list of (kind, joint_a, joint_b, motor_1, motor_2) with kind 0 = single,
    1 = differential; motors = list of MotorType (index = motor id).
    """
    units, motors = [], []
    for s in legs:
        for suffix in ("0_acetabulofemoral_roll", "8_knee_flexor"):
            units.append((0, f"{s}{suffix}", None, len(motors), -1))
            motors.append(SINGLE[suffix])
        (swing, lateral), typ = DIFFERENTIAL
        units.append((1, f"{s}{swing}", f"{s}{lateral}", len(motors), len(motors) + 1))
        motors += [typ, typ]
    return units, motors
