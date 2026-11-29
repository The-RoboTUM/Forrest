"""Isaac Lab's initial robot state, reproduced for the MuJoCo models.

Used by: every reset (`warp_sim.py`, `cli/simulate.py`, tendon tools, tests).
How: sets the free joint and the listed joints, then the KFT spool and the j4 pulley lock so the constraints hold.

Source of truth (IsaacNext):
  * source/isaaclab_assets/isaaclab_assets/robots/forrest.py  -> init_state.joint_pos
        j5 (metatarsophalangeal) = -19.9 deg, j6 (interphalangeal) = +25 deg,
        knee flexor = actuation.flexor_angle_deg, pantograph = 0.0, every other joint 0.0
  * configs/forrest/default/base.yaml -> robot.initial_base_position (z = 1.32 m above the ground)

The pantograph actuators hold 0.0 in Isaac ("actuated but always set to 0.0"); at the zero pose the
pantograph four-bar closes exactly at slide 0. The old MuJoCo 'stance' keyframe used 0.04, which tears
the loop open by 40 mm per leg at t=0 and preloads the linkage with ~5 kN.
"""

from __future__ import annotations

import mujoco
import numpy as np

ISAAC_JOINT_POS_DEG = {
    "r5_metatarsophalangeal": -19.9,
    "l5_metatarsophalangeal": -19.9,
    "r6_interphalangeal": 25.0,
    "l6_interphalangeal": 25.0,
}
ISAAC_BASE_HEIGHT = 1.32  # m above the ground
ISAAC_FLEXOR_ANGLE_DEG = 0.0  # actuation.flexor_angle_deg
PANTOGRAPH_TARGET = 0.0  # Isaac holds the pantograph slide at 0
LEGACY_PANTOGRAPH_TARGET = 0.04  # value used by the original MuJoCo scripts / 'stance' keyframe

# Chain angles (j3, j4, j5, j6, j8) of the Isaac start pose, for the tendon model.
ISAAC_CHAIN_POSE = np.radians([0.0, 0.0, -19.9, 25.0, ISAAC_FLEXOR_ANGLE_DEG])


def isaac_init_qpos(m: mujoco.MjModel, base_height: float = ISAAC_BASE_HEIGHT) -> np.ndarray:
    q = m.qpos0.copy()
    floor_z = m.geom_pos[m.geom("floor").id][2] if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor") >= 0 else 0.0
    q[0:7] = [0.0, 0.0, floor_z + base_height, 1.0, 0.0, 0.0, 0.0]
    for j in range(m.njnt):
        if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            q[m.jnt_qposadr[j]] = 0.0
    for name, deg in ISAAC_JOINT_POS_DEG.items():
        q[m.joint(name).qposadr[0]] = np.radians(deg)
    for s in ("r", "l"):
        q8 = np.radians(ISAAC_FLEXOR_ANGLE_DEG)
        q[m.joint(f"{s}8_knee_flexor").qposadr[0]] = q8
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_kft_spool_slide") >= 0:  # native model
            eq = m.eq(f"{s}_kft_spool_winch")
            q[m.joint(f"{s}_kft_spool_slide").qposadr[0]] = eq.data[0] + eq.data[1] * q8
    from forrest_mujoco.sim.tendon_switch import (
        apply_pulley_lock,  # native model: j4 pulley angle from the lower GST cable
    )

    return apply_pulley_lock(m, q)


def isaac_init_ctrl(m: mujoco.MjModel, qpos: np.ndarray, pantograph: float = PANTOGRAPH_TARGET) -> np.ndarray:
    """Position-actuator targets that hold the start pose (pantograph actuators: ``pantograph``)."""
    ctrl = np.zeros(m.nu)
    for a in range(m.nu):
        jid = m.actuator_trnid[a, 0]
        ctrl[a] = pantograph if "pantograph" in m.joint(jid).name else qpos[m.jnt_qposadr[jid]]
    return ctrl


def reset_to_isaac_init(m: mujoco.MjModel, d: mujoco.MjData, pantograph: float = PANTOGRAPH_TARGET) -> None:
    mujoco.mj_resetData(m, d)
    d.qpos[:] = isaac_init_qpos(m)
    d.ctrl[:] = isaac_init_ctrl(m, d.qpos, pantograph)
    mujoco.mj_forward(m, d)


def pantograph_actuators(m: mujoco.MjModel) -> list[int]:
    return [a for a in range(m.nu) if "pantograph" in m.joint(m.actuator_trnid[a, 0]).name]
