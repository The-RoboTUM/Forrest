"""Left-right symmetry for Forrest: mirror maps for observations and actions, and RSL-RL's augmentation hook.

Mirroring is a reflection through the robot's sagittal plane (y -> -y in the base frame) together with swapping
the left and right legs:

  base linear velocity  (vx, vy, vz)  -> (vx, -vy, vz)
  base angular velocity (wx, wy, wz)  -> (-wx, wy, -wz)      (angular velocity is a pseudo-vector)
  projected gravity     (gx, gy, gz)  -> (gx, -gy, gz)
  command (vx, vy, wz)                -> (vx, -vy, -wz)
  joints / actions                    -> partner joint on the other leg, times a sign
  gait clock (sin, cos of the phase)  -> (-sin, -cos)        (swapping the legs shifts the phase by half a cycle)

The joint signs are derived from the model's joint axes at the start pose: the right joint's axis is reflected
(hinge axes as pseudo-vectors: a -> -R a, slide axes as vectors: a -> R a, R = diag(1, -1, 1)) and compared with
the left partner's axis; +1 if they agree, -1 if they point opposite.

``mirror_obs_actions`` is the ``data_augmentation_func`` for RSL-RL's ``symmetry_cfg``: it returns the batch with
its mirror image appended along the batch dimension.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

REFLECT = np.diag([1.0, -1.0, 1.0])


def partner(name: str) -> str:
    """Name of the same joint on the other leg (r... <-> l...)."""
    if name[0] == "r":
        return "l" + name[1:]
    if name[0] == "l":
        return "r" + name[1:]
    raise ValueError(f"joint {name} has no side prefix")


def joint_mirror_sign(m: mujoco.MjModel, d: mujoco.MjData, name: str) -> float:
    """+1 / -1: how the angle of ``name`` maps onto its partner under the sagittal reflection."""
    j, k = m.joint(name).id, m.joint(partner(name)).id
    a, b = d.xaxis[j], d.xaxis[k]
    mirrored = REFLECT @ a if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else -(REFLECT @ a)
    dot = float(mirrored @ b)
    if abs(dot) < 0.9:
        raise ValueError(f"joint axes of {name} and {partner(name)} are not mirror images (dot {dot:.2f})")
    return 1.0 if dot > 0 else -1.0


@dataclass
class MirrorMaps:
    obs_perm: torch.Tensor  # mirrored_obs = obs[:, obs_perm] * obs_sign
    obs_sign: torch.Tensor
    act_perm: torch.Tensor
    act_sign: torch.Tensor
    critic_perm: torch.Tensor | None = None  # separate critic inputs (env.critic_obs), same convention
    critic_sign: torch.Tensor | None = None


def build_mirror_maps(m: mujoco.MjModel, qpos0: np.ndarray, obs_joint_names, action_joint_names, device,
                      contacts: bool = False, critic: bool = False) -> MirrorMaps:
    """Mirror permutations/signs for the observation layout of forrest_mujoco.rl.env.ForrestEnv."""
    d = mujoco.MjData(m)
    d.qpos[:] = qpos0
    mujoco.mj_kinematics(m, d)
    nj, na = len(obs_joint_names), len(action_joint_names)

    def joint_block(names):
        idx = {n: i for i, n in enumerate(names)}
        perm = [idx[partner(n)] for n in names]
        sign = [joint_mirror_sign(m, d, n) for n in names]
        return perm, sign

    jp, js = joint_block(list(obs_joint_names))
    ap, asg = joint_block(list(action_joint_names))
    perm, sign = [], []

    def add(block_perm, block_sign):
        off = len(perm)
        perm.extend(off + p for p in block_perm)
        sign.extend(block_sign)

    add([0, 1, 2], [1, -1, 1])  # base linear velocity
    add([0, 1, 2], [-1, 1, -1])  # base angular velocity
    add([0, 1, 2], [1, -1, 1])  # projected gravity
    add([0, 1, 2], [1, -1, -1])  # command vx, vy, wz
    add(jp, js)  # joint positions
    add(jp, js)  # joint velocities
    add(ap, asg)  # last actions
    add([0, 1], [-1, -1])  # gait clock
    if contacts:
        add([1, 0], [1, 1])  # foot contacts (left, right) -> swap
    assert len(perm) == 12 + 2 * nj + na + 2 + 2 * contacts
    f = dict(device=device)
    maps = MirrorMaps(
        obs_perm=torch.tensor(perm, dtype=torch.long, **f),
        obs_sign=torch.tensor(sign, dtype=torch.float32, **f),
        act_perm=torch.tensor(ap, dtype=torch.long, **f),
        act_sign=torch.tensor(asg, dtype=torch.float32, **f),
    )
    if critic:  # noise-free policy inputs + height (1) + tendon states (3 right, 3 left) + motor heat (3 left, 3 right)
        add([0], [1])
        add([3, 4, 5, 0, 1, 2], [1] * 6)
        add([3, 4, 5, 0, 1, 2], [1] * 6)
        maps.critic_perm = torch.tensor(perm, dtype=torch.long, **f)
        maps.critic_sign = torch.tensor(sign, dtype=torch.float32, **f)
    return maps


def mirror_obs(x: torch.Tensor, maps: MirrorMaps, key: str = "policy") -> torch.Tensor:
    if key == "critic":
        return x[:, maps.critic_perm] * maps.critic_sign
    return x[:, maps.obs_perm] * maps.obs_sign


def mirror_actions(a: torch.Tensor, maps: MirrorMaps) -> torch.Tensor:
    return a[:, maps.act_perm] * maps.act_sign


def mirror_obs_actions(obs=None, actions=None, env=None):
    """RSL-RL ``data_augmentation_func``: returns (obs + mirrored obs, actions + mirrored actions)."""
    maps = env.mirror_maps
    obs_out = act_out = None
    if obs is not None:
        n = obs.batch_size[0]
        obs_out = TensorDict(
            {k: torch.cat([v, mirror_obs(v, maps, k)], dim=0) for k, v in obs.items()},
            batch_size=[2 * n],
            device=obs.device,
        )
    if actions is not None:
        act_out = torch.cat([actions, mirror_actions(actions, maps)], dim=0)
    return obs_out, act_out
