"""Left/right mirror maps of observations and actions, and RSL-RL's symmetry augmentation hook.

Used by: `rl/env.py` builds the maps; `cli/train.py` passes `mirror_obs_actions` to RSL-RL.
How: Permutations and signs per observation block; joint signs come from comparing mirrored joint axes in the model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

REFLECT = np.diag([1.0, -1.0, 1.0])


def partner(name: str) -> str:
    if name[0] == "r":
        return "l" + name[1:]
    if name[0] == "l":
        return "r" + name[1:]
    raise ValueError(f"joint {name} has no side prefix")


def joint_mirror_sign(m: mujoco.MjModel, d: mujoco.MjData, name: str) -> float:
    j, k = m.joint(name).id, m.joint(partner(name)).id
    a, b = d.xaxis[j], d.xaxis[k]
    mirrored = REFLECT @ a if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else -(REFLECT @ a)
    dot = float(mirrored @ b)
    # The CAD legs differ by ~0.3 deg; this only rejects joints that aren't mirrored at all.
    if abs(dot) < 0.9:
        raise ValueError(f"joint axes of {name} and {partner(name)} are not mirror images (dot {dot:.2f})")
    return 1.0 if dot > 0 else -1.0


@dataclass
class MirrorMaps:
    obs_perm: torch.Tensor
    obs_sign: torch.Tensor
    act_perm: torch.Tensor
    act_sign: torch.Tensor
    critic_perm: torch.Tensor | None = None
    critic_sign: torch.Tensor | None = None


# Block order must match ForrestEnv._observations.
def build_mirror_maps(
    m: mujoco.MjModel,
    qpos0: np.ndarray,
    obs_joint_names: Sequence[str],
    action_joint_names: Sequence[str],
    device: str | torch.device,
    contacts: bool = False,
    critic: bool = False,
) -> MirrorMaps:
    d = mujoco.MjData(m)
    d.qpos[:] = qpos0
    mujoco.mj_kinematics(m, d)
    nj, na = len(obs_joint_names), len(action_joint_names)

    def joint_block(names: list[str]) -> tuple[list[int], list[float]]:
        idx = {n: i for i, n in enumerate(names)}
        perm = [idx[partner(n)] for n in names]
        sign = [joint_mirror_sign(m, d, n) for n in names]
        return perm, sign

    jp, js = joint_block(list(obs_joint_names))
    ap, asg = joint_block(list(action_joint_names))
    perm, sign = [], []

    def add(block_perm: list[int], block_sign: list[float]) -> None:
        off = len(perm)
        perm.extend(off + p for p in block_perm)
        sign.extend(block_sign)

    add([0, 1, 2], [1, -1, 1])
    add([0, 1, 2], [-1, 1, -1])  # angular velocity is a pseudo-vector
    add([0, 1, 2], [1, -1, 1])
    add([0, 1, 2], [1, -1, -1])
    add(jp, js)
    add(jp, js)
    add(ap, asg)
    add([0, 1], [-1, -1])  # swapping the legs shifts the clock by half a cycle
    if contacts:
        add([1, 0], [1, 1])
    assert len(perm) == 12 + 2 * nj + na + 2 + 2 * contacts
    f = dict(device=device)
    maps = MirrorMaps(
        obs_perm=torch.tensor(perm, dtype=torch.long, **f),
        obs_sign=torch.tensor(sign, dtype=torch.float32, **f),
        act_perm=torch.tensor(ap, dtype=torch.long, **f),
        act_sign=torch.tensor(asg, dtype=torch.float32, **f),
    )
    if critic:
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


def mirror_obs_actions(
    obs: TensorDict | None = None, actions: torch.Tensor | None = None, env: Any = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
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
