"""Picks the active version of each switched tendon (GST, EDT-2, DFT) for its engagement state A-D.

Used by: Every CPU simulation (`cli/simulate.py`, tendon tools, tests); `warp_sim.py` has the GPU twin. Also `apply_pulley_lock` for hand-set poses.
How: Reads MuJoCo's wrap points, picks wrapped / j5-only / j6-only, and moves the spring stiffness and damping onto it in the MjModel.
"""

from __future__ import annotations

import mujoco
import numpy as np

# MuJoCo's via site between j5 and j6 is exact only while the cable touches both, hence three versions.
SWITCHED = ("gst", "edt2", "dft")
SIDES = ("r", "l")
PULLEY_LOCK = "{s}_gst_pulley_lock"


def apply_pulley_lock(m: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    for s in SIDES:
        # Hand-set poses must satisfy the lock equality, or it snaps the pulley on the first step.
        name = PULLEY_LOCK.format(s=s)
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, name) < 0:
            continue
        t = m.tendon(name).id
        adr, num = m.tendon_adr[t], m.tendon_num[t]
        joints = [int(j) for j in m.wrap_objid[adr : adr + num]]
        coefs = [float(c) for c in m.wrap_prm[adr : adr + num]]
        eq = [e for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_TENDON and m.eq_obj1id[e] == t][0]
        target = m.tendon_length0[t] + m.eq_data[eq, 0]
        rest = sum(c * qpos[m.jnt_qposadr[j]] for j, c in zip(joints[1:], coefs[1:]))
        qpos[m.jnt_qposadr[joints[0]]] = (target - rest) / coefs[0]
    return qpos


class TendonStateSwitcher:
    def __init__(self, model: mujoco.MjModel, enabled: bool = True) -> None:
        self.enabled = enabled
        self.groups = []
        for s in SIDES:
            for k in SWITCHED:
                ids = [model.tendon(f"{s}_{k}{suffix}").id for suffix in ("", "_j5", "_j6")]
                self.groups.append(
                    {
                        "name": f"{s}_{k}",
                        "ids": ids,
                        "c5": model.geom(f"{s}_pulley_j5").id,
                        "c6": model.geom(f"{s}_pulley_j6").id,
                        # After apply() only the active version keeps the nominal values.
                        "stiffness": float(max(model.tendon_stiffness[i] for i in ids)),
                        "damping": float(max(model.tendon_damping[i] for i in ids)),
                        "alpha": float(max(model.tendon_rgba[i, 3] for i in ids)),
                        "active": ids[0],
                        "state": "A",
                    }
                )
        self.all_ids = [i for g in self.groups for i in g["ids"]]

    @staticmethod
    def _engaged(d: mujoco.MjData, tendon_id: int) -> set[int]:
        adr, num = d.ten_wrapadr[tendon_id], d.ten_wrapnum[tendon_id]
        obj = np.asarray(d.wrap_obj).reshape(-1)[adr : adr + num]
        return {int(o) for o in obj if o >= 0}

    def select(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
        for g in self.groups:
            wrapped, j5, j6 = g["ids"]
            eng = self._engaged(d, wrapped)
            if g["c5"] in eng and g["c6"] in eng:
                g["active"], g["state"] = wrapped, "A"
                continue
            # The version ignoring a pulley the cable still touches cuts through it, so it is too short.
            active = j5 if d.ten_length[j5] >= d.ten_length[j6] else j6
            on5 = g["c5"] in self._engaged(d, j5)
            on6 = g["c6"] in self._engaged(d, j6)
            if active == j5:
                state = "D" if on5 else "C"
            else:
                state = "B" if on6 else "C"
            g["active"], g["state"] = active, state

    def apply(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
        self.select(m, d)
        for g in self.groups:
            for i in g["ids"]:
                on = i == g["active"]
                # Writes the MjModel: don't share one model between simulations.
                m.tendon_stiffness[i] = g["stiffness"] if (on and self.enabled) else 0.0
                m.tendon_damping[i] = g["damping"] if (on and self.enabled) else 0.0
                m.tendon_rgba[i, 3] = g["alpha"] if on else 0.0

    def effective(self, name: str) -> tuple[int, str]:
        for g in self.groups:
            if g["name"] == name:
                return g["active"], g["state"]
        raise KeyError(name)

    def forward_passive(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
        # Switching between the stages avoids the one-step lag of switching in a control callback.
        mujoco.mj_fwdPosition(m, d)
        self.apply(m, d)
        mujoco.mj_fwdVelocity(m, d)
