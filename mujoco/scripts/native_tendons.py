"""Engagement-state switching for the native Forrest tendons.

GST and EDT-2 run over two consecutive small pulleys (j5, then j6). MuJoCo needs a fixed via site
between two wrapping pulleys, which is exact only while the cable is on both of them (state A).
To get exact straight-line behaviour when the cable lifts off, the model contains three versions of
each of these tendons, all with the same rest length:

    <side>_<tendon>       wrapped : ... -> j5 -> via -> j6 -> ...   exact in state A
    <side>_<tendon>_j5    j5-only : ... -> j5 -> end (no j6)        exact in states D and C
    <side>_<tendon>_j6    j6-only : ... -> j6 -> end (no j5)        exact in states B and C

Exactly one version carries the spring and damping at any time. The choice is purely geometric and
uses MuJoCo's own wrapping result, so it never switches between paths of different length:

    * the wrapped version touches both j5 and j6  -> state A, use it
    * otherwise use the LONGER of j5-only / j6-only: the version that ignores a pulley the cable
      should touch cuts through that pulley and is therefore too short.

At the switching instant the cable leaves a pulley with zero wrap angle, so the old and the new
version have the same length and moment arms: forces stay continuous.
"""

from __future__ import annotations

import numpy as np
import mujoco

SWITCHED = ("gst", "edt2")
SIDES = ("r", "l")


class TendonStateSwitcher:
    """Activates the correct tendon version (A / B / C / D) for GST and EDT-2 on both legs."""

    def __init__(self, model: mujoco.MjModel, enabled: bool = True):
        self.enabled = enabled
        self.groups = []
        for s in SIDES:
            for k in SWITCHED:
                ids = [model.tendon(f"{s}_{k}{suffix}").id for suffix in ("", "_j5", "_j6")]
                self.groups.append(
                    {
                        "name": f"{s}_{k}",
                        "ids": ids,  # wrapped, j5-only, j6-only
                        "c5": model.geom(f"{s}_pulley_j5").id,
                        "c6": model.geom(f"{s}_pulley_j6").id,
                        "stiffness": float(model.tendon_stiffness[ids[0]]),
                        "damping": float(model.tendon_damping[ids[0]]),
                        "alpha": float(model.tendon_rgba[ids[0], 3]),
                        "active": ids[0],
                        "state": "A",
                    }
                )
        self.all_ids = [i for g in self.groups for i in g["ids"]]

    @staticmethod
    def _engaged(d: mujoco.MjData, tendon_id: int) -> set[int]:
        """Geom ids the tendon is currently wrapped around."""
        adr, num = d.ten_wrapadr[tendon_id], d.ten_wrapnum[tendon_id]
        obj = np.asarray(d.wrap_obj).reshape(-1)[adr : adr + num]
        return {int(o) for o in obj if o >= 0}

    def select(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
        """Pick the active version of every switched tendon. Needs tendon lengths/wrapping (mj_fwdPosition)."""
        for g in self.groups:
            wrapped, j5, j6 = g["ids"]
            eng = self._engaged(d, wrapped)
            if g["c5"] in eng and g["c6"] in eng:
                g["active"], g["state"] = wrapped, "A"
                continue
            active = j5 if d.ten_length[j5] >= d.ten_length[j6] else j6
            on5 = g["c5"] in self._engaged(d, j5)
            on6 = g["c6"] in self._engaged(d, j6)
            if active == j5:
                state = "D" if on5 else "C"
            else:
                state = "B" if on6 else "C"
            g["active"], g["state"] = active, state

    def apply(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
        """Select the versions and move stiffness/damping (and visibility) onto the active ones."""
        self.select(m, d)
        for g in self.groups:
            for i in g["ids"]:
                on = i == g["active"]
                m.tendon_stiffness[i] = g["stiffness"] if (on and self.enabled) else 0.0
                m.tendon_damping[i] = g["damping"] if (on and self.enabled) else 0.0
                m.tendon_rgba[i, 3] = g["alpha"] if on else 0.0

    def effective(self, name: str) -> tuple[int, str]:
        """(active tendon id, state letter) for a group such as 'r_gst'."""
        for g in self.groups:
            if g["name"] == name:
                return g["active"], g["state"]
        raise KeyError(name)

    def forward_passive(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
        """Exact (no one-step lag) passive forces: position stage, switch, then velocity stage."""
        mujoco.mj_fwdPosition(m, d)
        self.apply(m, d)
        mujoco.mj_fwdVelocity(m, d)
