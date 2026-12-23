"""Single-world WarpSim rig wrapper for running playground gaits on CPU (`forrest-playground-run`).

Reads models, configs, and meshes exclusively through `forrest_playground.sources.Sources`.
Supports `free`, `pitch` (x/z/pitch), and `planar` (x/z) root setups without writing scratch files into `bundle/`.
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from forrest_mujoco.rl.env import EnvCfg
from forrest_mujoco.sim.start_pose import isaac_init_qpos
from forrest_mujoco.sim.warp_sim import WarpSim

from forrest_playground.gait_player import FALL_CRITERIA, NAMES
from forrest_playground.model_export import actuator_ids_for_joints, discover_leg_geoms, replace_root_for_mode
from forrest_playground.sources import ModelEntry, Sources


def _write_resolved_xml(
    entry: ModelEntry, out_dir: Path, mode: str = "planar", torso_spring: float = 0.0
) -> tuple[Path, str]:
    root = ET.parse(entry.xml).getroot()
    root.find("compiler").set("meshdir", str(entry.meshes))
    base_name = replace_root_for_mode(root, mode, torso_spring=torso_spring)
    out = out_dir / f"{entry.id}_{mode}{f'_k{torso_spring:g}' if torso_spring else ''}.xml"
    out.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return out, base_name


class Plant:
    def __init__(
        self,
        src: Sources,
        mode: str = "planar",
        torso_spring: float = 0.0,
        ctrl_substeps: int = 10,
        timestep: float | None = None,
        motor_model: str = "hardware_v1",
        model: str | None = None,
        tendon_overrides: dict | None = None,
    ):
        self.src = src
        entry = src.entry(model) if model else src.discover_models()[0]
        self.mode, self.torso_spring, self.ctrl_substeps = mode, torso_spring, ctrl_substeps
        cfg = EnvCfg()
        with tempfile.TemporaryDirectory(prefix="forrest_rig_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            xml_path, base_name = _write_resolved_xml(entry, tmp_root, mode, torso_spring)
            free_path, _ = _write_resolved_xml(entry, tmp_root, "free")
            self.sim = WarpSim(
                1,
                model_path=xml_path,
                profile=entry.profile,
                substeps=1,
                timestep=timestep,
                device="cpu",
                use_graph=False,
                motor_model=motor_model,
                njmax=cfg.njmax,
                per_world=bool(tendon_overrides),
            )
            free_model = mujoco.MjModel.from_xml_path(str(free_path))
        m = self.m = self.sim.mjm
        if tendon_overrides:
            k_view = self.sim.view("tendon_stiffness")
            sw_view = self.sim.view("switch_k")
            ls_view = self.sim.view("tendon_lengthspring")
            for key, ov in tendon_overrides.items():
                k_scale = float(ov.get("kScale", 1.0))
                rest_delta = float(ov.get("restDelta", 0.0))
                for suf in ("", "_j5", "_j6"):
                    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, key + suf)
                    if tid >= 0:
                        k_view[:, tid] *= k_scale
                        lo, hi = float(m.tendon_lengthspring[tid, 0]), float(m.tendon_lengthspring[tid, 1])
                        if lo == hi:
                            ls_view[:, tid, :] += rest_delta
                        else:
                            ls_view[:, tid, 1] += rest_delta
                if key in self.sim.switch_names:
                    sw_view[:, self.sim.switch_names.index(key)] *= k_scale
        self.dt = m.opt.timestep * ctrl_substeps
        self.ctrl_ids = actuator_ids_for_joints(m, NAMES)
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in NAMES])
        self.floor = m.geom("floor").id
        self.floor_z = float(m.geom_pos[self.floor, 2])
        self.base = m.body(base_name).id
        self.leg_of = discover_leg_geoms(m)
        self.q0 = self._init_qpos(free_model)
        self.neutral = self.q0[self.qadr].copy()
        naconmax = self.sim.dw.contact.dist.shape[0]
        self._cids = wp.array(np.arange(naconmax, dtype=np.int32), dtype=wp.int32, device="cpu")
        self._cf = wp.zeros(naconmax, dtype=wp.spatial_vectorf, device="cpu")
        self.reset()

    def _init_qpos(self, free: mujoco.MjModel) -> np.ndarray:
        qf = isaac_init_qpos(free)
        if self.mode == "free":
            return qf
        m, q = self.m, self.m.qpos0.copy()
        for j in range(m.njnt):
            n = m.joint(j).name
            q[m.jnt_qposadr[j]] = (
                {"base_tx": 0.0, "base_ry": 0.0, "base_tz": qf[2]}[n]
                if n in ("base_tx", "base_ry", "base_tz")
                else qf[free.joint(n).qposadr[0]]
            )
        return q

    def reset(self, height: float = 0.0, vx: float = 0.0) -> None:
        s, m = self.sim, self.m
        q = torch.tensor(self.q0, dtype=torch.float32).unsqueeze(0)
        qd = torch.zeros(1, m.nv)
        zi = 2 if self.mode == "free" else m.jnt_qposadr[m.joint("base_tz").id]
        xi = 0 if self.mode == "free" else m.jnt_dofadr[m.joint("base_tx").id]
        q[0, zi] += height
        qd[0, xi] += vx
        s.qpos[:] = q
        s.qvel[:] = qd
        s.qacc_warmstart.zero_()
        s.time.zero_()
        ctrl = torch.zeros(1, m.nu)
        ctrl[0, self.ctrl_ids] = torch.tensor(self.neutral, dtype=torch.float32)
        s.ctrl[:] = ctrl
        if s.hw_units:
            s.motor_heat.zero_()
            s.motor_tau.zero_()
        s.forward()
        self.foot_force = np.zeros((2, 3))
        self.hit: dict | None = None
        self.alive = True

    def set_targets(self, targets) -> None:
        t = torch.as_tensor(np.asarray(targets, np.float32).reshape(1, 8).copy())
        self.sim.ctrl[:, self.ctrl_ids] = t

    def step(self) -> bool:
        for _ in range(self.ctrl_substeps):
            self.sim.step()
            self._contacts()
        q = self.sim.qpos.numpy()[0]
        self.alive = self.alive and bool(np.isfinite(q).all())
        return self.alive

    def _contacts(self) -> None:
        s = self.sim
        dw = s.dw
        nacon = int(dw.nacon.numpy()[0])
        self.foot_force[:] = 0.0
        if nacon == 0:
            return
        mjw.contact_force(s.mw, dw, self._cids, True, self._cf)
        f = self._cf.numpy()[:nacon]
        geom = dw.contact.geom.numpy()[:nacon]
        floor = self.floor
        with_floor = (geom[:, 0] == floor) | (geom[:, 1] == floor)
        other = np.where(geom[:, 0] == floor, geom[:, 1], geom[:, 0])
        sign = np.where(geom[:, 0] == floor, 1.0, -1.0)[:, None]
        fw = f[:, :3] * sign
        nonfoot_thr = float(FALL_CRITERIA["nonfoot_contact_N"])
        for c in np.nonzero(with_floor)[0]:
            g = int(other[c])
            leg = int(self.leg_of[g])
            if leg >= 0:
                self.foot_force[leg] += fw[c]
            elif self.hit is None and abs(fw[c][2]) > nonfoot_thr:
                self.hit = {"time_s": float(s.time[0]), "geom": self.m.geom(g).name, "force_N": float(abs(fw[c][2]))}

    def vx(self) -> float:
        q = self.sim.qvel.numpy()[0]
        return float(q[0] if self.mode == "free" else q[self.m.joint("base_tx").dofadr[0]])

    def height(self) -> float:
        return float(self.sim.xpos[0, self.base, 2].numpy()) - self.floor_z

    def pitch(self) -> float:
        if self.mode == "pitch":
            return float(self.sim.qpos.numpy()[0, self.m.joint("base_ry").qposadr[0]])
        if self.mode == "planar":
            return 0.0
        qw, qx, qy, qz = self.sim.xquat[0, self.base].numpy()
        return float(np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1)))
