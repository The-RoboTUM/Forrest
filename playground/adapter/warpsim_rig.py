"""Thin WarpSim rig wrapper for running playground gaits on CPU (`run_on_warpsim.py`).

Reads models, configs, and meshes exclusively through `sources.Sources` (the monorepo's `models/` and `mujoco/`).
Supports `free`, `pitch` (x/z/pitch), and `planar` (x/z) root setups without writing scratch files into `bundle/`.
"""

from __future__ import annotations

import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from gait_player import FALL_CRITERIA, NAMES, KeyframeGait, sample
from model_export import replace_root_for_mode
from sources import Sources

import mujoco
from forrest_mujoco.rl.env import EnvCfg
from forrest_mujoco.sim.start_pose import isaac_init_qpos
from forrest_mujoco.sim.warp_sim import WarpSim


def _write_resolved_xml(src: Sources, out_dir: Path, mode: str = "planar", torso_spring: float = 0.0, model: str = "proposed") -> tuple[Path, str]:
    root = ET.parse(src.model(model)).getroot()
    root.find("compiler").set("meshdir", str(src.meshes))
    base_name = replace_root_for_mode(root, mode, torso_spring=torso_spring)
    out = out_dir / f"{model}_{mode}{f'_k{torso_spring:g}' if torso_spring else ''}.xml"
    out.write_text(ET.tostring(root, encoding="unicode"))
    return out, base_name


def _discover_leg_geoms(m: mujoco.MjModel) -> np.ndarray:
    """Assign collision mesh geoms to leg index (0 = left, 1 = right, -1 = non-foot) dynamically from body hierarchy."""
    JO = mujoco.mjtObj.mjOBJ_JOINT
    side_to_idx = {"l": 0, "r": 1}

    def side_of_body(b: int) -> int:
        while b > 0:
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                n = mujoco.mj_id2name(m, JO, j) or ""
                if re.match(r"^[lr](\d|p\d)", n):
                    return side_to_idx[n[0]]
            b = m.body_parentid[b]
        return -1

    leg_of = np.full(m.ngeom, -1)
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] != 0:
            leg_of[g] = side_of_body(int(m.geom_bodyid[g]))
    return leg_of


class Plant:
    def __init__(
        self,
        src: Sources,
        nworld: int = 1,
        mode: str = "planar",
        torso_spring: float = 0.0,
        ctrl_substeps: int = 10,
        timestep: float | None = None,
        motor_model: str = "hardware_v1",
        model: str | None = None,
        tendon_overrides: dict | None = None,
    ):
        self.src = src
        model = model or src.discover_models()[0].id
        self.mode, self.torso_spring, self.ctrl_substeps, self.nworld = mode, torso_spring, ctrl_substeps, nworld
        cfg = EnvCfg()
        with tempfile.TemporaryDirectory(prefix="forrest_rig_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            xml_path, base_name = _write_resolved_xml(src, tmp_root, mode, torso_spring, model)
            free_path, _ = _write_resolved_xml(src, tmp_root, "free", model=model)
            self.sim = WarpSim(
                nworld,
                model_path=xml_path,
                profile=src.profile(model),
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
                        # Keep deadband lower bound at 0 for tension-only cables ([0, L0]); match forrest.js
                        lo, hi = float(m.tendon_lengthspring[tid, 0]), float(m.tendon_lengthspring[tid, 1])
                        if lo == hi:
                            ls_view[:, tid, :] += rest_delta
                        else:
                            ls_view[:, tid, 1] += rest_delta
                if key in self.sim.switch_names:
                    sw_view[:, self.sim.switch_names.index(key)] *= k_scale
        self.dt = m.opt.timestep * ctrl_substeps
        self.ctrl_ids = [
            next(
                a
                for a in range(m.nu)
                if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a, 0] == m.joint(n).id
            )
            for n in NAMES
        ]
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in NAMES])
        self.vadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in NAMES])
        self.floor = m.geom("floor").id
        self.floor_z = float(m.geom_pos[self.floor, 2])
        self.base = m.body(base_name).id
        self.leg_of = _discover_leg_geoms(m)
        self.q0 = self._init_qpos(free_model)
        self.neutral = self.q0[self.qadr].copy()
        naconmax = self.sim.dw.contact.dist.shape[0]
        self._cids = wp.array(np.arange(naconmax, dtype=np.int32), dtype=wp.int32, device="cpu")
        self._cf = wp.zeros(naconmax, dtype=wp.spatial_vectorf, device="cpu")
        self.reset()

    def _init_qpos(self, free: mujoco.MjModel):
        qf = isaac_init_qpos(free)
        if self.mode == "free":
            return qf
        m, q = self.m, self.m.qpos0.copy()
        for j in range(m.njnt):
            n = m.joint(j).name
            q[m.jnt_qposadr[j]] = (
                {"base_tx": 0.0, "base_ry": 0.0, "base_tz": qf[2]}.get(n, None)
                if n in ("base_tx", "base_ry", "base_tz")
                else qf[free.joint(n).qposadr[0]]
            )
        return q

    def reset(self, height: float = 0.0, vx: float = 0.0):
        s, m = self.sim, self.m
        q = torch.tensor(self.q0, dtype=torch.float32).repeat(self.nworld, 1)
        qd = torch.zeros(self.nworld, m.nv)
        zi = 2 if self.mode == "free" else m.jnt_qposadr[m.joint("base_tz").id]
        xi = 0 if self.mode == "free" else m.jnt_dofadr[m.joint("base_tx").id]
        q[:, zi] += height
        qd[:, xi] += vx
        s.qpos[:] = q
        s.qvel[:] = qd
        s.qacc_warmstart.zero_()
        s.time.zero_()
        ctrl = torch.zeros(self.nworld, m.nu)
        ctrl[:, self.ctrl_ids] = torch.tensor(self.neutral, dtype=torch.float32)
        s.ctrl[:] = ctrl
        if s.hw_units:
            s.motor_heat.zero_()
            s.motor_tau.zero_()
        s.forward()
        n = self.nworld
        self.foot_force = np.zeros((n, 2, 3))
        self.hit = [None] * n
        self.alive = np.ones(n, bool)

    def set_targets(self, targets):
        t = torch.as_tensor(np.broadcast_to(np.asarray(targets, np.float32), (self.nworld, 8)).copy())
        self.sim.ctrl[:, self.ctrl_ids] = t

    def step(self):
        for _ in range(self.ctrl_substeps):
            self.sim.step()
            self._contacts()
        q = self.sim.qpos.numpy()
        self.alive &= np.isfinite(q).all(1)
        return self.alive

    def _contacts(self):
        s = self.sim
        dw = s.dw
        nacon = int(dw.nacon.numpy()[0])
        self.foot_force[:] = 0.0
        if nacon == 0:
            return
        mjw.contact_force(s.mw, dw, self._cids, True, self._cf)
        f = self._cf.numpy()[:nacon]
        geom = dw.contact.geom.numpy()[:nacon]
        world = dw.contact.worldid.numpy()[:nacon]
        floor = self.floor
        with_floor = (geom[:, 0] == floor) | (geom[:, 1] == floor)
        other = np.where(geom[:, 0] == floor, geom[:, 1], geom[:, 0])
        sign = np.where(geom[:, 0] == floor, 1.0, -1.0)[:, None]
        fw = f[:, :3] * sign
        nonfoot_thr = float(FALL_CRITERIA["nonfoot_contact_N"])
        for c in np.nonzero(with_floor)[0]:
            w, g = int(world[c]), int(other[c])
            leg = self.leg_of[g]
            if leg >= 0:
                self.foot_force[w, leg] += fw[c]
            elif self.hit[w] is None and abs(fw[c][2]) > nonfoot_thr:
                self.hit[w] = {"time_s": float(s.time[w]), "geom": self.m.geom(g).name, "force_N": float(abs(fw[c][2]))}

    def vx(self):
        q = self.sim.qvel.numpy()
        return q[:, 0].astype(float) if self.mode == "free" else q[:, self.m.joint("base_tx").dofadr[0]].astype(float)

    def height(self):
        return self.sim.xpos[:, self.base, 2].numpy().astype(float) - self.floor_z

    def pitch(self):
        if self.mode == "pitch":
            return self.sim.qpos.numpy()[:, self.m.joint("base_ry").qposadr[0]].astype(float)
        if self.mode == "planar":
            return np.zeros(self.nworld, dtype=float)
        qw, qx, qy, qz = self.sim.xquat[:, self.base].numpy().T
        return np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1)).astype(float)


class Multi:
    def __init__(self, plant: Plant, gs: list[dict]):
        self.gs = [KeyframeGait(plant, g) for g in gs]
        for w, kg in enumerate(self.gs):
            kg.w = w
        s = plant.sim
        if not s.hw_units:
            return
        v = s.hw_kd.numpy()
        for w, g in enumerate(gs):
            for jn in ("l2_pseudo_acetabulofemoral_flexion", "r2_pseudo_acetabulofemoral_flexion"):
                v[w, s.hw_joint_names.index(jn)] = g.get("hip_kd_scale", 1.0)
        s.hw_kd.assign(v)

    def targets(self, t: float):
        return np.stack([g.targets(t) for g in self.gs]), np.array([g.phase for g in self.gs])


def launch(p: Plant, M: Multi, gs: list[dict]):
    """Apply optional running start (`gait['launch'] = {vx, phase0, dz}`)."""
    m = p.m
    q, v = p.sim.qpos.numpy().copy(), p.sim.qvel.numpy().copy()
    zi = 2 if p.mode == "free" else m.jnt_qposadr[m.joint("base_tz").id]
    xi = 0 if p.mode == "free" else m.jnt_dofadr[m.joint("base_tx").id]
    for w, (g, kg) in enumerate(zip(gs, M.gs)):
        L = g.get("launch")
        if not L:
            continue
        kg.phase = L["phase0"]
        kg.launched = True
        for leg, s_ in ((0, "l"), (1, "r")):
            if not L.get("set_pose", True):
                break
            ph = L["phase0"] + 0.5 * leg
            q[w, m.jnt_qposadr[m.joint(s_ + "2_pseudo_acetabulofemoral_flexion").id]] = sample(kg.c_hip, ph)[0]
            wpos = sample(kg.c_winch, ph)[0]
            q[w, m.jnt_qposadr[m.joint(s_ + "8_knee_flexor").id]] = wpos
            eq = m.eq(f"{s_}_kft_spool_winch")
            q[w, m.jnt_qposadr[m.joint(f"{s_}_kft_spool_slide").id]] = eq.data[0] + eq.data[1] * wpos
        q[w, zi] += L.get("dz", 0.0)
        v[w, xi] = L["vx"]
    p.sim.qpos[:] = torch.tensor(q)
    p.sim.qvel[:] = torch.tensor(v)
    p.sim.forward()
