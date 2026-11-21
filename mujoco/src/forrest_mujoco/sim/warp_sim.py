"""`WarpSim`: thousands of Forrest robots stepped in parallel on the GPU with MuJoCo Warp.

Used by: `rl/env.py` (training, `forrest-play`, `forrest-view`).
How: Loads a model, applies the profile's actuators and per-world randomization, and captures the substeps (motor kernel, MuJoCo step, tendon-switch kernel) in one CUDA graph.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from forrest_mujoco.config import load_profile
from forrest_mujoco.paths import DEFAULT_MODEL, DEFAULT_PROFILE
from forrest_mujoco.sim.start_pose import isaac_init_qpos
from forrest_mujoco.sim.tendon_switch import SIDES, SWITCHED

if TYPE_CHECKING:
    import torch

    from forrest_mujoco.config import Section

__all__ = ["DEFAULT_MODEL", "DEFAULT_PROFILE", "WarpSim", "apply_isaac_actuation"]


def apply_isaac_actuation(m: mujoco.MjModel, params: Section) -> dict:
    act = params.actuation
    groups = {name: getattr(act, name) for name in ("pantograph", "hip_swing", "hip_roll", "hip_lateral", "knee_flex")}
    applied = {}
    for a in range(m.nu):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        jname = m.joint(m.actuator_trnid[a, 0]).name
        for gname, g in groups.items():
            # Isaac treats these as regexes; the profiles only use literal names.
            if jname in g.joint_names_expr:
                kp, kd, effort = float(g.stiffness), float(g.damping), float(g.effort_limit_sim)
                m.actuator_gainprm[a, 0] = kp
                m.actuator_biasprm[a, :3] = [0.0, -kp, -kd]
                m.actuator_forcelimited[a] = 1
                m.actuator_forcerange[a] = [-effort, effort]
                applied[jname] = (gname, kp, kd, effort)
    passive = act.passive_tendon_chain
    for jname in passive.joint_names_expr:
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname) >= 0:
            m.dof_damping[m.joint(jname).dofadr[0]] = float(passive.damping)
    return applied


@wp.func
def _touches(wrap_obj: wp.array2d(dtype=wp.vec2i), w: int, adr: int, num: int, geom: int) -> int:
    for p in range(adr, adr + num):
        if wrap_obj[w, p // 2][p % 2] == geom:
            return 1
    return 0


@wp.kernel
def switch_tendons(
    ten_wrapadr: wp.array2d(dtype=int),
    ten_wrapnum: wp.array2d(dtype=int),
    wrap_obj: wp.array2d(dtype=wp.vec2i),
    ten_length: wp.array2d(dtype=float),
    groups: wp.array2d(dtype=int),  # wrapped, j5-only, j6-only tendon id, j5 pulley, j6 pulley geom
    k_nom: wp.array2d(dtype=float),
    b_nom: wp.array(dtype=float),
    stiffness: wp.array2d(dtype=float),
    damping: wp.array2d(dtype=float),
    state: wp.array2d(dtype=int),  # 0..3 = A..D
):
    w, g = wp.tid()
    t_w = groups[g, 0]
    t_5 = groups[g, 1]
    t_6 = groups[g, 2]
    c5 = groups[g, 3]
    c6 = groups[g, 4]
    on5 = _touches(wrap_obj, w, ten_wrapadr[w, t_w], ten_wrapnum[w, t_w], c5)
    on6 = _touches(wrap_obj, w, ten_wrapadr[w, t_w], ten_wrapnum[w, t_w], c6)
    active = t_w
    st = 0
    if on5 == 0 or on6 == 0:
        if ten_length[w, t_5] >= ten_length[w, t_6]:
            active = t_5
            st = 2
            if _touches(wrap_obj, w, ten_wrapadr[w, t_5], ten_wrapnum[w, t_5], c5) == 1:
                st = 3
        else:
            active = t_6
            st = 2
            if _touches(wrap_obj, w, ten_wrapadr[w, t_6], ten_wrapnum[w, t_6], c6) == 1:
                st = 1
    for t in range(3):
        tid = groups[g, t]
        if tid == active:
            stiffness[w, tid] = k_nom[w, g]
            damping[w, tid] = b_nom[g]
        else:
            stiffness[w, tid] = 0.0
            damping[w, tid] = 0.0
    state[w, g] = st


VEL_LIMIT_GROUPS = ("hip_swing", "hip_roll", "hip_lateral", "knee_flex")
MOTOR_SAT_RATIO = 4.0  # full torque up to 75 % of v_lim


def motor_velocity_limits(m: mujoco.MjModel, params: Section) -> dict:
    out = {}
    for gname in VEL_LIMIT_GROUPS:
        g = getattr(params.actuation, gname)
        for j in g.joint_names_expr:
            out[j] = float(g.velocity_limit_sim)
    return out


@wp.kernel
def motor_pd_dc(
    ctrl: wp.array2d(dtype=float),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    act: wp.array(dtype=int),
    qadr: wp.array(dtype=int),
    dadr: wp.array(dtype=int),
    prm: wp.array2d(dtype=float),  # kp, kd, effort, v_lim, stall torque, ctrl lo, ctrl hi
    qfrc_applied: wp.array2d(dtype=float),
):
    w, i = wp.tid()
    # Speed is limited through torque: overwriting qvel injects energy through the coupled mass matrix.
    qd = qvel[w, dadr[i]]
    target = wp.clamp(ctrl[w, act[i]], prm[i, 5], prm[i, 6])
    tau = prm[i, 0] * (target - qpos[w, qadr[i]]) - prm[i, 1] * qd
    x = qd / prm[i, 3]
    hi = wp.min(prm[i, 2], prm[i, 4] * (1.0 - x))
    lo = wp.max(-prm[i, 2], prm[i, 4] * (-1.0 - x))
    qfrc_applied[w, dadr[i]] = wp.clamp(tau, lo, hi)


@wp.func
def _envelope(prm: wp.array3d(dtype=float), w: int, m: int, speed: float) -> float:
    s = wp.abs(speed)
    out = float(0.0)
    if s <= prm[w, m, 3]:
        out = prm[w, m, 7]
    for i in range(3):
        a = prm[w, m, 3 + i]
        b = prm[w, m, 4 + i]
        if s > a and s <= b:
            out = prm[w, m, 7 + i] + (prm[w, m, 8 + i] - prm[w, m, 7 + i]) * (s - a) / (b - a)
    return out


@wp.func
def _motor(
    prm: wp.array3d(dtype=float),
    heat: wp.array2d(dtype=float),
    strength: wp.array2d(dtype=float),
    w: int,
    m: int,
    tau: float,
    speed: float,
) -> float:
    peak = prm[w, m, 0]
    cont = prm[w, m, 1]
    hn = wp.sqrt(wp.max(heat[w, m], 0.0)) / cont
    avail = peak
    if hn > 1.0:
        avail = peak + (cont - peak) * wp.min((hn - 1.0) / 0.1, 1.0)
    scale = strength[w, m] * avail / peak
    lim = peak * scale
    # The envelope limits motoring only; braking may use the full available torque.
    if tau * speed > 0.0:
        lim = _envelope(prm, w, m, speed) * scale
    return wp.clamp(tau, -lim, lim)


@wp.kernel
def hw_motors(
    ctrl: wp.array2d(dtype=float),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    units: wp.array2d(dtype=int),  # kind (0 single, 1 differential), joint a, joint b, motor 1, motor 2
    jidx: wp.array2d(dtype=int),  # actuator, qpos adr, dof adr
    jprm: wp.array2d(dtype=float),  # kp, kd, ctrl lo, ctrl hi
    kp_scale: wp.array2d(dtype=float),
    kd_scale: wp.array2d(dtype=float),
    mprm: wp.array3d(dtype=float),  # per world and motor: peak, cont, tau_th, 4 envelope speeds, 4 envelope torques
    strength: wp.array2d(dtype=float),
    heat: wp.array2d(dtype=float),  # squared motor torque low-passed with tau_th
    motor_tau: wp.array2d(dtype=float),
    dt: float,
    qfrc_applied: wp.array2d(dtype=float),
):
    w, u = wp.tid()
    kind = units[u, 0]
    ja = units[u, 1]
    m1 = units[u, 3]
    qa = qvel[w, jidx[ja, 2]]
    ta = (
        kp_scale[w, ja]
        * jprm[ja, 0]
        * (wp.clamp(ctrl[w, jidx[ja, 0]], jprm[ja, 2], jprm[ja, 3]) - qpos[w, jidx[ja, 1]])
        - kd_scale[w, ja] * jprm[ja, 1] * qa
    )
    if kind == 0:
        t1 = _motor(mprm, heat, strength, w, m1, ta, qa)
        qfrc_applied[w, jidx[ja, 2]] = t1
        motor_tau[w, m1] = t1
        heat[w, m1] = heat[w, m1] + dt / mprm[w, m1, 2] * (t1 * t1 - heat[w, m1])
    else:
        jb = units[u, 2]
        m2 = units[u, 4]
        qb = qvel[w, jidx[jb, 2]]
        tb = (
            kp_scale[w, jb]
            * jprm[jb, 0]
            * (wp.clamp(ctrl[w, jidx[jb, 0]], jprm[jb, 2], jprm[jb, 3]) - qpos[w, jidx[jb, 1]])
            - kd_scale[w, jb] * jprm[jb, 1] * qb
        )
        # 1:1 differential: motor speeds qa +- qb, motor torques (ta +- tb) / 2.
        t1 = _motor(mprm, heat, strength, w, m1, 0.5 * (ta + tb), qa + qb)
        t2 = _motor(mprm, heat, strength, w, m1 + 1, 0.5 * (ta - tb), qa - qb)
        qfrc_applied[w, jidx[ja, 2]] = t1 + t2
        qfrc_applied[w, jidx[jb, 2]] = t1 - t2
        motor_tau[w, m1] = t1
        motor_tau[w, m2] = t2
        heat[w, m1] = heat[w, m1] + dt / mprm[w, m1, 2] * (t1 * t1 - heat[w, m1])
        heat[w, m2] = heat[w, m2] + dt / mprm[w, m2, 2] * (t2 * t2 - heat[w, m2])


class WarpSim:
    def __init__(
        self,
        nworld: int,
        model_path: str | Path = DEFAULT_MODEL,
        profile: str | Path = DEFAULT_PROFILE,
        substeps: int = 10,
        timestep: float | None = None,
        integrator: str | None = None,
        nconmax: int | None = None,
        njmax: int | None = None,
        device: str = "cuda:0",
        use_graph: bool = True,
        velocity_limits: bool = True,
        com_offsets: dict | None = None,
        motor_model: str = "isaac",
        randomize: dict | None = None,
        per_world: bool = False,
    ) -> None:
        wp.config.quiet = True
        wp.init()
        self.device = device
        self.nworld, self.substeps = nworld, substeps
        self.params = load_profile(profile)

        m = mujoco.MjModel.from_xml_path(str(model_path))
        self.actuation = apply_isaac_actuation(m, self.params)
        if timestep is not None:
            m.opt.timestep = timestep
        if integrator is not None:
            m.opt.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{integrator.upper()}")
        self.mjm = m
        self.motor_model = motor_model
        rnd = randomize or {}
        if motor_model == "hardware_v1":
            velocity_limits = False
        self.velocity_limits = motor_velocity_limits(m, self.params) if velocity_limits else {}
        motor_rows = []
        for jname, vlim in self.velocity_limits.items():
            j = m.joint(jname).id
            a = next(
                a
                for a in range(m.nu)
                if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a, 0] == j
            )
            kp, kd, effort = (
                float(m.actuator_gainprm[a, 0]),
                float(-m.actuator_biasprm[a, 2]),
                float(m.actuator_forcerange[a, 1]),
            )
            lo, hi = m.actuator_ctrlrange[a] if m.actuator_ctrllimited[a] else (-1e9, 1e9)
            motor_rows.append(
                (a, m.jnt_qposadr[j], m.jnt_dofadr[j], (kp, kd, effort, vlim, MOTOR_SAT_RATIO * effort, lo, hi))
            )
            m.actuator_gainprm[a, 0] = 0.0
            m.actuator_biasprm[a, :3] = 0.0
        self.hw_units = []
        if motor_model == "hardware_v1":
            from forrest_mujoco.sim.motors import hardware_v1_units

            units, motors = hardware_v1_units()
            jnames = []
            for _, a, b, _, _ in units:
                jnames += [a] + ([b] if b else [])
            jrows_i, jrows_f = [], []
            for jn in jnames:
                j = m.joint(jn).id
                a = next(
                    a
                    for a in range(m.nu)
                    if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a, 0] == j
                )
                lo, hi = m.actuator_ctrlrange[a] if m.actuator_ctrllimited[a] else (-1e9, 1e9)
                jrows_i.append((a, m.jnt_qposadr[j], m.jnt_dofadr[j]))
                jrows_f.append((float(m.actuator_gainprm[a, 0]), float(-m.actuator_biasprm[a, 2]), lo, hi))
                m.actuator_gainprm[a, 0] = 0.0
                m.actuator_biasprm[a, :3] = 0.0
            dof_of = {jn: m.jnt_dofadr[m.joint(jn).id] for jn in jnames}
            for kind, a, b, i1, _ in units:
                if kind == 0:
                    m.dof_armature[dof_of[a]] = motors[i1].armature
                    m.dof_frictionloss[dof_of[a]] = motors[i1].friction
                else:
                    # Each joint drives both motors; doubling the friction is an approximation.
                    for jn in (a, b):
                        m.dof_armature[dof_of[jn]] = 2 * motors[i1].armature
                        m.dof_frictionloss[dof_of[jn]] = 2 * motors[i1].friction
            self.hw_units = [(k, jnames.index(a), jnames.index(b) if b else -1, i1, i2) for k, a, b, i1, i2 in units]
            self.hw_motors = motors
            self.hw_joint_names = jnames
            self.hw_dofs = [dof_of[jn] for jn in jnames]
            mrows = [[t.peak, t.cont, t.tau_th] + [c[0] for c in t.curve] + [c[1] for c in t.curve] for t in motors]
            self.motor_cont = np.array([t.cont for t in motors], dtype=np.float32)
        self.dt = m.opt.timestep * substeps

        d = mujoco.MjData(m)
        d.qpos[:] = isaac_init_qpos(m)
        mujoco.mj_forward(m, d)
        self.qpos0_init = d.qpos.copy()

        with wp.ScopedDevice(device):
            # Every per-world array must exist before the graph capture below, which keeps their pointers.
            self.mw = mjw.put_model(m)
            self.dw = mjw.put_data(m, d, nworld=nworld, nconmax=nconmax, njmax=njmax)
            self.mw.tendon_stiffness = wp.array(np.tile(m.tendon_stiffness, (nworld, 1)), dtype=float)
            self.mw.tendon_damping = wp.array(np.tile(m.tendon_damping, (nworld, 1)), dtype=float)
            if com_offsets:
                ipos = np.tile(m.body_ipos, (nworld, 1, 1)).astype(np.float32)
                for body, off in com_offsets.items():
                    ipos[:, m.body(body).id] += np.asarray(off, dtype=np.float32)
                self.mw.body_ipos = wp.array(ipos, dtype=wp.vec3)
            self._init_switcher(m)
            if "tendon_k_scale" in rnd:
                ks = rnd["tendon_k_scale"].astype(np.float32)
                self.mw.tendon_stiffness = wp.array(np.tile(m.tendon_stiffness, (nworld, 1)) * ks, dtype=float)
                # The switcher rewrites switched tendons' stiffness from switch_k every step, so scale it too.
                gk = np.stack([ks[:, row[0]] for row in self._switch_rows], axis=1) * self._switch_k_nom[None]
                self.switch_k = wp.array(gk.astype(np.float32), dtype=float)
            if "tendon_rest_delta" in rnd:
                ls = np.tile(m.tendon_lengthspring, (nworld, 1, 1)).astype(np.float32)
                same = np.isclose(ls[..., 0], ls[..., 1])
                ls[..., 1] += rnd["tendon_rest_delta"]
                # Fixed-length tendons stay fixed; one-sided ones keep the lower end of their dead band.
                ls[..., 0] = np.where(same, ls[..., 1], ls[..., 0])
                self.mw.tendon_lengthspring = wp.array(ls, dtype=wp.vec2)
            if "mass_scale" in rnd:
                ms = rnd["mass_scale"].astype(np.float32)
                self.mw.body_mass = wp.array(np.tile(m.body_mass, (nworld, 1)) * ms, dtype=float)
                self.mw.body_inertia = wp.array(np.tile(m.body_inertia, (nworld, 1, 1)) * ms[..., None], dtype=wp.vec3)
            if "geom_friction" in rnd:
                gf = np.tile(m.geom_friction, (nworld, 1, 1)).astype(np.float32)
                for g, mu in rnd["geom_friction"].items():
                    gf[:, g, 0] = mu
                self.mw.geom_friction = wp.array(gf, dtype=wp.vec3)
            if "frictionloss_scale" in rnd:
                self.mw.dof_frictionloss = wp.array(
                    np.tile(m.dof_frictionloss, (nworld, 1)) * rnd["frictionloss_scale"], dtype=float
                )
            if self.hw_units:
                nj, nm = len(self.hw_joint_names), len(self.hw_motors)
                self.hw_units_wp = wp.array(np.array(self.hw_units, dtype=np.int32), dtype=int)
                self.hw_jidx = wp.array(np.array(jrows_i, dtype=np.int32), dtype=int)
                self.hw_jprm = wp.array(np.array(jrows_f, dtype=np.float32), dtype=float)
                ones = lambda k: np.ones((nworld, k), dtype=np.float32)  # noqa: E731
                self.hw_kp = wp.array(rnd.get("kp_scale", ones(nj)).astype(np.float32), dtype=float)
                self.hw_kd = wp.array(rnd.get("kd_scale", ones(nj)).astype(np.float32), dtype=float)
                self.hw_mprm = wp.array(np.tile(np.array(mrows, dtype=np.float32), (nworld, 1, 1)), dtype=float)
                self.hw_strength = wp.array(rnd.get("motor_strength", ones(nm)).astype(np.float32), dtype=float)
                self.hw_heat = wp.zeros((nworld, nm), dtype=float)
                self.hw_tau = wp.zeros((nworld, nm), dtype=float)
            if per_world:
                self._make_per_world(m)
            self.n_motors = len(motor_rows)
            if motor_rows:
                col = lambda k: wp.array(np.array([r[k] for r in motor_rows], dtype=np.int32), dtype=int)  # noqa: E731
                self.motor_act, self.motor_qadr, self.motor_dadr = col(0), col(1), col(2)
                self.motor_prm = wp.array(np.array([r[3] for r in motor_rows], dtype=np.float32), dtype=float)

        T = wp.to_torch
        self.qpos, self.qvel, self.ctrl = T(self.dw.qpos), T(self.dw.qvel), T(self.dw.ctrl)
        self.qacc_warmstart = T(self.dw.qacc_warmstart)
        self.xpos, self.xquat = T(self.dw.xpos), T(self.dw.xquat)
        self.cvel = T(self.dw.cvel)
        self.geom_xpos, self.geom_xmat = T(self.dw.geom_xpos), T(self.dw.geom_xmat)
        self.ten_length = T(self.dw.ten_length)
        self.qfrc_actuator = T(self.dw.qfrc_actuator)
        self.qfrc_applied = T(self.dw.qfrc_applied)
        self.motor_dofs = [m.jnt_dofadr[m.joint(j).id] for j in self.velocity_limits]
        self.time = T(self.dw.time)
        self.tendon_state = T(self.state)
        if self.hw_units:
            self.motor_heat = T(self.hw_heat)
            self.motor_tau = T(self.hw_tau)

        self.pantograph_act = [a for a in range(m.nu) if "pantograph" in m.joint(m.actuator_trnid[a, 0]).name]
        self.graph = None
        if use_graph:
            with wp.ScopedDevice(device):
                self._substeps()
                with wp.ScopedCapture() as cap:
                    self._substeps()
                self.graph = cap.graph

    # Model fields sim2real may vary per world; per-world copies keep their pointers fixed for the CUDA graph.
    PER_WORLD_FIELDS = (
        "body_mass",
        "body_inertia",
        "body_subtreemass",
        "body_ipos",
        "geom_friction",
        "dof_frictionloss",
        "dof_armature",
        "dof_damping",
        "tendon_lengthspring",
    )

    def _make_per_world(self, m: mujoco.MjModel) -> None:
        self.nominal = {}
        for name in self.PER_WORLD_FIELDS:
            arr = getattr(self.mw, name)
            self.nominal[name] = np.array(getattr(m, name), dtype=np.float32)
            if arr.shape[0] == self.nworld:
                continue
            tiled = np.tile(self.nominal[name], (self.nworld,) + (1,) * self.nominal[name].ndim)
            setattr(self.mw, name, wp.array(tiled, dtype=arr.dtype))
        self.nominal["tendon_stiffness"] = np.array(m.tendon_stiffness, dtype=np.float32)
        self.nominal["switch_k"] = self._switch_k_nom.copy()
        if self.hw_units:
            self.nominal["hw_mprm"] = self.hw_mprm.numpy()[0].copy()

    def view(self, name: str) -> torch.Tensor:
        """Zero-copy torch view of a per-world model array (``mw`` field, ``switch_k`` or ``hw_*``)."""
        arr = getattr(self, name) if name.startswith(("switch_", "hw_")) else getattr(self.mw, name)
        return wp.to_torch(arr)

    def _init_switcher(self, m: mujoco.MjModel) -> None:
        rows, k, b, names = [], [], [], []
        for s in SIDES:
            for t in SWITCHED:
                ids = [m.tendon(f"{s}_{t}{suf}").id for suf in ("", "_j5", "_j6")]
                rows.append(ids + [m.geom(f"{s}_pulley_j5").id, m.geom(f"{s}_pulley_j6").id])
                k.append(max(m.tendon_stiffness[i] for i in ids))
                b.append(max(m.tendon_damping[i] for i in ids))
                names.append(f"{s}_{t}")
        self.switch_groups = wp.array(np.array(rows, dtype=np.int32), dtype=int)
        self._switch_rows, self._switch_k_nom = rows, np.array(k, dtype=np.float32)
        self.switch_k = wp.array(np.tile(self._switch_k_nom, (self.nworld, 1)), dtype=float)
        self.switch_b = wp.array(np.array(b, dtype=np.float32), dtype=float)
        self.switch_names = names
        self.state = wp.zeros((self.nworld, len(rows)), dtype=int)

    def _switch(self) -> None:
        wp.launch(
            switch_tendons,
            dim=(self.nworld, self.switch_groups.shape[0]),
            inputs=[
                self.dw.ten_wrapadr,
                self.dw.ten_wrapnum,
                self.dw.wrap_obj,
                self.dw.ten_length,
                self.switch_groups,
                self.switch_k,
                self.switch_b,
                self.mw.tendon_stiffness,
                self.mw.tendon_damping,
                self.state,
            ],
        )

    def _substeps(self) -> None:
        for _ in range(self.substeps):
            if self.n_motors:
                wp.launch(
                    motor_pd_dc,
                    dim=(self.nworld, self.n_motors),
                    inputs=[
                        self.dw.ctrl,
                        self.dw.qpos,
                        self.dw.qvel,
                        self.motor_act,
                        self.motor_qadr,
                        self.motor_dadr,
                        self.motor_prm,
                        self.dw.qfrc_applied,
                    ],
                )
            if self.hw_units:
                wp.launch(
                    hw_motors,
                    dim=(self.nworld, len(self.hw_units)),
                    inputs=[
                        self.dw.ctrl,
                        self.dw.qpos,
                        self.dw.qvel,
                        self.hw_units_wp,
                        self.hw_jidx,
                        self.hw_jprm,
                        self.hw_kp,
                        self.hw_kd,
                        self.hw_mprm,
                        self.hw_strength,
                        self.hw_heat,
                        self.hw_tau,
                        float(self.mjm.opt.timestep),
                        self.dw.qfrc_applied,
                    ],
                )
            # The switch takes effect next substep, like the CPU switcher in a control callback.
            mjw.step(self.mw, self.dw)
            self._switch()

    def step(self) -> None:
        with wp.ScopedDevice(self.device):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self._substeps()

    def motor_torque(self, dofs: Sequence[int]) -> torch.Tensor:
        return self.qfrc_actuator[:, dofs] + self.qfrc_applied[:, dofs]

    def forward(self) -> None:
        with wp.ScopedDevice(self.device):
            mjw.forward(self.mw, self.dw)
            self._switch()
