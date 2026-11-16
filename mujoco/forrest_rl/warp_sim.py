"""Batched Forrest simulation on the GPU with MuJoCo Warp.

* Loads a native-tendon scene (tools/build_native_tendons.py) and applies Isaac Lab's actuator settings
  (PD gains, effort limits, passive-joint damping) from the Forrest parameter profile, so the MuJoCo robot
  is actuated like the Isaac one.
* Runs ``nworld`` copies in parallel. Every physics substep is followed by the tendon-state switcher as a
  Warp kernel (same rule as scripts/native_tendons.py, per world), so GST / EDT-2 use the cable version
  that matches their engagement state A-D. The switcher writes per-world tendon stiffness/damping.
* Motor velocity limits (DC-motor torque-speed curve): the hip and knee-flexor motors' PD torque is computed
  in a Warp kernel before every substep and clipped to
      tau_max(qd) = min(effort, sat * (1 - qd / v_lim)),  tau_min(qd) = max(-effort, sat * (-1 - qd / v_lim))
  with v_lim = the profile's ``velocity_limit_sim`` (hip swing / lateral 28 rad/s, hip roll / knee flexor
  13 rad/s) and sat = MOTOR_SAT_RATIO * effort: full torque up to 75 % of v_lim, falling linearly to 0 at v_lim,
  so a motor cannot drive its joint past v_lim (Isaac Lab's DCMotor model). The torque goes to qfrc_applied and
  the MuJoCo position actuators of these joints are switched off. (Clamping qvel instead, like PhysX's
  max joint velocity, injects energy through the coupled mass matrix and blows the simulation up.)
  Disable with ``velocity_limits=False`` (plain MuJoCo position actuators, no speed limit).
* Substeps are captured once in a CUDA graph, so a control step is a single graph launch.
* State is exposed as zero-copy torch tensors (``self.qpos``, ``self.qvel``, ``self.ctrl``, ...).
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import mujoco
import numpy as np
import warp as wp
import mujoco_warp as mjw

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.modules.setdefault("isaaclab.curriculums", MagicMock())
sys.modules.setdefault("isaaclab.curriculums.command_bins", MagicMock())
from isaaclab.tendons.parameter_loader import load_forrest_parameter_config  # noqa: E402
from native_tendons import SIDES, SWITCHED  # noqa: E402
from start_pose import isaac_init_qpos  # noqa: E402

DEFAULT_MODEL = REPO / "models" / "scene_forrest_native_tendons_j5_20mm.xml"  # j5 design study; hardware radii: *_figure1.xml
DEFAULT_PROFILE = REPO / "src" / "configs" / "forrest" / "j5_20mm"  # hardware radii: figure1


# ----------------------------------------------------------------------------------------------
# Isaac actuator settings
# ----------------------------------------------------------------------------------------------
def apply_isaac_actuation(m: mujoco.MjModel, params) -> dict:
    """Set position-actuator gains / effort limits and passive-joint damping like Isaac's base.yaml.

    Isaac's implicit PD actuator: tau = kp (q_target - q) - kd qdot, clipped to +-effort. MuJoCo position
    actuator: gain kp, bias [0, -kp, -kd], forcerange +-effort. Velocity limits: see motor_velocity_limits().
    """
    act = params.actuation
    groups = {name: getattr(act, name) for name in ("pantograph", "hip_swing", "hip_roll", "hip_lateral", "knee_flex")}
    applied = {}
    for a in range(m.nu):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:  # e.g. tendon controls added by tools
            continue
        jname = m.joint(m.actuator_trnid[a, 0]).name
        for gname, g in groups.items():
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


# ----------------------------------------------------------------------------------------------
# Tendon-state switcher kernel (GPU version of scripts/native_tendons.py)
# ----------------------------------------------------------------------------------------------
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
    groups: wp.array2d(dtype=int),  # per group: wrapped id, j5-only id, j6-only id, j5 pulley geom, j6 pulley geom
    k_nom: wp.array(dtype=float),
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
            stiffness[w, tid] = k_nom[g]
            damping[w, tid] = b_nom[g]
        else:
            stiffness[w, tid] = 0.0
            damping[w, tid] = 0.0
    state[w, g] = st


# ----------------------------------------------------------------------------------------------
# Motor velocity limits
# ----------------------------------------------------------------------------------------------
VEL_LIMIT_GROUPS = ("hip_swing", "hip_roll", "hip_lateral", "knee_flex")  # motors (not pantograph/passive dampers)
MOTOR_SAT_RATIO = 4.0  # DC-motor stall torque / effort limit: full torque up to (1 - 1/4) = 75 % of v_lim


def motor_velocity_limits(m: mujoco.MjModel, params) -> dict:
    """{joint name: velocity_limit_sim [rad/s]} for the motor joints, from the parameter profile."""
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
    prm: wp.array2d(dtype=float),  # per motor: kp, kd, effort, v_lim, sat, ctrl_lo, ctrl_hi
    qfrc_applied: wp.array2d(dtype=float),
):
    w, i = wp.tid()
    qd = qvel[w, dadr[i]]
    target = wp.clamp(ctrl[w, act[i]], prm[i, 5], prm[i, 6])
    tau = prm[i, 0] * (target - qpos[w, qadr[i]]) - prm[i, 1] * qd
    x = qd / prm[i, 3]
    hi = wp.min(prm[i, 2], prm[i, 4] * (1.0 - x))
    lo = wp.max(-prm[i, 2], prm[i, 4] * (-1.0 - x))
    qfrc_applied[w, dadr[i]] = wp.clamp(tau, lo, hi)


# ----------------------------------------------------------------------------------------------
# Batched simulation
# ----------------------------------------------------------------------------------------------
class WarpSim:
    """``nworld`` Forrest robots stepped in parallel; one ``step()`` = ``substeps`` physics steps."""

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
    ):
        wp.config.quiet = True
        wp.init()
        self.device = device
        self.nworld, self.substeps = nworld, substeps
        self.params = load_forrest_parameter_config(profile)

        m = mujoco.MjModel.from_xml_path(str(model_path))
        self.actuation = apply_isaac_actuation(m, self.params)
        if timestep is not None:
            m.opt.timestep = timestep
        if integrator is not None:
            m.opt.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{integrator.upper()}")
        self.mjm = m
        self.velocity_limits = motor_velocity_limits(m, self.params) if velocity_limits else {}
        motor_rows = []
        for jname, vlim in self.velocity_limits.items():  # DC-motor PD in a kernel replaces these actuators
            j = m.joint(jname).id
            a = next(a for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a, 0] == j)
            kp, kd, effort = float(m.actuator_gainprm[a, 0]), float(-m.actuator_biasprm[a, 2]), float(m.actuator_forcerange[a, 1])
            lo, hi = m.actuator_ctrlrange[a] if m.actuator_ctrllimited[a] else (-1e9, 1e9)
            motor_rows.append((a, m.jnt_qposadr[j], m.jnt_dofadr[j], (kp, kd, effort, vlim, MOTOR_SAT_RATIO * effort, lo, hi)))
            m.actuator_gainprm[a, 0] = 0.0
            m.actuator_biasprm[a, :3] = 0.0
        self.dt = m.opt.timestep * substeps  # control period

        d = mujoco.MjData(m)
        d.qpos[:] = isaac_init_qpos(m)
        mujoco.mj_forward(m, d)
        self.qpos0_init = d.qpos.copy()

        with wp.ScopedDevice(device):
            self.mw = mjw.put_model(m)
            self.dw = mjw.put_data(m, d, nworld=nworld, nconmax=nconmax, njmax=njmax)
            # per-world tendon stiffness / damping (kernels read [world % rows])
            self.mw.tendon_stiffness = wp.array(np.tile(m.tendon_stiffness, (nworld, 1)), dtype=float)
            self.mw.tendon_damping = wp.array(np.tile(m.tendon_damping, (nworld, 1)), dtype=float)
            # per-world centre-of-mass offsets {body name: (nworld, 3) array}, e.g. Isaac's base_com randomization;
            # set before the CUDA graph capture (the graph keeps the array pointer)
            if com_offsets:
                ipos = np.tile(m.body_ipos, (nworld, 1, 1)).astype(np.float32)
                for body, off in com_offsets.items():
                    ipos[:, m.body(body).id] += np.asarray(off, dtype=np.float32)
                self.mw.body_ipos = wp.array(ipos, dtype=wp.vec3)
            self._init_switcher(m)
            self.n_motors = len(motor_rows)
            if motor_rows:
                col = lambda k: wp.array(np.array([r[k] for r in motor_rows], dtype=np.int32), dtype=int)  # noqa: E731
                self.motor_act, self.motor_qadr, self.motor_dadr = col(0), col(1), col(2)
                self.motor_prm = wp.array(np.array([r[3] for r in motor_rows], dtype=np.float32), dtype=float)

        # zero-copy torch views
        T = wp.to_torch
        self.qpos, self.qvel, self.ctrl = T(self.dw.qpos), T(self.dw.qvel), T(self.dw.ctrl)
        self.qacc_warmstart = T(self.dw.qacc_warmstart)
        self.xpos, self.xquat = T(self.dw.xpos), T(self.dw.xquat)
        self.cvel = T(self.dw.cvel)
        self.geom_xpos, self.geom_xmat = T(self.dw.geom_xpos), T(self.dw.geom_xmat)
        self.ten_length = T(self.dw.ten_length)
        self.qfrc_actuator = T(self.dw.qfrc_actuator)
        self.qfrc_applied = T(self.dw.qfrc_applied)
        # motor torque per dof: DC-motor kernel output (qfrc_applied) + any remaining MuJoCo actuators
        self.motor_dofs = [m.jnt_dofadr[m.joint(j).id] for j in self.velocity_limits]
        self.time = T(self.dw.time)
        self.tendon_state = T(self.state)  # (nworld, ngroups): 0..3 = A..D

        self.pantograph_act = [a for a in range(m.nu) if "pantograph" in m.joint(m.actuator_trnid[a, 0]).name]
        self.graph = None
        if use_graph:
            with wp.ScopedDevice(device):
                self._substeps()  # compile kernels before capture
                with wp.ScopedCapture() as cap:
                    self._substeps()
                self.graph = cap.graph

    def _init_switcher(self, m):
        rows, k, b, names = [], [], [], []
        for s in SIDES:
            for t in SWITCHED:
                ids = [m.tendon(f"{s}_{t}{suf}").id for suf in ("", "_j5", "_j6")]
                rows.append(ids + [m.geom(f"{s}_pulley_j5").id, m.geom(f"{s}_pulley_j6").id])
                k.append(max(m.tendon_stiffness[i] for i in ids))
                b.append(max(m.tendon_damping[i] for i in ids))
                names.append(f"{s}_{t}")
        self.switch_groups = wp.array(np.array(rows, dtype=np.int32), dtype=int)
        self.switch_k = wp.array(np.array(k, dtype=np.float32), dtype=float)
        self.switch_b = wp.array(np.array(b, dtype=np.float32), dtype=float)
        self.switch_names = names
        self.state = wp.zeros((self.nworld, len(rows)), dtype=int)

    def _switch(self):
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

    def _substeps(self):
        for _ in range(self.substeps):
            if self.n_motors:
                wp.launch(motor_pd_dc, dim=(self.nworld, self.n_motors), inputs=[
                    self.dw.ctrl, self.dw.qpos, self.dw.qvel, self.motor_act, self.motor_qadr, self.motor_dadr,
                    self.motor_prm, self.dw.qfrc_applied])
            mjw.step(self.mw, self.dw)
            self._switch()  # uses this step's wrapping; takes effect next substep (as on the CPU)

    def step(self):
        """Advance all worlds by one control period (``substeps`` physics steps)."""
        with wp.ScopedDevice(self.device):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self._substeps()

    def motor_torque(self, dofs):
        """Joint torque of the motors at these dof addresses (kernel torque + MuJoCo actuator force)."""
        return self.qfrc_actuator[:, dofs] + self.qfrc_applied[:, dofs]

    def forward(self):
        """Recompute kinematics, tendons and the switcher (call after writing qpos/qvel, e.g. resets)."""
        with wp.ScopedDevice(self.device):
            mjw.forward(self.mw, self.dw)
            self._switch()
