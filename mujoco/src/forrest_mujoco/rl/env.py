"""Forrest velocity-tracking task on MuJoCo Warp, as an RSL-RL VecEnv.

Mirrors Isaac Lab's Forrest task (IsaacNext: velocity_env_cfg.py + config/forrest/base.py, rl_env_cfg.py and
the profile's train.yaml) on flat ground:

  observations  base lin/ang velocity (body frame), projected gravity, velocity command, joint positions
                (relative to the start pose) and velocities, last action  [+ gait clock, see below];
                Isaac's uniform observation noise during training
  actions       position offsets for the 8 actuated joints around the start pose, scaled per joint as in
                train.yaml (roll 15 deg, lateral 10 deg, flexion 45 deg, knee flexor 203 deg); pantograph held at 0
  rewards       train.yaml weights and Isaac's term definitions, each multiplied by the control dt like
                Isaac's RewardManager
  commands      Isaac's UniformVelocityCommand (heading mode, 2 % standing envs, resampled every 10 s);
                optional linear speed curriculum (see EnvCfg)
  terminations  time-out (8 s), base touching the ground, base lower than 0.5 m
  resets        Isaac's start pose, random x/y (+-0.5 m) and yaw

Gait clock (addition, ``EnvCfg.gait_weight``): a phase oscillator whose frequency grows with the commanded
speed; the legs are half a period apart. Each leg should be in stance for the first ``duty`` of its cycle
and in the air for the rest. The reward pays for a planted (non-sliding) foot in stance and an unloaded
foot in swing. Because the step frequency is set by the clock, tracking a speed v forces a step length of
about v / (2 f): taking many small steps to collect reward is not possible.

Step length (addition, weight ``step_length``, 0 = off): the clock fixes the timing but not the distance, so a
policy can step on time in place. This term pays at every touchdown for how far the foot travelled along the
commanded direction since its lift-off, compared with the stride the clock implies (v / f per foot, i.e. a
step of v / (2 f) between the feet). The score is a sharp peak on a broad base,
  peak_frac * exp(-(e / std_sharp)^2) + (1 - peak_frac) * exp(-(e / std_wide)^2),   e = advance - v/f,
so hitting the stride pays fully and falls off steeply around it, while far-off steps still get a gradient. Only the first touchdown per leg per clock
cycle is paid (a leg gets one credit when its clock enters swing), so extra small steps earn nothing; scaled so
that one paid touchdown per period gives a time-average of 1 per leg (same 0..1 scale as gait_clock).

Swing clearance (addition, weight ``swing_clearance``, 0 = off): "in the air" in the gait reward only means 3 mm
off the floor. This term pays, while the clock says swing and the foot is off the floor, for the foot's height
above its standing height, saturating at ``swing_height``: (1 - stance) * (1 - contact) * clamp(dz / h, 0, 1).

Swing fold (addition, weight ``swing_fold``, 0 = off): ostrich-style leg tuck in swing. Clearance can be had by
lifting a nearly straight leg from the hip; this term pays, under the same swing/off-floor condition, for how much
the hip-to-foot distance is shorter than when standing, saturating at ``swing_fold_length``:
(1 - stance) * (1 - contact) * clamp((L_stand - L) / fold, 0, 1), with L = |foot (j6) - hip flexion axis|.
With ``swing_fold_relative`` the reference is the other leg's current length instead of L_stand, so crouching on
both legs earns nothing (the absolute version can be farmed by sinking the body while shuffling).

Anti-kick shaping (both off by default): ``swing_clearance_hip_sigma`` > 0 counts foot height only mid-swing, scaled
by exp(-(d / sigma)^2) with d the horizontal foot-to-hip distance, so a straight leg kicked forward earns no
clearance. ``swing_overlift`` (negative weight) penalises a swing foot higher than ``swing_lift_max`` above its
standing height, linearly in metres: (1 - contact) * max(dz - lift_max, 0), averaged over both legs.

Foot width (addition, weight ``feet_width``, 0 = off): penalises the left-right foot spacing (heading frame) below
``feet_min_width``, linearly in metres; a negative spacing means the legs are crossed.

Push-off (addition, weight ``push_off``, 0 = off): sprint-style leg sweep. At every lift-off it pays for how far the
foot is behind the hip along the commanded direction, saturating at ``push_off_dist``; only the first lift-off per leg
per clock swing is paid (no farming by tapping), scaled like step_length (time-average = the score per second). ``swing_fold_signed`` (with ``swing_fold_relative``)
lets swing_fold go down to -1 when the swing leg is longer than the other leg, i.e. a straight kicked leg.

Motor speed limits (``motor_velocity_limits``, default on): the hip and knee-flexor motors follow a DC-motor
torque-speed curve up to the profile's velocity_limit_sim, see forrest_mujoco/sim/warp_sim.py.

Leg balance (weight ``leg_balance``, 0 = off): penalises the difference between the two legs' share of ground contact,
each low-passed over about one stride, so a lopsided gait (skipping on one leg) costs reward. ``touchdown_vel`` (soft
landings) only counts the vertical landing speed above ``touchdown_vel_free``.

Torso centre-of-mass randomization (``base_com_range``, off by default): every env gets a fixed random shift of the
torso's centre of mass, uniform in +-range per axis, like Isaac's base_com startup event (Isaac: 5, 5, 1 cm).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from forrest_mujoco.rl.symmetry import build_mirror_maps
from forrest_mujoco.sim.tendon_switch import SIDES, SWITCHED
from forrest_mujoco.sim.warp_sim import DEFAULT_MODEL, DEFAULT_PROFILE, WarpSim

ACTION_JOINTS = (  # Isaac's actuated_joint_names order
    "l0_acetabulofemoral_roll",
    "l1_acetabulofemoral_lateral",
    "l2_pseudo_acetabulofemoral_flexion",
    "r0_acetabulofemoral_roll",
    "r1_acetabulofemoral_lateral",
    "r2_pseudo_acetabulofemoral_flexion",
    "l8_knee_flexor",
    "r8_knee_flexor",
)
EXCLUDED_OBS_JOINTS = ("r4p_intertarsal_pulley", "l4p_intertarsal_pulley")  # free GST pulleys (decorative here)
BASE_BODY = "base_assy_v2_1"
LEGS = ("l", "r")  # gait clock: left leg phase 0, right leg phase 0.5


@dataclass
class EnvCfg:
    num_envs: int = 4096
    model: str = str(DEFAULT_MODEL)
    profile: str = str(DEFAULT_PROFILE)
    substeps: int = 10  # 2 ms physics -> 50 Hz control (Isaac: 5 ms x 4)
    episode_length_s: float = 8.0
    njmax: int = 512
    base_com_range: tuple = (0.0, 0.0, 0.0)  # +-m (x, y, z) torso centre-of-mass shift per env; Isaac: 0.05, 0.05, 0.01
    motor_velocity_limits: bool = True  # DC-motor torque-speed curve up to the profile's velocity_limit_sim
    obs_noise: bool = True
    # commands (Isaac UniformVelocityCommand, Forrest train.yaml ranges)
    lin_vel_x: tuple = (3.2, 3.2)
    lin_vel_y: tuple = (0.0, 0.0)
    ang_vel_z: tuple = (-0.5, 0.5)
    heading_stiffness: float = 0.5
    rel_standing_envs: float = 0.02
    resampling_time_s: float = 10.0
    # speed curriculum (optional): lin_vel_x is sampled in [0, vmax], vmax grows when tracking is good
    curriculum: bool = True
    curriculum_start: float = 1.0
    curriculum_step: float = 0.2
    curriculum_threshold: float = 0.6  # mean tracking reward (0..1) of finished episodes needed to raise vmax
    curriculum_interval: int = 480  # control steps between curriculum checks (= 20 PPO iterations of 24 steps)
    # reward weights (train.yaml) and parameters
    weights: dict = field(
        default_factory=lambda: {
            "termination_penalty": -100.0,
            "track_base_height_exp": 2.0,
            "track_lin_vel_xy_exp": 4.0,
            "track_ang_vel_z_exp": 0.1,
            "joint_deviation_l1": -0.1,
            "hip_deviation_l1": -0.3,
            "lin_vel_z_l2": -0.3,
            "ang_vel_xy_l2": -0.05,
            "flat_orientation_l2": -1.0,
            "action_rate_l2": -0.005,
            "dof_acc_l2": -1.25e-8,
            "dof_torques_l2": -1.5e-8,
            "gait_clock": 2.0,
            "step_length": 0.0,
            "swing_clearance": 0.0,
            "swing_fold": 0.0,
            "swing_overlift": 0.0,
            "feet_width": 0.0,
            "push_off": 0.0,
            "motor_effort": 0.0,
            "touchdown_vel": 0.0,
            "flexor_stop": 0.0,
            "leg_balance": 0.0,
        }
    )
    base_height_target: float = 1.4
    base_height_std: float = 0.3
    lin_vel_std: float = 0.5
    ang_vel_std: float = 0.5
    base_too_low: float = 0.5
    # real actuators (forrest_mujoco/sim/motors.py): "isaac" = IsaacNext limits per joint, "hardware_v1" = AK10-9 (roll, knee
    # flexor) + 2x HEJ 70 through the hip differential, with torque-speed envelopes, heat, armature and friction
    motor_model: str = "isaac"
    # per-robot randomization, fixed for the whole run (0 = off)
    rand_motor_strength: float = 0.0  # +- fraction of motor torque (hardware_v1)
    rand_pd_gains: float = 0.0  # +- fraction of kp and kd (hardware_v1)
    rand_foot_friction: tuple = (0.0, 0.0)  # (lo, hi) sliding friction of feet and floor
    rand_mass: float = 0.0  # +- fraction of every body's mass and inertia
    rand_tendon_rest: float = 0.0  # +- m on every tendon's rest length
    rand_tendon_stiffness: float = 0.0  # +- fraction of every tendon's stiffness
    rand_joint_friction: float = 0.0  # +- fraction of joint friction
    # observations (noise, delays and contact flips only while obs_noise is on, i.e. in training)
    obs_contacts: bool = False  # foot contact (pressure sensors) as two policy inputs
    contact_flip_prob: float = 0.02  # chance per step that a contact reading is wrong
    lin_vel_noise: float = 0.1  # +- m/s uniform noise on the torso velocity input (estimator error)
    lin_vel_bias: float = 0.0  # +- m/s constant offset per episode on the torso velocity input
    obs_delay_steps: int = 0  # random delay of the policy inputs, 0..this many control steps (max 1)
    action_delay_steps: int = 0  # random delay of the actions, 0..this many control steps (max 1)
    critic_obs: bool = False  # separate critic inputs: noise-free policy inputs + height, tendon states, motor heat
    touchdown_vel_free: float = 0.0  # m/s, touchdown_vel only counts vertical landing speed above this
    flexor_stop_frac: float = 0.9  # flexor_stop penalises the knee winch beyond this fraction of its +-180 deg range
    # gait clock
    gait_freq_base: float = 1.2  # stride frequency [Hz] at zero speed ...
    gait_freq_per_mps: float = 0.25  # ... plus this per m/s of commanded speed (3.2 m/s -> 2.0 Hz)
    gait_duty_base: float = 0.6  # stance fraction at zero speed (walking) ...
    gait_duty_per_mps: float = -0.0625  # ... down to 0.4 at 3.2 m/s (running, with a flight phase)
    gait_slide_std: float = 0.1  # m/s, tolerance of foot speed in stance (0.5 let sliding feet keep ~half the reward)
    step_length_std_rel: float = 0.15  # sharp peak of the step-length reward: tolerance relative to the target ...
    step_length_std_min: float = 0.05  # ... but at least this [m]
    step_length_wide_rel: float = 0.6  # broad base: tolerance relative to the target ...
    step_length_wide_min: float = 0.15  # ... but at least this [m]
    step_length_peak_frac: float = 0.6  # share of the reward in the sharp peak
    swing_height: float = 0.12  # m, foot lift above standing height at which swing_clearance saturates
    swing_clearance_hip_sigma: float = 0.0  # m, >0: clearance only counts with the foot near/under the hip (mid-swing)
    feet_min_width: float = 0.10  # m, feet_width penalises left-right foot spacing (heading frame) below this
    swing_lift_max: float = 0.35  # m, swing_overlift penalises foot lift above standing height beyond this
    swing_fold_signed: bool = False  # (with swing_fold_relative) a swing leg LONGER than the other leg scores down to -1
    push_off_dist: float = 0.4  # m, push_off saturates when the foot leaves the ground this far behind the hip
    swing_fold_relative: bool = False  # measure the fold against the other leg (crouch-proof) instead of the standing leg
    swing_fold_length: float = 0.25  # m (the knee flexor can fold the leg ~0.30 m), leg shortening (hip-to-foot) in swing at which swing_fold saturates
    contact_dist: float = 0.003  # m, a foot geom closer than this to the floor counts as contact
    seed: int = 0


def _quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate world vectors v into the frame of quaternions q (w, x, y, z)."""
    w, xyz = q[:, :1], q[:, 1:]
    t = 2.0 * torch.cross(xyz, v, dim=1)
    return v - w * t + torch.cross(xyz, t, dim=1)


def _quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors v from the frame of quaternions q (w, x, y, z) into the world frame."""
    w, xyz = q[:, :1], q[:, 1:]
    t = 2.0 * torch.cross(xyz, v, dim=1)
    return v + w * t + torch.cross(xyz, t, dim=1)


def _yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class ForrestEnv:
    """RSL-RL ``VecEnv`` (duck-typed) for Forrest velocity tracking."""

    def __init__(self, cfg: EnvCfg, device: str = "cuda:0"):
        self.c, self.device = cfg, device
        self.cfg = asdict(cfg)  # RSL-RL's logger stores env.cfg with the run
        com = None
        if any(r > 0 for r in cfg.base_com_range):  # Isaac's base_com event (mode "startup"): fixed per env
            rng = np.random.default_rng(cfg.seed)
            r = np.asarray(cfg.base_com_range, dtype=np.float64)
            com = {BASE_BODY: rng.uniform(-r, r, size=(cfg.num_envs, 3))}
        self.sim = WarpSim(cfg.num_envs, cfg.model, cfg.profile, substeps=cfg.substeps, njmax=cfg.njmax, device=device,
                           velocity_limits=cfg.motor_velocity_limits, com_offsets=com, motor_model=cfg.motor_model,
                           randomize=self._randomization(cfg))
        m = self.sim.mjm
        self.num_envs = cfg.num_envs
        self.dt = self.sim.dt
        self.max_episode_length = int(round(cfg.episode_length_s / self.dt))
        self.gen = torch.Generator(device=device).manual_seed(cfg.seed)
        f32 = dict(device=device, dtype=torch.float32)

        # --- index maps --------------------------------------------------------------------
        self.q0 = torch.tensor(self.sim.qpos0_init, **f32)
        jnt = lambda n: m.joint(n).id  # noqa: E731
        self.act_ids = [next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == jnt(n)) for n in ACTION_JOINTS]
        self.act_qadr = torch.tensor([m.jnt_qposadr[jnt(n)] for n in ACTION_JOINTS], device=device)
        self.act_dadr = torch.tensor([m.jnt_dofadr[jnt(n)] for n in ACTION_JOINTS], device=device)
        scale_deg = {"roll": 15.0, "lateral": 10.0, "flexion": 45.0, "flexor": 203.0}
        self.action_scale = torch.tensor(
            [math.radians(next(v for k, v in scale_deg.items() if n.endswith(k))) for n in ACTION_JOINTS], **f32
        )
        self.default_targets = self.q0[self.act_qadr]
        self.pant_ids = self.sim.pantograph_act
        obs_j = [
            j
            for j in range(1, m.njnt)
            if m.joint(j).name not in EXCLUDED_OBS_JOINTS and not m.joint(j).name.endswith("_kft_spool_slide")
        ]
        self.obs_qadr = torch.tensor([m.jnt_qposadr[j] for j in obs_j], device=device)
        self.obs_dadr = torch.tensor([m.jnt_dofadr[j] for j in obs_j], device=device)
        self.obs_joint_names = [m.joint(j).name for j in obs_j]
        # left-right mirror maps of the observation/action layout (symmetry augmentation, forrest_mujoco/rl/symmetry.py)
        self.mirror_maps = build_mirror_maps(m, self.sim.qpos0_init, self.obs_joint_names, ACTION_JOINTS, device,
                                             contacts=cfg.obs_contacts, critic=cfg.critic_obs)
        pick = lambda names: torch.tensor([m.jnt_dofadr[jnt(n)] for n in names], device=device)  # noqa: E731
        self.hip_dadr = pick([n for n in ACTION_JOINTS if not n.endswith("flexor")])
        qadr = lambda names: torch.tensor([m.jnt_qposadr[jnt(n)] for n in names], device=device)  # noqa: E731
        self.lateral_qadr = qadr(["l1_acetabulofemoral_lateral", "r1_acetabulofemoral_lateral"])
        self.roll_qadr = qadr(["l0_acetabulofemoral_roll", "r0_acetabulofemoral_roll"])
        self.floor_geom = m.geom("floor").id
        self.base_geom = m.geom("base_assy_v2_1_collision").id
        foot_geoms = torch.full((m.ngeom,), -1, dtype=torch.long, device=device)
        for li, s in enumerate(LEGS):
            idx = "2" if s == "l" else "1"
            for b in ("s34_foot_connector_assy_", "s45_digit_assy_"):
                foot_geoms[m.geom(f"{b}{idx}_collision").id] = li
        self.foot_leg_of_geom = foot_geoms
        self.gst_groups = [i for i, (s, t) in enumerate((s, t) for s in SIDES for t in SWITCHED) if t == "gst"]
        self.foot_body = [m.body(f"s45_digit_assy_{'2' if s == 'l' else '1'}").id for s in LEGS]
        # hip flexion axis = origin of the body that carries the hip flexion joint
        self.hip_body = [m.jnt_bodyid[m.joint(f"{s}2_pseudo_acetabulofemoral_flexion").id] for s in LEGS]
        self.floor_z = float(m.geom_pos[self.floor_geom][2])
        if self.sim.hw_units:  # per unit (roll, knee, differential; per leg) the hottest motor, for the critic
            self.motor_cont = torch.tensor(self.sim.motor_cont, device=device)
            self.heat_units = [(u[3], u[4]) for u in self.sim.hw_units]

        # --- buffers -----------------------------------------------------------------------
        n = self.num_envs
        self.actions = torch.zeros(n, len(ACTION_JOINTS), **f32)
        self.prev_actions = torch.zeros_like(self.actions)
        self.obs_delay = torch.zeros(n, dtype=torch.bool, device=device)  # this env sees last step's inputs
        self.act_delay = torch.zeros(n, dtype=torch.bool, device=device)  # this env applies last step's action
        self.lin_bias = torch.zeros(n, 3, **f32)
        self.ground_time = torch.full((n, 2), 0.5, **f32)  # per leg, ground-contact share over about one stride
        self.last_policy_obs = None
        self.knee_qadr = self.act_qadr[[ACTION_JOINTS.index(f"{s}8_knee_flexor") for s in LEGS]]
        self.commands = torch.zeros(n, 3, **f32)
        self.heading_target = torch.zeros(n, **f32)
        self.standing = torch.zeros(n, dtype=torch.bool, device=device)
        self.cmd_timer = torch.zeros(n, **f32)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=device)
        self.phase = torch.zeros(n, **f32)
        self.prev_qvel = torch.zeros_like(self.sim.qvel)
        self.prev_foot_pos = torch.zeros(n, 2, 3, **f32)
        self.prev_contact = torch.ones(n, 2, dtype=torch.bool, device=device)
        self.liftoff_pos = torch.zeros(n, 2, 3, **f32)
        self.step_credit = torch.ones(n, 2, **f32)  # one paid touchdown per leg per clock cycle (step_length)
        self.push_credit = torch.ones(n, 2, **f32)  # one paid lift-off per leg per clock cycle (push_off)
        self.prev_clock_swing = torch.zeros(n, 2, dtype=torch.bool, device=device)
        self.foot_z0 = torch.zeros(n, 2, **f32)  # foot body height when standing in the start pose
        self.leg_len0 = torch.ones(n, 2, **f32)  # hip-to-foot distance when standing in the start pose
        self.swing_max_z = torch.zeros(n, 2, **f32)  # highest foot point of the current swing (step amplitude metric)
        self.last_lift = torch.tensor(0.0, device=device)
        self.last_fold = torch.tensor(0.0, device=device)
        self.last_fold_rel = torch.tensor(0.0, device=device)
        self.last_push = torch.tensor(0.0, device=device)
        self.episode_sums = {}
        self.vmax = cfg.curriculum_start if cfg.curriculum else cfg.lin_vel_x[1]
        self.curriculum_track, self.curriculum_count, self.steps = 0.0, 0, 0
        self.num_actions = len(ACTION_JOINTS)

        self._reset(torch.arange(n, device=device))
        self.obs = self._observations()

    # ------------------------------------------------------------------------------------------
    @staticmethod
    def _randomization(cfg: EnvCfg) -> dict:
        """Per-robot model values for WarpSim (numpy arrays, one row per robot), from the rand_* settings."""
        import mujoco

        n, rng, out = cfg.num_envs, np.random.default_rng(cfg.seed + 1), {}
        m = mujoco.MjModel.from_xml_path(cfg.model)
        U = lambda r, shape: rng.uniform(1.0 - r, 1.0 + r, size=shape)  # noqa: E731
        if cfg.rand_tendon_rest > 0 or cfg.rand_tendon_stiffness > 0:
            base = [m.tendon(t).name.removesuffix("_j5").removesuffix("_j6") for t in range(m.ntendon)]
            groups = sorted(set(base))
            col = np.array([groups.index(b) for b in base])
            springs = np.array(["lock" not in b for b in base], dtype=np.float64)
            if cfg.rand_tendon_rest > 0:  # same shift for every version of a cable
                d = rng.uniform(-cfg.rand_tendon_rest, cfg.rand_tendon_rest, size=(n, len(groups)))
                out["tendon_rest_delta"] = (d[:, col] * springs).astype(np.float32)
            if cfg.rand_tendon_stiffness > 0:
                k = U(cfg.rand_tendon_stiffness, (n, len(groups)))
                out["tendon_k_scale"] = np.where(springs > 0, k[:, col], 1.0).astype(np.float32)
        if cfg.rand_mass > 0:
            ms = U(cfg.rand_mass, (n, m.nbody))
            ms[:, 0] = 1.0
            out["mass_scale"] = ms
        if cfg.rand_foot_friction[1] > 0:
            mu = rng.uniform(*cfg.rand_foot_friction, size=n)
            feet = [g for g in range(m.ngeom) if m.geom(g).name.endswith("_collision")
                    and ("foot" in m.geom(g).name or "digit" in m.geom(g).name)]
            out["geom_friction"] = {g: mu for g in feet + [m.geom("floor").id]}
        if cfg.rand_joint_friction > 0:
            out["frictionloss_scale"] = U(cfg.rand_joint_friction, (n, m.nv))
        if cfg.motor_model == "hardware_v1":
            from forrest_mujoco.sim.motors import hardware_v1_units

            units, motors = hardware_v1_units()
            nj = sum(1 + (u[2] is not None) for u in units)
            if cfg.rand_motor_strength > 0:
                out["motor_strength"] = U(cfg.rand_motor_strength, (n, len(motors)))
            if cfg.rand_pd_gains > 0:
                out["kp_scale"], out["kd_scale"] = U(cfg.rand_pd_gains, (n, nj)), U(cfg.rand_pd_gains, (n, nj))
        return out

    def _rand(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen, device=self.device)

    def _resample_commands(self, ids):
        k = len(ids)
        if k == 0:
            return
        c = self.c
        vx_lo, vx_hi = (0.0, self.vmax) if c.curriculum else c.lin_vel_x
        self.commands[ids, 0] = self._rand(k, vx_lo, vx_hi)
        self.commands[ids, 1] = self._rand(k, *c.lin_vel_y)
        self.heading_target[ids] = self._rand(k, -math.pi, math.pi)
        self.standing[ids] = self._rand(k, 0.0, 1.0) < c.rel_standing_envs
        self.cmd_timer[ids] = c.resampling_time_s

    def _resample_commands_masked(self, mask):
        """Same as _resample_commands for the envs in a bool mask, without a GPU->CPU sync (no nonzero)."""
        n, c = self.num_envs, self.c
        vx_lo, vx_hi = (0.0, self.vmax) if c.curriculum else c.lin_vel_x
        self.commands[:, 0] = torch.where(mask, self._rand(n, vx_lo, vx_hi), self.commands[:, 0])
        self.commands[:, 1] = torch.where(mask, self._rand(n, *c.lin_vel_y), self.commands[:, 1])
        self.heading_target = torch.where(mask, self._rand(n, -math.pi, math.pi), self.heading_target)
        self.standing = torch.where(mask, self._rand(n, 0.0, 1.0) < c.rel_standing_envs, self.standing)
        self.cmd_timer = torch.where(mask, torch.full_like(self.cmd_timer, c.resampling_time_s), self.cmd_timer)

    def _update_commands(self):
        self.cmd_timer -= self.dt
        self._resample_commands_masked(self.cmd_timer <= 0)
        yaw = _yaw(self.sim.qpos[:, 3:7])
        err = torch.atan2(torch.sin(self.heading_target - yaw), torch.cos(self.heading_target - yaw))
        self.commands[:, 2] = torch.clamp(self.c.heading_stiffness * err, *self.c.ang_vel_z)
        self.commands.masked_fill_(self.standing[:, None], 0.0)

    def _reset(self, ids):
        if len(ids) == 0:
            return
        sim = self.sim
        q = self.q0.repeat(len(ids), 1)
        q[:, 0] += self._rand(len(ids), -0.5, 0.5)
        q[:, 1] += self._rand(len(ids), -0.5, 0.5)
        yaw = self._rand(len(ids), -math.pi, math.pi)
        q[:, 3:7] = torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], dim=1)
        sim.qpos[ids] = q
        sim.qvel[ids] = 0.0
        sim.qacc_warmstart[ids] = 0.0
        ctrl = torch.zeros(len(ids), sim.ctrl.shape[1], device=self.device)
        ctrl[:, self.act_ids] = self.default_targets
        ctrl[:, self.pant_ids] = 0.0
        sim.ctrl[ids] = ctrl
        self.actions[ids] = 0.0
        self.prev_actions[ids] = 0.0
        self.prev_qvel[ids] = 0.0
        self.episode_length_buf[ids] = 0
        self.phase[ids] = self._rand(len(ids), 0.0, 1.0)
        self._resample_commands(ids)
        for k in self.episode_sums:
            self.episode_sums[k][ids] = 0.0
        sim.forward()
        self.prev_foot_pos[ids] = sim.xpos[ids][:, self.foot_body]
        self.liftoff_pos[ids] = self.prev_foot_pos[ids]
        self.swing_max_z[ids] = self.prev_foot_pos[ids][..., 2]
        self.foot_z0[ids] = self.prev_foot_pos[ids][..., 2]
        self.leg_len0[ids] = torch.linalg.norm(self.prev_foot_pos[ids] - sim.xpos[ids][:, self.hip_body], dim=-1)
        self.prev_contact[ids] = True
        self.step_credit[ids] = 1.0
        self.push_credit[ids] = 1.0
        self.prev_clock_swing[ids] = False
        self.ground_time[ids] = 0.5
        c = self.c
        if c.obs_noise:  # per-episode sensor imperfections
            k = len(ids)
            self.obs_delay[ids] = self._rand(k, 0.0, 1.0) < (0.5 if c.obs_delay_steps > 0 else 0.0)
            self.act_delay[ids] = self._rand(k, 0.0, 1.0) < (0.5 if c.action_delay_steps > 0 else 0.0)
            if c.lin_vel_bias > 0:
                self.lin_bias[ids] = self._rand((k, 3), -c.lin_vel_bias, c.lin_vel_bias)
        if hasattr(sim, "motor_heat"):
            sim.motor_heat[ids] = 0.0
        if self.last_policy_obs is not None:
            self.last_policy_obs[ids] = 0.0  # marks "no previous inputs": filled with the current ones below

    # ------------------------------------------------------------------------------------------
    def _base_state(self):
        sim = self.sim
        quat = sim.qpos[:, 3:7]
        lin_b = _quat_rotate_inverse(quat, sim.qvel[:, 0:3])  # free-joint linear velocity is in world frame
        ang_b = sim.qvel[:, 3:6]  # free-joint angular velocity is in the body frame
        grav_b = _quat_rotate_inverse(quat, torch.tensor([[0.0, 0.0, -1.0]], device=self.device).expand(self.num_envs, 3))
        return quat, lin_b, ang_b, grav_b

    def _gait_params(self):
        speed = torch.linalg.norm(self.commands[:, :2], dim=1)
        freq = self.c.gait_freq_base + self.c.gait_freq_per_mps * speed
        duty = torch.clamp(self.c.gait_duty_base + self.c.gait_duty_per_mps * speed, 0.3, 0.7)
        return freq, duty

    def _observations(self):
        _, lin_b, ang_b, grav_b = self._base_state()
        c = self.c
        q = self.sim.qpos[:, self.obs_qadr] - self.q0[self.obs_qadr]
        qd = self.sim.qvel[:, self.obs_dadr]
        clock = torch.stack([torch.sin(2 * math.pi * self.phase), torch.cos(2 * math.pi * self.phase)], dim=1)
        parts = [lin_b, ang_b, grav_b, self.commands, q, qd, self.actions, clock]
        if c.obs_contacts:
            parts.append(self.prev_contact.float())  # foot pressure sensors
        clean = torch.nan_to_num(torch.cat(parts, dim=1), nan=0.0, posinf=0.0, neginf=0.0)
        if c.obs_noise:
            u = lambda x, s: x + self._rand(x.shape, -s, s)  # noqa: E731
            noisy = [u(lin_b, c.lin_vel_noise) + self.lin_bias, u(ang_b, 0.2), u(grav_b, 0.05), self.commands,
                     u(q, 0.01), u(qd, 1.5), self.actions, clock]
            if c.obs_contacts:
                flip = self._rand(self.prev_contact.shape, 0.0, 1.0) < c.contact_flip_prob
                noisy.append((self.prev_contact ^ flip).float())
            obs = torch.nan_to_num(torch.cat(noisy, dim=1), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            obs = clean
        if c.obs_noise and c.obs_delay_steps > 0:  # sensor / bus latency: some envs see last step's inputs
            if self.last_policy_obs is None:
                self.last_policy_obs = obs.clone()
            fresh = (self.last_policy_obs == 0).all(1)  # just reset: no previous inputs yet
            prev = torch.where(fresh[:, None], obs, self.last_policy_obs)
            self.last_policy_obs = obs.clone()
            obs = torch.where(self.obs_delay[:, None], prev, obs)
        out = {"policy": obs}
        if c.critic_obs:  # critic only (training): exact inputs + privileged state
            z = (self.sim.qpos[:, 2] - self.floor_z)[:, None]
            ten = self.sim.tendon_state.float() / 3.0
            if hasattr(self.sim, "motor_heat"):
                h = torch.sqrt(self.sim.motor_heat.clamp(min=0.0)) / self.motor_cont
                heat = torch.stack([torch.maximum(h[:, i], h[:, j]) if j >= 0 else h[:, i] for i, j in self.heat_units], dim=1)
            else:
                heat = torch.zeros(self.num_envs, 6, device=self.device)
            out["critic"] = torch.nan_to_num(torch.cat([clean, z, ten, heat], dim=1), nan=0.0, posinf=0.0, neginf=0.0)
        return TensorDict(out, batch_size=[self.num_envs], device=self.device)

    def _foot_contacts(self):
        """(num_envs, 2) bool: left/right foot touching the floor; also base-floor contact per env."""
        # The whole (fixed-size) contact buffer is processed on the GPU and entries past nacon are masked out,
        # so the contact count never has to be copied to the CPU (that forced a sync every control step).
        dw = self.sim.dw
        nacon = wp.to_torch(dw.nacon)[0]
        geom = wp.to_torch(dw.contact.geom)
        dist = wp.to_torch(dw.contact.dist)
        world = wp.to_torch(dw.contact.worldid).long().clamp(0, self.num_envs - 1)
        valid = torch.arange(dist.shape[0], device=self.device) < nacon
        close = valid & (dist < self.c.contact_dist)
        g = geom.long().clamp(min=0)
        with_floor = (g[:, 0] == self.floor_geom) | (g[:, 1] == self.floor_geom)
        other = torch.where(g[:, 0] == self.floor_geom, g[:, 1], g[:, 0]).clamp(max=self.foot_leg_of_geom.shape[0] - 1)
        leg = self.foot_leg_of_geom[other]
        sel = (close & with_floor & (leg >= 0)).float()
        feet = torch.zeros(self.num_envs * 2, device=self.device)
        feet.scatter_reduce_(0, world * 2 + leg.clamp(min=0), sel, reduce="amax")
        selb = (close & with_floor & (other == self.base_geom)).float()
        base = torch.zeros(self.num_envs, device=self.device)
        base.scatter_reduce_(0, world, selb, reduce="amax")
        return feet.view(self.num_envs, 2) > 0, base > 0

    def _rewards(self, terminated, feet, base_lin_b, base_ang_b, grav_b):
        c, sim = self.c, self.sim
        z = sim.qpos[:, 2] - self.floor_z
        yaw = _yaw(sim.qpos[:, 3:7])
        v_world = sim.qvel[:, 0:3]
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        v_yaw = torch.stack([cy * v_world[:, 0] + sy * v_world[:, 1], -sy * v_world[:, 0] + cy * v_world[:, 1]], dim=1)
        ang_z_world = _quat_rotate(sim.qpos[:, 3:7], sim.qvel[:, 3:6])[:, 2]  # Isaac: root_ang_vel_w[:, 2]
        qacc = (sim.qvel - self.prev_qvel) / self.dt
        torque = sim.motor_torque(self.act_dadr)

        # gait clock: desired stance s per leg (smoothed), actual contact, foot speed
        freq, duty = self._gait_params()
        leg_phase = torch.stack([self.phase, (self.phase + 0.5) % 1.0], dim=1)
        # smooth periodic indicator of [0, duty): sum over the neighbouring periods
        k = 40.0
        d = duty[:, None]
        stance = sum(torch.sigmoid(k * (leg_phase + n)) - torch.sigmoid(k * (leg_phase + n - d)) for n in (-1.0, 0.0, 1.0))
        stance = torch.where(self.standing[:, None], torch.ones_like(stance), stance)
        foot_pos = sim.xpos[:, self.foot_body]
        foot_speed = torch.linalg.norm((foot_pos - self.prev_foot_pos)[..., :2], dim=-1) / self.dt
        contact = feet.float()
        gait = stance * contact * torch.exp(-((foot_speed / c.gait_slide_std) ** 2)) + (1 - stance) * (1 - contact)

        # step length: at touchdown, foot advance along the commanded direction since lift-off vs. stride v / f
        touchdown = feet & ~self.prev_contact
        cmd_w = torch.stack([cy * self.commands[:, 0] - sy * self.commands[:, 1],
                             sy * self.commands[:, 0] + cy * self.commands[:, 1]], dim=1)
        speed = torch.linalg.norm(cmd_w, dim=1)
        cmd_dir = cmd_w / speed.clamp(min=1e-6)[:, None]
        advance = ((foot_pos - self.liftoff_pos)[..., :2] * cmd_dir[:, None, :]).sum(-1)  # (n, 2)
        target = (speed / freq)[:, None]
        std = torch.clamp(c.step_length_std_rel * target, min=c.step_length_std_min)
        wide = torch.clamp(c.step_length_wide_rel * target, min=c.step_length_wide_min)
        e = advance - target
        score = c.step_length_peak_frac * torch.exp(-((e / std) ** 2)) + (1 - c.step_length_peak_frac) * torch.exp(-((e / wide) ** 2))
        clock_swing = stance < 0.5
        swing_entry = clock_swing & ~self.prev_clock_swing
        self.step_credit = torch.where(swing_entry, torch.ones_like(self.step_credit), self.step_credit)
        self.push_credit = torch.where(swing_entry, torch.ones_like(self.push_credit), self.push_credit)
        self.prev_clock_swing = clock_swing
        paid = touchdown.float() * self.step_credit
        self.step_credit = self.step_credit * (1.0 - touchdown.float())
        step_r = score * paid / (freq[:, None] * self.dt)
        moving = (speed > 0.1) & ~self.standing
        # push-off: at lift-off, how far behind the hip the foot is along the commanded direction (sprinting leg sweep)
        liftoff = (~feet & self.prev_contact & clock_swing).float() * self.push_credit  # first clock-swing lift-off only
        self.push_credit = self.push_credit * (1.0 - liftoff)
        behind = ((sim.xpos[:, self.hip_body] - foot_pos)[..., :2] * cmd_dir[:, None, :]).sum(-1)
        push_r = torch.clamp(behind / c.push_off_dist, 0.0, 1.0) * liftoff / (freq[:, None] * self.dt)
        push = torch.where(moving, push_r.mean(1), torch.zeros_like(speed))
        self.last_push = (behind * liftoff).sum() / liftoff.sum().clamp(min=1.0)
        # motor effort: squared motor torque relative to each motor's continuous rating (heat / power draw)
        if hasattr(sim, "motor_tau"):
            effort = (sim.motor_tau / self.motor_cont).square().mean(1)
        else:
            effort = torch.zeros_like(speed)
        # soft landing: vertical foot speed at touchdown, scaled like step_length (one touchdown per cycle = vz^2/s)
        vz = (foot_pos[..., 2] - self.prev_foot_pos[..., 2]) / self.dt
        vz_hard = torch.clamp(vz.abs() - c.touchdown_vel_free, min=0.0)
        land = (touchdown.float() * vz_hard.square() / (freq[:, None] * self.dt)).mean(1)
        # leg balance: both legs should spend the same share of time on the ground (no skipping / limping);
        # ground share low-passed over about one stride
        a = torch.clamp(freq * self.dt, max=1.0)[:, None]
        self.ground_time = self.ground_time + a * (contact - self.ground_time)
        balance = (self.ground_time[:, 0] - self.ground_time[:, 1]).abs()
        balance = torch.where(moving, balance, torch.zeros_like(balance))
        # knee winch resting against its +-180 deg stop (a free holding force in the sim)
        q8 = sim.qpos[:, self.knee_qadr].abs()
        stop = torch.clamp((q8 - c.flexor_stop_frac * math.pi) / ((1.0 - c.flexor_stop_frac) * math.pi), 0.0, 1.0).mean(1)
        # swing clearance: foot height above standing height while the clock says swing and the foot is off the floor
        lift_h = torch.clamp((foot_pos[..., 2] - self.foot_z0) / c.swing_height, 0.0, 1.0)
        if c.swing_clearance_hip_sigma > 0:  # mid-swing only: a foot kicked out ahead of the hip earns no clearance
            d_hip = torch.linalg.norm((foot_pos - sim.xpos[:, self.hip_body])[..., :2], dim=-1)
            lift_h = lift_h * torch.exp(-((d_hip / c.swing_clearance_hip_sigma) ** 2))
        clearance = ((1 - stance) * (1 - contact) * lift_h).mean(1)
        overlift = ((1 - contact) * torch.clamp(foot_pos[..., 2] - self.foot_z0 - c.swing_lift_max, min=0.0)).mean(1)
        # foot spacing: lateral distance left foot - right foot in the heading frame (< 0 = legs crossed)
        d_lr = foot_pos[:, 0, :2] - foot_pos[:, 1, :2]
        feet_w = -sy * d_lr[:, 0] + cy * d_lr[:, 1]
        self.last_feet_width = feet_w
        narrow = torch.clamp(c.feet_min_width - feet_w, min=0.0)
        # swing fold: leg shortening (hip to foot) vs. standing while the clock says swing and the foot is off the floor
        leg_len = torch.linalg.norm(foot_pos - sim.xpos[:, self.hip_body], dim=-1)
        # reference: the standing leg length, or (swing_fold_relative) the other leg's current length, so that
        # crouching on both legs earns nothing - only a swing leg shorter than the supporting leg counts
        ref_len = leg_len.flip(1).detach() if c.swing_fold_relative else self.leg_len0
        fold_h = torch.clamp((ref_len - leg_len) / c.swing_fold_length, -1.0 if c.swing_fold_signed else 0.0, 1.0)
        fold = ((1 - stance) * (1 - contact) * fold_h).mean(1)
        self.last_fold = ((self.leg_len0 - leg_len) * (1 - contact)).sum() / (1 - contact).sum().clamp(min=1.0)
        self.last_fold_rel = ((leg_len.flip(1) - leg_len) * (1 - contact)).sum() / (1 - contact).sum().clamp(min=1.0)
        step_len = torch.where(moving, step_r.mean(1), torch.zeros_like(speed))
        self.last_advance = (advance * touchdown.float()).sum() / touchdown.float().sum().clamp(min=1.0)

        terms = {
            "termination_penalty": terminated.float(),
            "track_base_height_exp": torch.exp(-((z - c.base_height_target) ** 2) / c.base_height_std**2),
            "track_lin_vel_xy_exp": torch.exp(-((self.commands[:, :2] - v_yaw) ** 2).sum(1) / c.lin_vel_std**2),
            "track_ang_vel_z_exp": torch.exp(-((self.commands[:, 2] - ang_z_world) ** 2) / c.ang_vel_std**2),
            "joint_deviation_l1": (sim.qpos[:, self.lateral_qadr] - self.q0[self.lateral_qadr]).abs().sum(1),
            "hip_deviation_l1": (sim.qpos[:, self.roll_qadr] - self.q0[self.roll_qadr]).abs().sum(1),
            "lin_vel_z_l2": base_lin_b[:, 2] ** 2,
            "ang_vel_xy_l2": (base_ang_b[:, :2] ** 2).sum(1),
            "flat_orientation_l2": (grav_b[:, :2] ** 2).sum(1),
            "action_rate_l2": ((self.actions - self.prev_actions) ** 2).sum(1),
            "dof_acc_l2": (qacc[:, self.hip_dadr] ** 2).sum(1),
            "dof_torques_l2": (torque**2).sum(1),
            "gait_clock": gait.mean(1),
            "step_length": step_len,
            "swing_clearance": clearance,
            "swing_fold": fold,
            "swing_overlift": overlift,
            "feet_width": narrow,
            "push_off": push,
            "motor_effort": effort,
            "touchdown_vel": land,
            "flexor_stop": stop,
            "leg_balance": balance,
        }
        reward = torch.zeros(self.num_envs, device=self.device)
        for name, value in terms.items():
            w = c.weights.get(name, 0.0)
            if w == 0.0:
                continue
            r = torch.nan_to_num(value * w * self.dt)
            reward += r
            self.episode_sums.setdefault(name, torch.zeros(self.num_envs, device=self.device))
            self.episode_sums[name] += r
        return reward, terms

    # ------------------------------------------------------------------------------------------
    def get_observations(self) -> TensorDict:
        return self.obs

    def step(self, actions: torch.Tensor):
        sim = self.sim
        self.prev_actions[:] = self.actions
        self.actions[:] = torch.nan_to_num(actions)
        applied = torch.where(self.act_delay[:, None], self.prev_actions, self.actions)  # actuator/bus delay
        sim.ctrl[:, self.act_ids] = self.default_targets + applied * self.action_scale
        sim.ctrl[:, self.pant_ids] = 0.0
        self.prev_qvel[:] = sim.qvel
        self.prev_foot_pos[:] = sim.xpos[:, self.foot_body]

        sim.step()

        self.episode_length_buf += 1
        freq, _ = self._gait_params()
        self.phase = (self.phase + freq * self.dt) % 1.0
        self._update_commands()

        feet, base_contact = self._foot_contacts()
        _, lin_b, ang_b, grav_b = self._base_state()
        z = sim.qpos[:, 2] - self.floor_z
        nonfinite = ~torch.isfinite(sim.qpos).all(1)
        terminated = base_contact | (z < self.c.base_too_low) | nonfinite
        time_outs = self.episode_length_buf >= self.max_episode_length
        reward, terms = self._rewards(terminated, feet, lin_b, ang_b, grav_b)
        lift = ~feet & self.prev_contact  # record lift-off positions for the step-length reward
        foot_now = sim.xpos[:, self.foot_body]
        self.liftoff_pos = torch.where(lift[..., None], foot_now, self.liftoff_pos)
        # step amplitude metric: lift height of the swings that ended in this step
        self.swing_max_z = torch.where(lift, foot_now[..., 2], torch.maximum(self.swing_max_z, foot_now[..., 2]))
        td = (feet & ~self.prev_contact).float()
        self.last_lift = ((self.swing_max_z - self.liftoff_pos[..., 2]) * td).sum() / td.sum().clamp(min=1.0)
        self.prev_contact = feet.clone()
        dones = terminated | time_outs

        # logging of finished episodes (Isaac style: per-term sum per second)
        extras = {"time_outs": time_outs, "log": {}}
        done_ids = dones.nonzero().flatten()
        if len(done_ids):
            ep_s = self.episode_length_buf[done_ids].float() * self.dt
            for name, buf in self.episode_sums.items():
                extras["log"][f"/Episode_Reward/{name}"] = (buf[done_ids] / ep_s.clamp(min=self.dt)).mean()
            extras["log"]["/Episode/length_s"] = ep_s.mean()
            extras["log"]["/Episode/terminated_frac"] = terminated[done_ids].float().mean()
        extras["log"]["/Metrics/base_height"] = z.mean()
        extras["log"]["/Metrics/forward_speed_cmd"] = self.commands[:, 0].mean()
        yaw = _yaw(sim.qpos[:, 3:7])  # speed along each robot's own heading (commands are in that frame)
        extras["log"]["/Metrics/forward_speed"] = (torch.cos(yaw) * sim.qvel[:, 0] + torch.sin(yaw) * sim.qvel[:, 1]).mean()
        extras["log"]["/Metrics/gait_clock"] = terms["gait_clock"].mean()
        extras["log"]["/Metrics/step_length"] = terms["step_length"].mean()
        extras["log"]["/Metrics/touchdown_advance_m"] = self.last_advance
        extras["log"]["/Metrics/touchdown_lift_m"] = self.last_lift
        extras["log"]["/Metrics/swing_clearance"] = terms["swing_clearance"].mean()
        extras["log"]["/Metrics/swing_fold"] = terms["swing_fold"].mean()
        extras["log"]["/Metrics/swing_overlift_m"] = terms["swing_overlift"].mean()
        extras["log"]["/Metrics/feet_width_m"] = self.last_feet_width.mean()
        extras["log"]["/Metrics/liftoff_behind_hip_m"] = self.last_push  # foot behind the hip at lift-off
        extras["log"]["/Metrics/feet_crossed_frac"] = (self.last_feet_width < 0).float().mean()
        extras["log"]["/Metrics/swing_leg_shortening_m"] = self.last_fold  # mean over feet off the floor
        extras["log"]["/Metrics/swing_leg_vs_other_m"] = self.last_fold_rel  # swing leg shorter than the other leg by
        extras["log"]["/Metrics/vmax"] = self.vmax
        if hasattr(sim, "motor_heat"):
            hn = torch.sqrt(sim.motor_heat.clamp(min=0.0)) / self.motor_cont
            extras["log"]["/Metrics/motor_heat_ratio_mean"] = hn.mean()  # 1 = at the continuous rating
            extras["log"]["/Metrics/motor_heat_ratio_max"] = hn.max(1).values.mean()
            extras["log"]["/Metrics/motor_effort"] = terms["motor_effort"].mean()
        extras["log"]["/Metrics/flexor_at_stop"] = terms["flexor_stop"].mean()
        extras["log"]["/Metrics/leg_ground_time_diff"] = terms["leg_balance"].mean()
        extras["log"]["/Metrics/gst_state_A_frac"] = (sim.tendon_state[:, self.gst_groups] == 0).float().mean()

        # speed curriculum: raise vmax when finished episodes tracked well over the last interval
        self.steps += 1
        if self.c.curriculum and len(done_ids):
            self.curriculum_track += terms["track_lin_vel_xy_exp"][done_ids].sum().item()
            self.curriculum_count += len(done_ids)
        if self.c.curriculum and self.steps % self.c.curriculum_interval == 0 and self.curriculum_count:
            if self.curriculum_track / self.curriculum_count > self.c.curriculum_threshold:
                self.vmax = min(self.c.lin_vel_x[1], self.vmax + self.c.curriculum_step)
            self.curriculum_track, self.curriculum_count = 0.0, 0

        # nonfinite worlds are reset with the others
        self._reset(done_ids)
        self.obs = self._observations()
        return self.obs, reward, dones, extras
