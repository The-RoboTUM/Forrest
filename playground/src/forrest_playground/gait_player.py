"""Keyframe gait player and playground gait conventions.

Self-contained Python implementation matching `web/src/core/gait.js`.
"""

from __future__ import annotations

import numpy as np

# Gait motor order (4 motors per leg, left then right). Always map to MuJoCo actuators by joint name
# because RL order in `forrest_mujoco.rl.env.ACTION_JOINTS` differs (6 hips then 2 winches).
NAMES = [
    s + suf
    for s in "lr"
    for suf in (
        "0_acetabulofemoral_roll",
        "1_acetabulofemoral_lateral",
        "2_pseudo_acetabulofemoral_flexion",
        "8_knee_flexor",
    )
]
HIP, WINCH = (2, 6), (3, 7)
CTRL_SUB = 5  # 100 Hz target updates at the 2 ms physics step
N = 2000  # periodic curve sample resolution

# Overhead gantry spring-damper used in playground ground setups (exported to robot.json for forrest.js).
GANTRY_K = 20000.0
GANTRY_C = 1800.0

GAIT_DEFAULTS = {
    "stand": {"hip": 0.15, "winch": 0.5},
    "t_hold": 0.3,
    "ramp_cycles": 3,
    "hip_kd_scale": 4.0,
    "smooth": 0.025,
    "phase0": 0.0,
}

# Playground gait-evaluation fall criteria (stricter than ForrestEnv RL termination, which uses 0.5 m and no pitch cutoff).
FALL_CRITERIA = {
    "min_base_height_m": 0.6,
    "max_pitch_rad": 1.0,
    "nonfoot_contact_N": 2.0,
}


def validate_gait(gait: dict, label: str = "gait") -> None:
    """Validate that a gait dict has the required periodic keyframe structure."""
    if not isinstance(gait, dict):
        raise TypeError(f"{label}: expected dict, got {type(gait).__name__}")
    for key in ("T", "hip", "winch"):
        if key not in gait:
            raise ValueError(f"{label}: missing required field {key!r}")
    t_val = float(gait["T"])
    if not np.isfinite(t_val) or t_val <= 0:
        raise ValueError(f"{label}: T must be finite and positive, got {gait['T']!r}")
    if gait.get("T_start") is not None:
        ts_val = float(gait["T_start"])
        if not np.isfinite(ts_val) or ts_val <= 0:
            raise ValueError(f"{label}: T_start must be finite and positive, got {gait['T_start']!r}")
    for key in ("hip", "winch"):
        pts = gait[key]
        if not isinstance(pts, list) or len(pts) < 2:
            raise ValueError(f"{label}: {key!r} must be a list of at least 2 [phase, angle] pairs")
        prev_p = -np.inf
        for pt in pts:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"{label}: invalid keyframe point {pt!r} in {key!r}")
            p, v = float(pt[0]), float(pt[1])
            if not (np.isfinite(p) and np.isfinite(v)):
                raise ValueError(f"{label}: non-finite keyframe point {pt!r} in {key!r}")
            if p < prev_p:
                raise ValueError(f"{label}: keyframe phases in {key!r} must be sorted ascending")
            prev_p = p


def curve(keys, smooth: float = 0.025):
    """Dense periodic curve (N samples over phase 0..1) and its phase derivative."""
    p = np.array([k[0] for k in keys], float)
    v = np.array([k[1] for k in keys], float)
    grid = np.arange(N) / N
    lin = np.interp(grid, np.r_[p - 1, p, p + 1], np.r_[v, v, v])
    if smooth > 0:
        k = np.exp(-0.5 * (np.minimum(grid, 1 - grid) / smooth) ** 2)
        lin = np.real(np.fft.ifft(np.fft.fft(lin) * np.fft.fft(k / k.sum())))
    d = (np.roll(lin, -1) - np.roll(lin, 1)) * N / 2
    return lin, d


def sample(c, phase):
    i = (np.mod(phase, 1.0) * N).astype(int) % N
    return c[0][i], c[1][i]


class KeyframeGait:
    def __init__(self, plant, gait: dict):
        self.p, self.G = plant, {**GAIT_DEFAULTS, **gait}
        if self.G.get("T_start") is None:
            self.G["T_start"] = float(self.G["T"])
        self.phase = 0.0
        self.t_prev = 0.0
        self.launched = False
        self.loaded = (False, False)
        self.count = (0, 0)
        self.frozen = False
        s = plant.sim
        sm = self.G.get("smooth", 0.025)
        self.c_hip, self.c_winch = curve(self.G["hip"], sm), curve(self.G["winch"], sm)
        if not s.hw_units:  # isaac motor model: no hw kd scaling / gains from the profile PD rows
            self.kp_hip, self.kd_hip = 400.0, 2.0
            return
        v = s.hw_kd.numpy()
        for jn in ("l2_pseudo_acetabulofemoral_flexion", "r2_pseudo_acetabulofemoral_flexion"):
            v[:, s.hw_joint_names.index(jn)] = self.G.get("hip_kd_scale", 1.0)
        s.hw_kd.assign(v)
        j = s.hw_joint_names.index("l2_pseudo_acetabulofemoral_flexion")
        self.kp_hip = float(s.hw_jprm.numpy()[j, 0])
        self.kd_hip = float(s.hw_jprm.numpy()[j, 1]) * self.G.get("hip_kd_scale", 1.0)

    def _leg_phase(self, leg: int) -> float:
        return (self.phase + float(self.G.get("phase0", 0.0)) + 0.5 * leg) % 1.0

    def gate_contact(self, fz, dt_phys: float) -> None:
        """Contact gating (`gait['gate'] = {td, hold, accept: (lo, hi), fz}`)."""
        gt = self.G["gate"]
        on, offthr = gt["fz"], 0.3 * gt["fz"]
        loaded, count = list(self.loaded), list(self.count)
        self.frozen = False
        for leg in (0, 1):
            want = bool(fz[leg] > offthr if loaded[leg] else fz[leg] >= on)
            count[leg] = count[leg] + 1 if want != loaded[leg] else 0
            if count[leg] * dt_phys >= 0.01 - 1e-9:
                loaded[leg], count[leg] = want, 0
                if want and (self.launched or self.blend(self.t_prev) >= 1.0):
                    d = (self._leg_phase(leg) - gt["td"] + 0.5) % 1.0 - 0.5
                    if gt["accept"][0] <= d <= gt["accept"][1]:
                        self.phase -= d
                        self.resets = getattr(self, "resets", 0) + 1
        self.loaded, self.count = tuple(loaded), tuple(count)
        if self.launched or self.blend(self.t_prev) >= 1.0:
            for leg in (0, 1):
                d = (self._leg_phase(leg) - gt["td"] + 0.5) % 1.0 - 0.5
                if -gt["hold"] <= d < 0 and not loaded[leg]:
                    self.frozen = True
                    self.waits = getattr(self, "waits", 0) + 1

    def contact(self, fz, dt_phys: float) -> None:
        if self.G.get("gate"):
            self.gate_contact(fz, dt_phys)
            return
        sync = self.G.get("sync")
        loaded, count = list(self.loaded), list(self.count)
        for leg in (0, 1):
            want = bool(fz[leg] > 4 if loaded[leg] else fz[leg] >= 10)
            count[leg] = count[leg] + 1 if want != loaded[leg] else 0
            if count[leg] * dt_phys >= 0.01 - 1e-9:
                loaded[leg], count[leg] = want, 0
                if want and sync and (self.launched or self.blend(self.t_prev) >= 1.0):
                    ph = self._leg_phase(leg)
                    lo, hi = sync["window"]
                    if lo <= ph <= hi:
                        self.phase += sync["td_phase"] - ph
                        self.resets = getattr(self, "resets", 0) + 1
        self.loaded, self.count = tuple(loaded), tuple(count)

    def period(self, t: float) -> float:
        g = self.G
        if self.launched or g["ramp_cycles"] <= 0:
            return g["T"]
        if t < g["t_hold"]:
            return g["T_start"]
        denom = g["ramp_cycles"] * 0.5 * (g["T_start"] + g["T"])
        k = min(1.0, (t - g["t_hold"]) / denom) if denom > 0 else 1.0
        return g["T_start"] + k * (g["T"] - g["T_start"])

    def blend(self, t: float) -> float:
        g = self.G
        if self.launched or g["ramp_cycles"] <= 0:
            return 1.0
        if t < g["t_hold"]:
            return 0.0
        denom = g["ramp_cycles"] * 0.5 * (g["T_start"] + g["T"])
        x = min(1.0, (t - g["t_hold"]) / denom) if denom > 0 else 1.0
        return x * x * (3 - 2 * x)

    def targets(self, t: float) -> np.ndarray:
        g = self.G
        period = self.period(t)
        if (t >= g["t_hold"] or self.launched) and not self.frozen:
            self.phase += (t - self.t_prev) / period
        self.t_prev = t
        b = self.blend(t)
        out = np.zeros(8)
        ff = np.zeros(8)
        phase0 = float(g.get("phase0", 0.0))
        for leg in (0, 1):
            ph = self.phase + phase0 + 0.5 * leg
            hip, dhip = sample(self.c_hip, ph)
            win, _ = sample(self.c_winch, ph)
            raibert = g.get("raibert")
            if raibert and b >= 1.0:
                lp = ph % 1.0
                wgt = np.clip((lp - 0.70) / 0.10, 0, 1) if lp >= 0.5 else np.clip((0.35 - lp) / 0.15, 0, 1)
                vx = float(self.p.vx())
                hip = hip + wgt * np.clip(raibert["k"] * (vx - raibert["v0"]), -0.35, 0.35)
            out[HIP[leg]] = g["stand"]["hip"] + b * (hip - g["stand"]["hip"])
            out[WINCH[leg]] = g["stand"]["winch"] + b * (win - g["stand"]["winch"])
            ff[HIP[leg]] = b * dhip / period
        out[list(HIP)] += self.kd_hip / self.kp_hip * ff[list(HIP)]
        return out


def apply_launch(sim, m, kg: KeyframeGait, gait: dict, mode: str) -> None:
    """Apply optional running start (`gait['launch'] = {vx, phase0, dz}`) to a single-world WarpSim."""
    import torch
    from forrest_mujoco.sim.tendon_switch import apply_pulley_lock

    launch_cfg = gait.get("launch")
    if not launch_cfg:
        return
    q = sim.qpos.numpy().copy()
    v = sim.qvel.numpy().copy()
    kg.phase = float(launch_cfg["phase0"])
    kg.launched = True
    phase0_extra = float(gait.get("phase0", 0.0))
    if launch_cfg.get("set_pose", True):
        for leg, s_ in ((0, "l"), (1, "r")):
            ph = kg.phase + phase0_extra + 0.5 * leg
            q[0, m.jnt_qposadr[m.joint(f"{s_}2_pseudo_acetabulofemoral_flexion").id]] = sample(kg.c_hip, ph)[0]
            wpos = sample(kg.c_winch, ph)[0]
            q[0, m.jnt_qposadr[m.joint(f"{s_}8_knee_flexor").id]] = wpos
            eq = m.eq(f"{s_}_kft_spool_winch")
            q[0, m.jnt_qposadr[m.joint(f"{s_}_kft_spool_slide").id]] = eq.data[0] + eq.data[1] * wpos
        apply_pulley_lock(m, q[0])
    if mode != "hung":
        zi = 2 if mode == "free" else m.jnt_qposadr[m.joint("base_tz").id]
        xi = 0 if mode == "free" else m.jnt_dofadr[m.joint("base_tx").id]
        q[0, zi] += float(launch_cfg.get("dz", 0.0))
        v[0, xi] = float(launch_cfg["vx"])
    sim.qpos[:] = torch.tensor(q, dtype=torch.float32)
    sim.qvel[:] = torch.tensor(v, dtype=torch.float32)
    sim.forward()
