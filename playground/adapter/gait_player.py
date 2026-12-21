"""Keyframe gait player and playground gait conventions.

Self-contained Python implementation matching `web/src/core/gait.js`. Used by `build_bundle.py`,
`reference.py`, and `run_on_warpsim.py` so `playground/` has no dependency on external research repos.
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

GAIT_DEFAULTS = {
    "stand": {"hip": 0.15, "winch": 0.5},
    "t_hold": 0.3,
    "ramp_cycles": 3,
    "hip_kd_scale": 4.0,
    "smooth": 0.025,
    "phase0": 0.0,
}

FALL_CRITERIA = {
    "min_base_height_m": 0.6,
    "max_pitch_rad": 1.0,
    "nonfoot_contact_N": 2.0,
    "source": "playground/adapter/gait_player.py (enforced in warpsim_rig.py and run_on_warpsim.py)",
}


def validate_gait(gait: dict, label: str = "gait") -> None:
    """Validate that a gait dict has the required periodic keyframe structure."""
    for key in ("T", "hip", "winch"):
        if key not in gait:
            raise ValueError(f"{label}: missing required field {key!r}")
    if float(gait["T"]) <= 0:
        raise ValueError(f"{label}: T must be positive, got {gait['T']!r}")
    for key in ("hip", "winch"):
        pts = gait[key]
        if not isinstance(pts, list) or len(pts) < 2:
            raise ValueError(f"{label}: {key!r} must be a list of at least 2 [phase, angle] pairs")
        for pt in pts:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"{label}: invalid keyframe point {pt!r} in {key!r}")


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
        self.w = 0
        self.phase = 0.0
        self.t_prev = 0.0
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

    launched = False
    loaded = (False, False)
    count = (0, 0)
    frozen = False

    def _leg_phase(self, leg):
        return (self.phase + self.G.get("phase0_offset", 0.0) + 0.5 * leg) % 1.0

    def gate_contact(self, fz, dt_phys):
        """Contact gating (`gait['gate'] = {td, hold, accept: (lo, hi), fz}`)."""
        Gt = self.G["gate"]
        on, offthr = Gt["fz"], 0.3 * Gt["fz"]
        loaded, count = list(self.loaded), list(self.count)
        self.frozen = False
        for leg in (0, 1):
            want = fz[leg] > offthr if loaded[leg] else fz[leg] >= on
            count[leg] = count[leg] + 1 if want != loaded[leg] else 0
            if count[leg] * dt_phys >= 0.01 - 1e-9:
                loaded[leg], count[leg] = want, 0
                if want and (self.launched or self.blend(self.t_prev) >= 1.0):
                    d = (self._leg_phase(leg) - Gt["td"] + 0.5) % 1.0 - 0.5
                    if Gt["accept"][0] <= d <= Gt["accept"][1]:
                        self.phase -= d
                        self.resets = getattr(self, "resets", 0) + 1
        self.loaded, self.count = tuple(loaded), tuple(count)
        if self.launched or self.blend(self.t_prev) >= 1.0:
            for leg in (0, 1):
                d = (self._leg_phase(leg) - Gt["td"] + 0.5) % 1.0 - 0.5
                if -Gt["hold"] <= d < 0 and not loaded[leg]:
                    self.frozen = True
                    self.waits = getattr(self, "waits", 0) + 1

    def contact(self, fz, dt_phys):
        if self.G.get("gate"):
            return self.gate_contact(fz, dt_phys)
        S = self.G.get("sync")
        loaded, count = list(self.loaded), list(self.count)
        for leg in (0, 1):
            want = fz[leg] > 4 if loaded[leg] else fz[leg] >= 10
            count[leg] = count[leg] + 1 if want != loaded[leg] else 0
            if count[leg] * dt_phys >= 0.01 - 1e-9:
                loaded[leg], count[leg] = want, 0
                if want and S and (self.launched or self.blend(self.t_prev) >= 1.0):
                    off = self.G.get("phase0_offset", 0.0) + 0.5 * leg
                    ph = (self.phase + off) % 1.0
                    lo, hi = S["window"]
                    if lo <= ph <= hi:
                        self.phase += S["td_phase"] - ph
                        self.resets = getattr(self, "resets", 0) + 1
        self.loaded, self.count = tuple(loaded), tuple(count)

    def period(self, t):
        G = self.G
        if self.launched or G["ramp_cycles"] <= 0:
            return G["T"]
        if t < G["t_hold"]:
            return G["T_start"]
        denom = G["ramp_cycles"] * 0.5 * (G["T_start"] + G["T"])
        k = min(1.0, (t - G["t_hold"]) / denom) if denom > 0 else 1.0
        return G["T_start"] + k * (G["T"] - G["T_start"])

    def blend(self, t):
        G = self.G
        if self.launched or G["ramp_cycles"] <= 0:
            return 1.0
        if t < G["t_hold"]:
            return 0.0
        denom = G["ramp_cycles"] * 0.5 * (G["T_start"] + G["T"])
        x = min(1.0, (t - G["t_hold"]) / denom) if denom > 0 else 1.0
        return x * x * (3 - 2 * x)

    def targets(self, t):
        G = self.G
        T = self.period(t)
        if (t >= G["t_hold"] or self.launched) and not self.frozen:
            self.phase += (t - self.t_prev) / T
        self.t_prev = t
        b = self.blend(t)
        out = np.zeros(8)
        ff = np.zeros(8)
        for leg, off in ((0, G.get("phase0", 0.0)), (1, G.get("phase0", 0.0) + 0.5)):
            ph = self.phase + off
            hip, dhip = sample(self.c_hip, ph)
            win, _ = sample(self.c_winch, ph)
            R = G.get("raibert")
            if R and b >= 1.0:
                lp = ph % 1.0
                wgt = np.clip((lp - 0.70) / 0.10, 0, 1) if lp >= 0.5 else np.clip((0.35 - lp) / 0.15, 0, 1)
                vx = float(self.p.vx()[self.w])
                hip = hip + wgt * np.clip(R["k"] * (vx - R["v0"]), -0.35, 0.35)
            out[HIP[leg]] = G["stand"]["hip"] + b * (hip - G["stand"]["hip"])
            out[WINCH[leg]] = G["stand"]["winch"] + b * (win - G["stand"]["winch"])
            ff[HIP[leg]] = b * dhip / T
        out[list(HIP)] += self.kd_hip / self.kp_hip * ff[list(HIP)]
        return out
