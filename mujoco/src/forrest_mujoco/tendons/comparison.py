"""Same robot, two tendon models: the analytic (torch) model vs. the native MuJoCo tendons.

Both runs use the identical MJCF (same masses, contacts, timestep, start pose). The only difference is
where the tendon forces come from:
  native    MuJoCo's own spatial tendons (pulley wrapping, dead-band springs, state switching)
  analytic  the native tendons are switched off; every physics step the analytic model from
            IsaacNext's isaaclab/tendons (the one Isaac Sim uses) gives each tendon's stretch and its gradient,
            and tension * gradient is written to qfrc_applied on j3, j4, j5, j6, j8
Tension in both: k * stretch + c * stretch rate when taut, never pushing, 0 when slack.

    forrest-compare-tendons                    # two viewer windows, proposed model, stand
    forrest-compare-tendons --scenario winch   # robot held in the air, knee winch winds
    forrest-compare-tendons --scenario swing   # held in the air, legs swing, lower legs flop
    forrest-compare-tendons --profile isaac  # IsaacNext values (j5 40 mm, GST preload)
    forrest-compare-tendons --headless --duration 3   # lockstep numbers + plot
    forrest-compare-tendons --only analytic    # one window

Scenarios (same inputs to both models):
  stand  start pose, motors hold it, the robot stands until it tips over
  winch  base held 0.3 m up; knee winch winds 90 deg, holds, unwinds, then oscillates +-60 deg
  swing  base held 0.4 m up; hips swing +-30 deg in opposite phase, the winch folds each knee as it swings
         forward; the passive lower legs (j4-j6) flop and the cables engage and disengage
All checks with pass/fail: forrest-check-tendons (forrest_mujoco/tendons/validation.py).

Profiles: proposed (training model, j5 20 mm), hardware (the robot as built, j5 40 mm), isaac (IsaacNext values).
In a window: R restarts from the start pose, P pauses, Rendering -> Tendon shows the cables (native only).
The text in the top-left corner says which model the window shows.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from forrest_mujoco.paths import CONFIGS, OUTPUTS, PROFILE_MODELS, REPO
from forrest_mujoco.sim.start_pose import PANTOGRAPH_TARGET, pantograph_actuators, reset_to_isaac_init
from forrest_mujoco.sim.tendon_switch import TendonStateSwitcher
from forrest_mujoco.tendons import builder as B

PROFILES = PROFILE_MODELS  # profile name -> native-tendon scene
TENDONS = B.TENDONS  # gst dft kft edt1 edt2
SIDES = ("l", "r")


class AnalyticTendons:
    """Analytic tendon forces for both legs, applied as joint torques."""

    def __init__(self, m, profile_dir):
        self.an = B.Analytic(profile_dir)
        td = B.TendonData(1, randomization_ranges=B.dummy_randomization, tc=self.an.tc, device="cpu")
        self.model = B.AnalyticTendonEnergyModel(td)  # one batch entry = 2 rows (left, right)
        self.k = {t: self.an.stiffness(t) for t in TENDONS}
        self.c = {t: float(self.an.damping.get(t, 0.0)) for t in TENDONS}
        legs = {leg.side: leg for leg in B.LEGS}
        self.qadr = np.array([[m.joint(legs[s].joints[j]).qposadr[0] for j in B.CHAIN] for s in SIDES])
        self.dadr = np.array([[m.joint(legs[s].joints[j]).dofadr[0] for j in B.CHAIN] for s in SIDES])
        self.tension = {t: np.zeros(2) for t in TENDONS}
        self.stretch = {t: np.zeros(2) for t in TENDONS}
        self.spring = {t: np.zeros(2) for t in TENDONS}

    def __call__(self, m, d):
        q = torch.tensor(d.qpos[self.qadr], dtype=torch.float32, requires_grad=True)
        qdot = d.qvel[self.dadr]
        with torch.enable_grad():
            deltas = self.model.delta_lengths(q).as_dict()
            tau = np.zeros((2, 5))
            for t in TENDONS:
                (g,) = torch.autograd.grad(deltas[t].sum(), q, retain_graph=True)  # legs are independent rows
                s = -deltas[t].detach().numpy().reshape(-1)  # stretch = L - L0 (+ taut)
                ds = -g.numpy()  # d stretch / dq
                rate = (ds * qdot).sum(axis=1)
                T = np.where(s > 0, np.maximum(0.0, self.k[t] * s + self.c[t] * rate), 0.0)
                tau -= T[:, None] * ds
                self.tension[t], self.stretch[t] = T, s
                self.spring[t] = self.k[t] * np.maximum(s, 0.0)  # without damping, for like-for-like checks
        d.qfrc_applied[self.dadr.reshape(-1)] = tau.reshape(-1)


class NativeTendons:
    """Native tendons: pick the A-D version each step; read tensions back for the overlay/log."""

    def __init__(self, m):
        self.sw = TendonStateSwitcher(m)
        self.tension = {t: np.zeros(2) for t in TENDONS}
        self.stretch = {t: np.zeros(2) for t in TENDONS}

    def __call__(self, m, d):
        self.sw.apply(m, d)
        for t in TENDONS:
            for i, s in enumerate(SIDES):
                try:
                    tid = self.sw.effective(f"{s}_{t}")[0]
                except KeyError:
                    tid = m.tendon(f"{s}_{t}").id
                k = max(m.tendon_stiffness[tid], 0.0)
                st = d.ten_length[tid] - m.tendon_lengthspring[tid, 1]
                self.stretch[t][i] = st
                self.tension[t][i] = k * max(st, 0.0)

    def state(self, s):
        return self.sw.effective(f"{s}_gst")[1]


def floor_z(m):
    """Base height is reported above the floor geom (it is not at z = 0 in these scenes)."""
    return float(m.geom_pos[m.geom("floor").id][2])


def _ramp(t, t0, t1):
    return float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))


def _winch(t):
    """Knee-winch target [rad]: wind to -90 deg, hold, unwind, then oscillate +-60 deg (negative = folds)."""
    if t < 1.4:
        return np.radians(-90.0) * (_ramp(t, 0.0, 0.6) - _ramp(t, 1.0, 1.4))
    return np.radians(-60.0) * np.sin(2 * np.pi * 1.0 * (t - 1.4))


def _swing(t, phase):
    """(hip flexion offset, winch target) [rad] for one leg; phase 0 / pi = opposite legs."""
    w = 2 * np.pi * 1.2 * t + phase
    a = _ramp(t, 0.0, 0.5)  # fade in
    return a * np.radians(30.0) * np.sin(w), a * np.radians(-35.0) * (1 + np.cos(w))


# name -> (base lift [m] or None = free, {joint: target(t) offset from the start pose})
SCENARIOS = {
    "stand": (None, {}),
    "winch": (0.3, {f"{s}8_knee_flexor": _winch for s in SIDES}),
    "swing": (0.4, {
        **{f"{s}2_pseudo_acetabulofemoral_flexion": (lambda t, p=p: _swing(t, p)[0]) for s, p in zip(SIDES, (0.0, np.pi))},
        **{f"{s}8_knee_flexor": (lambda t, p=p: _swing(t, p)[1]) for s, p in zip(SIDES, (0.0, np.pi))},
    }),
}


def make(kind, profile, scenario="stand"):
    """(model, data, forces, control callback, reset, step) for 'native' or 'analytic' on a profile + scenario."""
    xml = PROFILES[profile]
    m = mujoco.MjModel.from_xml_path(str(xml))
    if kind == "analytic":
        m.tendon_stiffness[:] = 0.0
        m.tendon_damping[:] = 0.0
        m.tendon_rgba[:, 3] = 0.0  # hide the (inactive) native cables
        forces = AnalyticTendons(m, CONFIGS / profile)
    else:
        forces = NativeTendons(m)
    d = mujoco.MjData(m)
    pant = pantograph_actuators(m)
    lift, targets = SCENARIOS[scenario]
    act = {m.joint(m.actuator_trnid[a, 0]).name: a for a in range(m.nu)}
    drive = [(act[j], f) for j, f in targets.items()]
    pin = {}

    def reset():
        mujoco.set_mjcb_control(None)
        reset_to_isaac_init(m, d)
        if lift is not None:
            d.qpos[2] += lift
            mujoco.mj_forward(m, d)
        pin["q"], pin["ctrl"] = d.qpos[:7].copy(), d.ctrl.copy()
        d.qfrc_applied[:] = 0.0
        forces(m, d)
        if kind == "native":
            forces.sw.forward_passive(m, d)

    def control(m_, d_):
        d_.ctrl[pant] = PANTOGRAPH_TARGET
        for a, f in drive:
            d_.ctrl[a] = pin["ctrl"][a] + f(d_.time)
        forces(m_, d_)

    def step():
        if lift is not None:  # base held in place (same for both models)
            d.qpos[:7], d.qvel[:6] = pin["q"], 0.0
        mujoco.mj_step(m, d)

    reset()
    return m, d, forces, control, reset, step


WATCH = tuple(f"{s}{j}" for s in SIDES for j in ("3f_femorotibial_front", "4f_intertarsal_front",
                                                     "5_metatarsophalangeal", "6_interphalangeal", "8_knee_flexor"))


def overlay(kind, m, d, forces):
    lines = [f"t {d.time:5.2f} s   base height {d.qpos[2] - floor_z(m):.3f} m"]
    for i, s in enumerate(SIDES):
        lines.append(f"{s}: j3 {np.degrees(d.qpos[m.joint(f'{s}3f_femorotibial_front').qposadr[0]]):6.1f}  "
                     f"j4 {np.degrees(d.qpos[m.joint(f'{s}4f_intertarsal_front').qposadr[0]]):6.1f}  "
                     f"j5 {np.degrees(d.qpos[m.joint(f'{s}5_metatarsophalangeal').qposadr[0]]):6.1f}  "
                     f"j6 {np.degrees(d.qpos[m.joint(f'{s}6_interphalangeal').qposadr[0]]):6.1f} deg")
        lines.append("    " + "  ".join(f"{t.upper()} {forces.tension[t][i]:5.0f}" for t in TENDONS) + " N")
    title = "ANALYTIC tendons (torch model -> qfrc_applied)" if kind == "analytic" else "NATIVE MuJoCo tendons"
    return title, "\n".join(lines)


def run_viewer(kind, profile, speed, scenario):
    import mujoco.viewer

    m, d, forces, control, reset, step = make(kind, profile, scenario)
    state = {"pause": False, "reset": False}

    def key(code):
        if code == ord("R"):
            state["reset"] = True
        elif code == ord("P"):
            state["pause"] = not state["pause"]

    with mujoco.viewer.launch_passive(m, d, key_callback=key) as v:
        with v.lock():
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = kind == "native"
            v.cam.lookat[:] = [0, 0, 0.8]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 3.2, 90 if kind == "native" else 90, -10
        mujoco.set_mjcb_control(control)
        t_wall, t_sim = time.time(), d.time
        while v.is_running():
            if state["reset"]:
                with v.lock():
                    reset()
                mujoco.set_mjcb_control(control)
                state["reset"] = False
                t_wall, t_sim = time.time(), d.time
            if not state["pause"]:
                with v.lock():
                    for _ in range(10):
                        step()
            else:
                t_wall, t_sim = time.time(), d.time
            title, body = overlay(kind, m, d, forces)
            with v.lock():
                v.set_texts([(mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOPLEFT, title, ""),
                             (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, body, "")])
            v.sync()
            ahead = (d.time - t_sim) / speed - (time.time() - t_wall)  # real-time pacing (analytic may lag)
            if ahead > 0:
                time.sleep(ahead)
    mujoco.set_mjcb_control(None)


def rollout(kind, profile, scenario, duration):
    """Simulate one model; log (100 Hz) base height, chain joint angles [deg] and tensions per leg."""
    m, d, forces, control, _, step = make(kind, profile, scenario)
    mujoco.set_mjcb_control(control)
    log = {"t": [], "z": [], "q": {n: [] for n in WATCH}, "T": {t: [] for t in TENDONS}}
    t0 = time.time()
    try:
        while d.time < duration - 1e-9:
            step()
            if not np.all(np.isfinite(d.qpos)):
                print(f"{kind}: simulation diverged at t={d.time:.3f}s")
                break
            if round(d.time / m.opt.timestep) % 5 == 0:
                log["t"].append(d.time)
                log["z"].append(d.qpos[2] - floor_z(m))
                for n in WATCH:
                    log["q"][n].append(np.degrees(d.qpos[m.joint(n).qposadr[0]]))
                for t in TENDONS:
                    log["T"][t].append(forces.tension[t].copy())
    finally:
        mujoco.set_mjcb_control(None)
    out = {k: (np.array(v) if not isinstance(v, dict) else {kk: np.array(vv) for kk, vv in v.items()}) for k, v in log.items()}
    out["wall"] = time.time() - t0
    return out


def run_headless(profile, duration, out, scenario="stand"):
    runs = {}
    for kind in ("native", "analytic"):
        runs[kind] = r = rollout(kind, profile, scenario, duration)
        print(f"{kind:8s}: {duration:.1f} s simulated in {r['wall']:.1f} s ({duration / r['wall']:.2f}x real time), "
              f"base height at end {r['z'][-1]:.3f} m")

    n_, a_ = runs["native"], runs["analytic"]
    n = min(len(n_["t"]), len(a_["t"]))
    print(f"\nprofile {profile}: difference analytic - native (same robot, same start)")
    print(f"{'window':>8s} {'max |dq| (deg)':>15s} {'worst joint':>24s} {'height diff':>12s}")
    for h in (0.05, 0.1, 0.25, 0.5, 1.0, duration):
        k = min(n, max(1, int(round(h / 0.01))))
        dq = {j: np.abs(n_["q"][j][:k] - a_["q"][j][:k]).max() for j in WATCH}
        worst = max(dq, key=dq.get)
        print(f"{h:7.2f}s {dq[worst]:15.2f} {worst:>24s} {np.abs(n_['z'][:k] - a_['z'][:k]).max() * 100:9.2f} cm")
    for side, i in (("right", 1), ("left", 0)):
        s = side[0]
        print(f"\n{side} leg, native | analytic")
        for tt in (0.02, 0.1, 0.5, 1.0):
            k = min(n - 1, int(round(tt / 0.01)) - 1)
            print(f"  t={tt:4.2f}  j5 {n_['q'][f'{s}5_metatarsophalangeal'][k]:6.1f} | {a_['q'][f'{s}5_metatarsophalangeal'][k]:6.1f} deg"
                  f"   j6 {n_['q'][f'{s}6_interphalangeal'][k]:6.1f} | {a_['q'][f'{s}6_interphalangeal'][k]:6.1f} deg"
                  + "".join(f"   {t.upper()} {n_['T'][t][k, i]:4.0f} | {a_['T'][t][k, i]:4.0f}" for t in ("gst", "dft", "kft"))
                  + " N")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pinned = SCENARIOS[scenario][0] is not None  # base held: its height is constant, show the winch instead
    panels = [("r j8 winch [deg]", lambda r: r["q"]["r8_knee_flexor"]) if pinned else ("base height [m]", lambda r: r["z"]),
              ("r j3 knee [deg]", lambda r: r["q"]["r3f_femorotibial_front"]),
              ("r j4 ankle [deg]", lambda r: r["q"]["r4f_intertarsal_front"]),
              ("r j5 toe base [deg]", lambda r: r["q"]["r5_metatarsophalangeal"]),
              ("r j6 toe [deg]", lambda r: r["q"]["r6_interphalangeal"]),
              ("r GST tension [N]", lambda r: r["T"]["gst"][:, 1]),
              ("r DFT tension [N]", lambda r: r["T"]["dft"][:, 1]),
              ("r KFT tension [N]", lambda r: r["T"]["kft"][:, 1])]
    fig, axes = plt.subplots(4, 2, figsize=(11, 10), sharex=True)
    for ax, (label, f) in zip(axes.flat, panels):
        ax.plot(n_["t"], f(n_), color="#2a6fdb", lw=1.6, label="native MuJoCo")
        ax.plot(a_["t"], f(a_), color="#e0702a", lw=1.6, ls="--", label="analytic")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    fig.suptitle(f"Tendon models, profile {profile}, scenario {scenario}")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"\nplot: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=list(PROFILES), default="proposed")
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="stand")
    ap.add_argument("--only", choices=["native", "analytic"], help="open just one window")
    ap.add_argument("--headless", action="store_true", help="no windows: run both in lockstep, print and plot")
    ap.add_argument("--duration", type=float, default=2.0, help="headless: seconds to simulate")
    ap.add_argument("--speed", type=float, default=1.0, help="viewer: playback speed (0.25 = slow motion)")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "tendon_model_comparison.png")
    args = ap.parse_args()

    if args.headless:
        out = args.out if args.scenario == "stand" else args.out.with_name(f"{args.out.stem}_{args.scenario}.png")
        run_headless(args.profile, args.duration, out, args.scenario)
    elif args.only:
        run_viewer(args.only, args.profile, args.speed, args.scenario)
    else:  # one process per window (two viewers in one process are not reliable)
        cmd = [sys.executable, "-m", "forrest_mujoco.tendons.comparison", "--profile", args.profile, "--scenario", args.scenario,
               "--speed", str(args.speed), "--only"]
        procs = [subprocess.Popen(cmd + [k], cwd=REPO) for k in ("native", "analytic")]
        try:
            for p in procs:
                p.wait()
        except KeyboardInterrupt:
            for p in procs:
                p.terminate()


if __name__ == "__main__":
    main()
