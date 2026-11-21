#!/usr/bin/env python3
"""Check the native MuJoCo tendons against the analytic tendon model, with pass/fail per check.

Three layers, because each catches different bugs:
  static    random poses over the joint ranges: lengths, moment arms (dL/dq), engagement state A-D.
            Checks the geometry. Joints (and the KFT spool) are set by hand, so it cannot see constraint slip.
  dynamic   scenarios simulated with both models (forrest-compare-tendons: stand, winch, swing).
            Knee j3, ankle j4 and winch j8 must stay within 3 deg for at least 1 s (a freely swinging leg is
            chaotic, so longer runs split anyway); tendon forces are compared on identical states (the analytic model evaluated on the native run), so the free, chaotic toe
            joint j6 doesn't hide or fake errors. Checks the physics (damping, switching, constraints).
  policy    a trained policy walks on the native model (the training env on the CPU); at every control step
            both models give their tendon forces for that exact state. Checks the poses training visits.

    forrest-check-tendons                       # everything, proposed model
    forrest-check-tendons --only static dynamic
    forrest-check-tendons --profile hardware --policy none

Forces are compared spring-only (k * stretch, no damping) so the two are like for like. Error measure: rms of
(native - analytic) over the samples, relative to the analytic peak (at least 50 N). Known, accepted
differences are listed under the table (left leg: CAD asymmetry; GST: j4 anchors by design).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

from forrest_mujoco.paths import CONFIGS
from forrest_mujoco.tendons import builder as B
from forrest_mujoco.tendons import comparison as C

TENDONS = B.TENDONS
LEGS = {leg.side: leg for leg in B.LEGS}
TOL = {
    "stretch_mm": 1.0,  # static: rms stretch error where taut
    "arm_rel": 0.10,  # static: rms moment-arm error / rms moment arm
    "state_agree": 0.90,  # static/policy: engagement state agrees with the analytic one
    "force_rel": 0.10,  # rms force error / max(analytic peak, 50 N)
    "joint_deg": 3.0,  # dynamic: knee, ankle and winch stay this close ...
    "track_s": 1.0,  # ... for at least this long (after that, passive swinging legs amplify tiny differences)
}
KNOWN = {
    "left": "left leg: the CAD legs are not mirror images; rest lengths are fitted per leg, so the left tendons "
            "start up to 1 mm pre-stretched (forrest-symmetrize-model). The analytic model is symmetric.",
    "gst_anchor": "GST: where a cable runs straight to its j4-pulley anchor instead of along the ring the native "
                  "path is shorter by design (real anchor bars, docs/tendons.md); fitted only where both "
                  "cables are on their rings.",
}

rows = []  # (layer, case, check, value, limit, ok, note)


def record(layer, case, check, value, limit, ok, note=""):
    rows.append((layer, case, check, value, limit, ok, note))


def force_err(tn, ta):
    """rms(native - analytic) / max(analytic peak, 50 N)."""
    return float(np.sqrt(np.mean((tn - ta) ** 2)) / max(np.max(ta), 50.0))


def note_for(side, tendon=""):
    n = []
    if side == "l":
        n.append("left")
    if tendon == "gst":
        n.append("gst_anchor")
    return ",".join(n)


# ----------------------------------------------------------------------------------------------
def static(profile, n, rng):
    m = mujoco.MjModel.from_xml_path(str(C.PROFILES[profile]))
    an = B.Analytic(CONFIGS / profile)
    for side, leg in LEGS.items():
        Q = B.sample_chain(m, leg, rng, n)
        states = {}
        L, G = B.mujoco_lengths(m, leg, Q, states_out=states)
        dl, dg = an.deltas_and_grads(Q)
        n_state = min(n, 300)  # analytic state needs one debug evaluation per pose (slow)
        for k in TENDONS:
            L0 = m.tendon_lengthspring[m.tendon(f"{side}_{k}").id, 1]
            k_s = an.stiffness(k)
            taut = dl[k] <= 0.0
            err = (L[k] - L0) + dl[k]
            s_mm = float(np.sqrt(np.mean(err[taut] ** 2)) * 1e3) if taut.any() else 0.0
            record("static", f"{side}_{k}", "stretch rms where taut [mm]", s_mm, TOL["stretch_mm"],
                   s_mm <= TOL["stretch_mm"], note_for(side, k))
            fn, fa = k_s * np.maximum(0, L[k] - L0), k_s * np.maximum(0, -dl[k])
            fe = force_err(fn, fa)
            record("static", f"{side}_{k}", "force error", fe, TOL["force_rel"], fe <= TOL["force_rel"], note_for(side, k))
            arm_n, arm_a = G[k][taut], -dg[k][taut]  # moment arms where it matters (taut)
            if taut.sum() > 10:
                ae = float(np.sqrt(np.mean((arm_n - arm_a) ** 2)) / max(np.sqrt(np.mean(arm_a**2)), 1e-6))
                record("static", f"{side}_{k}", "moment-arm error (taut)", ae, TOL["arm_rel"], ae <= TOL["arm_rel"],
                       note_for(side, k))
            if k in states:
                a_st = np.array([B.analytic_state(an, q, k) for q in Q[:n_state]])
                n_st = np.array(states[k][:n_state])
                ag = float(np.mean(a_st == n_st))
                record("static", f"{side}_{k}", "state A-D agreement", ag, TOL["state_agree"],
                       ag >= TOL["state_agree"], note_for(side, k))


# ----------------------------------------------------------------------------------------------
def dynamic(profile, scenario, duration, window):
    """Both models simulate the scenario; then the analytic model is evaluated on the native states."""
    runs = {kind: C.rollout(kind, profile, scenario, duration) for kind in ("native", "analytic")}
    nr, ar = runs["native"], runs["analytic"]
    n = min(len(nr["t"]), len(ar["t"]))
    for side in ("r", "l"):
        dq = np.max([np.abs(nr["q"][f"{side}{j}"][:n] - ar["q"][f"{side}{j}"][:n])
                     for j in ("3f_femorotibial_front", "4f_intertarsal_front", "8_knee_flexor")], axis=0)
        off = np.nonzero(dq > TOL["joint_deg"])[0]
        tracked = float(nr["t"][off[0]]) if len(off) else float(nr["t"][n - 1])
        need = min(TOL["track_s"], duration - 0.01)
        record("dynamic", f"{scenario} {side}", f"j3/j4/j8 within {TOL['joint_deg']:.0f} deg for [s]", tracked, need,
               tracked >= need, note_for(side))

    # same states: replay the native run and evaluate both force models on it
    m, d, forces, control, _, step = C.make("native", profile, scenario)
    an = C.AnalyticTendons(m, CONFIGS / profile)
    nat = C.NativeTendons(m)  # evaluator on the copied state (the sim's own one lags a step)
    scratch = mujoco.MjData(m)
    mujoco.set_mjcb_control(control)
    T_n = {t: [] for t in TENDONS}
    T_a = {t: [] for t in TENDONS}
    try:
        while d.time < window - 1e-9:
            step()
            if round(d.time / m.opt.timestep) % 5:
                continue
            scratch.qpos[:], scratch.qvel[:] = d.qpos, d.qvel
            mujoco.mj_fwdPosition(m, scratch)
            nat(m, scratch)
            an(m, scratch)
            for t in TENDONS:
                T_n[t].append(nat.tension[t].copy())
                T_a[t].append(an.spring[t].copy())
    finally:
        mujoco.set_mjcb_control(None)
    for i, side in enumerate(C.SIDES):
        for t in TENDONS:
            tn, ta = np.array(T_n[t])[:, i], np.array(T_a[t])[:, i]
            if max(tn.max(), ta.max()) < 5.0:
                continue  # stays slack in this scenario: nothing to compare
            fe = force_err(tn, ta)
            record("dynamic", f"{scenario} {side}_{t}", f"force error, same states (peak {ta.max():.0f} N)", fe,
                   TOL["force_rel"], fe <= TOL["force_rel"], note_for(side, t))


# ----------------------------------------------------------------------------------------------
def policy(profile_unused, policy_dir, seconds, speed):
    """Walk with a trained policy (training env, CPU); compare tendon forces on every visited state."""
    import torch

    from forrest_mujoco.rl.checkpoint import find_checkpoint, load_actor, load_env_cfg
    from forrest_mujoco.rl.env import ForrestEnv

    ckpt = find_checkpoint(policy_dir)
    cfg, _ = load_env_cfg(ckpt.parent)
    cfg.num_envs, cfg.obs_noise, cfg.curriculum = 1, False, False
    cfg.base_com_range = (0.0, 0.0, 0.0)
    for name in vars(type(cfg)) | vars(cfg):  # nominal robot: no randomization
        if name.startswith("rand_"):
            setattr(cfg, name, (0.0, 0.0) if isinstance(getattr(cfg, name), tuple) else 0.0)
    cfg.lin_vel_x, cfg.lin_vel_y, cfg.rel_standing_envs = (speed, speed), (0.0, 0.0), 0.0
    cfg.episode_length_s = seconds + 5
    env = ForrestEnv(cfg, device="cpu")
    obs = env.get_observations()
    o = obs["policy"] if hasattr(obs, "keys") else obs
    net = load_actor(ckpt, o.shape[-1], len(env.act_ids))
    profile = Path(cfg.model).name
    profile = next((p for p, x in C.PROFILES.items() if x.name == profile), "proposed")

    m = mujoco.MjModel.from_xml_path(str(C.PROFILES[profile]))
    d = mujoco.MjData(m)
    native = C.NativeTendons(m)
    an = C.AnalyticTendons(m, CONFIGS / profile)
    an_B = B.Analytic(CONFIGS / profile)
    T_n = {t: [] for t in TENDONS}
    T_a = {t: [] for t in TENDONS}
    st_n, st_a = [], []
    falls = 0
    for i in range(int(seconds / env.dt)):
        with torch.no_grad():
            o = obs["policy"] if hasattr(obs, "keys") else obs
            obs, _, done, _ = env.step(net(o))
        falls += int(done[0])
        d.qpos[:], d.qvel[:] = env.sim.qpos[0].numpy(), env.sim.qvel[0].numpy()
        mujoco.mj_fwdPosition(m, d)
        native(m, d)  # picks the active versions, reads their stretch
        an(m, d)
        for t in TENDONS:
            T_n[t].append(native.tension[t].copy())
            T_a[t].append(an.spring[t].copy())
        if i % 5 == 0:  # analytic state is slow: every 5th step, right leg
            q = d.qpos[an.qadr[1]]
            st_a.append(B.analytic_state(an_B, q, "gst"))
            st_n.append(native.state("r"))
    case = f"{ckpt.parent.name} {speed:.1f} m/s"
    print(f"policy rollout: {seconds:.0f} s, {falls} falls")
    for i, side in enumerate(C.SIDES):
        for t in TENDONS:
            tn, ta = np.array(T_n[t])[:, i], np.array(T_a[t])[:, i]
            if max(tn.max(), ta.max()) < 5.0:
                continue
            fe = force_err(tn, ta)
            record("policy", f"{case} {side}_{t}", f"force error (peak {ta.max():.0f} N)", fe, TOL["force_rel"],
                   fe <= TOL["force_rel"], note_for(side, t))
    ag = float(np.mean(np.array(st_a) == np.array(st_n)))
    record("policy", f"{case} r_gst", "state A-D agreement", ag, TOL["state_agree"], ag >= TOL["state_agree"], "gst_anchor")


# ----------------------------------------------------------------------------------------------
def report():
    print(f"\n{'layer':8s} {'case':34s} {'check':46s} {'value':>8s} {'limit':>7s}  result")
    for layer, case, check, value, limit, ok, note in rows:
        res = "PASS" if ok else ("known" if note else "FAIL")
        print(f"{layer:8s} {case:34s} {check:46s} {value:8.3f} {limit:7.2f}  {res}{'  (' + note + ')' if (note and not ok) else ''}")
    fails = [r for r in rows if not r[5] and not r[6]]
    known = [r for r in rows if not r[5] and r[6]]
    print(f"\n{len(rows)} checks: {len(rows) - len(fails) - len(known)} pass, {len(known)} outside the limit for a "
          f"known reason, {len(fails)} FAIL")
    used = sorted({n for r in known for n in r[6].split(",") if n})
    for n in used:
        print(f"  {n}: {KNOWN[n]}")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=list(C.PROFILES), default="proposed")
    ap.add_argument("--only", nargs="+", choices=["static", "dynamic", "policy"], default=["static", "dynamic", "policy"])
    ap.add_argument("--poses", type=int, default=1500, help="static: random poses per leg")
    ap.add_argument("--policy", default="policies/baseline_v2", help="policy folder, or 'none'")
    ap.add_argument("--seconds", type=float, default=5.0, help="policy rollout length")
    ap.add_argument("--speed", type=float, default=2.0)
    args = ap.parse_args()

    if "static" in args.only:
        print("static: random poses ...", flush=True)
        static(args.profile, args.poses, np.random.default_rng(0))
    if "dynamic" in args.only:
        for scenario, duration, window in (("stand", 2.0, 1.0), ("winch", 3.0, 3.0), ("swing", 3.0, 3.0)):
            print(f"dynamic: {scenario} ...", flush=True)
            dynamic(args.profile, scenario, duration, window)
    if "policy" in args.only and args.policy != "none":
        print(f"policy: {args.policy} ...", flush=True)
        policy(args.profile, args.policy, args.seconds, args.speed)
    sys.exit(0 if report() else 1)


if __name__ == "__main__":
    main()
