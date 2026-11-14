#!/usr/bin/env python3
"""Compare the native MuJoCo tendons against the analytic tendon model.

1. Static torques: joint torques produced by the native tendons (MuJoCo passive forces,
   KFT routed through the spool equality) vs. the analytic model's -dE/dq at random poses.
   The analytic torques are also shown with the J3/J4 sign flip that the old simulate.py applied,
   to make that bug visible.
2. Rollout: the same robot simulated from the 'stance' keyframe (a) with native tendons and
   (b) with analytic tendon torques written to qfrc_applied every physics step (correct sign).

Usage:
    python tools/compare_tendon_dynamics.py [--duration 2.0]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_native_tendons as B  # noqa: E402
from native_tendons import TendonStateSwitcher  # noqa: E402  (scripts/ is on the path via B)

REPO = Path(__file__).resolve().parent.parent
NATIVE_XML = REPO / "models" / "scene_forrest_native_tendons.xml"
BASE_XML = Path("~/Documents/RoboTUM/humanoid_robot_models/forrest_urdf/urdf/scene_forrest_isaac.xml").expanduser()


def analytic_torques(an, Q, flip_j3_j4=False):
    """-dE/dq of the analytic spring energy (no damping) for chain angles Q (N x 5)."""
    n = Q.shape[0]
    td = B.TendonData(n, randomization_ranges=B.dummy_randomization, tc=an.tc, device="cpu")
    model = B.AnalyticTendonEnergyModel(td)
    qt = torch.tensor(np.repeat(Q, 2, axis=0), dtype=torch.float32, requires_grad=True)
    out = model.energy(qt)
    (g,) = torch.autograd.grad(out.energy, qt)
    tau = -g.numpy()[::2]
    if flip_j3_j4:
        tau[:, :2] *= -1
    return tau


def native_torques(m, leg, Q):
    """Joint torques from native tendon springs (zero velocity) on the 5 chain joints."""
    d = mujoco.MjData(m)
    s = leg.side
    qadr = [m.joint(leg.joints[k]).qposadr[0] for k in B.CHAIN]
    dadr = [m.joint(leg.joints[k]).dofadr[0] for k in B.CHAIN]
    spool_q = m.joint(f"{s}_kft_spool_slide").qposadr[0]
    spool_v = m.joint(f"{s}_kft_spool_slide").dofadr[0]
    r8 = -m.eq(f"{s}_kft_spool_winch").data[1]
    tau = np.zeros((len(Q), 5))
    sw = TendonStateSwitcher(m)
    for i, q in enumerate(Q):
        d.qpos[:] = m.qpos0
        d.qpos[qadr] = q
        d.qpos[spool_q] = -r8 * q[4]
        d.qvel[:] = 0
        sw.forward_passive(m, d)  # position stage, pick tendon versions, then passive forces
        tau[i] = d.qfrc_passive[dadr]
        tau[i, 4] += d.qfrc_passive[spool_v] * (-r8)  # spool force reaches the winch through the equality
    return tau


def static_check(an, m, rng, n=600):
    print("=== Static joint torques: native vs analytic (-dE/dq), random poses over the joint ranges ===")
    for leg in B.LEGS[:1]:
        Q = B.sample_chain(m, leg, rng, n)
        tn = native_torques(m, leg, Q)
        ta = analytic_torques(an, Q)
        tf = analytic_torques(an, Q, flip_j3_j4=True)
        print(f"{'joint':5s} {'rms analytic':>13s} {'rms error':>10s} {'rel':>6s} {'corr':>6s} | {'corr w/ old flip':>16s}")
        for j, name in enumerate(B.CHAIN):
            ref = np.sqrt(np.mean(ta[:, j] ** 2))
            err = np.sqrt(np.mean((tn[:, j] - ta[:, j]) ** 2))
            corr = np.corrcoef(tn[:, j], ta[:, j])[0, 1] if ref > 1e-9 else float("nan")
            corr_f = np.corrcoef(tn[:, j], tf[:, j])[0, 1] if ref > 1e-9 else float("nan")
            print(f"{name:5s} {ref:10.2f} Nm {err:7.2f} Nm {err / max(ref, 1e-9):6.3f} {corr:6.3f} | {corr_f:16.3f}")


def deadband_check(m):
    """The dead-band spring must be zero when slack and -k (L - L0) when stretched."""
    d = mujoco.MjData(m)
    worst = 0.0
    rng = np.random.default_rng(0)
    sw = TendonStateSwitcher(m)
    for _ in range(200):
        d.qpos[:] = m.qpos0
        for leg in B.LEGS:
            for k in B.CHAIN:
                jid = m.joint(leg.joints[k]).id
                d.qpos[m.jnt_qposadr[jid]] = rng.uniform(*m.jnt_range[jid])
        sw.forward_passive(m, d)
        J = B.tendon_jacobian(m, d)
        L0 = m.tendon_lengthspring[:, 1]
        force = -m.tendon_stiffness * np.maximum(0.0, d.ten_length - L0)
        expected = J.T @ force
        worst = max(worst, np.max(np.abs(expected - d.qfrc_passive)))
    print(f"\n=== Dead-band spring check: max |qfrc_passive - J^T(-k max(0, L-L0))| = {worst:.2e} N(m) ===")


class AnalyticTorqueController:
    """Reference: analytic tendon torques applied to the original (tendon-free) model each step."""

    def __init__(self, m, an):
        self.an = an
        self.td = B.TendonData(1, randomization_ranges=B.dummy_randomization, tc=an.tc, device="cpu")
        self.model = B.AnalyticTendonEnergyModel(self.td)
        self.q_ids = [[m.joint(leg.joints[k]).qposadr[0] for k in B.CHAIN] for leg in B.LEGS]
        self.d_ids = [[m.joint(leg.joints[k]).dofadr[0] for k in B.CHAIN] for leg in B.LEGS]

    def __call__(self, m, d):
        d.ctrl[-2:] = 0.04
        q = torch.tensor(np.array([d.qpos[ids] for ids in self.q_ids]), dtype=torch.float32, requires_grad=True)
        with torch.enable_grad():
            (g,) = torch.autograd.grad(self.model.energy(q).energy, q)
        tau = -g.numpy()
        for ids, t in zip(self.d_ids, tau):
            d.qfrc_applied[ids] = t


def native_controller(m):
    """Pantograph hold + tendon state switching (same as scripts/simulate.py)."""
    sw = TendonStateSwitcher(m)

    def cb(m_, d_):
        d_.ctrl[-2:] = 0.04
        sw.apply(m_, d_)

    cb.switcher = sw
    return cb


def rollout(m, duration, controller=None):
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stance").id)
    d.ctrl[:] = m.key_ctrl[m.key("stance").id]
    if controller is None:
        controller = native_controller(m)
    if hasattr(controller, "switcher"):
        controller.switcher.forward_passive(m, d)
    mujoco.set_mjcb_control(controller)
    names = [n for leg in B.LEGS for n in leg.joints.values()]
    qadr = [m.joint(n).qposadr[0] for n in names]
    log_t, log_q, log_z = [], [], []
    t0 = time.time()
    while d.time < duration:
        mujoco.mj_step(m, d)
        if len(log_t) == 0 or d.time - log_t[-1] >= 0.01 - 1e-9:
            log_t.append(d.time)
            log_q.append(d.qpos[qadr].copy())
            log_z.append(d.qpos[2])
    wall = time.time() - t0
    mujoco.set_mjcb_control(None)
    finite = bool(np.all(np.isfinite(d.qpos)))
    return np.array(log_t), np.array(log_q), np.array(log_z), wall, finite, names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=2.0)
    args = ap.parse_args()

    an = B.Analytic()
    m_native = mujoco.MjModel.from_xml_path(str(NATIVE_XML))
    m_springs = mujoco.MjModel.from_xml_path(str(NATIVE_XML))
    m_springs.tendon_damping[:] = 0.0  # like-for-like with the spring-only analytic reference
    m_base = mujoco.MjModel.from_xml_path(str(BASE_XML))
    rng = np.random.default_rng(3)

    static_check(an, m_native, rng)
    deadband_check(m_native)

    print(f"\n=== Rollout from 'stance' keyframe, {args.duration:.1f} s ===")
    _, _, zd, wd, okd, _ = rollout(m_native, args.duration)
    tn, qn, zn, wn, okn, names = rollout(m_springs, args.duration)
    ta, qa, za, wa, oka, _ = rollout(m_base, args.duration, AnalyticTorqueController(m_base, an))
    print(f"native (springs+damping): finite={okd}  realtime factor {args.duration / wd:6.2f}x  base z end {zd[-1]:.3f}")
    print(f"native (springs only)   : finite={okn}  realtime factor {args.duration / wn:6.2f}x  base z end {zn[-1]:.3f}")
    print(f"analytic (springs only) : finite={oka}  realtime factor {args.duration / wa:6.2f}x  base z end {za[-1]:.3f}")
    print("springs-only native vs analytic:")
    n = min(len(qn), len(qa))
    for horizon in (0.1, 0.25, 0.5, 1.0, args.duration):
        k = min(n, int(round(horizon / 0.01)))
        dq = np.degrees(np.abs(qn[:k] - qa[:k])).max(axis=0)
        worst = int(np.argmax(dq))
        print(
            f"  first {horizon:4.2f}s: max joint-angle difference {dq.max():6.2f} deg ({names[worst]}), "
            f"base z diff {np.abs(zn[:k] - za[:k]).max() * 100:5.2f} cm"
        )


if __name__ == "__main__":
    main()
