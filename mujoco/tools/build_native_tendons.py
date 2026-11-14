#!/usr/bin/env python3
"""Build a Forrest MJCF with *native* MuJoCo spatial tendons.

The analytic tendon model (isaaclab.tendons.models.analytic) describes five
tendons per leg in the sagittal plane: GST, DFT, KFT, EDT1, EDT2. This script
turns that description into MuJoCo physics:

* attachment points  -> <site> on the body the tendon is fixed to
* pulleys            -> wrap-only <geom type="cylinder"> on the joint axes
* wrap side          -> <site> used as ``sidesite`` (taken from the analytic tangent points)
* spring             -> tendon ``stiffness`` with dead-band ``springlength="0 L0"`` (pull only, slack below L0)
* damping            -> tendon ``damping``

Two parts of the mechanism need special constructions:

GST (compound pulley at J4)
    The upper cable (with the spring) is wound on the big pulley (r=0.10), the
    inextensible lower cable on the small pulley (r=0.05) of the same free
    pulley body. Eliminating the pulley angle gives
        spring stretch = upper path + 2 * lower path + const,
    which is exactly a two-branch spatial tendon joined by ``<pulley divisor="0.5"/>``.

KFT (knee-flexor winch)
    The winch can wind more than 180 deg of cable, beyond what MuJoCo cylinder
    wrapping supports. Because the winch is coaxial with the hip, the KFT length
    splits into ``-r8 * q8`` (exactly linear, unbounded) plus a function of the
    knee angle only. The linear part is carried by a virtual "spool" slider on
    the thigh whose position is tied to the winch angle by a joint equality
    (slide = -r8 * q8). The spatial tendon starts on the slider, wraps a
    thigh-fixed cylinder (bounded wrap angle) and ends on the shin.

Rest lengths L0 are fitted so that ``L_mujoco(q) - L0 == -delta_analytic(q)``;
the residual and moment-arm agreement are printed as a validation report.

Usage:
    python tools/build_native_tendons.py \
        --scene ~/Documents/RoboTUM/humanoid_robot_models/forrest_urdf/urdf/scene_forrest_isaac.xml \
        --out models/scene_forrest_native_tendons.xml
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import mujoco
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
# The parameter loader imports an Isaac Lab curriculum module that is not needed here.
sys.modules.setdefault("isaaclab.curriculums", MagicMock())
sys.modules.setdefault("isaaclab.curriculums.command_bins", MagicMock())

import isaaclab.tendons.models.analytic.indices as tids  # noqa: E402
from isaaclab.tendons.models.analytic.analytic_energy_model import AnalyticTendonEnergyModel  # noqa: E402
from isaaclab.tendons.models.analytic.constants import dummy_randomization  # noqa: E402
from isaaclab.tendons.models.analytic.tendon_data import TendonData  # noqa: E402
from isaaclab.tendons.parameter_loader import load_forrest_parameter_config  # noqa: E402

sys.path.insert(0, str(REPO / "scripts"))
from native_tendons import SWITCHED, TendonStateSwitcher  # noqa: E402

VARIANT_SUFFIXES = ("_j5", "_j6")  # straight-line versions of the switched tendons

TENDONS = ("gst", "dft", "kft", "edt1", "edt2")
CHAIN = ("j3", "j4", "j5", "j6", "j8")  # analytic joint order
DEFAULT_ALPHA_2 = np.deg2rad(280.0)  # thigh direction in the analytic 2-D frame (matches the MJCF at q=0)


@dataclass(frozen=True)
class Leg:
    side: str  # "r" / "l"
    thigh: str
    shin: str  # link 34
    tarsus: str  # link 4'5
    foot: str  # link 56
    digit: str  # link 67
    joints: dict  # analytic joint key -> MJCF joint name


LEGS = (
    Leg(
        "r",
        "outside_hip_v2_assy_axial_1",
        "s12_front_assy_1",
        "s23_assy_1",
        "s34_foot_connector_assy_1",
        "s45_digit_assy_1",
        {
            "j3": "r3f_femorotibial_front",
            "j4": "r4f_intertarsal_front",
            "j5": "r5_metatarsophalangeal",
            "j6": "r6_interphalangeal",
            "j8": "r8_knee_flexor",
        },
    ),
    Leg(
        "l",
        "outside_hip_v2_assy_axial_left_1",
        "s12_front_assy_2",
        "s23_assy_2",
        "s34_foot_connector_assy_2",
        "s45_digit_assy_2",
        {
            "j3": "l3f_femorotibial_front",
            "j4": "l4f_intertarsal_front",
            "j5": "l5_metatarsophalangeal",
            "j6": "l6_interphalangeal",
            "j8": "l8_knee_flexor",
        },
    ),
)

COLORS = {
    "gst": [0.95, 0.25, 0.2, 1],
    "dft": [0.2, 0.55, 0.95, 1],
    "kft": [0.95, 0.75, 0.1, 1],
    "edt1": [0.3, 0.85, 0.35, 1],
    "edt2": [0.75, 0.35, 0.9, 1],
}


# ----------------------------------------------------------------------------------------------
# Analytic model access
# ----------------------------------------------------------------------------------------------
class Analytic:
    """Deterministic analytic model (no parameter randomization) loaded from the Forrest YAML."""

    def __init__(self, params_path=None):
        params = load_forrest_parameter_config(params_path)
        self.tc = params.to_tendon_constants(device="cpu")
        self.damping = params.tendon_damping()
        self.td1 = TendonData(1, randomization_ranges=dummy_randomization, tc=self.tc, device="cpu")
        self.model1 = AnalyticTendonEnergyModel(self.td1)
        # The visualization path helpers read module-level td/tc: point them at the deterministic data.
        import isaaclab.tendons.models.analytic.visualization.context as ctx
        import isaaclab.tendons.models.analytic.visualization.kinematics as vkin
        import isaaclab.tendons.models.analytic.visualization.paths as vpaths

        for mod in (ctx, vkin, vpaths):
            mod.td, mod.tc = self.td1, self.tc
        self.vkin, self.vpaths = vkin, vpaths

    def scalar(self, name):
        return float(getattr(self.td1, name).flatten()[0])

    def radius(self, idx):
        return float(self.td1.pulley_radii[0, idx])

    def stiffness(self, tendon):
        return self.scalar(f"{tendon}_stiffness")

    def debug_frame(self, q):
        """Analytic debug dict (python scalars) for one leg at chain angles q (j3, j4, j5, j6, j8)."""
        qt = torch.tensor(np.array([q, q]), dtype=torch.float32)
        out = self.model1.energy(qt, debug=True)
        frame = {}
        for k, v in out.debug.items():
            if isinstance(v, torch.Tensor):
                v = v.detach()[0]
                frame[k] = v.item() if v.ndim == 0 else v.numpy()
        frame["deltas"] = {k: float(v.detach()[0]) for k, v in out.delta_lengths.items()}
        return frame

    def thetas(self, q):
        td = self.td1
        ids = [0, 1, 2, 3, 2, 1, 2, 1, 2, 0, 4]  # theta index -> joint index (see kinematics.py)
        return np.array(
            [float(td.joint_directions.reshape(-1, 5)[0, j]) * q[j] + float(td.tendon_offsets_theta[0, i]) for i, j in enumerate(ids)]
        )

    def paths(self, q):
        """All analytic tendon polylines (2-D, J2 at the origin) at chain angles q."""
        f = self.debug_frame(q)
        alphas = self.vkin.compute_alphas(DEFAULT_ALPHA_2, self.thetas(q))
        joints = self.vkin.compute_joint_locations(alphas)
        P = self.vpaths
        g = P.compute_gst_attachment_points(DEFAULT_ALPHA_2, joints, f)
        out = {
            "joints": [np.asarray(j) for j in joints],
            "alphas": alphas,
            "gst_upper": [np.asarray(p) for p in g[0]],
            "gst_lower": [np.asarray(p) for p in g[3]],
            "kft": [np.asarray(p) for p in P.compute_kft_points(alphas[5], joints, f, self.radius(tids.I_RADIUS_KFT_8))[0]],
            "dft": [np.asarray(p) for p in P.compute_dft_points(alphas, joints, f, 0.04, 0.01)[0]],
            "edt1": [np.asarray(p) for p in P.compute_edt1_points(alphas, joints, f, 0.04)[0]],
            "edt2": [np.asarray(p) for p in P.compute_edt2_points(alphas, joints, f, 0.04, 0.01)[0]],
            "frame": f,
        }
        return out

    def deltas_and_grads(self, Q):
        """delta_l per tendon and d(delta)/dq for a batch of chain angles Q (N x 5)."""
        n = Q.shape[0]
        td = TendonData(n, randomization_ranges=dummy_randomization, tc=self.tc, device="cpu")
        model = AnalyticTendonEnergyModel(td)
        # TendonData(batch) holds 2 rows per batch entry (left / right leg): feed every sample twice.
        qt = torch.tensor(np.repeat(Q, 2, axis=0), dtype=torch.float32, requires_grad=True)
        deltas = model.delta_lengths(qt).as_dict()
        out_d, out_g = {}, {}
        for k in TENDONS:
            (grad,) = torch.autograd.grad(deltas[k].sum(), qt, retain_graph=True)
            out_d[k] = deltas[k].detach().numpy()[::2]
            out_g[k] = grad.numpy()[::2]
        return out_d, out_g

    def state_ok(self, q, tendon):
        """True when the tendon is in its fully wrapped state (all pulleys engaged) at q."""
        f = self.debug_frame(q)
        key = {"gst": "GST_state_A", "dft": "DFT_state_A", "edt1": "EDT1_state_a", "edt2": "EDT2_state_a"}[tendon]
        alt = {"gst": "GST_state_a"}.get(tendon)
        return bool(f.get(key, False) or (alt and f.get(alt, False)))


# ----------------------------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------------------------
def unit(v):
    return v / np.linalg.norm(v)


def rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


class Poser:
    """Evaluates MJCF body poses for given analytic chain angles of one leg."""

    def __init__(self, model, leg: Leg):
        self.m, self.leg = model, leg
        self.d = mujoco.MjData(model)
        self.qadr = {k: model.joint(n).qposadr[0] for k, n in leg.joints.items()}
        self.j2_xz = None
        self.plane_y = None

    def set(self, q):
        self.q = np.asarray(q, dtype=float).copy()
        self.d.qpos[:] = self.m.qpos0
        for k, v in zip(CHAIN, q):
            self.d.qpos[self.qadr[k]] = v
        mujoco.mj_kinematics(self.m, self.d)
        if self.j2_xz is None:
            hip = self.m.joint(self.leg.joints["j3"]).id
            j2 = self.m.body(self.leg.thigh).id
            self.j2_xz = self.d.xpos[j2][[0, 2]].copy()
            self.plane_y = float(self.d.xanchor[hip][1])

    def world(self, p2):
        """Analytic 2-D point (J2 at origin, x-z plane) -> world point on this leg's plane."""
        return np.array([self.j2_xz[0] + p2[0], self.plane_y, self.j2_xz[1] + p2[1]])

    def local(self, body, pw):
        b = self.m.body(body).id
        return self.d.xmat[b].reshape(3, 3).T @ (pw - self.d.xpos[b])


# ----------------------------------------------------------------------------------------------
# Model construction
# ----------------------------------------------------------------------------------------------
def find_wrapped_config(an: Analytic, tendon, rng, ranges, tries=4000):
    """A chain configuration where the tendon wraps all its pulleys (for tangent / side extraction)."""
    preferred = np.zeros(5)
    if an.state_ok(preferred, tendon):
        return preferred
    for _ in range(tries):
        q = rng.uniform(ranges[:, 0], ranges[:, 1]) * 0.6
        if an.state_ok(q, tendon):
            return q
    raise RuntimeError(f"no fully wrapped configuration found for {tendon}")


def build(scene_path: Path, out_path: Path, params_path=None, seed=0, via56=0.35):
    an = Analytic(params_path)
    rng = np.random.default_rng(seed)

    spec = mujoco.MjSpec.from_file(str(scene_path))
    base_model = spec.compile()

    r3 = an.radius(tids.I_RADIUS_GST_3)
    r4 = an.radius(tids.I_RADIUS_GST_4)
    r4p = an.radius(tids.I_RADIUS_GST_4prime)
    r5 = an.radius(tids.I_RADIUS_GST_5)
    r6 = an.radius(tids.I_RADIUS_GST_6)
    r8 = an.radius(tids.I_RADIUS_KFT_8)
    for idx in (tids.I_RADIUS_DFT_5, tids.I_RADIUS_EDT1_5, tids.I_RADIUS_EDT2_5):
        assert abs(an.radius(idx) - r5) < 1e-9, "J5 pulley radii differ per tendon; one cylinder per radius needed"
    for idx in (tids.I_RADIUS_DFT_6, tids.I_RADIUS_EDT2_6):
        assert abs(an.radius(idx) - r6) < 1e-9, "J6 pulley radii differ per tendon"

    cyl_quat = [np.cos(-np.pi / 4), np.sin(-np.pi / 4), 0.0, 0.0]  # cylinder z-axis -> world y (joint axes)
    eps = 1e-4
    arc_report = {}

    for leg in LEGS:
        P = Poser(base_model, leg)
        ranges = np.array([base_model.jnt_range[base_model.joint(leg.joints[k]).id] for k in CHAIN])
        s = leg.side
        bodies = {n: spec.body(n) for n in (leg.thigh, leg.shin, leg.tarsus, leg.foot, leg.digit)}

        def site(body, name, pw, size=0.004, rgba=(1, 1, 1, 0.6)):
            bodies[body].add_site(name=name, pos=P.local(body, pw), size=[size, 0, 0], rgba=list(rgba), group=3)
            return name

        def cyl(body, name, center_w, radius):
            bodies[body].add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[radius, 0.012, 0],
                pos=P.local(body, center_w),
                quat=cyl_quat,
                contype=0,
                conaffinity=0,
                density=0,
                group=3,
                rgba=[0.8, 0.8, 0.8, 0.25],
            )
            return name

        wrapped_cache = {}

        def wrapped_samples(tendon, n=400):
            """Analytic paths at random poses (full joint ranges) where the tendon wraps all its pulleys."""
            if tendon not in wrapped_cache:
                qs = [q for q in rng.uniform(ranges[:, 0], ranges[:, 1], size=(n, 5)) if an.state_ok(q, tendon)]
                wrapped_cache[tendon] = [(q, an.paths(q)) for q in qs]
            return wrapped_cache[tendon]

        def side_site(body, name, tendon, path_key, tangent_ids, joint_id, radius, k=1.6):
            """Side site at the centre of the arc the tendon uses on this pulley over the whole joint range.

            The tangent points of every wrapped sample are expressed in the side-site body frame; the
            site goes on the bisector of the smallest arc containing all of them.
            """
            angles, center, saved_q = [], None, P.q.copy()
            for q, pw in wrapped_samples(tendon):
                P.set(q)
                c = P.local(body, P.world(pw["joints"][joint_id]))
                center = c if center is None else center
                for i in tangent_ids:
                    v = P.local(body, P.world(pw[path_key][i])) - c
                    angles.append(np.arctan2(v[2], v[0]))
            a = np.sort(np.mod(angles, 2 * np.pi))
            gaps = np.diff(np.concatenate([a, [a[0] + 2 * np.pi]]))
            g = int(np.argmax(gaps))
            start = a[(g + 1) % len(a)]
            cover = 2 * np.pi - gaps[g]
            mid = start + cover / 2
            assert cover < np.pi + 0.35, f"{name}: tendon uses {np.degrees(cover):.0f} deg of the pulley"
            pos = center + k * radius * np.array([np.cos(mid), 0.0, np.sin(mid)])
            bodies[body].add_site(name=name, pos=pos, size=[0.002, 0, 0], rgba=[1, 1, 1, 0.3], group=3)
            arc_report[name] = np.degrees(cover)
            P.set(saved_q)
            return name

        def via(body, name, a_w, b_w, lam=0.5):
            """Via site on the straight segment a->b between two pulleys (lam=0: at a, lam=1: at b).

            Putting it right next to a tangent point keeps the path exact while the cable is wrapped and
            lets MuJoCo lift the cable off the *other* pulley naturally (error bounded by that pulley's radius).
            """
            return site(body, name, a_w + lam * (b_w - a_w), size=0.0025)

        # ---- reference configuration q=0: joints and fixed attachment points ----
        P.set(np.zeros(5))
        ref = an.paths(np.zeros(5))
        J = [P.world(j) for j in ref["joints"]]  # j2, j3, j4, j5, j6, p7(toe tip)
        j2, j3, j4, j5, j6, toe = J

        # Pulley cylinders (coaxial with the joints; the body they sit on does not change lengths).
        c3 = cyl(leg.thigh, f"{s}_pulley_j3_gst", j3, r3)
        c4 = cyl(leg.shin, f"{s}_pulley_j4_gst_big", j4, r4)
        c4p = cyl(leg.tarsus, f"{s}_pulley_j4_gst_small", j4, r4p)
        c5 = cyl(leg.tarsus, f"{s}_pulley_j5", j5, r5)
        c6 = cyl(leg.foot, f"{s}_pulley_j6", j6, r6)
        c8 = cyl(leg.thigh, f"{s}_pulley_j8_kft", j2, r8)

        toe_site = site(leg.digit, f"{s}_toe_tip", toe)

        # ---------------- GST ----------------
        q_w = find_wrapped_config(an, "gst", rng, ranges)
        P.set(q_w)
        pw = an.paths(q_w)
        up = [P.world(p) for p in pw["gst_upper"]]  # start, p3_i, p3_o, p4_i, (p4_o drawing only)
        lo = [P.world(p) for p in pw["gst_lower"]]  # p4'_i, p4'_o, p5_i, p5_o, p6_i, p6_o, p7
        Jw = [P.world(j) for j in pw["joints"]]
        gst_start = site(leg.thigh, f"{s}_gst_start", up[0])
        ss3 = side_site(leg.thigh, f"{s}_gst_side_j3", "gst", "gst_upper", (1, 2), 1, r3)
        # Upper cable on the big pulley: tangent point T is fixed in the shin; the end anchor A
        # is fixed in the tarsus so that the arc T->A grows with q4 (r4 * theta4 term).
        t_ang = np.arctan2(*(up[3] - Jw[2])[[2, 0]])
        q4_lo, q4_hi = ranges[1]
        arc_at_qw = 0.35 + (q_w[1] - q4_lo)  # 20 deg wrap at the lower q4 limit
        assert arc_at_qw - q_w[1] + q4_hi < np.pi - 0.15, "big-pulley wrap would exceed 180 deg"
        a_dir = np.array([np.cos(t_ang + arc_at_qw), 0.0, np.sin(t_ang + arc_at_qw)])
        gst_anchor_big = site(leg.tarsus, f"{s}_gst_anchor_big", Jw[2] + (r4 + eps) * a_dir, size=0.003)
        mid = t_ang + 0.5 * (0.35 + (q4_hi - q4_lo) / 2)
        ss4 = site(
            leg.shin, f"{s}_gst_side_j4", Jw[2] + 1.3 * r4 * np.array([np.cos(mid), 0, np.sin(mid)]), 0.002, (1, 1, 1, 0.3)
        )
        # Lower cable starts on the small pulley (fixed arc in the tarsus frame) and runs to the toe tip.
        out_ang = np.arctan2(*(lo[1] - Jw[2])[[2, 0]])
        b_dir = np.array([np.cos(out_ang - 1.0), 0.0, np.sin(out_ang - 1.0)])
        gst_anchor_small = site(leg.tarsus, f"{s}_gst_anchor_small", Jw[2] + (r4p + eps) * b_dir, size=0.003)
        ss4p = side_site(leg.tarsus, f"{s}_gst_side_j4p", "gst", "gst_lower", (1,), 2, r4p)
        ss5g = side_site(leg.tarsus, f"{s}_gst_side_j5", "gst", "gst_lower", (2, 3), 3, r5)
        ss6g = side_site(leg.foot, f"{s}_gst_side_j6", "gst", "gst_lower", (4, 5), 4, r6)
        # Via sites on the straight segments between consecutive pulleys (MuJoCo needs a site between
        # two wrap geoms). Each segment is fixed in the frame of the link carrying both pulley axes.
        via34 = via(leg.shin, f"{s}_gst_via_34", up[2], up[3])
        via45 = via(leg.tarsus, f"{s}_gst_via_4p5", lo[1], lo[2], lam=0.02)  # at the J4' exit
        via56g = via(leg.foot, f"{s}_gst_via_56", lo[3], lo[4], lam=via56)

        t = spec.add_tendon(name=f"{s}_gst")
        t.wrap_site(gst_start)
        t.wrap_geom(c3, ss3)
        t.wrap_site(via34)
        t.wrap_geom(c4, ss4)
        t.wrap_site(gst_anchor_big)
        t.wrap_pulley(0.5)  # lower branch length counts twice (r4 / r4' = 2)
        t.wrap_site(gst_anchor_small)
        t.wrap_geom(c4p, ss4p)
        t.wrap_site(via45)
        t.wrap_geom(c5, ss5g)
        t.wrap_site(via56g)
        t.wrap_geom(c6, ss6g)
        t.wrap_site(toe_site)

        # Straight-line versions for lift-off states (see scripts/native_tendons.py):
        # j5-only (states D, C) and j6-only (states B, C). Same upper branch and 2:1 pulley.
        for suffix, (cg, sg) in (("_j5", (c5, ss5g)), ("_j6", (c6, ss6g))):
            t = spec.add_tendon(name=f"{s}_gst{suffix}")
            t.wrap_site(gst_start)
            t.wrap_geom(c3, ss3)
            t.wrap_site(via34)
            t.wrap_geom(c4, ss4)
            t.wrap_site(gst_anchor_big)
            t.wrap_pulley(0.5)
            t.wrap_site(gst_anchor_small)
            t.wrap_geom(c4p, ss4p)
            t.wrap_site(via45)
            t.wrap_geom(cg, sg)
            t.wrap_site(toe_site)

        # ---------------- DFT ----------------
        q_w = find_wrapped_config(an, "dft", rng, ranges)
        P.set(q_w)
        pw = an.paths(q_w)
        pts = [P.world(p) for p in pw["dft"]]  # pc5, p5_i, p5_o, p6_i, p6_o, p7
        Jw = [P.world(j) for j in pw["joints"]]
        dft_start = site(leg.tarsus, f"{s}_dft_start", pts[0])
        ss5d = side_site(leg.tarsus, f"{s}_dft_side_j5", "dft", "dft", (1, 2), 3, r5)
        ss6d = side_site(leg.foot, f"{s}_dft_side_j6", "dft", "dft", (3, 4), 4, r6)
        via56d = via(leg.foot, f"{s}_dft_via_56", pts[2], pts[3], lam=via56)
        t = spec.add_tendon(name=f"{s}_dft")
        t.wrap_site(dft_start)
        t.wrap_geom(c5, ss5d)
        t.wrap_site(via56d)
        t.wrap_geom(c6, ss6d)
        t.wrap_site(toe_site)

        # ---------------- EDT1 ----------------
        q_w = find_wrapped_config(an, "edt1", rng, ranges)
        P.set(q_w)
        pw = an.paths(q_w)
        pts = [P.world(p) for p in pw["edt1"]]  # pc4, p5_i, p5_o, p_end(link 56)
        Jw = [P.world(j) for j in pw["joints"]]
        e1_start = site(leg.shin, f"{s}_edt1_start", pts[0])
        ss5e1 = side_site(leg.tarsus, f"{s}_edt1_side_j5", "edt1", "edt1", (1, 2), 3, r5)
        e1_end = site(leg.foot, f"{s}_edt1_end", pts[3])
        t = spec.add_tendon(name=f"{s}_edt1")
        t.wrap_site(e1_start)
        t.wrap_geom(c5, ss5e1)
        t.wrap_site(e1_end)

        # ---------------- EDT2 ----------------
        q_w = find_wrapped_config(an, "edt2", rng, ranges)
        P.set(q_w)
        pw = an.paths(q_w)
        pts = [P.world(p) for p in pw["edt2"]]  # pc4, p5_i, p5_o, p6_i, p6_o, p7
        Jw = [P.world(j) for j in pw["joints"]]
        e2_start = site(leg.shin, f"{s}_edt2_start", pts[0])
        ss5e2 = side_site(leg.tarsus, f"{s}_edt2_side_j5", "edt2", "edt2", (1, 2), 3, r5)
        ss6e2 = side_site(leg.foot, f"{s}_edt2_side_j6", "edt2", "edt2", (3, 4), 4, r6)
        via56e = via(leg.foot, f"{s}_edt2_via_56", pts[2], pts[3], lam=via56)
        t = spec.add_tendon(name=f"{s}_edt2")
        t.wrap_site(e2_start)
        t.wrap_geom(c5, ss5e2)
        t.wrap_site(via56e)
        t.wrap_geom(c6, ss6e2)
        t.wrap_site(toe_site)
        for suffix, (cg, sg) in (("_j5", (c5, ss5e2)), ("_j6", (c6, ss6e2))):
            t = spec.add_tendon(name=f"{s}_edt2{suffix}")
            t.wrap_site(e2_start)
            t.wrap_geom(cg, sg)
            t.wrap_site(toe_site)

        # ---------------- KFT (spool slider + thigh-fixed wrap) ----------------
        P.set(np.zeros(5))
        kp = [P.world(p) for p in ref["kft"]]  # p8_i (winch anchor), p8_o (tangent), connector on shin
        kft_end = site(leg.shin, f"{s}_kft_end", kp[2])
        # Tangent angle of the cable leaving the winch over the knee range (depends on q3 only).
        tangents = []
        for q3 in np.linspace(*ranges[0], 25):
            pk = an.paths(np.array([q3, 0, 0, 0, 0]))["kft"]
            tangents.append(np.arctan2(pk[1][1], pk[1][0]))
        t0 = max(tangents) + np.deg2rad(40.0)  # thigh-fixed entry point, 40 deg before the latest tangent
        assert t0 - min(tangents) < np.pi - 0.2, "KFT thigh-fixed wrap would exceed 180 deg"
        T0 = j2 + r8 * np.array([np.cos(t0), 0.0, np.sin(t0)])
        upstream = np.array([-np.sin(t0), 0.0, np.cos(t0)])  # opposite of clockwise travel at T0
        spool_offset = 0.15  # > r8 * pi so the spool site never crosses the tangent point
        spool_pos_w = T0 + spool_offset * upstream
        spool = bodies[leg.thigh].add_body(name=f"{s}_kft_spool", pos=P.local(leg.thigh, spool_pos_w))
        # Tiny massive, non-colliding geom (explicit body inertials are not serialized by to_xml).
        spool.add_geom(
            name=f"{s}_kft_spool_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.004, 0, 0],
            mass=1e-3,
            contype=0,
            conaffinity=0,
            group=3,
            rgba=[1, 0.8, 0.1, 0.5],
        )
        spool.add_joint(
            name=f"{s}_kft_spool_slide",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            limited=mujoco.mjtLimited.mjLIMITED_FALSE,
            axis=P.d.xmat[base_model.body(leg.thigh).id].reshape(3, 3).T @ upstream,
            damping=0.0,
            armature=1e-3,
        )
        spool.add_site(name=f"{s}_kft_start", pos=[0, 0, 0], size=[0.004, 0, 0], rgba=[1, 1, 1, 0.6], group=3)
        mid8 = 0.5 * (t0 + np.mean(tangents))
        ss8 = site(leg.thigh, f"{s}_kft_side_j8", j2 + 1.6 * r8 * np.array([np.cos(mid8), 0, np.sin(mid8)]), 0.002)
        t = spec.add_tendon(name=f"{s}_kft")
        t.wrap_site(f"{s}_kft_start")
        t.wrap_geom(c8, ss8)
        t.wrap_site(kft_end)
        eq = spec.add_equality(
            name=f"{s}_kft_spool_winch",
            type=mujoco.mjtEq.mjEQ_JOINT,
            name1=f"{s}_kft_spool_slide",
            name2=leg.joints["j8"],
        )
        eq.data[0:5] = [0.0, -r8, 0.0, 0.0, 0.0]  # slide = -r8 * q8
        eq.solref = [0.004, 1.0]

    # ---------------- spring / damping parameters (first pass: no springs, fit L0) ----------------
    for lg in LEGS:
        for k in TENDONS:
            for suffix in ("",) + (VARIANT_SUFFIXES if k in SWITCHED else ()):
                tnd = spec.tendon(f"{lg.side}_{k}{suffix}")
                tnd.width = 0.0025
                tnd.rgba = COLORS[k][:3] + [1.0 if suffix == "" else 0.0]  # the switcher shows the active one
                tnd.group = 0

    model = spec.compile()
    fit = fit_rest_lengths(model, an, rng)
    for (side, k), (L0, _) in fit.items():
        tnd = spec.tendon(f"{side}_{k}")
        tnd.stiffness = [an.stiffness(k), 0.0, 0.0]  # linear spring (MuJoCo 4 takes polynomial coefficients)
        tnd.damping = [float(an.damping.get(k, 0.0)), 0.0, 0.0]
        tnd.springlength = [0.0, L0]  # dead band [0, L0]: force only when stretched beyond L0
        if k in SWITCHED:
            # Same cable, same rest length. Stiffness stays zero in the file so that a model used
            # WITHOUT the switcher behaves like the plain wrapped model (never triple-counts).
            for suffix in VARIANT_SUFFIXES:
                v = spec.tendon(f"{side}_{k}{suffix}")
                v.springlength = [0.0, L0]
                v.stiffness = [0.0, 0.0, 0.0]
                v.damping = [0.0, 0.0, 0.0]

    spec.modelname = "forrest_native_tendons"
    remap_keyframes(spec, base_model)
    model = spec.compile()  # meshdir still relative to the source scene here

    # Write the scene with meshdir relative to the output location, then reload it from disk.
    mesh_abs = (scene_path.parent / spec.meshdir).resolve() if spec.meshdir else scene_path.parent
    out_path.parent.mkdir(parents=True, exist_ok=True)
    spec.meshdir = str(mesh_abs)
    xml = spec.to_xml()  # to_xml recompiles, so it needs a resolvable meshdir
    rel = os.path.relpath(mesh_abs, out_path.parent.resolve())
    assert xml.count(f'meshdir="{mesh_abs}"') == 1
    out_path.write_text(xml.replace(f'meshdir="{mesh_abs}"', f'meshdir="{rel}"'))
    model = mujoco.MjModel.from_xml_path(str(out_path))
    print("\nPulley arc used by each tendon over the joint ranges (side sites sit at the arc centre):")
    for name, deg in arc_report.items():
        print(f"  {name:22s} {deg:6.1f} deg")
    report = validate(model, an, rng)
    report["states"] = validate_states(model, an, rng)
    return model, fit, report


def remap_keyframes(spec, base_model):
    """Re-express keyframes in the new joint layout.

    The spool slides are inserted inside the leg subtrees, which shifts the qpos/qvel addresses of
    every joint after them. Keyframes are remapped by joint name; each spool is set consistently with
    its winch angle (slide = -r8 * q8) so the equality constraint starts satisfied.
    """
    new_model = spec.compile()
    for key in spec.keys:
        kid = base_model.key(key.name).id
        old_qpos, old_qvel = base_model.key_qpos[kid], base_model.key_qvel[kid]
        qpos, qvel = new_model.qpos0.copy(), np.zeros(new_model.nv)
        for j in range(base_model.njnt):
            name = base_model.joint(j).name
            jt = base_model.jnt_type[j]
            nq = {0: 7, 1: 4}.get(jt, 1)
            nv = {0: 6, 1: 3}.get(jt, 1)
            oa, ov = base_model.jnt_qposadr[j], base_model.jnt_dofadr[j]
            na, nvadr = new_model.joint(name).qposadr[0], new_model.joint(name).dofadr[0]
            qpos[na : na + nq] = old_qpos[oa : oa + nq]
            qvel[nvadr : nvadr + nv] = old_qvel[ov : ov + nv]
        for leg in LEGS:
            eq = new_model.eq(f"{leg.side}_kft_spool_winch")
            q8 = qpos[new_model.joint(leg.joints["j8"]).qposadr[0]]
            qpos[new_model.joint(f"{leg.side}_kft_spool_slide").qposadr[0]] = eq.data[0] + eq.data[1] * q8
        key.qpos = qpos
        key.qvel = qvel


# ----------------------------------------------------------------------------------------------
# Fitting and validation
# ----------------------------------------------------------------------------------------------
def sample_chain(model, leg, rng, n):
    ranges = np.array([model.jnt_range[model.joint(leg.joints[k]).id] for k in CHAIN])
    return rng.uniform(ranges[:, 0], ranges[:, 1], size=(n, 5))


def tendon_jacobian(model, d):
    """Dense (ntendon x nv) tendon Jacobian, for both dense and sparse MuJoCo storage."""
    if d.ten_J.size == model.ntendon * model.nv:
        return np.array(d.ten_J).reshape(model.ntendon, model.nv)
    src = model if hasattr(model, "ten_J_rownnz") else d
    dense = np.zeros((model.ntendon, model.nv))
    mujoco.mju_sparse2dense(dense, d.ten_J, src.ten_J_rownnz, src.ten_J_rowadr, src.ten_J_colind)
    return dense


def mujoco_lengths(model, leg, Q, switching=True, states_out=None):
    """Effective tendon lengths and dL/dq (analytic chain joints, KFT through the spool equality).

    With switching, GST/EDT-2 use the version the runtime switcher would activate. ``states_out``
    (dict) receives the switcher's state letters per switched tendon.
    """
    d = mujoco.MjData(model)
    has_variants = all(f"{leg.side}_{k}_j5" in [model.tendon(i).name for i in range(model.ntendon)] for k in SWITCHED)
    sw = TendonStateSwitcher(model) if (switching and has_variants) else None
    s = leg.side
    qadr = [model.joint(leg.joints[k]).qposadr[0] for k in CHAIN]
    dadr = [model.joint(leg.joints[k]).dofadr[0] for k in CHAIN]
    spool_q = model.joint(f"{s}_kft_spool_slide").qposadr[0]
    spool_v = model.joint(f"{s}_kft_spool_slide").dofadr[0]
    r8 = -model.eq(f"{s}_kft_spool_winch").data[1]
    tid = {k: model.tendon(f"{s}_{k}").id for k in TENDONS}
    L = {k: np.zeros(len(Q)) for k in TENDONS}
    G = {k: np.zeros((len(Q), 5)) for k in TENDONS}
    for i, q in enumerate(Q):
        d.qpos[:] = model.qpos0
        d.qpos[qadr] = q
        d.qpos[spool_q] = -r8 * q[4]
        mujoco.mj_fwdPosition(model, d)
        moment = tendon_jacobian(model, d)
        if sw is not None:
            sw.select(model, d)
        for k in TENDONS:
            t = tid[k]
            if sw is not None and k in SWITCHED:
                t, st = sw.effective(f"{s}_{k}")
                if states_out is not None:
                    states_out.setdefault(k, []).append(st)
            L[k][i] = d.ten_length[t]
            G[k][i] = moment[t, dadr]
            G[k][i, 4] += moment[t, spool_v] * (-r8)
    return L, G


def fit_rest_lengths(model, an, rng, n=1500):
    """L0 such that L_mujoco - L0 matches the analytic stretch (-delta) where the analytic tendon is taut."""
    fit = {}
    for leg in LEGS:
        Q = sample_chain(model, leg, rng, n)
        L, _ = mujoco_lengths(model, leg, Q)
        dl, _ = an.deltas_and_grads(Q)
        for k in TENDONS:
            off = L[k] + dl[k]  # = L0 if the geometry matches
            # Fit where it matters and where the geometry is exact: taut and on all pulleys.
            sel = dl[k] <= 0.0
            if k != "kft":
                wrapped = np.array([an.state_ok(q, k) for q in Q])
                sel = sel & wrapped if (sel & wrapped).sum() > 20 else wrapped
            if sel.sum() < 20:
                sel = np.ones(len(Q), bool)
            fit[(leg.side, k)] = (float(np.median(off[sel])), float(np.std(off[sel])))
    return fit


def validate(model, an, rng, n=3000):
    print("\n=== Native vs analytic tendon geometry (uniform samples over MJCF joint ranges) ===")
    print("stretch error = (L - L0) - (-delta);  moment arm error = dL/dq - (-d delta/dq)")
    report = {}
    for leg in LEGS:
        Q = sample_chain(model, leg, rng, n)
        L, G = mujoco_lengths(model, leg, Q)
        dl, dg = an.deltas_and_grads(Q)
        for k in TENDONS:
            tnd = model.tendon(f"{leg.side}_{k}")
            L0 = model.tendon_lengthspring[tnd.id, 1]
            err = (L[k] - L0) + dl[k]
            arm_err = G[k] + dg[k]
            taut = dl[k] <= 0.0
            r = {
                "taut_frac": float(taut.mean()),
                "stretch_rms_mm": float(np.sqrt(np.mean(err**2)) * 1e3),
                "stretch_rms_taut_mm": float(np.sqrt(np.mean(err[taut] ** 2)) * 1e3) if taut.any() else float("nan"),
                "stretch_p99_mm": float(np.percentile(np.abs(err), 99) * 1e3),
                "arm_rms_mm": [float(x) for x in np.sqrt(np.mean(arm_err**2, axis=0)) * 1e3],
                "arm_ref_rms_mm": [float(x) for x in np.sqrt(np.mean(dg[k] ** 2, axis=0)) * 1e3],
                "force_rel_err": float(
                    np.sqrt(np.mean((np.maximum(0, L[k] - L0) - np.maximum(0, -dl[k])) ** 2))
                    / max(1e-9, np.sqrt(np.mean(np.maximum(0, -dl[k]) ** 2)))
                ),
            }
            report[(leg.side, k)] = r
            arms = " ".join(f"{a:5.1f}/{b:5.1f}" for a, b in zip(r["arm_rms_mm"], r["arm_ref_rms_mm"]))
            print(
                f"{leg.side}_{k:4s} L0={L0:.4f} taut={r['taut_frac']*100:5.1f}%  stretch rms {r['stretch_rms_mm']:6.2f} mm"
                f" (taut {r['stretch_rms_taut_mm']:6.2f}, p99 {r['stretch_p99_mm']:6.2f})  stretch-force rel.err {r['force_rel_err']:.3f}"
                f"\n         moment-arm rms err / ref [mm] j3 j4 j5 j6 j8: {arms}"
            )
    return report


ANALYTIC_STATE_PREFIX = {"gst": "GST_STATE_", "dft": "DFT_STATE_", "edt1": "EDT1_STATE_", "edt2": "EDT2_STATE_"}


def analytic_state(an, q, tendon):
    """Engagement state letter of the analytic model (the paper's Algorithms 1 and 3)."""
    f = an.debug_frame(q)
    for key, val in f.items():
        if key.upper().startswith(ANALYTIC_STATE_PREFIX[tendon]) and bool(val):
            return key[-1].upper()
    return "?"


def validate_states(model, an, rng, n=1200):
    """Per-state errors and agreement of the switcher's state with the analytic state."""
    print("\n=== Per engagement state (right leg): analytic state vs native, errors where taut ===")
    leg = LEGS[0]
    Q = sample_chain(model, leg, rng, n)
    sw_states = {}
    L, G = mujoco_lengths(model, leg, Q, states_out=sw_states)
    dl, dg = an.deltas_and_grads(Q)
    out = {}
    for k in ("gst", "edt2", "dft", "edt1"):
        L0 = model.tendon_lengthspring[model.tendon(f"{leg.side}_{k}").id, 1]
        err = (L[k] - L0) + dl[k]
        arm = G[k] + dg[k]
        a_st = np.array([analytic_state(an, q, k) for q in Q])
        n_st = np.array(sw_states.get(k, ["-"] * n))
        print(f"{k.upper()}:")
        for st in sorted(set(a_st)):
            sel = a_st == st
            taut = sel & (dl[k] <= 0)
            agree = np.mean(n_st[sel] == st) * 100 if k in sw_states else float("nan")
            e = np.sqrt(np.mean(err[taut] ** 2)) * 1e3 if taut.any() else float("nan")
            e_all = np.sqrt(np.mean(err[sel] ** 2)) * 1e3
            arms = np.sqrt(np.mean(arm[sel] ** 2, axis=0)) * 1e3
            print(
                f"  state {st}: n={sel.sum():4d} taut={taut.sum():4d}  stretch err taut {e:6.2f} mm (all {e_all:6.2f})"
                f"  arm err j3..j8 [{' '.join(f'{x:4.1f}' for x in arms)}] mm"
                + (f"  switcher agrees {agree:5.1f}%" if k in sw_states else "")
            )
            out[(k, st)] = {"taut_err_mm": e, "all_err_mm": e_all, "agree": agree}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--scene",
        type=Path,
        default=Path("~/Documents/RoboTUM/humanoid_robot_models/forrest_urdf/urdf/scene_forrest_isaac.xml").expanduser(),
    )
    ap.add_argument("--out", type=Path, default=REPO / "models" / "scene_forrest_native_tendons.xml")
    ap.add_argument("--parameters-file", default=None, help="Forrest parameter YAML file or directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--via56",
        type=float,
        default=0.35,  # best compromise found by sweeping 0.02..0.98 against the analytic model
        help="Position of the J5->J6 via site along the tangent segment (0: J5 exit, 1: J6 entry)",
    )
    args = ap.parse_args()
    model, fit, _ = build(args.scene.expanduser(), args.out, args.parameters_file, args.seed, args.via56)
    print(f"\nWrote {args.out}  (nq={model.nq}, nv={model.nv}, ntendon={model.ntendon}, neq={model.neq})")


if __name__ == "__main__":
    main()
