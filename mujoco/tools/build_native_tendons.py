#!/usr/bin/env python3
"""Build a Forrest MJCF with *native* MuJoCo spatial tendons.

Input:  the robot scene MJCF (humanoid_robot_models) + the analytic tendon model and a Forrest
        parameter profile (src/configs/forrest/<profile>).
Output: models/scene_forrest_native_tendons_<profile>.xml, a self-contained scene in which MuJoCo
        computes all tendon physics, plus a validation report against the analytic model.

The analytic tendon model (src/isaaclab/tendons/models/analytic) describes five tendons per leg in the
sagittal plane: GST, DFT, KFT, EDT-1, EDT-2. This script turns that description into MuJoCo elements:

  attachment points -> <site> on the body the tendon is fixed to
  pulleys           -> wrap-only <geom type="cylinder"> on the joint axes (no contact, no mass)
  wrap side         -> <site> used as ``sidesite``, at the centre of the arc the tendon uses
  spring            -> tendon ``stiffness`` with dead band ``springlength="0 L0"`` (pulls only when L > L0)
  damping           -> tendon ``damping``

Special constructions:

GST (compound pulley at j4)
    The upper cable (with the spring) winds on the big pulley (r = 0.10), the inextensible lower cable on
    the small pulley (r = 0.05) of the same free pulley body. Eliminating the pulley angle gives
    spring stretch = upper path + 2 * lower path + const -> two branches joined by <pulley divisor="0.5"/>.

KFT (knee-flexor winch)
    The winch can wind > 180 deg of cable, beyond MuJoCo's cylinder wrapping. Its length splits into
    -r8 * q8 (carried by a virtual spool slider tied to the winch by a joint equality) plus a part that
    depends only on the knee angle (bounded wrap around a thigh-fixed cylinder).

GST, EDT-2 and DFT (engagement states A-D)
    MuJoCo needs a via site between the consecutive j5 and j6 pulleys, which is exact only while the cable
    is on both (state A). Each of these tendons is therefore built in three versions -- wrapped, j5-only,
    j6-only -- and scripts/native_tendons.py activates the right one at runtime. The DFT is only ever taut
    in state A, but with a single version its via-site detour made it taut after lift-off. EDT-1 has a
    single pulley and needs one version.

Rest lengths L0 are fitted so that L_mujoco(q) - L0 == -delta_analytic(q) on taut, fully wrapped poses.
Keyframes: the original 'stance' (remapped, the spool slides shift joint addresses) and 'isaac_init'
(Isaac Lab's start pose, scripts/start_pose.py).

Usage:
    python tools/build_native_tendons.py                                   # figure1 profile (default)
    python tools/build_native_tendons.py --parameters-file src/configs/forrest/default \
        --out models/scene_forrest_native_tendons.xml                      # team's default profile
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
from native_tendons import PULLEY_LOCK, SWITCHED, TendonStateSwitcher, apply_pulley_lock  # noqa: E402
from start_pose import ISAAC_CHAIN_POSE, isaac_init_ctrl, isaac_init_qpos  # noqa: E402

VARIANT_SUFFIXES = ("_j5", "_j6")  # straight-line versions of the switched tendons

# Recommended parameter profile and the native model built from it (used as defaults by all tools).
# "figure1" = team defaults + tendon attachments measured from Figure 1 of the tendon notes + re-derived
# rest lengths. The team's unmodified "default" profile is still available via --parameters-file.
DEFAULT_PROFILE = REPO / "src" / "configs" / "forrest" / "figure1"
DEFAULT_MODEL = REPO / "models" / "scene_forrest_native_tendons_figure1.xml"
# robot description: the humanoid_robot_models checkout next to this repo (override: FORREST_ROBOT_MODELS)
ROBOT_MODELS = Path(os.environ.get("FORREST_ROBOT_MODELS", REPO.parent / "humanoid_robot_models"))
DEFAULT_SCENE = ROBOT_MODELS / "forrest_urdf" / "urdf" / "scene_forrest_isaac.xml"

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
    pulley: str = ""  # j4 compound GST pulley body (outer + inner ring), turns freely on pulley_joint
    pulley_joint: str = ""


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
        pulley="main_gst_pully_assy_1",
        pulley_joint="r4p_intertarsal_pulley",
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
        pulley="main_gst_pully_assy_2",
        pulley_joint="l4p_intertarsal_pulley",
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
class Poser:
    """MJCF body poses of one leg for given analytic chain angles (j3, j4, j5, j6, j8).

    The analytic model is planar: its 2-D frame has J2 (hip flexion / knee-flexor axis) at the origin
    and coincides with the leg's x-z plane in the MJCF (thigh at -80 deg, identical link lengths), so
    a 2-D point maps to world as (x, plane_y, z) relative to J2.
    """

    def __init__(self, model, leg: Leg):
        self.m, self.leg = model, leg
        self.d = mujoco.MjData(model)
        self.qadr = {k: model.joint(n).qposadr[0] for k, n in leg.joints.items()}
        self.j2_xz = None
        self.plane_y = None
        self.q = np.zeros(5)

    def set(self, q):
        """Pose the leg (all other joints at qpos0) and run forward kinematics."""
        self.q = np.asarray(q, dtype=float).copy()
        self.d.qpos[:] = self.m.qpos0
        for k, v in zip(CHAIN, q, strict=True):
            self.d.qpos[self.qadr[k]] = v
        mujoco.mj_kinematics(self.m, self.d)
        if self.j2_xz is None:
            self.j2_xz = self.d.xpos[self.m.body(self.leg.thigh).id][[0, 2]].copy()
            self.plane_y = float(self.d.xanchor[self.m.joint(self.leg.joints["j3"]).id][1])

    def world(self, p2):
        """Analytic 2-D point (J2 at origin, x-z plane) -> world point on this leg's plane."""
        return np.array([self.j2_xz[0] + p2[0], self.plane_y, self.j2_xz[1] + p2[1]])

    def local(self, body, pw):
        """World point -> position in the frame of ``body`` at the current pose."""
        b = self.m.body(body).id
        return self.d.xmat[b].reshape(3, 3).T @ (pw - self.d.xpos[b])


def find_wrapped_config(an: Analytic, tendon, rng, ranges, tries=4000):
    """A chain configuration where the tendon wraps all its pulleys (state A), preferring q = 0."""
    preferred = np.zeros(5)
    if an.state_ok(preferred, tendon):
        return preferred
    for _ in range(tries):
        q = rng.uniform(ranges[:, 0], ranges[:, 1]) * 0.6
        if an.state_ok(q, tendon):
            return q
    raise RuntimeError(f"no fully wrapped configuration found for {tendon}")


def _angular_clusters(ang_deg, merge_gap=6.0):
    """Centres of the angular intervals covered by ``ang_deg`` (gaps < merge_gap deg are bridged)."""
    occ = np.zeros(720, bool)
    occ[((np.asarray(ang_deg) + 180.0) * 2).astype(int) % 720] = True
    idx = np.flatnonzero(occ)
    if idx.size == 0:
        return []
    groups, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > merge_gap * 2:
            groups.append((start, prev))
            start = i
        prev = i
    groups.append((start, prev))
    if len(groups) > 1 and groups[0][0] == 0 and groups[-1][1] == 719:  # wraps around +-180
        groups[0] = (groups[-1][0] - 720, groups[0][1])
        groups.pop()
    return [((a + b) / 2) / 2 - 180.0 for a, b in groups]


def pulley_anchors(base_model, leg: Leg, r_outer: float, r_inner: float):
    """GST anchor points on the j4 compound pulley, in the pulley body frame.

    Hardware (Figure 1 of the tendon notes + the CAD mesh): the pulley is a spoked sector with an outer ring
    (r4, incoming GST from the hip) and an inner ring (r4', outgoing GST to the foot). Each cable is anchored at
    the 2nd-to-last bar of its ring: the outer cable on the middle of the three outer-ring bars, the inner
    cable on the 2nd bar counted from the inner ring's free end (the end not shared with the outer ring).
    Bars are found as angular clusters of mesh material between the rings (outer) and between hub and inner
    ring (inner). Returns (outer_anchor_local, inner_anchor_local, info).
    """
    m = base_model
    b = m.body(leg.pulley).id
    jnt = m.joint(leg.pulley_joint).id
    c, ax = m.jnt_pos[jnt].copy(), m.jnt_axis[jnt] / np.linalg.norm(m.jnt_axis[jnt])
    e1 = np.cross(ax, [1.0, 0.0, 0.0] if abs(ax[0]) < 0.9 else [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    pts = []
    rng = np.random.default_rng(0)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        F = m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        Vb = V @ R.reshape(3, 3).T + m.geom_pos[g]
        T = Vb[F]
        u = rng.random((len(T), 40, 2))
        u = np.where(u.sum(-1, keepdims=True) > 1, 1 - u, u)
        pts.append((T[:, None, 0] + u[..., :1] * (T[:, None, 1] - T[:, None, 0]) + u[..., 1:] * (T[:, None, 2] - T[:, None, 0])).reshape(-1, 3))
        break  # the visual mesh is enough
    P = np.concatenate(pts) - c
    x, y = P @ e1, P @ e2
    r = np.hypot(x, y)
    ang = np.degrees(np.arctan2(y, x))

    def extent(rr):
        """Angular sector [lo, hi] (deg, lo in [0, 360), hi may exceed 360) covered by the ring at radius rr."""
        s = np.sort(np.mod(ang[np.abs(r - rr) < 0.0015], 360.0))
        gaps = np.diff(np.concatenate([s, [s[0] + 360.0]]))
        k = int(np.argmax(gaps))
        lo = s[(k + 1) % len(s)]
        return lo, lo + (360.0 - gaps[k])

    o_lo, o_hi = extent(r_outer)
    i_lo, i_hi = extent(r_inner)
    unwrap = lambda a, lo: lo + np.mod(a - lo, 360.0)  # noqa: E731
    bars_o = sorted(unwrap(a, o_lo - 10) for a in _angular_clusters(ang[np.abs(r - 0.5 * (r_outer + r_inner) * 1.0) < 0.003]))
    bars_i = sorted(unwrap(a, i_lo - 10) for a in _angular_clusters(ang[np.abs(r - 0.7 * r_inner) < 0.003]))
    bars_o = [a for a in bars_o if o_lo - 8 <= a <= o_hi + 8]
    bars_i = [a for a in bars_i if unwrap(a, i_lo - 10) <= i_hi + 8]
    assert len(bars_o) == 3, f"{leg.pulley}: expected 3 outer-ring bars, found {np.round(bars_o, 1)}"
    a_out = bars_o[1]
    # inner ring free end = the end of the inner sector farther from the outer sector's centre
    o_mid = unwrap(0.5 * (o_lo + o_hi), i_lo - 10)
    free_hi = abs(unwrap(i_hi, i_lo - 10) - o_mid) > abs(i_lo - o_mid)
    order = sorted(bars_i, reverse=free_hi)  # from the free end inward: [last, 2nd to last, ...]
    assert len(order) >= 3, f"{leg.pulley}: too few inner-ring bars {np.round(bars_i, 1)}"
    a_in = order[1]
    pt = lambda a, rad: c + rad * (np.cos(np.radians(a)) * e1 + np.sin(np.radians(a)) * e2)  # noqa: E731
    info = {
        "outer_sector": (o_lo, o_hi), "inner_sector": (i_lo, i_hi),
        "outer_bars": bars_o, "inner_bars": bars_i, "outer_anchor_deg": a_out, "inner_anchor_deg": a_in,
    }
    return pt(a_out, r_outer + ANCHOR_EPS), pt(a_in, r_inner + ANCHOR_EPS), info


def pulley_radii(an: Analytic) -> dict:
    """Pulley radii from the analytic model. All tendons share one cylinder per joint, so radii must agree."""
    r = {
        "j3": an.radius(tids.I_RADIUS_GST_3),
        "j4": an.radius(tids.I_RADIUS_GST_4),
        "j4p": an.radius(tids.I_RADIUS_GST_4prime),
        "j5": an.radius(tids.I_RADIUS_GST_5),
        "j6": an.radius(tids.I_RADIUS_GST_6),
        "j8": an.radius(tids.I_RADIUS_KFT_8),
    }
    for idx in (tids.I_RADIUS_DFT_5, tids.I_RADIUS_EDT1_5, tids.I_RADIUS_EDT2_5):
        assert abs(an.radius(idx) - r["j5"]) < 1e-9, "J5 pulley radii differ per tendon; one cylinder per radius needed"
    for idx in (tids.I_RADIUS_DFT_6, tids.I_RADIUS_EDT2_6):
        assert abs(an.radius(idx) - r["j6"]) < 1e-9, "J6 pulley radii differ per tendon"
    return r


# ----------------------------------------------------------------------------------------------
# Model construction
# ----------------------------------------------------------------------------------------------
CYLINDER_QUAT = [np.cos(-np.pi / 4), np.sin(-np.pi / 4), 0.0, 0.0]  # cylinder z-axis -> world y (joint axes)
ANCHOR_EPS = 1e-4  # sites that sit on a pulley rim are placed this far outside it (MuJoCo needs them outside)


class LegBuilder:
    """Adds the pulleys, sites and tendons of one leg to the MjSpec.

    Geometry is taken from the analytic model's tendon paths (visualization/paths.py): attachment points
    at a pose where the tendon is fully wrapped, wrap sides over the whole joint range. Every point is
    stored in the frame of the body it belongs to, so it moves with that link.
    """

    def __init__(self, spec, base_model, an: Analytic, leg: Leg, rng, radii: dict, via56: float, arc_report: dict):
        self.spec, self.an, self.leg, self.rng, self.r, self.via56 = spec, an, leg, rng, radii, via56
        self.base_model = base_model
        self.arc_report = arc_report
        self.s = leg.side
        self.P = Poser(base_model, leg)
        self.ranges = np.array([base_model.jnt_range[base_model.joint(leg.joints[k]).id] for k in CHAIN])
        self.bodies = {n: spec.body(n) for n in (leg.thigh, leg.shin, leg.tarsus, leg.foot, leg.digit, leg.pulley)}
        self.wrapped_cache = {}

    # ---- primitives ------------------------------------------------------------------------
    def site(self, body, name, pw, size=0.004, rgba=(1, 1, 1, 0.6)):
        """Site at world point ``pw`` (current pose), fixed in ``body``."""
        self.bodies[body].add_site(name=name, pos=self.P.local(body, pw), size=[size, 0, 0], rgba=list(rgba), group=3)
        return name

    def cyl(self, body, name, center_w, radius):
        """Wrap-only pulley cylinder (no contact, no mass) on a joint axis."""
        self.bodies[body].add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[radius, 0.012, 0],
            pos=self.P.local(body, center_w),
            quat=CYLINDER_QUAT,
            contype=0,
            conaffinity=0,
            density=0,
            group=3,
            rgba=[0.8, 0.8, 0.8, 0.25],
        )
        return name

    def via(self, body, name, a_w, b_w, lam=0.5):
        """Via site on the straight segment a->b between two pulleys (lam=0: at a, lam=1: at b).

        MuJoCo requires a site between two wrap geoms. A segment between two pulleys is fixed in the
        link that carries both pulley axes, so the via site is exact while the cable wraps both pulleys.
        """
        return self.site(body, name, a_w + lam * (b_w - a_w), size=0.0025)

    def wrapped_samples(self, tendon, n=400):
        """Analytic paths at random poses (full joint ranges) where the tendon wraps all its pulleys."""
        if tendon not in self.wrapped_cache:
            qs = [q for q in self.rng.uniform(self.ranges[:, 0], self.ranges[:, 1], size=(n, 5)) if self.an.state_ok(q, tendon)]
            self.wrapped_cache[tendon] = [(q, self.an.paths(q)) for q in qs]
        return self.wrapped_cache[tendon]

    def side_site(self, body, name, tendon, path_key, tangent_ids, joint_id, radius, k=1.6):
        """Side site at the centre of the arc the tendon uses on this pulley over the whole joint range.

        MuJoCo wraps on the side of the cylinder closest to the side site. The tangent points of every
        wrapped sample are expressed in the side-site body frame; the site goes on the bisector of the
        smallest arc that contains all of them, at k * radius from the axis.
        """
        P = self.P
        angles, center, saved_q = [], None, P.q.copy()
        for q, pw in self.wrapped_samples(tendon):
            P.set(q)
            c = P.local(body, P.world(pw["joints"][joint_id]))
            center = c if center is None else center
            for i in tangent_ids:
                v = P.local(body, P.world(pw[path_key][i])) - c
                angles.append(np.arctan2(v[2], v[0]))
        a = np.sort(np.mod(angles, 2 * np.pi))
        gaps = np.diff(np.concatenate([a, [a[0] + 2 * np.pi]]))
        g = int(np.argmax(gaps))
        cover = 2 * np.pi - gaps[g]
        mid = a[(g + 1) % len(a)] + cover / 2
        assert cover < np.pi + 0.35, f"{name}: tendon uses {np.degrees(cover):.0f} deg of the pulley"
        pos = center + k * radius * np.array([np.cos(mid), 0.0, np.sin(mid)])
        self.bodies[body].add_site(name=name, pos=pos, size=[0.002, 0, 0], rgba=[1, 1, 1, 0.3], group=3)
        self.arc_report[name] = np.degrees(cover)
        P.set(saved_q)
        return name

    def wrapped_pose(self, tendon):
        """Pose the leg in a fully wrapped configuration; returns (analytic paths, joint positions in world)."""
        q_w = find_wrapped_config(self.an, tendon, self.rng, self.ranges)
        self.P.set(q_w)
        pw = self.an.paths(q_w)
        return q_w, pw, [self.P.world(j) for j in pw["joints"]]

    # ---- the leg -------------------------------------------------------------------------------
    def build(self):
        P, leg, s, r = self.P, self.leg, self.s, self.r
        P.set(np.zeros(5))
        self.ref = self.an.paths(np.zeros(5))
        j2, j3, j4, j5, j6, toe = [P.world(j) for j in self.ref["joints"]]  # p7 = toe tip
        self.j2 = j2

        # Pulleys, coaxial with the joints (which of the two links carries one does not change lengths).
        self.c3 = self.cyl(leg.thigh, f"{s}_pulley_j3_gst", j3, r["j3"])
        # j4 compound pulley: both rings sit on the free-turning pulley body (its angle follows the lower GST)
        # (centred on the pulley's own rotation axis, where the anchors are measured; the analytic j4 point can
        # be ~1 mm off on the left leg, which would put the rim anchors inside the cylinder)
        j4p_axis = P.d.xanchor[self.base_model.joint(leg.pulley_joint).id].copy()
        self.c4 = self.cyl(leg.pulley, f"{s}_pulley_j4_gst_big", j4p_axis, r["j4"])
        self.c4p = self.cyl(leg.pulley, f"{s}_pulley_j4_gst_small", j4p_axis, r["j4p"])
        self.c5 = self.cyl(leg.tarsus, f"{s}_pulley_j5", j5, r["j5"])
        self.c6 = self.cyl(leg.foot, f"{s}_pulley_j6", j6, r["j6"])
        self.c8 = self.cyl(leg.thigh, f"{s}_pulley_j8_kft", j2, r["j8"])
        self.toe_site = self.site(leg.digit, f"{s}_toe_tip", toe)

        self.add_gst()
        self.add_dft()
        self.add_edt1()
        self.add_edt2()
        self.add_kft()

    def add_gst(self):
        """GST: spring cable (thigh -> j3 -> outer ring of the j4 pulley) + inextensible lower cable (inner ring -> toe).

        Hardware: both cables end on the free-turning j4 compound pulley, at the 2nd-to-last bar of their ring
        (``pulley_anchors``). The pulley angle is set by the inextensible lower cable. While the lower cable is
        on the j5 and j6 pulleys its wrap on the inner ring is linear in the joints (dq4'/dj5 = r5/r4', dq4'/dj6 =
        r6/r4'), so a fixed tendon ``<s>_gst_pulley_lock`` held constant by an equality turns the pulley exactly
        as the cable does. The GST is still one spatial tendon: upper branch to the outer anchor, then
        <pulley divisor="0.5"/> and the lower branch from the inner anchor (r4 / r4' = 2). While both cables are
        wrapped its length does not depend on the pulley angle, so the stretch equals the analytic model's. When
        a cable would unwind past its anchor it runs straight to it (MuJoCo stops wrapping), and the equality
        hands the pulley-torque imbalance to j5/j6 like the real lower cable.
        """
        leg, s, r = self.leg, self.s, self.r
        q_w, pw, Jw = self.wrapped_pose("gst")
        up = [self.P.world(p) for p in pw["gst_upper"]]  # start, p3_i, p3_o, p4_i, (p4_o: drawing only)
        lo = [self.P.world(p) for p in pw["gst_lower"]]  # p4'_i, p4'_o, p5_i, p5_o, p6_i, p6_o, p7
        start = self.site(leg.thigh, f"{s}_gst_start", up[0])
        ss3 = self.side_site(leg.thigh, f"{s}_gst_side_j3", "gst", "gst_upper", (1, 2), 1, r["j3"])

        # Real anchors on the pulley body (fixed in its frame, independent of the pose).
        a_out, a_in, info = pulley_anchors(self.base_model, leg, r["j4"], r["j4p"])
        pb = self.bodies[leg.pulley]
        pb.add_site(name=f"{s}_gst_anchor_big", pos=a_out, size=[0.004, 0, 0], rgba=[1, 1, 1, 0.8], group=3)
        pb.add_site(name=f"{s}_gst_anchor_small", pos=a_in, size=[0.004, 0, 0], rgba=[1, 1, 1, 0.8], group=3)
        anchor_big, anchor_small = f"{s}_gst_anchor_big", f"{s}_gst_anchor_small"
        self.add_pulley_lock(a_out, a_in, info)

        t_ang = np.arctan2(*(up[3] - Jw[2])[[2, 0]])
        q4_lo, q4_hi = self.ranges[1]
        mid = t_ang + 0.5 * (0.35 + (q4_hi - q4_lo) / 2)
        ss4 = self.site(
            leg.shin, f"{s}_gst_side_j4", Jw[2] + 1.3 * r["j4"] * np.array([np.cos(mid), 0, np.sin(mid)]), 0.002, (1, 1, 1, 0.3)
        )
        ss4p = self.side_site(leg.tarsus, f"{s}_gst_side_j4p", "gst", "gst_lower", (1,), 2, r["j4p"])
        ss5 = self.side_site(leg.tarsus, f"{s}_gst_side_j5", "gst", "gst_lower", (2, 3), 3, r["j5"])
        ss6 = self.side_site(leg.foot, f"{s}_gst_side_j6", "gst", "gst_lower", (4, 5), 4, r["j6"])
        via34 = self.via(leg.shin, f"{s}_gst_via_34", up[2], up[3])
        via45 = self.via(leg.tarsus, f"{s}_gst_via_4p5", lo[1], lo[2], lam=0.02)  # at the j4' exit (always wrapped)
        via56 = self.via(leg.foot, f"{s}_gst_via_56", lo[3], lo[4], lam=self.via56)

        def upper(t):
            t.wrap_site(start)
            t.wrap_geom(self.c3, ss3)
            t.wrap_site(via34)
            t.wrap_geom(self.c4, ss4)
            t.wrap_site(anchor_big)
            t.wrap_pulley(0.5)  # the lower branch counts twice (r4 / r4' = 2)
            t.wrap_site(anchor_small)
            t.wrap_geom(self.c4p, ss4p)
            t.wrap_site(via45)

        t = self.spec.add_tendon(name=f"{s}_gst")  # wrapped version: state A
        upper(t)
        t.wrap_geom(self.c5, ss5)
        t.wrap_site(via56)
        t.wrap_geom(self.c6, ss6)
        t.wrap_site(self.toe_site)
        # Straight-line versions for lift-off (scripts/native_tendons.py): j5-only (D, C), j6-only (B, C).
        for suffix, (cg, sg) in (("_j5", (self.c5, ss5)), ("_j6", (self.c6, ss6))):
            t = self.spec.add_tendon(name=f"{s}_gst{suffix}")
            upper(t)
            t.wrap_geom(cg, sg)
            t.wrap_site(self.toe_site)

    def add_pulley_lock(self, a_out_local, a_in_local, info):
        """Fixed tendon + equality that turn the j4 pulley with the inextensible lower GST.

        Reference (Figure 1 of the notes, the Isaac start pose): the lower cable leaves its inner-ring anchor
        exactly tangentially (zero wrap). Elsewhere the inner-ring wrap is w = q4'(q) - q4'(q_ref), with q4' the
        analytic lower-cable wrap (linear in j5, j6 in state A), and the anchor sits w behind the tangent point.
        """
        leg, s, P, an, m = self.leg, self.s, self.P, self.an, self.base_model
        saved_q = P.q.copy()
        q_ref = np.asarray(ISAAC_CHAIN_POSE, float)
        jp, j4j = m.joint(leg.pulley_joint).id, m.joint(leg.joints["j4"]).id
        pb = m.body(leg.pulley).id

        def frame():
            ax = P.d.xaxis[jp] / np.linalg.norm(P.d.xaxis[jp])
            e1 = np.cross(ax, [0.0, 0.0, 1.0])
            e1 /= np.linalg.norm(e1)
            return P.d.xanchor[jp].copy(), ax, e1, np.cross(ax, e1)

        def ang(p, fr):
            c, _, e1, e2 = fr
            return np.arctan2((p - c) @ e2, (p - c) @ e1)

        wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi  # noqa: E731
        P.set(q_ref)
        fr = frame()
        pw = an.paths(q_ref)
        p4i, p4o = (P.world(p) for p in pw["gst_lower"][:2])  # lower cable: split point, departure tangent
        u3, u4i = P.world(pw["gst_upper"][2]), P.world(pw["gst_upper"][3])  # upper: j3 exit, arrival tangent
        dir_l = np.sign(wrap(ang(p4o, fr) - ang(p4i, fr)))  # sense of the lower wrap (towards the departure)
        anchor_w = lambda local: P.d.xpos[pb] + P.d.xmat[pb].reshape(3, 3) @ local  # noqa: E731
        # pulley joint angle that puts the inner anchor on the departure tangent (rotation about +axis)
        r4p_ref = wrap(ang(p4o, fr) - ang(anchor_w(a_in_local), fr))  # P.set leaves the pulley joint at 0
        sgn_t = float(np.sign(P.d.xaxis[j4j] @ fr[1]))  # tarsus joint axis vs pulley joint axis
        # analytic lower-cable wrap sensitivities (rad/rad) at the reference
        q4p = lambda q: float(an.debug_frame(q)["GST_q4prime"])  # noqa: E731
        h = 1e-3
        a = np.zeros(5)
        for i in range(4):
            dq = np.zeros(5)
            dq[i] = h
            a[i] = (q4p(q_ref + dq) - q4p(q_ref - dq)) / (2 * h)
        assert abs(a[0]) < 1e-3 and abs(a[1]) < 1e-3, f"lower GST wrap depends on j3/j4: {a}"
        # r4p(q) = r4p_ref + sgn_t (j4 - j4_ref) - dir_l * (a5 (j5 - j5_ref) + a6 (j6 - j6_ref))
        coef = {leg.pulley_joint: 1.0, leg.joints["j4"]: -sgn_t, leg.joints["j5"]: dir_l * a[2], leg.joints["j6"]: dir_l * a[3]}
        C = r4p_ref - sgn_t * q_ref[1] + dir_l * (a[2] * q_ref[2] + a[3] * q_ref[3])
        name = PULLEY_LOCK.format(s=s)
        t = self.spec.add_tendon(name=name)
        for jn, cf in coef.items():
            t.wrap_joint(jn, float(cf))
        t.group = 5
        L0 = sum(cf * m.qpos0[m.joint(jn).qposadr[0]] for jn, cf in coef.items())
        self.spec.add_equality(type=mujoco.mjtEq.mjEQ_TENDON, objtype=mujoco.mjtObj.mjOBJ_TENDON, name1=name,
                               name=name, data=[C - L0] + [0.0] * 11)

        # report: wraps at the reference pose (Figure 1 shows both cables leaving their anchors tangentially)
        d2 = P.d
        d2.qpos[m.joint(leg.pulley_joint).qposadr[0]] = r4p_ref
        mujoco.mj_kinematics(m, d2)
        dir_u = np.sign(wrap(ang(P.world(pw["gst_upper"][4]), fr) - ang(u4i, fr))) if len(pw["gst_upper"]) > 4 else 1.0
        w_u = dir_u * wrap(ang(anchor_w(a_out_local), fr) - ang(u4i, fr))
        self.arc_report[f"{s}_gst_pulley"] = (
            f"anchors at bars {info['outer_anchor_deg'] % 360:.0f}/{info['inner_anchor_deg'] % 360:.0f} deg (pulley frame, "
            f"{info['inner_anchor_deg'] - info['outer_anchor_deg']:.0f} deg apart); reference pose: pulley joint "
            f"{np.degrees(r4p_ref):+.1f} deg, inner wrap 0, outer wrap {np.degrees(w_u):+.1f} deg; "
            f"lock {' '.join(f'{k}:{v:+.3f}' for k, v in coef.items())} = {C:+.4f}"
        )
        P.set(saved_q)

    def add_dft(self):
        """DFT: tarsus (behind, above j5) -> back of j5 -> under j6 -> toe tip. Three versions like the GST.

        The analytic DFT is only taut in state A, but a single wrapped version keeps its j5-j6 via site after
        lift-off; that detour made it taut (up to ~450 N) in ~4 % of the lifted-off poses where the real tendon is
        slack. The straight versions follow the true path, so the switcher keeps it slack there.
        """
        leg, s, r = self.leg, self.s, self.r
        _, pw, _ = self.wrapped_pose("dft")
        pts = [self.P.world(p) for p in pw["dft"]]  # pc5, p5_i, p5_o, p6_i, p6_o, p7
        start = self.site(leg.tarsus, f"{s}_dft_start", pts[0])
        ss5 = self.side_site(leg.tarsus, f"{s}_dft_side_j5", "dft", "dft", (1, 2), 3, r["j5"])
        ss6 = self.side_site(leg.foot, f"{s}_dft_side_j6", "dft", "dft", (3, 4), 4, r["j6"])
        via56 = self.via(leg.foot, f"{s}_dft_via_56", pts[2], pts[3], lam=self.via56)
        t = self.spec.add_tendon(name=f"{s}_dft")
        t.wrap_site(start)
        t.wrap_geom(self.c5, ss5)
        t.wrap_site(via56)
        t.wrap_geom(self.c6, ss6)
        t.wrap_site(self.toe_site)
        for suffix, (cg, sg) in (("_j5", (self.c5, ss5)), ("_j6", (self.c6, ss6))):
            t = self.spec.add_tendon(name=f"{s}_dft{suffix}")
            t.wrap_site(start)
            t.wrap_geom(cg, sg)
            t.wrap_site(self.toe_site)

    def add_edt1(self):
        """EDT-1: shin (front, above j4) -> front of j5 -> foot link 56. One pulley, so MuJoCo lifts it off j5 natively."""
        leg, s, r = self.leg, self.s, self.r
        _, pw, _ = self.wrapped_pose("edt1")
        pts = [self.P.world(p) for p in pw["edt1"]]  # pc4, p5_i, p5_o, end on link 56
        start = self.site(leg.shin, f"{s}_edt1_start", pts[0])
        ss5 = self.side_site(leg.tarsus, f"{s}_edt1_side_j5", "edt1", "edt1", (1, 2), 3, r["j5"])
        end = self.site(leg.foot, f"{s}_edt1_end", pts[3])
        t = self.spec.add_tendon(name=f"{s}_edt1")
        t.wrap_site(start)
        t.wrap_geom(self.c5, ss5)
        t.wrap_site(end)

    def add_edt2(self):
        """EDT-2: shin (front, above j4) -> front of j5 -> over j6 -> toe tip. Taut in all states: three versions."""
        leg, s, r = self.leg, self.s, self.r
        _, pw, _ = self.wrapped_pose("edt2")
        pts = [self.P.world(p) for p in pw["edt2"]]  # pc4, p5_i, p5_o, p6_i, p6_o, p7
        start = self.site(leg.shin, f"{s}_edt2_start", pts[0])
        ss5 = self.side_site(leg.tarsus, f"{s}_edt2_side_j5", "edt2", "edt2", (1, 2), 3, r["j5"])
        ss6 = self.side_site(leg.foot, f"{s}_edt2_side_j6", "edt2", "edt2", (3, 4), 4, r["j6"])
        via56 = self.via(leg.foot, f"{s}_edt2_via_56", pts[2], pts[3], lam=self.via56)
        t = self.spec.add_tendon(name=f"{s}_edt2")
        t.wrap_site(start)
        t.wrap_geom(self.c5, ss5)
        t.wrap_site(via56)
        t.wrap_geom(self.c6, ss6)
        t.wrap_site(self.toe_site)
        for suffix, (cg, sg) in (("_j5", (self.c5, ss5)), ("_j6", (self.c6, ss6))):
            t = self.spec.add_tendon(name=f"{s}_edt2{suffix}")
            t.wrap_site(start)
            t.wrap_geom(cg, sg)
            t.wrap_site(self.toe_site)

    def add_kft(self):
        """KFT: knee-flexor winch (coaxial with j2) -> connector on the shin near j3.

        The winch can hold > 180 deg of cable, beyond MuJoCo's cylinder wrapping. Since the winch is coaxial
        with the hip, the KFT length = -r8 * q8 (linear, unbounded) + a function of the knee angle only.
        The linear part is a virtual spool slider on the thigh tied to the winch by a joint equality
        (slide = -r8 * q8); the spatial tendon runs from the spool around a thigh-fixed cylinder, whose wrap
        angle depends only on the knee and stays far below 180 deg.
        """
        leg, s, r, P = self.leg, self.s, self.r, self.P
        P.set(np.zeros(5))
        kp = [P.world(p) for p in self.ref["kft"]]  # winch anchor, tangent point, connector on the shin
        end = self.site(leg.shin, f"{s}_kft_end", kp[2])
        # Angle at which the cable leaves the winch, over the knee range (depends on q3 only).
        tangents = []
        for q3 in np.linspace(*self.ranges[0], 25):
            pk = self.an.paths(np.array([q3, 0, 0, 0, 0]))["kft"]
            tangents.append(np.arctan2(pk[1][1], pk[1][0]))
        t0 = max(tangents) + np.deg2rad(40.0)  # thigh-fixed entry point, 40 deg before the latest tangent
        assert t0 - min(tangents) < np.pi - 0.2, "KFT thigh-fixed wrap would exceed 180 deg"
        T0 = self.j2 + r["j8"] * np.array([np.cos(t0), 0.0, np.sin(t0)])
        upstream = np.array([-np.sin(t0), 0.0, np.cos(t0)])  # opposite of the (clockwise) cable travel at T0
        spool_offset = 0.15  # > r8 * pi, so the spool site never reaches the tangent point
        thigh = self.bodies[leg.thigh]
        spool = thigh.add_body(name=f"{s}_kft_spool", pos=P.local(leg.thigh, T0 + spool_offset * upstream))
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
            axis=P.d.xmat[self.base_model.body(leg.thigh).id].reshape(3, 3).T @ upstream,
            damping=0.0,
            armature=1e-3,
        )
        spool.add_site(name=f"{s}_kft_start", pos=[0, 0, 0], size=[0.004, 0, 0], rgba=[1, 1, 1, 0.6], group=3)
        mid = 0.5 * (t0 + np.mean(tangents))
        ss8 = self.site(leg.thigh, f"{s}_kft_side_j8", self.j2 + 1.6 * r["j8"] * np.array([np.cos(mid), 0, np.sin(mid)]), 0.002)
        t = self.spec.add_tendon(name=f"{s}_kft")
        t.wrap_site(f"{s}_kft_start")
        t.wrap_geom(self.c8, ss8)
        t.wrap_site(end)
        eq = self.spec.add_equality(
            name=f"{s}_kft_spool_winch", type=mujoco.mjtEq.mjEQ_JOINT, name1=f"{s}_kft_spool_slide", name2=leg.joints["j8"]
        )
        eq.data[0:5] = [0.0, -r["j8"], 0.0, 0.0, 0.0]  # slide = -r8 * q8
        eq.solref = [0.004, 1.0]


# Collision groups (MuJoCo collides two geoms if contype_a & conaffinity_b or contype_b & conaffinity_a):
#   floor                                   contype 1, conaffinity 1
#   ordinary robot links                    contype 2, conaffinity 1      -> ground only
#   right tarsus / foot connector / digit   contype 4, conaffinity 1 | 8  -> ground + left ones
#   left  tarsus / foot connector / digit   contype 8, conaffinity 1 | 4  -> ground + right ones
# (= the original MJCF's cross-leg-only self collision, restricted to Isaac's selective body list)
SELF_COLLIDING = ("s23_assy", "s34_foot_connector_assy", "s45_digit_assy")
FEET = ("s34_foot_connector_assy", "s45_digit_assy")
FOOT_HULL_VERTICES = None  # no cap: passive standing changes with caps <= 256 (full hulls have ~430-480 vertices)


def simplify_collisions(spec, base_model, foot_friction: float):
    """GPU-friendly collision geometry; visual meshes are kept unchanged.

    Full CAD collision meshes (up to ~200k faces) are far too expensive for thousands of parallel worlds.
      * feet (foot connector, digit): keep the mesh; MuJoCo collides it through its convex hull (~430-480
        vertices). A box around a bent foot part reaches 1-2 cm below the real part, and capping the hull
        at <= 256 vertices already changes passive standing, so the feet keep their full hulls;
      * all other links: an oriented bounding box (PCA fit to the compiled mesh vertices in the body
        frame); they only touch the ground when the robot falls.
    Bodies have explicit inertials, so the collision geometry does not change masses.
    """
    m, d = base_model, mujoco.MjData(base_model)
    mujoco.mj_kinematics(m, d)
    report = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        body_name = m.body(m.geom_bodyid[g]).name
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        R = m.geom_quat[g]
        Rm = np.zeros(9)
        mujoco.mju_quat2Mat(Rm, R)
        vb = v @ Rm.reshape(3, 3).T + m.geom_pos[g]  # vertices in the body frame
        c = vb.mean(axis=0)
        _, _, axes = np.linalg.svd(vb - c, full_matrices=False)
        axes = axes.T  # columns = principal axes
        if np.linalg.det(axes) < 0:
            axes[:, 2] *= -1
        proj = (vb - c) @ axes
        lo, hi = proj.min(axis=0), proj.max(axis=0)
        center = c + axes @ ((lo + hi) / 2)
        half = np.maximum((hi - lo) / 2, 0.002)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, axes.flatten())

        body = spec.body(body_name)
        stem = body_name.rsplit("_", 1)[0]
        right = body_name.endswith("_1")
        if stem in SELF_COLLIDING:
            contype, conaffinity = (4, 1 | 8) if right else (8, 1 | 4)
        else:
            contype, conaffinity = 2, 1
        collision_meshes = [sg for sg in body.geoms if sg.type == mujoco.mjtGeom.mjGEOM_MESH and (sg.contype or sg.conaffinity)]
        if stem in FEET:
            for sg in collision_meshes:
                sg.contype, sg.conaffinity = contype, conaffinity
                sg.friction = [foot_friction, 0.005, 0.0001]
                sg.name = f"{body_name}_collision"
                if FOOT_HULL_VERTICES:
                    spec.mesh(sg.meshname).maxhullvert = FOOT_HULL_VERTICES
            report.append((body_name, "convex hull"))
            continue
        for sg in collision_meshes:  # drop the collision mesh, keep the visual mesh
            spec.delete(sg)
        body.add_geom(
            name=f"{body_name}_collision",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=half,
            pos=center,
            quat=quat,
            contype=contype,
            conaffinity=conaffinity,
            density=0,
            group=2,
            rgba=[0.9, 0.5, 0.2, 0.35],
        )
        report.append((body_name, 2 * half))
    return report


def style_tendons(spec):
    """Tendon colours/width; the straight-line versions start hidden (the switcher shows the active one)."""
    for lg in LEGS:
        for k in TENDONS:
            for suffix in ("",) + (VARIANT_SUFFIXES if k in SWITCHED else ()):
                tnd = spec.tendon(f"{lg.side}_{k}{suffix}")
                tnd.width = 0.0025
                tnd.rgba = COLORS[k][:3] + [1.0 if suffix == "" else 0.0]
                tnd.group = 0


def set_springs(spec, an: Analytic, fit: dict):
    """Pull-only springs: stiffness and damping from the YAML, fitted rest length L0, dead band [0, L0]."""
    for (side, k), (L0, _) in fit.items():
        tnd = spec.tendon(f"{side}_{k}")
        tnd.stiffness = [an.stiffness(k), 0.0, 0.0]  # linear spring (MuJoCo 4 takes polynomial coefficients)
        tnd.damping = [float(an.damping.get(k, 0.0)), 0.0, 0.0]
        tnd.springlength = [0.0, L0]  # no force below L0, -k (L - L0) above
        if k in SWITCHED:
            # Same cable, same rest length. Stiffness stays zero in the file so that a model used
            # WITHOUT the switcher behaves like the plain wrapped model (never counts a spring twice).
            for suffix in VARIANT_SUFFIXES:
                v = spec.tendon(f"{side}_{k}{suffix}")
                v.springlength = [0.0, L0]
                v.stiffness = [0.0, 0.0, 0.0]
                v.damping = [0.0, 0.0, 0.0]


def write_scene(spec, scene_path: Path, out_path: Path):
    """Write the scene with meshdir relative to the output file; returns the model reloaded from disk."""
    mesh_abs = (scene_path.parent / spec.meshdir).resolve() if spec.meshdir else scene_path.parent
    out_path.parent.mkdir(parents=True, exist_ok=True)
    spec.meshdir = str(mesh_abs)
    xml = spec.to_xml()  # to_xml recompiles, so it needs a resolvable meshdir
    rel = os.path.relpath(mesh_abs, out_path.parent.resolve())
    assert xml.count(f'meshdir="{mesh_abs}"') == 1
    out_path.write_text(xml.replace(f'meshdir="{mesh_abs}"', f'meshdir="{rel}"'))
    return mujoco.MjModel.from_xml_path(str(out_path))


def build(scene_path: Path, out_path: Path, params_path=None, seed=0, via56=0.35, collision="primitive"):
    """Build, fit, write and validate the native-tendon scene. Returns (model, fitted rest lengths, report)."""
    an = Analytic(params_path)
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec.from_file(str(scene_path))
    base_model = spec.compile()
    radii = pulley_radii(an)

    arc_report = {}
    for leg in LEGS:
        LegBuilder(spec, base_model, an, leg, rng, radii, via56, arc_report).build()
    style_tendons(spec)
    if collision == "primitive":
        foot_friction = float(load_forrest_parameter_config(params_path).training.events.foot_dynamic_friction_range[1])
        boxes = simplify_collisions(spec, base_model, foot_friction)
        n_hull = sum(1 for _, v in boxes if isinstance(v, str))
        print(f"Collision: {len(boxes) - n_hull} links -> fitted boxes, {n_hull} feet -> full convex hulls, "
              f"foot friction {foot_friction}")

    fit = fit_rest_lengths(spec.compile(), an, rng)
    set_springs(spec, an, fit)
    spec.modelname = "forrest_native_tendons"
    # implicitfast: 1.6x faster on the GPU than implicit at the same 2 ms step; real joints differ by < 2 deg
    # over 1 s of random motion (5 ms steps are unstable with the stiff tendons).
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    remap_keyframes(spec, base_model)
    model = write_scene(spec, scene_path, out_path)

    print("\nPulley arc used by each tendon over the joint ranges (side sites sit at the arc centre):")
    for name, deg in arc_report.items():
        print(f"  {name:22s} {deg:6.1f} deg" if not isinstance(deg, str) else f"  {name:22s} {deg}")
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
        apply_pulley_lock(new_model, qpos)
        key.qpos = qpos
        key.qvel = qvel
    # Isaac Lab's start pose (forrest.py init_state): pantograph 0 so the four-bar starts closed.
    q_isaac = isaac_init_qpos(new_model)
    spec.add_key(name="isaac_init", qpos=q_isaac, qvel=np.zeros(new_model.nv), ctrl=isaac_init_ctrl(new_model, q_isaac))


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


def _pulley_lock_grad(model, leg):
    """(pulley dof, {chain index: d pulley / d q}) from the pulley-lock fixed tendon, or None."""
    name = PULLEY_LOCK.format(s=leg.side)
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, name) < 0:
        return None
    t = model.tendon(name).id
    adr, num = model.tendon_adr[t], model.tendon_num[t]
    jids, coefs = model.wrap_objid[adr : adr + num], model.wrap_prm[adr : adr + num]
    chain = {model.joint(leg.joints[k]).id: i for i, k in enumerate(CHAIN)}
    grad = {chain[j]: -c / coefs[0] for j, c in zip(jids[1:], coefs[1:]) if j in chain}
    return model.jnt_dofadr[jids[0]], grad


def mujoco_lengths(model, leg, Q, switching=True, states_out=None, j4_wrapped_out=None):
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
    lock = _pulley_lock_grad(model, leg)
    c4_ids = {model.geom(f"{s}_pulley_j4_gst_big").id, model.geom(f"{s}_pulley_j4_gst_small").id}
    L = {k: np.zeros(len(Q)) for k in TENDONS}
    G = {k: np.zeros((len(Q), 5)) for k in TENDONS}
    for i, q in enumerate(Q):
        d.qpos[:] = model.qpos0
        d.qpos[qadr] = q
        d.qpos[spool_q] = -r8 * q[4]
        apply_pulley_lock(model, d.qpos)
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
            if lock is not None:  # the pulley follows the joints through the lock equality: total derivative
                for ci, dpdq in lock[1].items():
                    G[k][i, ci] += moment[t, lock[0]] * dpdq
            if k == "gst" and j4_wrapped_out is not None:  # both cables on their rings (not straight to an anchor)
                j4_wrapped_out.append(c4_ids <= TendonStateSwitcher._engaged(d, t))
    return L, G


def fit_rest_lengths(model, an, rng, n=1500):
    """L0 such that L_mujoco - L0 matches the analytic stretch (-delta) where the analytic tendon is taut."""
    fit = {}
    for leg in LEGS:
        Q = sample_chain(model, leg, rng, n)
        j4w = []
        L, _ = mujoco_lengths(model, leg, Q, j4_wrapped_out=j4w)
        dl, _ = an.deltas_and_grads(Q)
        for k in TENDONS:
            off = L[k] + dl[k]  # = L0 if the geometry matches
            # Fit where it matters and where the geometry is exact: taut and on all pulleys (GST: also both
            # cables on their j4 rings; elsewhere a cable runs straight to its anchor and the models differ).
            sel = dl[k] <= 0.0
            if k != "kft":
                wrapped = np.array([an.state_ok(q, k) for q in Q])
                if k == "gst":
                    wrapped &= np.array(j4w, bool)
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
    ap.add_argument("--scene", type=Path, default=DEFAULT_SCENE, help="robot scene MJCF (humanoid_robot_models)")
    ap.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--parameters-file", default=str(DEFAULT_PROFILE), help="Forrest parameter profile (YAML file or directory)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--collision",
        choices=["primitive", "mesh"],
        default="primitive",
        help="primitive: fitted boxes (fast, GPU-friendly, default); mesh: original CAD collision meshes",
    )
    ap.add_argument(
        "--via56",
        type=float,
        default=0.35,  # best compromise found by sweeping 0.02..0.98 against the analytic model
        help="Position of the J5->J6 via site along the tangent segment (0: J5 exit, 1: J6 entry)",
    )
    args = ap.parse_args()
    model, _, _ = build(args.scene.expanduser(), args.out, args.parameters_file, args.seed, args.via56, args.collision)
    print(f"\nWrote {args.out}  (nq={model.nq}, nv={model.nv}, ntendon={model.ntendon}, neq={model.neq})")


if __name__ == "__main__":
    main()
