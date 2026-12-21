"""Shared recording format for the playground (bundle/recordings/*.json + index.json).

A recording is a motion the playground can WATCH (exact replay of the recorded state) or REPLAY (feed its
motor targets into the playground physics). Joints are stored by MuJoCo joint name, so recordings made on
the free-body model and on the planar model load into any playground setup.

    {"format": "forrest-playground-recording/1", "title", "kind", "provenance": {...},
     "dt": s, "time": [...], "base": {"x": [...], "z": [...], "pitch": [...]},   # z = height above floor
     "joints": {name: [...rad...]}, "targets": {name: [...rad...]} (the 8 motors, optional),
     "contact": [[left, right], ...] (0/1, optional), "vx": [...] (optional),
     "helpers": {"speed_force_N": [...], "pitch_torque_Nm": [...], "body_weight_N": float, "settings": {...}} (optional)}
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from sources import BUNDLE

OUT = BUNDLE / "recordings"
FORMAT = "forrest-playground-recording/1"


def _r(a, nd=4):
    return [round(float(x), nd) for x in np.asarray(a).reshape(-1)]


def pitch_from_quat(q):
    w, x, y, z = q
    return math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))


def write_recording(stem: str, *, title: str, kind: str, provenance: dict, time, base_x, base_z, pitch,
                    joints: dict, targets: dict | None = None, contact=None, vx=None, helpers: dict | None = None) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    time = np.asarray(time, float)
    rec = {"format": FORMAT, "title": title, "kind": kind, "provenance": provenance,
           "dt": float(np.median(np.diff(time))) if len(time) > 1 else 0.0, "time": _r(time, 4),
           "base": {"x": _r(base_x), "z": _r(base_z), "pitch": _r(pitch)},
           "joints": {n: _r(v) for n, v in joints.items()}}
    if targets:
        rec["targets"] = {n: _r(v) for n, v in targets.items()}
    if contact is not None:
        rec["contact"] = np.asarray(contact).astype(int).tolist()
    if vx is not None:
        rec["vx"] = _r(vx, 3)
    if helpers:
        # rig helpers (run_on_warpsim.py --helpers): soft speed / pitch links whose force the gait should not need
        rec["helpers"] = {k: (_r(v, 2) if isinstance(v, (list, np.ndarray)) else v) for k, v in helpers.items()}
    path = OUT / f"{stem}.json"
    path.write_text(json.dumps(rec, separators=(",", ":")))
    _index_add(stem, rec)
    return path


def _index_add(stem: str, rec: dict) -> None:
    idx_path = OUT / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"format": FORMAT, "recordings": []}
    idx["recordings"] = [r for r in idx["recordings"] if r["file"] != f"{stem}.json"]
    t = rec["time"]
    idx["recordings"].append({"file": f"{stem}.json", "title": rec["title"], "kind": rec["kind"],
                              "seconds": t[-1] - t[0] if t else 0, "has_targets": "targets" in rec,
                              "note": rec["provenance"].get("note", "")})
    idx["recordings"].sort(key=lambda r: (r["kind"], r["title"]))
    idx_path.write_text(json.dumps(idx, indent=1))


# ---------------------------------------------------------------- frozen-policy rollouts -> recordings
# Converts existing rollouts (experiments/hwv1_motion_prior/runs/policy_probe/*.npz, written by policy_probe.py:
# deterministic, mean robot, free body, no training). Runs no simulation: reads the recorded states and targets.
ROLLOUTS = ["robust_v1_v2.5_hardware_v1", "robust_v1_v3_hardware_v1", "robust_v1_v4_hardware_v1",
            "robust_v1_v5_hardware_v1", "robust_v1_v6_hardware_v1", "robust_v1_v7_hardware_v1",
            "baseline_v2_v2.5_hardware_v1", "baseline_v2_v2.5_isaac"]


def export_rollouts(src, stems=ROLLOUTS) -> None:
    import xml.etree.ElementTree as ET

    import mujoco
    import plant

    NAMES = plant.NAMES
    probe = src.rollouts
    root = ET.parse(src.model("proposed")).getroot()
    root.find("compiler").set("meshdir", str(src.meshes))
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    floor_z = float(m.geom_pos[m.geom("floor").id, 2])
    names = [m.joint(j).name for j in range(m.njnt)]
    for stem in stems:
        npz, js = probe / f"{stem}.npz", probe / f"{stem}.json"
        if not npz.exists():
            print(f"skip {stem}: not recorded")
            continue
        z = np.load(npz)
        meta = json.loads(js.read_text()) if js.exists() else {}
        st = z["state"]
        if st.shape[1] != m.nq + m.nv:
            print(f"skip {stem}: state width {st.shape[1]} != nq+nv {m.nq + m.nv} of the current proposed.xml")
            continue
        q = st[:, : m.nq]
        # forward distance along the robot's own heading (the policies drift in yaw; the playground is 2D)
        yaw = np.arctan2(2 * (q[:, 3] * q[:, 6] + q[:, 4] * q[:, 5]), 1 - 2 * (q[:, 5] ** 2 + q[:, 6] ** 2))
        dxy = np.diff(q[:, :2], axis=0, prepend=q[:1, :2])
        along = np.cumsum(dxy[:, 0] * np.cos(yaw) + dxy[:, 1] * np.sin(yaw))
        joints = {n: q[:, m.jnt_qposadr[j]] for j, n in enumerate(names) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE}
        speed = meta.get("speed_cmd")
        tag = f"_v{speed:g}_" if speed is not None else "_v"
        pol = stem[: stem.index(tag)] if tag in stem else stem
        motor = meta.get("motor_model", "?")
        title = f"{pol} at {speed:g} m/s command ({motor} motors)" if speed is not None else stem
        ended = "fell at" if meta.get("terminated") else "ran"
        prov = {"source": f"experiments/hwv1_motion_prior/runs/policy_probe/{stem}.npz", "policy": pol,
                "checkpoint": meta.get("checkpoint"), "speed_cmd": speed, "motor_model": motor,
                "trained_motor_model": meta.get("trained_motor_model"),
                "note": f"free body, {ended} {meta.get('seconds_run', q.shape[0] * 0.02):.1f} s; mean speed after 2 s "
                        f"{meta.get('heading_speed_after_2s') or meta.get('mean_vx_after_2s') or 0:.2f} m/s along its heading. Lateral, roll and yaw are not shown in the playground."}
        path = write_recording(
            stem, title=title, kind="RL policy (recorded)", provenance=prov, time=z["time"],
            base_x=along, base_z=q[:, 2] - floor_z, pitch=[pitch_from_quat(r[3:7]) for r in q], joints=joints,
            targets={n: z["target"][:, i] for i, n in enumerate(NAMES)} if "target" in z else None,
            contact=z["contact"] if "contact" in z else None, vx=z["vx"] if "vx" in z else None)
        print(f"wrote {path.name} ({q.shape[0]} frames, {path.stat().st_size / 1e3:.0f} kB)")


