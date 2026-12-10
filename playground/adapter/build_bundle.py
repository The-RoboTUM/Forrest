"""Builds playground/bundle/ (everything the website loads) from the Forrest monorepo.

    python playground/adapter/build_bundle.py

Steps:
  1. models/<model>_<setup>.xml + meshes/hull_*.stl   browser physics models (model_export.py)
  2. robot.json                                       every robot fact the website uses, read from mujoco/
                                                      (instantiates WarpSim to take its exact model edits)
  3. visual.bin / visual.json                         CAD meshes from models/complex/meshes_decimated/
  4. gaits.json                                       built-in gait fixtures + optional motion_priors/gaits/*.json
  5. recordings/                                      live policy rollouts from mujoco/policies/*
  6. reference/                                       WarpSim traces the web parity tests compare JS against
  7. manifest.json                                    monorepo commit + file hashes (manifest.py)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # adapter modules, also under python -I

import argparse
import json
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from gait_player import CTRL_SUB, FALL_CRITERIA, GAIT_DEFAULTS, NAMES, N
from manifest import stamp
from model_export import (
    BASE,
    HUNG_Z,
    MODES,
    cluster,
    read_stl,
    strip_and_root,
    write_hulls,
)
from sources import BUNDLE, ModelEntry, Sources, locate, use_imports

# Naming map from the model's joint names to the roles the website talks about. Validated against every model:
# a missing joint stops the build. Motor joints come from forrest_mujoco.sim.motors (SINGLE / DIFFERENTIAL).
PASSIVE_ROLES = {
    "knee": "3f_femorotibial_front",
    "kneeb": "3b_femorotibial_back",
    "ankle": "4f_intertarsal_front",
    "pulley": "4p_intertarsal_pulley",
    "mtp": "5_metatarsophalangeal",
    "toe": "6_interphalangeal",
    "panto": "p1_pantograph",
    "spool": "_kft_spool_slide",
}
REFERENCE_GAIT = "v5e"
REFERENCE_RUNS = {"hung": 3.0, "planar": 0.5}  # planar contact dynamics diverge chaotically after ~0.5-1 s


def robot_description(src: Sources, entry: ModelEntry, leg_order: list) -> dict:
    """leg_order: sides in gait leg order (leg 0, leg 1), from gait_player.NAMES (left first)."""
    from forrest_mujoco.sim import motors as M
    from forrest_mujoco.sim.start_pose import isaac_init_qpos
    from forrest_mujoco.sim.tendon_switch import SIDES
    from forrest_mujoco.sim.warp_sim import WarpSim

    import mujoco

    # WarpSim on the free model with the real meshes: exactly what training and simulations run.
    root = ET.parse(entry.xml).getroot()
    root.find("compiler").set("meshdir", str(src.meshes))
    tmp = BUNDLE / f"_{entry.id}_tmp.xml"
    tmp.write_text(ET.tostring(root, encoding="unicode"))
    try:
        sim = WarpSim(
            1,
            model_path=tmp,
            profile=entry.profile,
            substeps=1,
            device="cpu",
            use_graph=False,
            motor_model="hardware_v1",
        )
    finally:
        tmp.unlink()
    m = sim.mjm
    name = lambda kind, i: mujoco.mj_id2name(m, kind, i)  # noqa: E731
    JO, AO, TO, GO, BO = (
        mujoco.mjtObj.mjOBJ_JOINT,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        mujoco.mjtObj.mjOBJ_TENDON,
        mujoco.mjtObj.mjOBJ_GEOM,
        mujoco.mjtObj.mjOBJ_BODY,
    )
    jnames = {name(JO, j) for j in range(m.njnt)}

    (swing, lateral), _ = M.DIFFERENTIAL
    motor_roles = {"roll": "0_acetabulofemoral_roll", "lat": lateral, "hip": swing, "winch": "8_knee_flexor"}
    assert set(M.SINGLE) == {motor_roles["roll"], motor_roles["winch"]}, "motors.SINGLE changed: update the role map"
    assert set(leg_order) == set(SIDES), f"gait legs {leg_order} vs model sides {SIDES}"
    roles = {}
    for s in leg_order:
        roles[s] = {r: f"{s}{suf}" for r, suf in {**motor_roles, **PASSIVE_ROLES}.items()}
        missing = [j for j in roles[s].values() if j not in jnames]
        if missing:
            sys.exit(f"{entry.id}: joints {missing} not in the model; update PASSIVE_ROLES in build_bundle.py")

    def side_of_body(b):
        while b > 0:
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                n = name(JO, j) or ""
                if re.match(r"^[lr](\d|p\d)", n):
                    return n[0]
            b = m.body_parentid[b]
        return None

    feet = {s: [] for s in leg_order}
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] != 0:
            feet[side_of_body(m.geom_bodyid[g])].append(name(GO, g))
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
    base_body = name(BO, m.jnt_bodyid[free])
    assert base_body == BASE, f"root body is {base_body}, model_export.BASE says {BASE}"

    spool = {}
    for s in leg_order:
        e = m.eq(f"{s}_kft_spool_winch")
        spool[s] = {
            "slide": roles[s]["spool"],
            "winch": roles[s]["winch"],
            "c0": float(e.data[0]),
            "c1": float(e.data[1]),
            "radius": float(-e.data[1]),
        }

    dofs = {
        name(JO, j): {
            "armature": float(m.dof_armature[m.jnt_dofadr[j]]),
            "frictionloss": float(m.dof_frictionloss[m.jnt_dofadr[j]]),
            "damping": float(m.dof_damping[m.jnt_dofadr[j]]),
        }
        for j in range(m.njnt)
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    }
    acts = {
        name(AO, i): {
            "joint": name(JO, m.actuator_trnid[i, 0]),
            "gainprm0": float(m.actuator_gainprm[i, 0]),
            "biasprm": [float(x) for x in m.actuator_biasprm[i, :3]],
            "forcelimited": int(m.actuator_forcelimited[i]),
            "forcerange": [float(x) for x in m.actuator_forcerange[i]],
            "ctrlrange": [float(x) for x in m.actuator_ctrlrange[i]],
        }
        for i in range(m.nu)
    }
    tendons = {
        name(TO, t): {
            "stiffness": float(m.tendon_stiffness[t]),
            "damping": float(m.tendon_damping[t]),
            "springlength": [float(x) for x in m.tendon_lengthspring[t]],
        }
        for t in range(m.ntendon)
    }
    logical = sorted({n.split("_", 1)[1] for n in tendons if n[:2] in ("l_", "r_") and not n.endswith(("_j5", "_j6", "_lock"))})
    switch = [
        {
            "name": nm,
            "tendons": [name(TO, r) for r in row[:3]],
            "pulleys": [name(GO, r) for r in row[3:]],
            "k": float(k),
            "b": float(b),
        }
        for row, nm, k, b in zip(sim._switch_rows, sim.switch_names, sim._switch_k_nom, sim.switch_b.numpy())
    ]
    q0 = isaac_init_qpos(m)
    try:
        prof_rel = entry.profile.relative_to(src.monorepo).as_posix()
    except ValueError:
        prof_rel = str(entry.profile)
    try:
        model_rel = entry.xml.relative_to(src.monorepo).as_posix()
    except ValueError:
        model_rel = str(entry.xml)
    return {
        "label": entry.label,
        "source_model": model_rel,
        "profile": prof_rel,
        "timestep": float(m.opt.timestep),
        "integrator": int(m.opt.integrator),
        "gravity": [float(x) for x in m.opt.gravity],
        "mass": float(sum(m.body_mass)),
        "floor_geom": "floor",
        "floor_z": float(m.geom_pos[m.geom("floor").id][2]),
        "base_body": base_body,
        "base_z0": float(q0[2]),
        "hung_z": HUNG_Z,
        "sides": list(leg_order),
        "roles": roles,
        "feet": feet,
        "spool": spool,
        "tendons_logical": logical,
        "init_qpos": {name(JO, j): float(q0[m.jnt_qposadr[j]]) for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE},
        "dofs": dofs,
        "actuators": acts,
        "tendons": tendons,
        "switch": switch,
        "hw": {
            "joints": sim.hw_joint_names,
            "jprm": [{"kp": r[0], "kd": r[1], "lo": r[2], "hi": r[3]} for r in sim.hw_jprm.numpy().tolist()],
            "units": [list(map(int, u)) for u in sim.hw_units],
            "motors": [
                {
                    "name": t.name,
                    "peak": t.peak,
                    "cont": t.cont,
                    "tau_th": t.tau_th,
                    "curve": [list(c) for c in t.curve],
                    "armature": t.armature,
                    "friction": t.friction,
                }
                for t in sim.hw_motors
            ],
        },
    }


def conventions() -> dict:
    return {
        "gait_motor_order": list(NAMES),
        "control_substeps": int(CTRL_SUB),
        "gait_curve_samples": int(N),
        "gait_defaults": json.loads(json.dumps(GAIT_DEFAULTS)),
        "fall": dict(FALL_CRITERIA),
    }


def load_gaits(src: Sources, extra_dirs: list[Path] | None = None) -> tuple[dict, list[str]]:
    """Load gait JSON files from `playground/adapter/gaits/`, optional `motion_priors/gaits/`, and `--gaits-dir`."""
    dirs = [src.gaits]
    if src.motion_priors_gaits.is_dir():
        dirs.append(src.motion_priors_gaits)
    for d in extra_dirs or []:
        dirs.append(d.resolve())
    tables: dict[str, dict] = {}
    sources_used: list[str] = []
    for d in dirs:
        if not d.is_dir():
            continue
        files = sorted(d.glob("*.json"))
        if files:
            sources_used.append(str(d))
        for f in files:
            data = json.loads(f.read_text())
            if isinstance(data, dict) and "gaits" in data and isinstance(data["gaits"], dict):
                tables.update(data["gaits"])
            elif isinstance(data, dict) and "gait" in data and isinstance(data["gait"], dict):
                tables[f.stem] = data["gait"]
            elif isinstance(data, dict):
                tables[f.stem] = data
    if REFERENCE_GAIT not in tables:
        sys.exit(f"required reference gait {REFERENCE_GAIT!r} not found in {src.gaits}")
    return tables, sources_used


def build_visual(src: Sources, visual_spec, cell: float):
    meshes, blobs, off = {}, [], 0
    for v in visual_spec:
        if v["mesh"] in meshes:
            continue
        tris = read_stl(src.meshes / v["file"]) * np.array(v["scale"])
        pos, idx = cluster(tris, cell)
        meshes[v["mesh"]] = {"offset": off, "nv": int(len(pos)), "nt": int(len(idx)), "src_tris": int(len(tris))}
        b = pos.tobytes() + idx.tobytes()
        blobs.append(b)
        off += len(b)
    (BUNDLE / "visual.bin").write_bytes(b"".join(blobs))
    (BUNDLE / "visual.json").write_text(json.dumps({"cell_m": cell, "meshes": meshes, "geoms": visual_spec}, indent=1))
    print(f"visual: {len(meshes)} meshes, {off / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=float, default=2.5e-3, help="visual mesh clustering cell, m")
    ap.add_argument("--skip-reference", action="store_true", help="skip WarpSim parity traces (faster)")
    ap.add_argument("--skip-recordings", action="store_true", help="skip rolling out mujoco/policies/* (faster)")
    ap.add_argument("--gaits-dir", type=Path, action="append", default=[], help="extra folder of gait JSON files to include")
    a = ap.parse_args()
    src = locate()
    use_imports(src)
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    (BUNDLE / "models").mkdir(parents=True)
    (BUNDLE / "meshes").mkdir()

    entries = src.discover_models()
    default_model = entries[0].id
    robot = {"schema": "forrest-playground-robot/1", "default_model": default_model, "models": {}, "conventions": conventions()}
    visual_spec = None
    for entry in entries:
        xml = entry.xml
        root = ET.parse(xml).getroot()
        coll = {g.get("mesh") for g in root.iter("geom") if g.get("type") == "mesh" and g.get("contype") != "0"}
        hulls = write_hulls(xml, src.meshes, BUNDLE / "meshes")
        for mode in MODES:
            text, visual = strip_and_root(xml, mode, coll, hulls)
            (BUNDLE / "models" / f"{entry.id}_{mode}.xml").write_text(text)
            visual_spec = visual_spec or visual
        legs = list(dict.fromkeys(n[0] for n in robot["conventions"]["gait_motor_order"]))  # ['l', 'r']
        robot["models"][entry.id] = desc = robot_description(src, entry, legs)
        desc["collision_meshes"] = sorted({h["file"] for h in hulls.values()})
        print(f"{entry.id} ({entry.label}): {len(desc['dofs'])} joints, {len(desc['tendons'])} tendons, {desc['mass']:.2f} kg")
    (BUNDLE / "robot.json").write_text(json.dumps(robot, indent=1))
    build_visual(src, visual_spec, a.cell)

    tables, gait_sources = load_gaits(src, a.gaits_dir)
    (BUNDLE / "gaits.json").write_text(json.dumps({"source": ", ".join(gait_sources), "gaits": tables}))
    print(f"gaits: {len(tables)} ({', '.join(sorted(tables))})")

    if not a.skip_recordings:
        from recordings import export_rollouts

        export_rollouts(src)

    if not a.skip_reference:
        from reference import write_reference

        for mode, seconds in REFERENCE_RUNS.items():
            write_reference(src, tables[REFERENCE_GAIT], REFERENCE_GAIT, mode, seconds, model_name=default_model)

    m = stamp(BUNDLE, src)
    print(f"manifest: {len(m['files'])} files, monorepo {str(m['sources']['monorepo']['commit'])[:7]}")


if __name__ == "__main__":
    main()
