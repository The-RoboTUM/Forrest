"""Builds bundle/ (everything the website loads) from the pinned sources. The website reads nothing else.

    python adapter/build_bundle.py            # needs the Python environment in adapter/requirements.txt

Steps (each output is listed in docs/bundle.md):
  1. models/<model>_<setup>.xml + meshes/hull_*.stl   browser physics models (model_export.py)
  2. robot.json                                       every robot fact the website uses, read from forrest-mujoco
                                                      (instantiates WarpSim to take its exact model edits)
  3. visual.bin / visual.json                         CAD meshes for display only
  4. gaits.json                                       gaits.py tables and their defaults
  5. recordings/                                      frozen-policy rollouts (runs/policy_probe), converted
  6. reference/                                       WarpSim traces the web tests compare the JS port against
  7. manifest.json                                    source commits + file hashes (manifest.py)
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

from manifest import stamp
from model_export import BASE, HUNG_Z, MODES, cluster, read_stl, strip_and_root, write_hulls
from sources import BUNDLE, PROFILES, locate, use_imports

MODELS = tuple(PROFILES)
# Naming map from the model's joint names to the roles the website talks about. Validated against every model:
# a missing joint stops the build. Motor joints come from forrest_mujoco.sim.motors (SINGLE / DIFFERENTIAL).
PASSIVE_ROLES = {"knee": "3f_femorotibial_front", "kneeb": "3b_femorotibial_back", "ankle": "4f_intertarsal_front",
                 "pulley": "4p_intertarsal_pulley", "mtp": "5_metatarsophalangeal", "toe": "6_interphalangeal",
                 "panto": "p1_pantograph", "spool": "_kft_spool_slide"}
REFERENCE_GAIT = "v5e"
REFERENCE_RUNS = {"hung": 3.0, "planar": 0.5}  # planar contact dynamics diverge chaotically after ~0.5-1 s


def robot_description(src, model: str, leg_order: list) -> dict:
    """leg_order: sides in gait leg order (leg 0, leg 1), from the gait motor order (plant.NAMES: left first)."""
    import mujoco
    from forrest_mujoco.sim import motors as M
    from forrest_mujoco.sim.start_pose import isaac_init_qpos
    from forrest_mujoco.sim.tendon_switch import SIDES
    from forrest_mujoco.sim.warp_sim import WarpSim

    # WarpSim on the free model with the real meshes: exactly what training and the experiments simulate.
    root = ET.parse(src.model(model)).getroot()
    root.find("compiler").set("meshdir", str(src.meshes))
    tmp = BUNDLE / f"_{model}_tmp.xml"
    tmp.write_text(ET.tostring(root, encoding="unicode"))
    try:
        sim = WarpSim(1, model_path=tmp, profile=src.profile(model), substeps=1, device="cpu", use_graph=False,
                      motor_model="hardware_v1")
    finally:
        tmp.unlink()
    m = sim.mjm
    name = lambda kind, i: mujoco.mj_id2name(m, kind, i)  # noqa: E731
    JO, AO, TO, GO, BO = (mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR, mujoco.mjtObj.mjOBJ_TENDON,
                          mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_BODY)
    jnames = {name(JO, j) for j in range(m.njnt)}

    # roles per side
    (swing, lateral), _ = M.DIFFERENTIAL
    motor_roles = {"roll": "0_acetabulofemoral_roll", "lat": lateral, "hip": swing, "winch": "8_knee_flexor"}
    assert set(M.SINGLE) == {motor_roles["roll"], motor_roles["winch"]}, "motors.SINGLE changed: update the role map"
    assert set(leg_order) == set(SIDES), f"gait legs {leg_order} vs model sides {SIDES}"
    roles = {}
    for s in leg_order:
        roles[s] = {r: f"{s}{suf}" for r, suf in {**motor_roles, **PASSIVE_ROLES}.items()}
        missing = [j for j in roles[s].values() if j not in jnames]
        if missing:
            sys.exit(f"{model}: joints {missing} not in the model; update PASSIVE_ROLES in build_bundle.py")

    # feet = collision mesh geoms, assigned to a side by the joints above them
    def side_of_body(b):
        while b > 0:
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                n = name(JO, j) or ""
                if re.match(r"^[lr](\d|p\d)", n):  # side joints: l0_..., r8_..., lp1_pantograph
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

    # winch spool: joint equality slide = c0 + c1 * winch  (the KFT spool, see docs/tendons.md upstream)
    spool = {}
    for s in leg_order:
        e = m.eq(f"{s}_kft_spool_winch")
        spool[s] = {"slide": roles[s]["spool"], "winch": roles[s]["winch"], "c0": float(e.data[0]), "c1": float(e.data[1]),
                    "radius": float(-e.data[1])}

    dofs = {name(JO, j): {"armature": float(m.dof_armature[m.jnt_dofadr[j]]), "frictionloss": float(m.dof_frictionloss[m.jnt_dofadr[j]]),
                          "damping": float(m.dof_damping[m.jnt_dofadr[j]])}
            for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE}
    acts = {name(AO, i): {"joint": name(JO, m.actuator_trnid[i, 0]), "gainprm0": float(m.actuator_gainprm[i, 0]),
                          "biasprm": [float(x) for x in m.actuator_biasprm[i, :3]], "forcelimited": int(m.actuator_forcelimited[i]),
                          "forcerange": [float(x) for x in m.actuator_forcerange[i]], "ctrlrange": [float(x) for x in m.actuator_ctrlrange[i]]}
            for i in range(m.nu)}
    tendons = {name(TO, t): {"stiffness": float(m.tendon_stiffness[t]), "damping": float(m.tendon_damping[t]),
                             "springlength": [float(x) for x in m.tendon_lengthspring[t]]} for t in range(m.ntendon)}
    logical = sorted({n.split("_", 1)[1] for n in tendons if n[:2] in ("l_", "r_") and not n.endswith(("_j5", "_j6", "_lock"))})
    switch = [{"name": nm, "tendons": [name(TO, r) for r in row[:3]], "pulleys": [name(GO, r) for r in row[3:]], "k": float(k), "b": float(b)}
              for row, nm, k, b in zip(sim._switch_rows, sim.switch_names, sim._switch_k_nom, sim.switch_b.numpy())]
    q0 = isaac_init_qpos(m)
    return {
        "source_model": f"forrest-mujoco/models/{model}.xml", "profile": f"forrest-mujoco/configs/{PROFILES[model]}",
        "timestep": float(m.opt.timestep), "integrator": int(m.opt.integrator), "gravity": [float(x) for x in m.opt.gravity],
        "mass": float(sum(m.body_mass)), "floor_geom": "floor", "floor_z": float(m.geom_pos[m.geom("floor").id][2]),
        "base_body": base_body, "base_z0": float(q0[2]), "hung_z": HUNG_Z,
        "sides": list(leg_order), "roles": roles, "feet": feet, "spool": spool, "tendons_logical": logical,
        "init_qpos": {name(JO, j): float(q0[m.jnt_qposadr[j]]) for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE},
        "dofs": dofs, "actuators": acts, "tendons": tendons, "switch": switch,
        "hw": {"joints": sim.hw_joint_names,
               "jprm": [{"kp": r[0], "kd": r[1], "lo": r[2], "hi": r[3]} for r in sim.hw_jprm.numpy().tolist()],
               "units": [list(map(int, u)) for u in sim.hw_units],
               "motors": [{"name": t.name, "peak": t.peak, "cont": t.cont, "tau_th": t.tau_th, "curve": [list(c) for c in t.curve],
                           "armature": t.armature, "friction": t.friction} for t in sim.hw_motors]},
    }


def conventions() -> dict:
    """Research conventions the playground follows, each read from (or cited to) its source."""
    import gaits
    import keyframes
    import plant
    import run_kf
    return {
        "gait_motor_order": list(plant.NAMES),
        "control_substeps": int(run_kf.CTRL_SUB),
        "gait_curve_samples": int(keyframes.N),
        "gait_defaults": json.loads(json.dumps(gaits.BASE, default=list)),
        # inline literals in run_kf.py main loop / plant.py _contacts (not importable): cited, not invented
        "fall": {"min_base_height_m": 0.6, "max_pitch_rad": 1.0, "nonfoot_contact_N": 2.0,
                 "source": "experiments/hwv1_motion_prior/run_kf.py (main loop) and plant.py (_contacts)"},
    }


def build_visual(src, visual_spec, cell):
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
    ap.add_argument("--skip-reference", action="store_true", help="skip the WarpSim parity traces (faster)")
    a = ap.parse_args()
    src = locate()
    use_imports(src)
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    (BUNDLE / "models").mkdir(parents=True)
    (BUNDLE / "meshes").mkdir()

    robot = {"schema": "forrest-playground-robot/1", "models": {}, "conventions": conventions()}
    visual_spec = None
    for model in MODELS:
        xml = src.model(model)
        root = ET.parse(xml).getroot()
        coll = {g.get("mesh") for g in root.iter("geom") if g.get("type") == "mesh" and g.get("contype") != "0"}
        hulls = write_hulls(xml, src.meshes, BUNDLE / "meshes")
        for mode in MODES:
            text, visual = strip_and_root(xml, mode, coll, hulls)
            (BUNDLE / "models" / f"{model}_{mode}.xml").write_text(text)
            visual_spec = visual_spec or visual
        legs = list(dict.fromkeys(n[0] for n in robot["conventions"]["gait_motor_order"]))  # ['l', 'r']
        robot["models"][model] = desc = robot_description(src, model, legs)
        desc["collision_meshes"] = sorted({h["file"] for h in hulls.values()})
        print(f"{model}: {len(desc['dofs'])} joints, {len(desc['tendons'])} tendons, {desc['mass']:.2f} kg")
    (BUNDLE / "robot.json").write_text(json.dumps(robot, indent=1))
    build_visual(src, visual_spec, a.cell)

    import gaits
    tables = {k: json.loads(json.dumps(g, default=list)) for k, g in gaits.GAITS.items()}
    (BUNDLE / "gaits.json").write_text(json.dumps({"source": "experiments/hwv1_motion_prior/gaits.py", "gaits": tables}))
    print(f"gaits: {len(tables)}")

    from recordings import export_rollouts
    export_rollouts(src)

    if not a.skip_reference:
        from reference import write_reference
        for mode, seconds in REFERENCE_RUNS.items():
            write_reference(src, gaits.GAITS[REFERENCE_GAIT], REFERENCE_GAIT, mode, seconds)

    m = stamp(BUNDLE, src)
    print(f"manifest: {len(m['files'])} files, forrest {str(m['sources']['forrest']['commit'])[:7]} "
          f"/ forrest-mujoco {str(m['sources']['forrest-mujoco']['commit'])[:7]}")


if __name__ == "__main__":
    main()
