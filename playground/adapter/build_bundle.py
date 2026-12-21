"""Builds playground/bundle/ (everything the website loads) from the Forrest monorepo.

    python playground/adapter/build_bundle.py

Builds into a staging directory first and syncs cleanly into `playground/bundle/` on success (preserving
the `bundle/` directory inode so a running Vite dev server doesn't lose its `publicDir` watcher, and never
leaving a half-wiped bundle on error).

Steps:
  1. models/<model>_<setup>.xml + meshes/hull_*.stl   browser physics models (model_export.py)
  2. robot.json                                       every robot fact the website uses, read from mujoco/
  3. visual.bin / visual.json                         CAD meshes per model (deduplicated by source file & scale)
  4. gaits.json                                       built-in gait fixtures + optional motion_priors/gaits/*.json
  5. recordings/                                      live policy rollouts from policies/ or mujoco/policies/
  6. reference/                                       WarpSim traces the web parity tests compare JS against
  7. manifest.json                                    monorepo commit + file hashes (manifest.py)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # adapter modules, also under python -I

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from gait_player import CTRL_SUB, FALL_CRITERIA, GAIT_DEFAULTS, NAMES, N, validate_gait
from manifest import stamp
from model_export import HUNG_Z, MODES, cluster, read_stl, strip_and_root, write_hulls
from sources import BUNDLE, PLAYGROUND, ModelEntry, Sources, locate, repo_rel, use_imports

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
MOTOR_MODEL = "hardware_v1"


def robot_description(src: Sources, entry: ModelEntry, leg_order: list) -> dict:
    """leg_order: sides in gait leg order (leg 0, leg 1), from gait_player.NAMES (left first)."""
    import mujoco
    from forrest_mujoco.sim import motors as M
    from forrest_mujoco.sim.start_pose import isaac_init_qpos
    from forrest_mujoco.sim.tendon_switch import SIDES
    from forrest_mujoco.sim.warp_sim import WarpSim

    # WarpSim on the free model with the real meshes: exactly what training and simulations run.
    root = ET.parse(entry.xml).getroot()
    root.find("compiler").set("meshdir", str(entry.meshes))
    with tempfile.TemporaryDirectory(prefix="forrest_desc_") as tmp_dir:
        tmp = Path(tmp_dir) / f"{entry.id}.xml"
        tmp.write_text(ET.tostring(root, encoding="unicode"))
        sim = WarpSim(
            1,
            model_path=tmp,
            profile=entry.profile,
            substeps=1,
            device="cpu",
            use_graph=False,
            motor_model=MOTOR_MODEL,
        )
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
            side = side_of_body(m.geom_bodyid[g])
            if side in feet:
                feet[side].append(name(GO, g))
    free = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    base_body = name(BO, m.jnt_bodyid[free])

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
    return {
        "label": entry.label,
        "source_model": repo_rel(entry.xml, src.monorepo),
        "profile": repo_rel(entry.profile, src.monorepo),
        "motor_model": MOTOR_MODEL,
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
    """Load and validate gait JSON files from `playground/adapter/gaits/`, `motion_priors/gaits/`, and `--gaits-dir`."""
    dirs = [(src.gaits, True)]
    if src.motion_priors_gaits.is_dir():
        dirs.append((src.motion_priors_gaits, False))
    for d in extra_dirs or []:
        dirs.append((d.resolve(), False))
    tables: dict[str, dict] = {}
    sources_used: list[str] = []
    for d, is_builtin in dirs:
        if not d.is_dir():
            continue
        files = sorted(d.glob("*.json"))
        if files:
            sources_used.append(repo_rel(d, src.monorepo))
        for f in files:
            data = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("HYPOTHETICAL_overrides"):
                print(f"note: skipping hypothetical gait export {f.name} (contains HYPOTHETICAL_overrides)")
                continue
            loaded: dict[str, dict] = {}
            if isinstance(data, dict) and "gaits" in data and isinstance(data["gaits"], dict):
                loaded = data["gaits"]
            elif isinstance(data, dict) and "gait" in data and isinstance(data["gait"], dict):
                loaded = {f.stem: data["gait"]}
            elif isinstance(data, dict):
                loaded = {f.stem: data}
            for gname, gdata in loaded.items():
                if not is_builtin and gname == REFERENCE_GAIT and REFERENCE_GAIT in tables:
                    print(f"note: ignoring external override of built-in reference gait {REFERENCE_GAIT!r} in {f.name}")
                    continue
                validate_gait(gdata, label=f"{f.name}:{gname}")
                tables[gname] = gdata
    if REFERENCE_GAIT not in tables:
        sys.exit(f"required reference gait {REFERENCE_GAIT!r} not found in {src.gaits}")
    return tables, sources_used


def build_visual(visual_by_model: dict[str, tuple[Path, list[dict]]], default_model: str, cell: float, bundle_dir: Path):
    """Build `visual.bin` + `visual.json` with per-model geom lists and deduplicated vertex-clustered meshes."""
    meshes: dict[str, dict] = {}
    key_to_id: dict[tuple[str, tuple[float, ...]], str] = {}
    blobs: list[bytes] = []
    off = 0
    geoms_by_model: dict[str, list[dict]] = {}

    for model_id, (mesh_dir, spec) in visual_by_model.items():
        out_geoms = []
        for v in spec:
            stl_path = (mesh_dir / v["file"]).resolve()
            file_hash = hashlib.sha256(stl_path.read_bytes()).hexdigest()[:10]
            dedup_key = (file_hash, tuple(v["scale"]))
            mesh_key = key_to_id.get(dedup_key)
            if mesh_key is None:
                mesh_key = v["mesh"] if v["mesh"] not in meshes else f"{v['mesh']}_{file_hash[:6]}"
                tris = read_stl(stl_path) * np.array(v["scale"])
                pos, idx = cluster(tris, cell)
                meshes[mesh_key] = {"offset": off, "nv": len(pos), "nt": len(idx), "src_tris": len(tris)}
                b = pos.tobytes() + idx.tobytes()
                blobs.append(b)
                off += len(b)
                key_to_id[dedup_key] = mesh_key
            out_geoms.append({**v, "mesh": mesh_key})
        geoms_by_model[model_id] = out_geoms

    (bundle_dir / "visual.bin").write_bytes(b"".join(blobs))
    (bundle_dir / "visual.json").write_text(
        json.dumps(
            {
                "cell_m": cell,
                "meshes": meshes,
                "geoms": geoms_by_model[default_model],
                "geoms_by_model": geoms_by_model,
            },
            indent=1,
        )
    )
    print(f"visual: {len(meshes)} meshes, {off / 1e6:.1f} MB")


def _sync_staging_to_bundle(staging: Path, target: Path) -> None:
    """Replace `target` contents from `staging` while preserving `target`'s directory inode for Vite `publicDir`."""
    target.mkdir(parents=True, exist_ok=True)
    for child in list(target.iterdir()):
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    for child in staging.iterdir():
        shutil.move(str(child), str(target / child.name))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=float, default=2.5e-3, help="visual mesh clustering cell, m")
    ap.add_argument("--skip-reference", action="store_true", help="skip WarpSim parity traces (faster)")
    ap.add_argument("--skip-recordings", action="store_true", help="skip rolling out committed policies (faster)")
    ap.add_argument("--gaits-dir", type=Path, action="append", default=[], help="extra folder of gait JSON files to include")
    a = ap.parse_args()
    src = locate()
    use_imports(src)

    staging = Path(tempfile.mkdtemp(prefix=".bundle_stage_", dir=PLAYGROUND))
    try:
        (staging / "models").mkdir(parents=True)
        (staging / "meshes").mkdir()

        entries = src.discover_models()
        default_model = entries[0].id
        robot = {"schema": "forrest-playground-robot/1", "default_model": default_model, "models": {}, "conventions": conventions()}
        visual_by_model: dict[str, tuple[Path, list[dict]]] = {}
        for entry in entries:
            xml = entry.xml
            root = ET.parse(xml).getroot()
            coll = {g.get("mesh") for g in root.iter("geom") if g.get("type") == "mesh" and g.get("contype") != "0"}
            hulls = write_hulls(xml, entry.meshes, staging / "meshes")
            visual_spec = None
            for mode in MODES:
                text, visual = strip_and_root(xml, mode, coll, hulls)
                (staging / "models" / f"{entry.id}_{mode}.xml").write_text(text)
                visual_spec = visual_spec or visual
            visual_by_model[entry.id] = (entry.meshes, visual_spec or [])
            legs = list(dict.fromkeys(n[0] for n in robot["conventions"]["gait_motor_order"]))  # ['l', 'r']
            robot["models"][entry.id] = desc = robot_description(src, entry, legs)
            desc["collision_meshes"] = sorted({h["file"] for h in hulls.values()})
            print(f"{entry.id} ({entry.label}): {len(desc['dofs'])} joints, {len(desc['tendons'])} tendons, {desc['mass']:.2f} kg")
        (staging / "robot.json").write_text(json.dumps(robot, indent=1))
        build_visual(visual_by_model, default_model, a.cell, staging)

        tables, gait_sources = load_gaits(src, a.gaits_dir)
        (staging / "gaits.json").write_text(json.dumps({"source": ", ".join(gait_sources), "gaits": tables}))
        print(f"gaits: {len(tables)} ({', '.join(sorted(tables))})")

        if not a.skip_recordings:
            from recordings import export_rollouts

            export_rollouts(src, bundle_dir=staging)

        if not a.skip_reference:
            from reference import write_reference

            for mode, seconds in REFERENCE_RUNS.items():
                write_reference(src, tables[REFERENCE_GAIT], REFERENCE_GAIT, mode, seconds, model_name=default_model, bundle_dir=staging)

        m = stamp(staging, src)
        _sync_staging_to_bundle(staging, BUNDLE)
        print(f"manifest: {len(m['files'])} files, monorepo {str(m['sources']['monorepo']['commit'])[:7]}")
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
