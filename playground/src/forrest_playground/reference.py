"""WarpSim reference traces for checking the browser JS physics port (written to `bundle/reference/`)."""

from __future__ import annotations

import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from forrest_playground.gait_player import KeyframeGait, apply_launch
from forrest_playground.model_export import actuator_ids_for_joints, replace_root_for_mode
from forrest_playground.sources import BUNDLE, Sources

# About 1.5x the measured float32 (WarpSim) vs float64 (WASM) baseline across both 20 mm (proposed) and 40 mm (hardware) toe pulleys.
TOLERANCE = {
    "hung": {"joint_deg": 4.0, "toe_deg": 8.0, "tendon_mm": 7.0, "switch_agree": 0.98},
    "planar": {"joint_deg": 2.5, "toe_deg": 15.0, "tendon_mm": 11.0, "base_mm": 5.0, "switch_agree": 0.97},
}


def write_reference(
    src: Sources,
    gait: dict,
    gait_name: str,
    mode: str,
    seconds: float,
    model_name: str | None = None,
    *,
    bundle_dir: Path = BUNDLE,
) -> None:
    import numpy as np
    import torch
    from forrest_mujoco.rl.env import EnvCfg
    from forrest_mujoco.sim.warp_sim import WarpSim

    robot = json.loads((bundle_dir / "robot.json").read_text(encoding="utf-8"))
    model_name = model_name or robot.get("default_model") or next(iter(robot["models"]))
    plant, conv = robot["models"][model_name], robot["conventions"]
    entry = src.entry(model_name)
    # Run WarpSim on the upstream MJCF + original decimated meshes (not the exported hull XML),
    # so `parity.mjs` validates both the JS physics port and the convex-hull / XML export step.
    root = ET.parse(entry.xml).getroot()
    root.find("compiler").set("meshdir", str(entry.meshes))
    replace_root_for_mode(root, mode)
    with tempfile.TemporaryDirectory(prefix="forrest_ref_") as tmp_dir:
        tmp = Path(tmp_dir) / f"{model_name}_{mode}.xml"
        tmp.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
        sim = WarpSim(
            1,
            model_path=tmp,
            profile=entry.profile,
            substeps=1,
            device="cpu",
            use_graph=False,
            motor_model=plant.get("motor_model", "hardware_v1"),
            njmax=EnvCfg().njmax,
        )
    m = sim.mjm
    jn = [m.joint(j).name for j in range(m.njnt)]
    q = m.qpos0.copy()
    for j, n in enumerate(jn):
        if n in ("base_tx", "base_ry"):
            q[m.jnt_qposadr[j]] = 0.0
        elif n == "base_tz":
            q[m.jnt_qposadr[j]] = plant["base_z0"]
        else:
            q[m.jnt_qposadr[j]] = plant["init_qpos"][n]
    sim.qpos[:] = torch.tensor(q[None], dtype=torch.float32)
    sim.qvel.zero_()

    class _Shim:
        def __init__(self, s):
            self.sim = s

        def vx(self) -> float:
            if mode == "hung":
                return 0.0
            return float(self.sim.qvel.numpy()[0, m.joint("base_tx").dofadr[0]])

    kg = KeyframeGait(_Shim(sim), gait)
    apply_launch(sim, m, kg, gait, mode)

    names = conv["gait_motor_order"]
    ctrl_ids = actuator_ids_for_joints(m, names)
    q_cur = sim.qpos.numpy()[0]
    ctrl = np.zeros(m.nu)
    for i, n in zip(ctrl_ids, names):
        ctrl[i] = q_cur[m.joint(n).qposadr[0]]
    sim.ctrl[:] = torch.tensor(ctrl[None], dtype=torch.float32)
    sim.forward()

    tn = [m.tendon(t).name for t in range(m.ntendon)]
    rec = {"time": [], "qpos": [], "ten_length": [], "state": []}
    h = float(m.opt.timestep)
    sub = conv["control_substeps"]
    for _ in range(round(seconds / (sub * h))):
        t = float(sim.time.numpy()[0])
        tgt = kg.targets(t)
        c = sim.ctrl.numpy().copy()
        c[0, ctrl_ids] = tgt
        sim.ctrl[:] = torch.tensor(c)
        for _ in range(sub):
            sim.step()
        rec["time"].append(float(sim.time.numpy()[0]))
        rec["qpos"].append(sim.qpos.numpy()[0].astype(float).round(6).tolist())
        rec["ten_length"].append(sim.ten_length.numpy()[0].astype(float).round(6).tolist())
        rec["state"].append(sim.tendon_state.numpy()[0].tolist())
    out = {
        "model": model_name,
        "gait": gait_name,
        "gait_table": json.loads(json.dumps(gait, default=list)),
        "mode": mode,
        "seconds": seconds,
        "tolerance": TOLERANCE[mode],
        "joint_qposadr": {n: int(m.jnt_qposadr[j]) for j, n in enumerate(jn)},
        "tendons": tn,
        "switch_names": sim.switch_names,
        **rec,
    }
    (bundle_dir / "reference").mkdir(exist_ok=True)
    (bundle_dir / "reference" / f"{model_name}_{gait_name}_{mode}.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"reference: {model_name}/{gait_name} {mode} {seconds:g} s ({len(rec['time'])} samples)")
