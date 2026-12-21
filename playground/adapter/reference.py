"""WarpSim reference traces for checking the website's JS port (written to bundle/reference/).

The website re-implements parts of `forrest_mujoco` in JavaScript (tendon switch, hardware_v1 motors) and
the keyframe gait player (`gait_player.py`). These traces are what the same gait does on WarpSim with the
bundle's own model files; `web/tests/parity.mjs` replays them in the browser physics and fails if the port
drifts. Rebuilt with every bundle, so an upstream change (e.g. a new motor model) shows up as a failing
parity test until the port follows.
"""

from __future__ import annotations

import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from sources import BUNDLE

# About 1.5x the agreement measured at baseline (float32 WarpSim vs float64 WASM; the bistable toe is the most
# sensitive joint). A broken port is off by tens of degrees, so these still catch real drift.
TOLERANCE = {
    "hung": {"joint_deg": 2.5, "toe_deg": 8.0, "tendon_mm": 4.0, "switch_agree": 0.98},
    "planar": {"joint_deg": 2.5, "toe_deg": 13.0, "tendon_mm": 8.0, "switch_agree": 0.97},
}


def write_reference(
    src,
    gait: dict,
    gait_name: str,
    mode: str,
    seconds: float,
    model_name: str | None = None,
    *,
    bundle_dir: Path = BUNDLE,
) -> None:
    import torch
    from gait_player import KeyframeGait, sample

    from forrest_mujoco.rl.env import EnvCfg
    from forrest_mujoco.sim.warp_sim import WarpSim

    robot = json.loads((bundle_dir / "robot.json").read_text())
    model_name = model_name or robot.get("default_model") or next(iter(robot["models"]))
    plant, conv = robot["models"][model_name], robot["conventions"]
    root = ET.parse(bundle_dir / "models" / f"{model_name}_{mode}.xml").getroot()
    root.find("compiler").set("meshdir", str(bundle_dir / "meshes"))
    with tempfile.TemporaryDirectory(prefix="forrest_ref_") as tmp_dir:
        tmp = Path(tmp_dir) / f"{model_name}_{mode}.xml"
        tmp.write_text(ET.tostring(root, encoding="unicode"))
        sim = WarpSim(
            1,
            model_path=tmp,
            profile=src.profile(model_name),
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

    class Shim:
        nworld = 1

        def __init__(self, s):
            self.sim = s

        def vx(self):
            if mode == "hung":
                return np.array([0.0])
            return np.array([float(self.sim.qvel.numpy()[0, m.joint("base_tx").dofadr[0]])])

    g = gait
    kg = KeyframeGait(Shim(sim), g)  # sets hip_kd_scale on sim.hw_kd
    names = conv["gait_motor_order"]
    ctrl_ids = [next(i for i in range(m.nu) if m.actuator_trnid[i, 0] == m.joint(n).id) for n in names]
    vel = np.zeros(m.nv)
    L = g.get("launch")
    if L:
        kg.phase, kg.launched = L["phase0"], True
        if L.get("set_pose", True):
            for leg, s_ in ((0, "l"), (1, "r")):
                ph = L["phase0"] + 0.5 * leg
                R, sp = plant["roles"][s_], plant["spool"][s_]
                q[m.joint(R["hip"]).qposadr[0]] = sample(kg.c_hip, ph)[0]
                w = sample(kg.c_winch, ph)[0]
                q[m.joint(R["winch"]).qposadr[0]] = w
                q[m.joint(sp["slide"]).qposadr[0]] = sp["c0"] + sp["c1"] * w
        if mode != "hung":
            q[m.joint("base_tz").qposadr[0]] += L.get("dz", 0.0)
            vel[m.joint("base_tx").dofadr[0]] = L["vx"]
    sim.qpos[:] = torch.tensor(q[None], dtype=torch.float32)
    sim.qvel[:] = torch.tensor(vel[None], dtype=torch.float32)
    ctrl = np.zeros(m.nu)
    for i, n in zip(ctrl_ids, names):
        ctrl[i] = q[m.joint(n).qposadr[0]]
    sim.ctrl[:] = torch.tensor(ctrl[None], dtype=torch.float32)
    sim.forward()

    tn = [m.tendon(t).name for t in range(m.ntendon)]
    rec = {"time": [], "qpos": [], "ten_length": [], "state": []}
    h = float(m.opt.timestep)
    sub = conv["control_substeps"]
    for _ in range(int(round(seconds / (sub * h)))):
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
    (bundle_dir / "reference" / f"{gait_name}_{mode}.json").write_text(json.dumps(out))
    print(f"reference: {model_name}/{gait_name} {mode} {seconds:g} s ({len(rec['time'])} samples)")
