"""Plays a gait exported from the playground on Jovan's WarpSim (CPU) and writes the result back as a
playground recording, so the browser can show exactly what WarpSim did.

    python adapter/run_on_warpsim.py forrest_gait_v5e_edit.json [--seconds 8] [--mode planar|pitch] [--support]

Uses experiments/hwv1_motion_prior unchanged: plant.Plant (WarpSim, hardware_v1 motors, planar or pitch
assistance), keyframes.KeyframeGait and run_kf.launch, at 100 Hz targets / 2 ms physics like run_kf.py.

- `--support` applies the exported support from above (the playground's gantry: 20 kN/m, 1800 N s/m, upward
  only) as a vertical force on the base. Without it the run is unassisted (apart from the planar/pitch lock).
- HYPOTHETICAL tendon changes in the export (rest length, stiffness) are applied through WarpSim's own
  `tendon_rest_delta` / `tendon_k_scale`, and the result is titled HYPOTHETICAL. Virtual pulls have no
  WarpSim equivalent: the script stops unless `--ignore-pull` is given.
- Manual motor overrides in the export are not replayed (only the gait tables are); they are listed.
No training, no weights; writes bundle/recordings/ and re-stamps bundle/manifest.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import stamp  # noqa: E402
from recordings import write_recording  # noqa: E402
from sources import BUNDLE, locate, use_imports  # noqa: E402

TENDONS = ("kft", "gst", "dft", "edt1", "edt2")
SWITCH_SUFFIX = ("", "_j5", "_j6")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--mode", default=None, choices=["planar", "pitch"], help="default: the export's setup")
    ap.add_argument("--support", action="store_true", help="apply the exported support from above")
    ap.add_argument("--ignore-pull", action="store_true")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    a.export = a.export.resolve()
    src = locate()
    use_imports(src)

    ex = json.loads(a.export.read_text())
    gait = ex.get("gait", ex)
    meta = ex.get("playground", {})
    mode = a.mode or (meta.get("setup") if meta.get("setup") in ("planar", "pitch") else "planar")
    model = meta.get("model", "proposed")
    hyp = ex.get("HYPOTHETICAL_overrides") or {}
    if any(v.get("pull") for v in hyp.values()) and not a.ignore_pull:
        sys.exit("The export uses a virtual tendon pull, which WarpSim cannot apply. Re-run with --ignore-pull to drop it.")

    import mujoco
    import torch
    from plant import NAMES, Plant
    from run_kf import CTRL_SUB, Multi, launch

    randomize = None
    if hyp:
        import xml.etree.ElementTree as ET  # noqa: F401  (model is built by Plant)
        probe = Plant(nworld=1, mode=mode, ctrl_substeps=1, model=model)
        m0 = probe.m
        ks = np.ones((1, m0.ntendon), np.float32)
        rd = np.zeros((1, m0.ntendon), np.float32)
        for key, ov in hyp.items():
            for suf in SWITCH_SUFFIX:
                tid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_TENDON, key + suf)
                if tid >= 0:
                    ks[0, tid] = ov.get("kScale", 1.0)
                    rd[0, tid] = ov.get("restDelta", 0.0)
        randomize = {"tendon_k_scale": ks, "tendon_rest_delta": rd}
        del probe
    p = Plant(nworld=1, mode=mode, ctrl_substeps=1, model=model, randomize=randomize)
    p.reset()
    M = Multi(p, [gait])
    launch(p, M, [gait])
    m, h = p.m, float(p.m.opt.timestep)
    zq, zd = m.joint("base_tz").qposadr[0], m.joint("base_tz").dofadr[0]
    sup = meta.get("support") if a.support else None
    rec = {k: [] for k in ("time", "q", "target", "contact", "vx")}
    fail = None
    for _ in range(int(a.seconds / (h * CTRL_SUB))):
        t = float(p.sim.time.numpy()[0])
        tgt, _ = M.targets(t)
        p.set_targets(tgt)
        for _ in range(CTRL_SUB):
            if sup and sup.get("fraction", 0) > 0:
                q, v = p.sim.qpos.numpy(), p.sim.qvel.numpy()
                z_ref = p.floor_z + sup["height_above_floor_m"]
                f = max(0.0, 20000 * (z_ref - q[0, zq]) - 1800 * v[0, zd]) * sup["fraction"]
                fa = p.sim.qfrc_applied.numpy().copy()
                fa[0, zd] = f
                p.sim.qfrc_applied[:] = torch.tensor(fa)
            p.step()
            M.gs[0].contact(p.foot_force[0, :, 2], h)
        hg = float(p.height()[0])
        if fail is None and (p.hit[0] is not None or hg < 0.6 or not p.alive[0]):
            fail = {"time_s": t, "why": ("non-foot contact: " + p.hit[0]["geom"]) if p.hit[0] else ("height" if hg < 0.6 else "nonfinite")}
        rec["time"].append(t + h * CTRL_SUB)
        rec["q"].append(p.sim.qpos.numpy()[0].astype(float))
        rec["target"].append(np.asarray(tgt).reshape(-1, 8)[0].astype(float))
        rec["contact"].append((p.foot_force[0, :, 2] > 10).astype(int))
        rec["vx"].append(float(p.vx()[0]))
        if fail:
            break
    q = np.array(rec["q"])
    names = [m.joint(j).name for j in range(m.njnt)]
    joints = {n: q[:, m.jnt_qposadr[j]] for j, n in enumerate(names) if n not in ("base_tx", "base_tz", "base_ry")}
    pitch = q[:, m.joint("base_ry").qposadr[0]] if mode == "pitch" else np.zeros(len(q))
    x0 = q[0, m.joint("base_tx").qposadr[0]]
    name = a.name or a.export.stem
    hyp_tag = "HYPOTHETICAL " if hyp else ""
    summary = {"seconds": rec["time"][-1], "fell": fail, "distance_m": float(q[-1, m.joint("base_tx").qposadr[0]] - x0),
               "mode": mode, "model": model, "support": sup, "HYPOTHETICAL_overrides": hyp or None,
               "manual_motors_not_replayed": ex.get("manual_motors_active") or None}
    path = write_recording(
        f"warpsim_{name}", title=f"{hyp_tag}WarpSim run of {name} ({mode}{', supported' if sup else ''})",
        kind="WarpSim run of an exported gait",
        provenance={"export": str(a.export), "summary": summary, "simulator": "WarpSim (forrest-mujoco) CPU, hardware_v1",
                    "note": (f"fell at {fail['time_s']:.2f} s ({fail['why']})" if fail else f"ran {summary['seconds']:.1f} s")
                    + f", {summary['distance_m']:.2f} m"},
        time=rec["time"], base_x=q[:, m.joint("base_tx").qposadr[0]] - x0, base_z=q[:, zq] - p.floor_z, pitch=pitch,
        joints=joints, targets={n: np.array(rec["target"])[:, i] for i, n in enumerate(NAMES)},
        contact=rec["contact"], vx=rec["vx"])
    old = json.loads((BUNDLE / "manifest.json").read_text()).get("notes", {}) if (BUNDLE / "manifest.json").exists() else {}
    stamp(BUNDLE, src, notes={**old, f"recordings/{path.name}": "added by run_on_warpsim.py"})
    print(json.dumps(summary, indent=1))
    print(f"recording: {path}")


if __name__ == "__main__":
    main()
