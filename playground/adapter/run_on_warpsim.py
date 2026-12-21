"""Plays a gait exported from the playground on WarpSim (CPU) and writes the result back as a playground recording,
so the browser can show exactly what WarpSim did.

    python playground/adapter/run_on_warpsim.py forrest_gait_v5e_edit.json [--seconds 8] [--mode planar|pitch] [--support]

Uses `warpsim_rig.Plant` (WarpSim from `mujoco/`, hardware_v1 motors, planar or pitch assistance) and
`gait_player.KeyframeGait`, at 100 Hz targets / 2 ms physics.

- `--support` applies the exported support from above (the playground's gantry: 20 kN/m, 1800 N s/m, upward
  only) as a vertical force on the base. Without it the run is unassisted (apart from the planar/pitch lock).
- HYPOTHETICAL tendon changes in the export (rest length, stiffness) are applied through WarpSim's own
  `per_world` tendon views, and the result is titled HYPOTHETICAL. Virtual pulls have no WarpSim equivalent:
  the script stops unless `--ignore-pull` is given.
- Manual motor overrides in the export are not replayed (only the gait tables are); they are listed.
- `--helpers V` (pitch setup only): two SOFT, MEASURED links instead of locks.
  Speed: F = kx (x0 + V t - x) + dx (V - vx_lp); pitch: tau = kp (lean - pitch_lp) - dp pitchrate_lp, with
  the feedback low-passed over `--lp` s so swings inside a stride stay real and only slow drift is corrected.
  No vertical help. Both are written into the recording ("helpers") and shown in the Rig helpers chart.
No training, no weights; writes bundle/recordings/ and updates bundle/manifest.json incrementally.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gait_player import CTRL_SUB, FALL_CRITERIA, NAMES, validate_gait
from manifest import update_manifest_files
from recordings import sanitize_stem, write_recording
from sources import BUNDLE, locate, repo_rel, use_imports


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--mode", default=None, choices=["planar", "pitch"], help="default: the export's setup")
    ap.add_argument("--support", action="store_true", help="apply the exported support from above")
    ap.add_argument("--ignore-pull", action="store_true")
    ap.add_argument("--name", default=None)
    ap.add_argument("--helpers", type=float, default=None, metavar="V", help="soft speed/pitch helpers at speed V (pitch setup)")
    ap.add_argument("--lean", type=float, default=None, help="pitch helper target (default: pitch after launch)")
    ap.add_argument("--kx", type=float, default=600.0)
    ap.add_argument("--dx", type=float, default=300.0)
    ap.add_argument("--kp", type=float, default=150.0)
    ap.add_argument("--dp", type=float, default=30.0)
    ap.add_argument("--lp", type=float, default=0.3)
    a = ap.parse_args()
    a.export = a.export.resolve()
    src = locate()
    use_imports(src)

    ex = json.loads(a.export.read_text(encoding="utf-8"))
    gait = ex.get("gait", ex)
    validate_gait(gait, label=a.export.name)
    meta = ex.get("playground", {})
    mode = a.mode or (meta.get("setup") if meta.get("setup") in ("planar", "pitch") else "planar")
    if a.helpers is not None and mode != "pitch":
        sys.exit("--helpers needs --mode pitch (the speed/pitch rig leaves the torso free in pitch)")
    model = meta.get("model") or src.discover_models()[0].id
    hyp = ex.get("HYPOTHETICAL_overrides") or {}
    if any(v.get("pull") for v in hyp.values()) and not a.ignore_pull:
        sys.exit("The export uses a virtual tendon pull, which WarpSim cannot apply. Re-run with --ignore-pull to drop it.")

    import torch
    from warpsim_rig import Multi, Plant, launch

    p = Plant(src, nworld=1, mode=mode, ctrl_substeps=1, model=model, tendon_overrides=hyp or None)
    p.reset()
    M = Multi(p, [gait])
    launch(p, M, [gait])
    m, h = p.m, float(p.m.opt.timestep)
    n_steps = int(a.seconds / (h * CTRL_SUB))
    if n_steps <= 0:
        sys.exit(f"--seconds {a.seconds} is shorter than one control step ({h * CTRL_SUB:.4f} s)")

    zq, zd = m.joint("base_tz").qposadr[0], m.joint("base_tz").dofadr[0]
    sup = meta.get("support") if a.support else None
    hx = None
    if a.helpers is not None:
        qx, ix = m.joint("base_tx").qposadr[0], m.joint("base_tx").dofadr[0]
        qp, ip = m.joint("base_ry").qposadr[0], m.joint("base_ry").dofadr[0]
        q0, v0 = p.sim.qpos.numpy()[0], p.sim.qvel.numpy()[0]
        hx = {
            "x0": float(q0[qx]),
            "vlp": float(v0[ix]),
            "plp": float(q0[qp]),
            "wlp": float(v0[ip]),
            "lean": float(q0[qp]) if a.lean is None else a.lean,
            "al": h / max(a.lp, h),
        }
        t_launch = float(p.sim.time.numpy()[0])
    min_h = float(FALL_CRITERIA["min_base_height_m"])
    max_pitch = float(FALL_CRITERIA["max_pitch_rad"])
    rec = {k: [] for k in ("time", "q", "target", "contact", "vx", "F_speed", "tau_pitch")}
    fail = None
    for _ in range(n_steps):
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
            if hx:
                q, v = p.sim.qpos.numpy()[0], p.sim.qvel.numpy()[0]
                tt = float(p.sim.time.numpy()[0]) - t_launch
                hx["vlp"] += hx["al"] * (float(v[ix]) - hx["vlp"])
                hx["plp"] += hx["al"] * (float(q[qp]) - hx["plp"])
                hx["wlp"] += hx["al"] * (float(v[ip]) - hx["wlp"])
                hx["F"] = a.kx * (hx["x0"] + a.helpers * tt - float(q[qx])) + a.dx * (a.helpers - hx["vlp"])
                hx["tau"] = a.kp * (hx["lean"] - hx["plp"]) - a.dp * hx["wlp"]
                fa = p.sim.qfrc_applied.numpy().copy()
                fa[0, ix], fa[0, ip] = hx["F"], hx["tau"]
                p.sim.qfrc_applied[:] = torch.tensor(fa)
            p.step()
            M.gs[0].contact(p.foot_force[0, :, 2], h)
        hg = float(p.height()[0])
        pt = float(p.pitch()[0])
        if fail is None:
            if p.hit[0] is not None:
                fail = {"time_s": t, "why": "non-foot contact: " + p.hit[0]["geom"]}
            elif hg < min_h:
                fail = {"time_s": t, "why": f"height ({hg:.2f} m < {min_h:.2f} m)"}
            elif mode == "pitch" and abs(pt) > max_pitch:
                fail = {"time_s": t, "why": f"pitch ({pt:.2f} rad > {max_pitch:.2f} rad)"}
            elif not p.alive[0]:
                fail = {"time_s": t, "why": "nonfinite"}
        rec["time"].append(t + h * CTRL_SUB)
        rec["q"].append(p.sim.qpos.numpy()[0].astype(float))
        rec["target"].append(np.asarray(tgt).reshape(-1, 8)[0].astype(float))
        rec["contact"].append((p.foot_force[0, :, 2] > 10).astype(int))
        rec["vx"].append(float(p.vx()[0]))
        rec["F_speed"].append(hx["F"] if hx else 0.0)
        rec["tau_pitch"].append(hx["tau"] if hx else 0.0)
        if fail:
            break
    q = np.array(rec["q"])
    names = [m.joint(j).name for j in range(m.njnt)]
    joints = {n: q[:, m.jnt_qposadr[j]] for j, n in enumerate(names) if n not in ("base_tx", "base_tz", "base_ry")}
    pitch = q[:, m.joint("base_ry").qposadr[0]] if mode == "pitch" else np.zeros(len(q))
    x0 = q[0, m.joint("base_tx").qposadr[0]]
    name = sanitize_stem(a.name or a.export.stem)
    hyp_tag = "HYPOTHETICAL " if hyp else ""
    summary = {
        "seconds": rec["time"][-1],
        "fell": fail,
        "distance_m": float(q[-1, m.joint("base_tx").qposadr[0]] - x0),
        "mode": mode,
        "model": model,
        "support": sup,
        "HYPOTHETICAL_overrides": hyp or None,
        "helpers": None
        if not hx
        else {
            "v": a.helpers,
            "lean": hx["lean"],
            "kx": a.kx,
            "dx": a.dx,
            "kp": a.kp,
            "dp": a.dp,
            "lp_s": a.lp,
            "speed_force_mean_N": float(np.mean(rec["F_speed"])),
            "pitch_torque_mean_Nm": float(np.mean(rec["tau_pitch"])),
        },
        "manual_motors_not_replayed": ex.get("manual_motors_active") or None,
    }
    g_mag = float(np.linalg.norm(m.opt.gravity))
    path = write_recording(
        f"warpsim_{name}",
        title=f"{hyp_tag}WarpSim run of {name} ({mode}{', supported' if sup else ''}{f', rig helpers at {a.helpers:g} m/s' if hx else ''})",
        kind="WarpSim run of an exported gait",
        provenance={
            "export": repo_rel(a.export, src.monorepo),
            "summary": summary,
            "simulator": "WarpSim (forrest-mujoco) CPU, hardware_v1",
            "note": (f"fell at {fail['time_s']:.2f} s ({fail['why']})" if fail else f"ran {summary['seconds']:.1f} s")
            + f", {summary['distance_m']:.2f} m",
        },
        time=rec["time"],
        base_x=q[:, m.joint("base_tx").qposadr[0]] - x0,
        base_z=q[:, zq] - p.floor_z,
        pitch=pitch,
        joints=joints,
        targets={n: np.array(rec["target"])[:, i] for i, n in enumerate(NAMES)},
        contact=rec["contact"],
        vx=rec["vx"],
        helpers=None
        if not hx
        else {
            "speed_force_N": rec["F_speed"],
            "pitch_torque_Nm": rec["tau_pitch"],
            "body_weight_N": float(m.body_mass.sum() * g_mag),
            "settings": summary["helpers"],
        },
    )
    update_manifest_files(
        BUNDLE,
        [path, BUNDLE / "recordings" / "index.json"],
        notes={f"recordings/{path.name}": "added by run_on_warpsim.py"},
    )
    print(json.dumps(summary, indent=1))
    print(f"recording: {path}")


if __name__ == "__main__":
    main()
