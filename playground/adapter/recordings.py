"""Shared recording format for the playground (bundle/recordings/*.json + index.json) and live policy recorder.

A recording is a motion the playground can WATCH (exact replay of the recorded state) or REPLAY (feed its
motor targets into the playground physics). Joints are stored by MuJoCo joint name, so recordings made on
the free-body model and on the planar model load into any playground setup.

    {"format": "forrest-playground-recording/1", "title", "kind", "provenance": {...},
     "dt": s, "time": [...], "base": {"x": [...], "z": [...], "pitch": [...]},   # z = height above floor
     "joints": {name: [...rad...]}, "targets": {name: [...rad...]} (the 8 motors, optional),
     "contact": [[left, right], ...] (0/1, optional), "vx": [...] (optional),
     "helpers": {"speed_force_N": [...], "pitch_torque_Nm": [...], "body_weight_N": float, "settings": {...}} (optional)}

CLI usage (record any trained policy from `policies/` or `mujoco/policies/` into `bundle/recordings/`):

    python playground/adapter/recordings.py mujoco/policies/robust_v1 --speed 2.5 --seconds 8
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # adapter modules, also under python -I

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from gait_player import NAMES
from sources import BUNDLE, DEFAULT_ROLLOUTS, Sources, locate, repo_rel, use_imports

FORMAT = "forrest-playground-recording/1"
INDEX_FORMAT = "forrest-playground-recording-index/1"


def _round_list(a, nd: int = 4) -> list[float]:
    return [round(float(x), nd) for x in np.asarray(a).reshape(-1)]


def pitch_from_quat(q) -> float:
    w, x, y, z = q
    return math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))


def sanitize_stem(name: str) -> str:
    clean = re.sub(r"[^\w.-]+", "_", name).strip("._")
    if not clean:
        raise ValueError(f"invalid recording name: {name!r}")
    return clean


def validate_recording(rec: dict, label: str = "recording") -> None:
    """Validate required fields and matching frame lengths for `forrest-playground-recording/1`."""
    if rec.get("format") != FORMAT:
        raise ValueError(f"{label}: expected format {FORMAT!r}, got {rec.get('format')!r}")
    for key in ("title", "kind", "time", "base", "joints"):
        if key not in rec:
            raise ValueError(f"{label}: missing required field {key!r}")
    time_arr = rec["time"]
    if not isinstance(time_arr, list) or not time_arr:
        raise ValueError(f"{label}: 'time' must be a non-empty list")
    n = len(time_arr)
    base = rec["base"]
    if not isinstance(base, dict) or not all(k in base for k in ("x", "z", "pitch")):
        raise ValueError(f"{label}: 'base' must contain x, z, pitch")
    for k in ("x", "z", "pitch"):
        if len(base[k]) != n:
            raise ValueError(f"{label}: base.{k} length {len(base[k])} != time length {n}")
    if not isinstance(rec["joints"], dict):
        raise ValueError(f"{label}: 'joints' must be a dict")
    for jn, vals in rec["joints"].items():
        if len(vals) != n:
            raise ValueError(f"{label}: joints[{jn!r}] length {len(vals)} != time length {n}")


def write_recording(
    stem: str,
    *,
    title: str,
    kind: str,
    provenance: dict,
    time,
    base_x,
    base_z,
    pitch,
    joints: dict,
    targets: dict | None = None,
    contact=None,
    vx=None,
    helpers: dict | None = None,
    bundle_dir: Path = BUNDLE,
) -> Path:
    stem = sanitize_stem(stem)
    out_dir = bundle_dir / "recordings"
    out_dir.mkdir(parents=True, exist_ok=True)
    time = np.asarray(time, float)
    rec = {
        "format": FORMAT,
        "title": title,
        "kind": kind,
        "provenance": provenance,
        "dt": float(np.median(np.diff(time))) if len(time) > 1 else 0.0,
        "time": _round_list(time, 4),
        "base": {"x": _round_list(base_x), "z": _round_list(base_z), "pitch": _round_list(pitch)},
        "joints": {n: _round_list(v) for n, v in joints.items()},
    }
    if targets:
        rec["targets"] = {n: _round_list(v) for n, v in targets.items()}
    if contact is not None:
        rec["contact"] = np.asarray(contact).astype(int).tolist()
    if vx is not None:
        rec["vx"] = _round_list(vx, 3)
    if helpers:
        # rig helpers (run_on_warpsim.py --helpers): soft speed / pitch links whose force the gait should not need
        rec["helpers"] = {k: (_round_list(v, 2) if isinstance(v, (list, np.ndarray)) else v) for k, v in helpers.items()}
    path = out_dir / f"{stem}.json"
    path.write_text(json.dumps(rec, separators=(",", ":")))
    index_add(stem, rec, bundle_dir=bundle_dir)
    return path


def index_add(stem: str, rec: dict, *, bundle_dir: Path = BUNDLE) -> Path:
    out_dir = bundle_dir / "recordings"
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = out_dir / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"format": INDEX_FORMAT, "recordings": []}
    idx["format"] = INDEX_FORMAT
    idx["recordings"] = [r for r in idx["recordings"] if r["file"] != f"{stem}.json"]
    t = rec["time"]
    idx["recordings"].append(
        {
            "file": f"{stem}.json",
            "title": rec["title"],
            "kind": rec["kind"],
            "seconds": t[-1] - t[0] if t else 0,
            "has_targets": "targets" in rec,
            "note": rec.get("provenance", {}).get("note", ""),
        }
    )
    idx["recordings"].sort(key=lambda r: (r["kind"], r["title"]))
    idx_path.write_text(json.dumps(idx, indent=1))
    return idx_path


# ---------------------------------------------------------------- live policy rollouts from policies/ or mujoco/policies/


def record_policy(
    policy_path: Path,
    *,
    speed: float = 2.5,
    seconds: float = 6.0,
    stem: str | None = None,
    bundle_dir: Path = BUNDLE,
    src: Sources | None = None,
) -> Path | None:
    """Roll out a trained policy deterministically on CPU ForrestEnv and save a playground recording."""
    import torch

    import mujoco
    from forrest_mujoco.rl.checkpoint import find_checkpoint, load_actor, load_env_cfg
    from forrest_mujoco.rl.env import ForrestEnv, _yaw

    ckpt = find_checkpoint(str(policy_path))
    run_dir = ckpt.parent
    cfg, _ = load_env_cfg(run_dir)
    cfg.num_envs, cfg.obs_noise, cfg.curriculum = 1, False, False
    cfg.base_com_range = (0.0, 0.0, 0.0)
    cfg.sim2real_spread = 0.0  # expected robot: means of sim2real distributions
    cfg.lin_vel_x, cfg.lin_vel_y, cfg.rel_standing_envs = (speed, speed), (0.0, 0.0), 0.0
    cfg.episode_length_s = max(cfg.episode_length_s, seconds + 1.0)

    env = ForrestEnv(cfg, device="cpu")
    env.sim.qpos[:, 0:2] = 0.0
    env.sim.qpos[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    env.sim.forward()
    env.prev_foot_pos[:] = env.sim.xpos[:, env.foot_body]
    env.liftoff_pos[:] = env.prev_foot_pos
    env.heading_target[:] = 0.0
    env.obs = env._observations()

    m = env.sim.mjm
    ctrl_ids = [
        next(
            a
            for a in range(m.nu)
            if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a, 0] == m.joint(n).id
        )
        for n in NAMES
    ]
    obs0 = env.get_observations()["policy"]
    net = load_actor(ckpt, obs0.shape[-1], len(env.act_ids)).to("cpu")

    obs = env.get_observations()
    times, qs, tgts, contacts, speeds = [], [], [], [], []
    terminated = False
    steps = int(round(seconds / env.dt))
    with torch.inference_mode():
        for k in range(steps):
            action = net(obs["policy"])
            obs, _, done, _ = env.step(action)
            if bool(done[0]):
                terminated = True
                break
            feet, _ = env._foot_contacts()
            q = env.sim.qpos[0].cpu().numpy().copy()
            v = env.sim.qvel[0].cpu().numpy().copy()
            yaw = float(_yaw(env.sim.qpos[:1, 3:7])[0])
            times.append((k + 1) * env.dt)
            qs.append(q)
            tgts.append(env.sim.ctrl[0, ctrl_ids].cpu().numpy().copy())
            contacts.append(feet[0].cpu().numpy().astype(int).copy())
            speeds.append(math.cos(yaw) * float(v[0]) + math.sin(yaw) * float(v[1]))

    if not qs:
        print(f"skip {run_dir.name}: terminated on step 0 at speed {speed:g} m/s")
        return None

    q_arr = np.asarray(qs, float)
    tgt_arr = np.asarray(tgts, float)
    t_arr = np.asarray(times, float)
    vx_arr = np.asarray(speeds, float)

    # Forward distance along the robot's heading (policies can drift in yaw; the playground side view is 2D)
    yaw_arr = np.arctan2(
        2 * (q_arr[:, 3] * q_arr[:, 6] + q_arr[:, 4] * q_arr[:, 5]),
        1 - 2 * (q_arr[:, 5] ** 2 + q_arr[:, 6] ** 2),
    )
    dxy = np.diff(q_arr[:, :2], axis=0, prepend=q_arr[:1, :2])
    along = np.cumsum(dxy[:, 0] * np.cos(yaw_arr) + dxy[:, 1] * np.sin(yaw_arr))

    jnames = [m.joint(j).name for j in range(m.njnt)]
    joints = {n: q_arr[:, m.jnt_qposadr[j]] for j, n in enumerate(jnames) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE}
    motor = getattr(cfg, "motor_model", "isaac")
    manifest_path = run_dir / "params" / "manifest.json"
    pol_name = run_dir.name
    if manifest_path.is_file():
        try:
            pol_name = json.loads(manifest_path.read_text(encoding="utf-8")).get("name") or pol_name
        except (OSError, json.JSONDecodeError):
            pass
    rec_stem = stem or f"{pol_name}_v{speed:g}_{motor}"
    after2 = vx_arr[t_arr >= 2.0]
    mean_v = float(np.mean(after2)) if len(after2) else float(np.mean(vx_arr))
    ended = "fell at" if terminated else "ran"
    src_root = (src or locate()).monorepo
    prov = {
        "source": repo_rel(run_dir, src_root),
        "policy": pol_name,
        "checkpoint": ckpt.name,
        "model": str(cfg.model),
        "speed_cmd": speed,
        "motor_model": motor,
        "note": (
            f"free body, {ended} {t_arr[-1]:.1f} s; mean speed after 2 s "
            f"{mean_v:.2f} m/s along its heading. Lateral, roll and yaw are not shown in the playground."
        ),
    }
    path = write_recording(
        rec_stem,
        title=f"{pol_name} at {speed:g} m/s command ({motor} motors)",
        kind="RL policy (recorded)",
        provenance=prov,
        time=t_arr,
        base_x=along,
        base_z=q_arr[:, 2] - env.floor_z,
        pitch=[pitch_from_quat(r[3:7]) for r in q_arr],
        joints=joints,
        targets={n: tgt_arr[:, i] for i, n in enumerate(NAMES)},
        contact=contacts,
        vx=vx_arr,
        bundle_dir=bundle_dir,
    )
    print(f"wrote {path.name} ({len(t_arr)} frames, {path.stat().st_size / 1e3:.0f} kB, mean {mean_v:.2f} m/s)")
    return path


def export_rollouts(
    src: Sources,
    specs: list[tuple[str, float, float]] = DEFAULT_ROLLOUTS,
    *,
    bundle_dir: Path = BUNDLE,
) -> None:
    """Roll out committed monorepo policies (`policies/*` or `mujoco/policies/*`) into `bundle/recordings/`."""
    for pol_name, speed, seconds in specs:
        pdir = src.find_policy(pol_name)
        if pdir is None:
            print(f"skip {pol_name}: not found in {src.policy_dirs}")
            continue
        record_policy(pdir, speed=speed, seconds=seconds, bundle_dir=bundle_dir, src=src)


def main() -> None:
    from manifest import update_manifest_files

    ap = argparse.ArgumentParser(description="Record a trained Forrest policy into bundle/recordings/.")
    ap.add_argument("policy", type=Path, help="policy folder (e.g. mujoco/policies/robust_v1) or checkpoint file")
    ap.add_argument("--speed", type=float, default=2.5, help="commanded forward speed [m/s]")
    ap.add_argument("--seconds", type=float, default=8.0, help="rollout duration [s]")
    ap.add_argument("--name", default=None, help="output recording stem")
    args = ap.parse_args()

    src = locate()
    use_imports(src)
    path = record_policy(args.policy.resolve(), speed=args.speed, seconds=args.seconds, stem=args.name, src=src)
    if path is not None:
        update_manifest_files(
            BUNDLE,
            [path, BUNDLE / "recordings" / "index.json"],
            notes={f"recordings/{path.name}": f"recorded from {repo_rel(args.policy, src.monorepo)}"},
        )


if __name__ == "__main__":
    main()
