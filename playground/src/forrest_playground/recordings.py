"""Shared recording format (`recordings/*.json` + `index.json`) and deterministic RL policy recorder.

forrest-playground-record mujoco/policies/robust_v1 --speed 2.5 --seconds 8
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from forrest_playground.gait_player import NAMES
from forrest_playground.model_export import actuator_ids_for_joints
from forrest_playground.sources import BUNDLE, DEFAULT_ROLLOUTS, USER_RECORDINGS, Sources, locate, repo_rel

FORMAT = "forrest-playground-recording/1"
INDEX_FORMAT = "forrest-playground-recording-index/1"


def _round_list(a, nd: int = 4) -> list[float]:
    return [round(float(x), nd) for x in np.asarray(a).reshape(-1)]


def pitch_from_quat(q) -> float:
    w, x, y, z = q
    return math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))


def sanitize_stem(name: str) -> str:
    clean = re.sub(r"[^\w.-]+", "_", name).strip("._")
    if not clean or clean.lower() == "index":
        raise ValueError(f"invalid recording name: {name!r}")
    return clean


def validate_recording(rec: dict, label: str = "recording") -> None:
    """Validate required fields and matching frame lengths for `forrest-playground-recording/1`."""
    if not isinstance(rec, dict):
        raise TypeError(f"{label}: expected dict, got {type(rec).__name__}")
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
        raise TypeError(f"{label}: 'joints' must be a dict")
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
    recordings_dir: Path = USER_RECORDINGS,
) -> Path:
    stem = sanitize_stem(stem)
    out_dir = recordings_dir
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
        rec["helpers"] = {
            k: (_round_list(v, 2) if isinstance(v, (list, np.ndarray)) else v) for k, v in helpers.items()
        }
    path = out_dir / f"{stem}.json"
    path.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    index_add(stem, rec, recordings_dir=recordings_dir)
    return path


def index_add(stem: str, rec: dict, *, recordings_dir: Path = USER_RECORDINGS) -> Path:
    out_dir = recordings_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = out_dir / "index.json"
    idx = (
        json.loads(idx_path.read_text(encoding="utf-8"))
        if idx_path.exists()
        else {"format": INDEX_FORMAT, "recordings": []}
    )
    idx["format"] = INDEX_FORMAT
    idx["recordings"] = [r for r in idx["recordings"] if r["file"] != f"{stem}.json"]
    t = rec["time"]
    prov = rec.get("provenance") or {}
    raw_model = prov.get("model") or (prov.get("summary") or {}).get("model")
    model_id = Path(str(raw_model)).stem if raw_model else None
    idx["recordings"].append(
        {
            "file": f"{stem}.json",
            "title": rec["title"],
            "kind": rec["kind"],
            "seconds": t[-1] - t[0] if t else 0,
            "has_targets": "targets" in rec,
            "model": model_id,
            "motor_model": prov.get("motor_model"),
            "note": prov.get("note", ""),
        }
    )
    idx["recordings"].sort(key=lambda r: (r["kind"], r["title"]))
    idx_path.write_text(json.dumps(idx, indent=1), encoding="utf-8")
    return idx_path


def record_policy(
    policy_path: Path,
    *,
    speed: float = 2.5,
    seconds: float = 6.0,
    stem: str | None = None,
    recordings_dir: Path = USER_RECORDINGS,
    src: Sources | None = None,
) -> Path | None:
    """Roll out a trained policy deterministically on CPU ForrestEnv and save a playground recording."""
    import mujoco
    import torch
    from forrest_mujoco.rl.checkpoint import find_checkpoint, load_actor, load_env_cfg
    from forrest_mujoco.rl.env import ForrestEnv, _yaw

    ckpt = find_checkpoint(str(policy_path))
    run_dir = ckpt.parent
    cfg, _ = load_env_cfg(run_dir)
    cfg.num_envs, cfg.obs_noise, cfg.curriculum = 1, False, False
    cfg.base_com_range = (0.0, 0.0, 0.0)
    cfg.sim2real_spread = 0.0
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
    ctrl_ids = actuator_ids_for_joints(m, NAMES)
    obs0 = env.get_observations()["policy"]
    net = load_actor(ckpt, obs0.shape[-1], len(env.act_ids)).to("cpu")

    obs = env.get_observations()
    times, qs, tgts, contacts, speeds = [], [], [], [], []
    terminated = False
    steps = round(seconds / env.dt)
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

    yaw_arr = np.arctan2(
        2 * (q_arr[:, 3] * q_arr[:, 6] + q_arr[:, 4] * q_arr[:, 5]),
        1 - 2 * (q_arr[:, 5] ** 2 + q_arr[:, 6] ** 2),
    )
    dxy = np.diff(q_arr[:, :2], axis=0, prepend=q_arr[:1, :2])
    along = np.cumsum(dxy[:, 0] * np.cos(yaw_arr) + dxy[:, 1] * np.sin(yaw_arr))

    jnames = [m.joint(j).name for j in range(m.njnt)]
    joints = {
        n: q_arr[:, m.jnt_qposadr[j]] for j, n in enumerate(jnames) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    }
    motor = getattr(cfg, "motor_model", "isaac")
    pol_name = run_dir.name
    rec_stem = stem or f"{pol_name}_v{speed:g}_{motor}"
    after2 = vx_arr[t_arr >= 2.0]
    mean_v = float(np.mean(after2)) if len(after2) else float(np.mean(vx_arr))
    ended = "fell at" if terminated else "ran"
    src_root = (src or locate()).monorepo
    prov = {
        "source": repo_rel(run_dir, src_root),
        "policy": pol_name,
        "checkpoint": ckpt.name,
        "model": Path(str(cfg.model)).stem,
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
        recordings_dir=recordings_dir,
    )
    print(f"wrote {path.name} ({len(t_arr)} frames, {path.stat().st_size / 1e3:.0f} kB, mean {mean_v:.2f} m/s)")
    return path


def export_rollouts(
    src: Sources,
    specs: list[tuple[str, float, float]] = DEFAULT_ROLLOUTS,
    *,
    bundle_dir: Path = BUNDLE,
) -> None:
    """Roll out committed monorepo policies into `bundle/recordings/`."""
    for pol_name, speed, seconds in specs:
        pdir = src.find_policy(pol_name)
        if pdir is None:
            print(f"skip {pol_name}: not found in {src.policies}")
            continue
        record_policy(pdir, speed=speed, seconds=seconds, recordings_dir=bundle_dir / "recordings", src=src)


def main() -> None:
    ap = argparse.ArgumentParser(description="Record a trained Forrest policy into playground/recordings/.")
    ap.add_argument("policy", type=Path, help="policy folder (e.g. mujoco/policies/robust_v1) or checkpoint file")
    ap.add_argument("--speed", type=float, default=2.5, help="commanded forward speed [m/s]")
    ap.add_argument("--seconds", type=float, default=8.0, help="rollout duration [s]")
    ap.add_argument("--name", default=None, help="output recording stem")
    args = ap.parse_args()

    src = locate()
    record_policy(
        args.policy.resolve(),
        speed=args.speed,
        seconds=args.seconds,
        stem=args.name,
        recordings_dir=USER_RECORDINGS,
        src=src,
    )


if __name__ == "__main__":
    main()
