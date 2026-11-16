#!/usr/bin/env python3
"""Run a trained policy, print gait statistics and render a video.

Runs the policy deterministically (no action noise, no observation noise) on the GPU simulation at a fixed
commanded speed, records the robot, and renders an MP4 with MuJoCo's offscreen renderer (EGL on headless
machines, so no Isaac/RTX renderer is involved).

Usage:
    python scripts/play.py policies/j5_20mm_final_it2950 --speed 2.0 --seconds 8
    MUJOCO_GL=egl python scripts/play.py logs/rsl_rl/forrest_mujoco/<run>/model_1500.pt   # headless machine
Output: <run>/videos/<checkpoint>_v<speed>.mp4 and a gait summary on stdout.
"""

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
try:
    import tensordict  # noqa: F401
except ImportError:  # only used as a dict container by the env
    import types

    _td = types.ModuleType("tensordict")
    _td.TensorDict = lambda d, batch_size=None, device=None: d
    sys.modules["tensordict"] = _td
from forrest_rl.env import LEGS, ForrestEnv, _yaw  # noqa: E402
from forrest_rl.policy import find_checkpoint, load_actor, load_env_cfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="policy folder (e.g. policies/j5_20mm_final_it2950) or checkpoint file")
    ap.add_argument("--speed", type=float, default=2.0, help="commanded forward speed [m/s]")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    ckpt = find_checkpoint(args.checkpoint)
    run_dir = ckpt.parent
    cfg, _ = load_env_cfg(run_dir)
    cfg.num_envs, cfg.obs_noise, cfg.curriculum = 1, False, False
    cfg.base_com_range = (0.0, 0.0, 0.0)  # nominal robot (no centre-of-mass randomization)
    cfg.lin_vel_x, cfg.lin_vel_y, cfg.rel_standing_envs = (args.speed, args.speed), (0.0, 0.0), 0.0
    cfg.episode_length_s = max(cfg.episode_length_s, args.seconds + 1)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ForrestEnv(cfg, device=device)
    # start at the origin facing +x with heading target +x (resets during training use a random yaw)
    env.sim.qpos[:, 0:2] = 0.0
    env.sim.qpos[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    env.sim.forward()
    env.prev_foot_pos[:] = env.sim.xpos[:, env.foot_body]
    env.liftoff_pos[:] = env.prev_foot_pos
    env.heading_target[:] = 0.0
    env.obs = env._observations()

    obs0 = env.get_observations()["policy"]
    net = load_actor(ckpt, obs0.shape[-1], len(env.act_ids)).to(device)
    policy = lambda o: net(o["policy"])  # noqa: E731

    obs = env.get_observations()
    qpos, contacts, speed, feet_pos, headings, resets = [], [], [], [], [], 0
    steps = int(args.seconds / env.dt)
    with torch.inference_mode():
        for _ in range(steps):
            obs, _, done, _ = env.step(policy(obs))
            feet, _ = env._foot_contacts()
            qpos.append(env.sim.qpos[0].cpu().numpy().copy())
            contacts.append(feet[0].cpu().numpy().copy())
            feet_pos.append(env.sim.xpos[0, env.foot_body].cpu().numpy().copy())
            yaw = float(_yaw(env.sim.qpos[:1, 3:7])[0])  # speed along the robot's own heading
            speed.append(math.cos(yaw) * float(env.sim.qvel[0, 0]) + math.sin(yaw) * float(env.sim.qvel[0, 1]))
            headings.append(yaw)
            resets += int(done[0])
    qpos, contacts, speed, feet_pos = np.array(qpos), np.array(contacts), np.array(speed), np.array(feet_pos)

    # gait statistics (each leg): touchdowns per second and stance fraction
    print(f"\ncommanded {args.speed:.2f} m/s, achieved mean {np.mean(speed):.2f} m/s, falls/resets: {resets}")
    for li, s in enumerate(LEGS):
        c = contacts[:, li].astype(int)
        touchdowns = int(((c[1:] - c[:-1]) == 1).sum())
        print(f"  leg {s}: {touchdowns / args.seconds:.2f} steps/s, stance fraction {c.mean():.2f}")
    # step amplitude (each swing, lift-off -> touchdown): forward travel of the foot and lift height above its
    # lift-off height. Micro steps / contact flicker show up as ~0 m on both.
    target = args.speed / (cfg.gait_freq_base + cfg.gait_freq_per_mps * args.speed)
    for li, s in enumerate(LEGS):
        c = contacts[:, li].astype(int)
        lifts = np.flatnonzero((c[1:] - c[:-1]) == -1) + 1
        downs = np.flatnonzero((c[1:] - c[:-1]) == 1) + 1
        adv, lift = [], []
        for a in lifts:
            b = downs[downs > a]
            if len(b) == 0:
                break
            b = b[0]
            h = np.array([np.cos(headings[a - 1]), np.sin(headings[a - 1])])  # along the heading at lift-off
            adv.append(float((feet_pos[b, li, :2] - feet_pos[a - 1, li, :2]) @ h))
            lift.append(feet_pos[a:b + 1, li, 2].max() - feet_pos[a - 1, li, 2])
        if adv:
            adv, lift = np.array(adv), np.array(lift)
            real = ((adv > 0.25 * target) & (lift > 0.03)).mean()
            print(f"  leg {s} swings: {len(adv)}, forward travel median {np.median(adv):.2f} m (target {target:.2f}), "
                  f"lift median {np.median(lift) * 100:.1f} cm, max {lift.max() * 100:.1f} cm, real steps {real:.0%}")
        else:
            print(f"  leg {s} swings: 0")
    if contacts.size:
        step_len = np.mean(speed) / max(1e-6, ((contacts[1:, 0] > contacts[:-1, 0]).sum() / args.seconds)) if np.mean(speed) > 0.1 else 0
        print(f"  mean stride length (one leg) {step_len:.2f} m")

    if args.no_video:
        return
    m = mujoco.MjModel.from_xml_path(cfg.model)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(args.width, 640), max(args.height, 480)
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = m.body("base_assy_v2_1").id
    cam.distance, cam.azimuth, cam.elevation = 3.5, 90.0, -10.0
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]  # visual meshes only (group 2 = collision boxes, 3 = pulleys/sites)
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = True
    frames = []
    every = max(1, int(round((1 / 30) / env.dt)))  # ~30 fps
    for q in qpos[::every]:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, cam, opt)
        frames.append(renderer.render().copy())
    out = run_dir / "videos" / f"{ckpt.stem}_v{args.speed:.1f}.mp4"
    out.parent.mkdir(exist_ok=True)
    import imageio.v2 as imageio

    imageio.mimwrite(out, frames, fps=round(1 / (env.dt * every)), quality=7)
    print(f"video: {out}")


if __name__ == "__main__":
    main()
