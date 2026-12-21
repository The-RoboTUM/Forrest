"""Run a trained policy, print gait statistics and render a video.

Used by: `forrest-play`, and `scripts/periodic_videos.sh` during training.

Runs the policy deterministically (no action noise, no observation noise) on the GPU simulation at a fixed
commanded speed, records the robot, and renders an MP4 with MuJoCo's offscreen renderer (EGL on headless
machines, so no Isaac/RTX renderer is involved).

Usage:
    forrest-play policies/baseline_v2 --speed 2.0 --seconds 8
    forrest-play logs/rsl_rl/forrest_mujoco/<run>/model_1500.pt --no-video   # gait statistics only
Output: <run>/videos/<checkpoint>_v<speed>.mp4 and a gait summary on stdout.
"""

from __future__ import annotations

import argparse
import math
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen rendering without a display
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from forrest_mujoco.rl.checkpoint import find_checkpoint, load_actor, load_run_bundle  # noqa: E402
from forrest_mujoco.rl.env import LEGS, ForrestEnv, _yaw  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="policy folder (e.g. policies/baseline_v1) or checkpoint file")
    ap.add_argument("--speed", type=float, default=2.0, help="commanded forward speed [m/s]")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    ckpt = find_checkpoint(args.checkpoint)
    run_dir = ckpt.parent
    cfg, bundle = load_run_bundle(run_dir)
    if bundle["sim_status"] is not None:
        sid, matches, diffs = bundle["sim_status"]
        print(f"sim_id: {sid} ({'matches current' if matches else f'differs in {len(diffs)} field(s)'})")
    cfg.num_envs, cfg.obs_noise, cfg.curriculum = 1, False, False
    cfg.base_com_range = (0.0, 0.0, 0.0)
    cfg.sim2real_spread = 0.0  # the expected robot: means of the sim2real distributions
    cfg.lin_vel_x, cfg.lin_vel_y, cfg.rel_standing_envs = (args.speed, args.speed), (0.0, 0.0), 0.0
    cfg.episode_length_s = max(cfg.episode_length_s, args.seconds + 1)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ForrestEnv(
        cfg, device=device, actuators=bundle["actuators"], robot=bundle["robot"], sim2real=bundle["sim2real"]
    )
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
            yaw = float(_yaw(env.sim.qpos[:1, 3:7])[0])
            speed.append(math.cos(yaw) * float(env.sim.qvel[0, 0]) + math.sin(yaw) * float(env.sim.qvel[0, 1]))
            headings.append(yaw)
            resets += int(done[0])
    qpos, contacts, speed, feet_pos = np.array(qpos), np.array(contacts), np.array(speed), np.array(feet_pos)

    drift = math.degrees(math.atan2(math.sin(headings[-1] - headings[0]), math.cos(headings[-1] - headings[0])))
    print(
        f"\ncommanded {args.speed:.2f} m/s, achieved mean {np.mean(speed):.2f} m/s, falls/resets: {resets}, "
        f"heading drift {drift:+.0f} deg"
    )
    for li, s in enumerate(LEGS):
        c = contacts[:, li].astype(int)
        touchdowns = int(((c[1:] - c[:-1]) == 1).sum())
        print(f"  leg {s}: {touchdowns / args.seconds:.2f} steps/s, stance fraction {c.mean():.2f}")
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
            h = np.array([np.cos(headings[a - 1]), np.sin(headings[a - 1])])
            adv.append(float((feet_pos[b, li, :2] - feet_pos[a - 1, li, :2]) @ h))
            lift.append(feet_pos[a : b + 1, li, 2].max() - feet_pos[a - 1, li, 2])
        if adv:
            adv, lift = np.array(adv), np.array(lift)
            real = ((adv > 0.25 * target) & (lift > 0.03)).mean()
            print(
                f"  leg {s} swings: {len(adv)}, forward travel median {np.median(adv):.2f} m (target {target:.2f}), "
                f"lift median {np.median(lift) * 100:.1f} cm, max {lift.max() * 100:.1f} cm, real steps {real:.0%}"
            )
        else:
            print(f"  leg {s} swings: 0")
    if contacts.size:
        step_len = (
            np.mean(speed) / max(1e-6, ((contacts[1:, 0] > contacts[:-1, 0]).sum() / args.seconds))
            if np.mean(speed) > 0.1
            else 0
        )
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
    opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = True
    frames = []
    every = max(1, int(round((1 / 30) / env.dt)))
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
