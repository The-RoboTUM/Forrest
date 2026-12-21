"""Watch a trained policy live in the MuJoCo viewer on this laptop (CPU, one robot).

Used by: `forrest-view`.

Runs exactly the training environment (forrest_mujoco.rl.env.ForrestEnv: same model, tendon switching, observations,
gait clock and actuation) on the CPU and mirrors the robot into a passive MuJoCo viewer. Only the actor network
is loaded from the checkpoint, so rsl_rl is not needed.

    forrest-view policies/baseline_v2             # a folder from policies/
    forrest-view policies/baseline_v2 --speed 2.5
    forrest-view logs/rsl_rl/forrest_mujoco/<run>/model_1500.pt   # a training checkpoint
    forrest-view <checkpoint> --motor-limits off          # force the motor speed limits off/on

Motor speed limits (DC-motor torque-speed curve, forrest_mujoco/sim/warp_sim.py) follow the run's env_cfg.json; runs
trained before the limits existed have no entry there and are played without them, as they were trained.

The folder must contain the run's env_cfg.json next to the checkpoint.

Keys (viewer window):
    Up / Down      commanded forward speed +-0.2 m/s
    Left / Right   turn: heading target +-30 deg
    R              reset the robot
    P              pause / resume
The terminal prints commanded vs. actual speed twice a second. The camera follows the torso.
"""

from __future__ import annotations

import argparse
import math
import time

import mujoco
import mujoco.viewer
import torch

from forrest_mujoco.rl.checkpoint import find_checkpoint, load_actor, load_run_bundle
from forrest_mujoco.rl.env import ForrestEnv, _yaw

GLFW_UP, GLFW_DOWN, GLFW_LEFT, GLFW_RIGHT = 265, 264, 263, 262


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="policy folder (e.g. policies/baseline_v1) or checkpoint file")
    ap.add_argument("--speed", type=float, default=1.5, help="initial commanded forward speed [m/s]")
    ap.add_argument(
        "--motor-limits",
        choices=("auto", "on", "off"),
        default="auto",
        help="motor speed limits: auto = as trained (env_cfg.json), on, off",
    )
    args = ap.parse_args()

    ckpt = find_checkpoint(args.checkpoint)
    cfg, bundle = load_run_bundle(ckpt.parent)
    if bundle["sim_status"] is not None:
        sid, matches, diffs = bundle["sim_status"]
        print(f"sim_id: {sid} ({'matches current' if matches else f'differs in {len(diffs)} field(s)'})")
    cfg.num_envs, cfg.obs_noise, cfg.curriculum = 1, False, False
    cfg.base_com_range = (0.0, 0.0, 0.0)
    cfg.sim2real_spread = 0.0  # the expected robot: means of the sim2real distributions
    if args.motor_limits != "auto":
        cfg.motor_velocity_limits = args.motor_limits == "on"
    cfg.lin_vel_x, cfg.lin_vel_y, cfg.rel_standing_envs = (args.speed, args.speed), (0.0, 0.0), 0.0
    cfg.episode_length_s = 1e6
    print(
        f"model {cfg.model}\nprofile {cfg.profile}\nmotor speed limits {'on' if cfg.motor_velocity_limits else 'off'}"
    )

    env = ForrestEnv(
        cfg, device="cpu", actuators=bundle["actuators"], robot=bundle["robot"], sim2real=bundle["sim2real"]
    )
    obs = env.get_observations()
    obs_t = obs["policy"] if hasattr(obs, "keys") else obs
    net = load_actor(ckpt, obs_t.shape[-1], len(env.act_ids))
    print(f"loaded {ckpt.name}: actor {obs_t.shape[-1]} -> {len(env.act_ids)}")

    m = env.sim.mjm
    d = mujoco.MjData(m)
    m.geom_rgba[m.geom_group == 2, 3] = 0.0
    state = {"speed": args.speed, "paused": False, "reset": True}

    def on_key(key: int) -> None:
        if key == GLFW_UP:
            state["speed"] = min(state["speed"] + 0.2, 5.0)
        elif key == GLFW_DOWN:
            state["speed"] = max(state["speed"] - 0.2, 0.0)
        elif key in (GLFW_LEFT, GLFW_RIGHT):
            env.heading_target[:] += math.radians(30 if key == GLFW_LEFT else -30)
        elif key == ord("R"):
            state["reset"] = True
        elif key == ord("P"):
            state["paused"] = not state["paused"]

    def set_command() -> None:
        v = state["speed"]
        env.c.lin_vel_x = (v, v)  # survives the env's own command resampling
        env.commands[:, 0] = v
        env.commands[:, 1] = 0.0

    with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = 1
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 4.0, -15.0, 90.0
        last_print, speeds = 0.0, []
        while viewer.is_running():
            t0 = time.time()
            if state["reset"]:
                env._reset(torch.arange(1))
                env.heading_target[:] = _yaw(env.sim.qpos[:, 3:7])
                env.obs = env._observations()
                obs = env.get_observations()
                state["reset"] = False
            if not state["paused"]:
                set_command()
                with torch.no_grad():
                    o = obs["policy"] if hasattr(obs, "keys") else obs
                    obs, _, done, _ = env.step(net(o))
                if bool(done[0]):
                    env.heading_target[:] = _yaw(env.sim.qpos[:, 3:7])
                    print("fell -> reset", flush=True)
                yaw = _yaw(env.sim.qpos[:, 3:7])[0]
                speeds.append(float(math.cos(yaw) * env.sim.qvel[0, 0] + math.sin(yaw) * env.sim.qvel[0, 1]))
            with viewer.lock():
                d.qpos[:] = env.sim.qpos[0].numpy()
                d.qvel[:] = env.sim.qvel[0].numpy()
                mujoco.mj_forward(m, d)
            viewer.sync()
            if time.time() - last_print > 0.5 and speeds:
                last_print = time.time()
                print(f"command {state['speed']:.1f} m/s | actual {sum(speeds) / len(speeds):.2f} m/s", flush=True)
                speeds = []
            time.sleep(max(0.0, env.dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
