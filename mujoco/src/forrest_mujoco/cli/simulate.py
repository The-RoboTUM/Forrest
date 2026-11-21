"""The robot in the MuJoCo viewer (or headless), standing in Isaac's start pose with native tendons.

Used by: `forrest-sim`.
How: Plain MuJoCo on the CPU; a control callback holds the pantograph and runs the tendon switcher every step.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from forrest_mujoco.paths import DEFAULT_MODEL as DEFAULT_XML
from forrest_mujoco.paths import OUTPUTS
from forrest_mujoco.sim.start_pose import PANTOGRAPH_TARGET, pantograph_actuators, reset_to_isaac_init
from forrest_mujoco.sim.tendon_switch import TendonStateSwitcher

TENDON_NAMES = ("gst", "dft", "kft", "edt1", "edt2")


class TendonLogger:
    CHAIN = {
        "left": [
            "l3f_femorotibial_front",
            "l4f_intertarsal_front",
            "l5_metatarsophalangeal",
            "l6_interphalangeal",
            "l8_knee_flexor",
        ],
        "right": [
            "r3f_femorotibial_front",
            "r4f_intertarsal_front",
            "r5_metatarsophalangeal",
            "r6_interphalangeal",
            "r8_knee_flexor",
        ],
    }

    def __init__(self, model: mujoco.MjModel, out_dir: Path, name: str, switcher: TendonStateSwitcher) -> None:
        self.switcher = switcher
        out_dir.mkdir(parents=True, exist_ok=True)
        self.paths = {side: out_dir / f"{name}_{side}.jsonl" for side in ("left", "right")}
        for p in self.paths.values():
            p.write_text("", encoding="utf-8")
        self.tendon_ids = {
            side: {k: model.tendon(f"{side[0]}_{k}").id for k in TENDON_NAMES} for side in ("left", "right")
        }
        self.qadr = {side: [model.joint(n).qposadr[0] for n in names] for side, names in self.CHAIN.items()}
        print(f"Debug logs: {self.paths['left']}, {self.paths['right']}")

    def log(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        for side, ids in self.tendon_ids.items():
            row = {"sim_time": data.time, "joint_pos": data.qpos[self.qadr[side]].tolist()}
            for k, tid in ids.items():
                if k in ("gst", "edt2"):
                    tid, state = self.switcher.effective(f"{side[0]}_{k}")
                    row[f"{k}_state"] = state
                stretch = data.ten_length[tid] - model.tendon_lengthspring[tid, 1]
                row[f"{k}_length"] = float(data.ten_length[tid])
                row[f"{k}_stretch"] = float(stretch)
                row[f"{k}_active"] = bool(stretch > 0.0)
                row[f"{k}_tension"] = float(
                    model.tendon_stiffness[tid] * max(0.0, stretch) + model.tendon_damping[tid] * data.ten_velocity[tid]
                )
            with open(self.paths[side], "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Forrest MuJoCo simulation with native tendons")
    parser.add_argument("xml", nargs="?", default=str(DEFAULT_XML), help="Path to the MuJoCo scene XML")
    parser.add_argument("--debug", action="store_true", help="Log tendon state to JSONL files in outputs/")
    parser.add_argument("--debug-duration", type=float, default=5.0, help="Seconds of simulation to log (default: 5.0)")
    parser.add_argument("--output-file-name", type=str, default="tendon_data", help="Base name of the JSONL files")
    parser.add_argument("--disable-tendon", action="store_true", help="Switch tendon springs and damping off")
    parser.add_argument("--headless", action="store_true", help="Run without the viewer")
    parser.add_argument("--duration", type=float, default=0.05, help="Headless simulation duration in seconds")
    parser.add_argument(
        "--keyframe",
        default="isaac_init",
        help="Start pose: 'isaac_init' (Isaac Lab's init_state, default) or any keyframe in the XML, e.g. 'stance'",
    )
    parser.add_argument(
        "--pantograph-target",
        type=float,
        default=PANTOGRAPH_TARGET,
        help="Pantograph slide held by its actuators [m]; Isaac uses 0.0 (old MuJoCo scripts used 0.04)",
    )
    args = parser.parse_args()

    print(f"Loading MuJoCo model from: {args.xml}")
    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    if model.ntendon == 0:
        raise SystemExit("This model has no tendons; build one with tools/build_native_tendons.py")

    switcher = TendonStateSwitcher(model, enabled=not args.disable_tendon)
    if args.disable_tendon:
        model.tendon_stiffness[:] = 0.0
        model.tendon_damping[:] = 0.0
        print("Tendons disabled (stiffness and damping set to zero).")
    else:
        names = sorted({model.tendon(i).name.removesuffix("_j5").removesuffix("_j6") for i in range(model.ntendon)})
        print(f"Native tendons active: {', '.join(names)} (GST/EDT-2 switch A-D versions every step)")

    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.keyframe) >= 0:
        key_id = model.key(args.keyframe).id
        mujoco.mj_resetDataKeyframe(model, data, key_id)
        data.ctrl[:] = model.key_ctrl[key_id]
        print(f"Start pose: keyframe '{args.keyframe}'")
    elif args.keyframe == "isaac_init":
        reset_to_isaac_init(model, data, args.pantograph_target)
        print("Start pose: Isaac init_state (computed; this XML has no 'isaac_init' keyframe)")
    else:
        raise SystemExit(f"Keyframe '{args.keyframe}' not found in {args.xml}")
    pant = pantograph_actuators(model)
    data.ctrl[pant] = args.pantograph_target
    print(f"Pantograph actuators hold {args.pantograph_target:.3f} m")
    switcher.forward_passive(model, data)

    logger = TendonLogger(model, OUTPUTS, args.output_file_name, switcher) if args.debug else None
    logged_done = False

    def controller_callback(m: mujoco.MjModel, d: mujoco.MjData) -> None:
        nonlocal logged_done
        d.ctrl[pant] = args.pantograph_target
        # Takes effect next step; the versions have equal length when switching, so the lag causes no force jump.
        switcher.apply(m, d)
        if logger is not None:
            if d.time <= args.debug_duration:
                logger.log(m, d)
            elif not logged_done:
                print(f"Debug logging finished after {args.debug_duration}s.")
                logged_done = True

    mujoco.set_mjcb_control(controller_callback)

    if args.headless:
        print(f"Running simulation headlessly for {args.duration} seconds...")
        start = time.time()
        while data.time < args.duration:
            mujoco.mj_step(model, data)
        elapsed = time.time() - start
        if not np.all(np.isfinite(data.qpos)):
            raise SystemExit("Simulation diverged (non-finite state).")
        print(f"Simulation completed. Elapsed real time: {elapsed:.3f}s (Realtime factor: {data.time / elapsed:.3f}x)")
    else:
        print("Launching interactive MuJoCo viewer...  (tendons are drawn; enable site/geom group 3 to see pulleys)")
        model.geom_rgba[model.geom_group == 2, 3] = 0.0
        mujoco.viewer.launch(model, data, show_left_ui=True, show_right_ui=True)


if __name__ == "__main__":
    main()
