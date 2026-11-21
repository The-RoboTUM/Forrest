#!/usr/bin/env python3
import os
import sys
import argparse
import json
from pathlib import Path
import torch
import numpy as np
import mujoco
import mujoco.viewer

# analytic tendon model (isaaclab.tendons) from the IsaacNext checkout next to this repo
from forrest_mujoco.tendons.analytic import isaaclab_tendons  # noqa: E402

isaaclab_tendons()

from isaaclab.tendons.models.analytic.tendon_data import TendonData
from isaaclab.tendons.models.analytic.analytic_energy_model import AnalyticTendonEnergyModel
from isaaclab.tendons.models.analytic.constants import dummy_randomization
import isaaclab.tendons.models.analytic.indices as tids

# Joint names corresponding to the 5 tendon model joint inputs for left and right legs
joint_names_left = [
    "l3f_femorotibial_front",  # J3
    "l4f_intertarsal_front",  # J4
    "l5_metatarsophalangeal", # J5
    "l6_interphalangeal",     # J6
    "l8_knee_flexor",         # J8
]

joint_names_right = [
    "r3f_femorotibial_front",  # J3
    "r4f_intertarsal_front",  # J4
    "r5_metatarsophalangeal", # J5
    "r6_interphalangeal",     # J6
    "r8_knee_flexor",         # J8
]


class MujocoTendonManager:
    def __init__(self, model, device="cpu", jit=False, tendon_damping=None):
        self.device = device
        self.jit = jit
        # batch_size=1 creates tendon parameters for 2 legs (left and right)
        self.tendon_data = TendonData(batch_size=1, randomization_ranges=dummy_randomization, device=self.device)
        self.model = AnalyticTendonEnergyModel(self.tendon_data)

        self.tendon_damping = tendon_damping or {
            "gst": 20.0,
            "dft": 30.0,
            "kft": 30.0,
            "edt1": 30.0,
            "edt2": 30.0,
        }

        # Cache joint addresses
        self.qpos_ids_left = [model.joint(name).qposadr[0] for name in joint_names_left]
        self.qpos_ids_right = [model.joint(name).qposadr[0] for name in joint_names_right]

        self.dof_ids_left = [model.joint(name).dofadr[0] for name in joint_names_left]
        self.dof_ids_right = [model.joint(name).dofadr[0] for name in joint_names_right]

        self._prev_delta_lengths = None
        
        if self.jit:
            self._compiled_compute = torch.compile(self._compute_torques_and_deltas, mode="reduce-overhead")
        else:
            self._compiled_compute = self._compute_torques_and_deltas

    def _tendon_stiffness(self, name: str, delta: torch.Tensor) -> torch.Tensor:
        stiffness = getattr(self.tendon_data, f"{name}_stiffness")
        stiffness = stiffness.to(device=delta.device, dtype=delta.dtype)
        while stiffness.ndim < delta.ndim:
            stiffness = stiffness.unsqueeze(-1)
        return stiffness

    def _damping_potential(self, deltas: dict[str, torch.Tensor], dt: float) -> torch.Tensor:
        if self._prev_delta_lengths is None or dt <= 0.0:
            return sum(delta.sum() * 0.0 for delta in deltas.values())

        damping = None

        for name, delta in deltas.items():
            prev = self._prev_delta_lengths[name].to(device=delta.device, dtype=delta.dtype)
            delta_dot = (delta.detach() - prev) / dt

            # Match current slack logic: tendons are active when delta_l <= 0.
            active = (delta.detach() <= 0.0)

            spring_coeff = self._tendon_stiffness(name, delta) * delta.detach()
            raw_damping_coeff = float(self.tendon_damping[name]) * delta_dot
            total_coeff = torch.clamp(spring_coeff + raw_damping_coeff, max=0.0)
            coeff = (total_coeff - spring_coeff) * active.to(dtype=delta.dtype)

            # Tendons can only pull: clamp damping so spring+damping tension never reverses.
            term = (coeff.detach() * delta).sum()

            damping = term if damping is None else damping + term

        return damping

    def _store_delta_lengths(self, deltas: dict[str, torch.Tensor]):
        self._prev_delta_lengths = {name: delta.detach().clone() for name, delta in deltas.items()}

    def _compute_torques_and_deltas(self, joint_angles: torch.Tensor, prev_delta_lengths: dict[str, torch.Tensor] | None, dt: float):
        delta_tuple = self.model.delta_lengths_jit(joint_angles)
        deltas = {
            "gst": delta_tuple[0],
            "dft": delta_tuple[1],
            "kft": delta_tuple[2],
            "edt1": delta_tuple[3],
            "edt2": delta_tuple[4],
        }
        energy = self.model.energy_from_delta_lengths_jit(delta_tuple)
        
        damping = torch.tensor(0.0, device=joint_angles.device, dtype=joint_angles.dtype)
        if prev_delta_lengths is not None and dt > 0.0:
            for name, delta in deltas.items():
                prev = prev_delta_lengths[name]
                delta_dot = (delta.detach() - prev) / dt
                active = (delta.detach() <= 0.0)
                
                stiffness = self._tendon_stiffness(name, delta)
                spring_coeff = stiffness * delta.detach()
                raw_damping_coeff = float(self.tendon_damping[name]) * delta_dot
                total_coeff = torch.clamp(spring_coeff + raw_damping_coeff, max=0.0)
                coeff = (total_coeff - spring_coeff) * active.to(dtype=delta.dtype)
                
                term = (coeff.detach() * delta).sum()
                damping = damping + term
                
        total_energy = energy + damping
        
        tendon_torques = torch.autograd.grad(
            outputs=total_energy,
            inputs=joint_angles,
            grad_outputs=torch.ones_like(total_energy),
            create_graph=False,
            allow_unused=False,
        )[0]
        
        return tendon_torques, deltas

    def step(self, mj_model, mj_data, debug=False):
        dt = mj_model.opt.timestep

        # Read joint angles
        q_left = torch.tensor([mj_data.qpos[idx] for idx in self.qpos_ids_left], dtype=torch.float32, device=self.device)
        q_right = torch.tensor([mj_data.qpos[idx] for idx in self.qpos_ids_right], dtype=torch.float32, device=self.device)

        # Batch left and right leg: shape (2, 5)
        joint_angles = torch.stack([q_left, q_right], dim=0)
        joint_angles.requires_grad_(True)

        with torch.inference_mode(False), torch.enable_grad():
            if self.jit and not debug and hasattr(self.model, "energy_from_delta_lengths_jit") and hasattr(self.model, "delta_lengths_jit"):
                tendon_torques, deltas = self._compiled_compute(joint_angles, self._prev_delta_lengths, dt)
                output = None
            else:
                output = self.model.energy(joint_angles, debug=debug)
                energy = output.energy
                deltas = output.delta_lengths

                # Compute damping and add to total potential energy
                damping = self._damping_potential(deltas, dt)
                total_energy = energy + damping

                # Autograd joint torques (dE/dq)
                tendon_torques = torch.autograd.grad(
                    outputs=total_energy,
                    inputs=joint_angles,
                    create_graph=False,
                    allow_unused=False,
                )[0]

            # Reverse torque directions on J3 and J4 to match torque_mapper.py in Isaac Lab
            tendon_torques = tendon_torques.clone()
            tendon_torques[:, tids.I_JOINT_3] *= -1.0
            tendon_torques[:, tids.I_JOINT_4] *= -1.0

            self._store_delta_lengths(deltas)

        # Torques applied to joints are -dE/dq
        torques_left = -tendon_torques[0].detach().cpu().numpy()
        torques_right = -tendon_torques[1].detach().cpu().numpy()

        # Zero out controlled DOFs in qfrc_applied, then apply computed torques
        mj_data.qfrc_applied[self.dof_ids_left] = 0.0
        mj_data.qfrc_applied[self.dof_ids_right] = 0.0

        for i, dof_id in enumerate(self.dof_ids_left):
            mj_data.qfrc_applied[dof_id] += torques_left[i]

        for i, dof_id in enumerate(self.dof_ids_right):
            mj_data.qfrc_applied[dof_id] += torques_right[i]

        if debug:
            info = output.debug or {}
            info["tendon_torques_left"] = tendon_torques[0]
            info["tendon_torques_right"] = tendon_torques[1]
            return info
        return None


def tensor_to_python(value):
    """Detach a tensor and convert it to a JSON-serializable Python value."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.ndim == 0:
            return value.item()
        return value.numpy().tolist()
    elif isinstance(value, np.ndarray):
        if value.ndim == 0:
            return value.item()
        return value.tolist()
    return value


def leg_tensordict_to_python_dict(tensordict):
    """Split a two-leg tendon debug tensor dictionary into left/right JSON dictionaries."""
    data_left = {}
    data_right = {}

    for key, value in tensordict.items():
        if key == "tendon_torques_left":
            data_left["tendon_torques"] = tensor_to_python(value)
            continue
        if key == "tendon_torques_right":
            data_right["tendon_torques"] = tensor_to_python(value)
            continue

        if isinstance(value, (list, tuple)):
            value_left = value[0]
            value_right = value[1]
        elif isinstance(value, torch.Tensor):
            value_left = value[0]
            value_right = value[1]
        else:
            continue

        if isinstance(value_left, torch.Tensor) and value_left.ndim > 1:
            continue

        data_left[key] = tensor_to_python(value_left)
        data_right[key] = tensor_to_python(value_right)

    return data_left, data_right


def main():
    parser = argparse.ArgumentParser(description="Forrest Robot MuJoCo Tendon Simulation")
    parser.add_argument("xml", nargs="?", default=str(Path(os.environ.get("FORREST_ROBOT_MODELS", Path(__file__).resolve().parents[2] / "humanoid_robot_models")) / "forrest_urdf" / "urdf" / "scene_forrest_isaac.xml"),
                        help="Path to the MuJoCo XML file")
    parser.add_argument("--debug", action="store_true", help="Enable outputting debug information to JSONL files")
    parser.add_argument("--debug-duration", type=float, default=5.0, help="Simulation duration to log in seconds (default: 5.0)")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory for debug JSONL files (default: outputs)")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Torch device to run the tendon model on (cpu or cuda)")
    parser.add_argument("--jit", action="store_true", help="Enable JIT-compiled path for tendon calculations")
    parser.add_argument("--disable-tendon", action="store_true", help="Disable the tendon model and forces entirely")
    args = parser.parse_args()

    print(f"Loading MuJoCo model from: {args.xml}")
    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)

    # Initialize the custom tendon manager
    tendon_manager = MujocoTendonManager(model, device=args.device, jit=args.jit)

    # Reset to default keyframe
    if model.nkey > 0:
        try:
            key_id = model.key("stance").id
        except KeyError:
            key_id = 0
        key_name = model.key(key_id).name
        print(f"Resetting simulation to keyframe '{key_name}'")
        mujoco.mj_resetDataKeyframe(model, data, key_id)
        # Apply keyframe ctrl targets to the actuators
        data.ctrl[:] = model.key_ctrl[key_id]

    # Setup debug paths and files if debug mode is on
    debug_left_path = None
    debug_right_path = None
    logged_done = False

    if args.debug:
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        debug_left_path = output_path / "gst_data_left.jsonl"
        debug_right_path = output_path / "gst_data_right.jsonl"
        
        # Clear files
        debug_left_path.write_text("", encoding="utf-8")
        debug_right_path.write_text("", encoding="utf-8")
        print(f"Debug logs initialized: {debug_left_path}, {debug_right_path}")

    # Set up the control callback
    def controller_callback(model, data):
        nonlocal logged_done
        
        # Set the last two control inputs to 0.04
        data.ctrl[-2:] = 0.04
        
        if args.disable_tendon:
            return
            
        is_debug_active = args.debug and (data.time <= args.debug_duration)
        
        if is_debug_active:
            # Capture pre-step joint angles
            q_left = [float(data.qpos[idx]) for idx in tendon_manager.qpos_ids_left]
            q_right = [float(data.qpos[idx]) for idx in tendon_manager.qpos_ids_right]
            
            # Apply tendon torques and extract debug info
            debug_info = tendon_manager.step(model, data, debug=True)
            
            if debug_info is not None:
                data_left, data_right = leg_tensordict_to_python_dict(debug_info)
                
                # Align values with expected plot keys
                data_left["delta_l"] = data_left.get("GST_delta_L_s")
                data_right["delta_l"] = data_right.get("GST_delta_L_s")
                
                # Derive discrete GST state
                gst_not_slack = data_left.get("GST_not_slack", True)
                if not gst_not_slack:
                    data_left["state"] = "s"
                else:
                    if data_left.get("GST_state_a", False):
                        data_left["state"] = "a"
                    elif data_left.get("GST_state_b", False):
                        data_left["state"] = "b"
                    elif data_left.get("GST_state_c", False):
                        data_left["state"] = "c"
                    elif data_left.get("GST_state_d", False):
                        data_left["state"] = "d"
                    else:
                        data_left["state"] = "unknown"

                gst_not_slack_right = data_right.get("GST_not_slack", True)
                if not gst_not_slack_right:
                    data_right["state"] = "s"
                else:
                    if data_right.get("GST_state_a", False):
                        data_right["state"] = "a"
                    elif data_right.get("GST_state_b", False):
                        data_right["state"] = "b"
                    elif data_right.get("GST_state_c", False):
                        data_right["state"] = "c"
                    elif data_right.get("GST_state_d", False):
                        data_right["state"] = "d"
                    else:
                        data_right["state"] = "unknown"
                
                # Add time and joint info
                data_left["sim_time"] = data.time
                data_right["sim_time"] = data.time
                data_left["joint_pos"] = q_left
                data_right["joint_pos"] = q_right
                data_left["joint_pos_after_step"] = q_left
                data_right["joint_pos_after_step"] = q_right
                
                with open(debug_left_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(data_left) + "\n")
                with open(debug_right_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(data_right) + "\n")
        else:
            if args.debug and not logged_done and data.time > args.debug_duration:
                print(f"Debug logging finished for specified duration ({args.debug_duration}s).")
                logged_done = True
            
            # Non-debug torque step
            tendon_manager.step(model, data, debug=False)

    # Set the control callback to apply control inputs and tendon forces
    mujoco.set_mjcb_control(controller_callback)
    if not args.disable_tendon:
        print("Tendon plugin is active (applying tendon forces).")
    else:
        print("Tendon plugin is disabled (running without tendon forces).")

    # Launch the interactive MuJoCo viewer
    print("Launching interactive MuJoCo viewer...")
    for _ in range(5000):
        mujoco.mj_step(model, data)


if __name__ == "__main__":
    main()
