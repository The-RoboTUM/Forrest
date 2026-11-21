#!/usr/import/env python3
import os
import sys
import argparse
import json
from pathlib import Path
import torch
import numpy as np
import mujoco
import mujoco.viewer
import jax
import jax.numpy as jnp

# analytic tendon model (isaaclab.tendons) from the IsaacNext checkout next to this repo
from forrest_mujoco.tendons.analytic import isaaclab_tendons  # noqa: E402

isaaclab_tendons()

# Mock isaaclab.curriculums to support standalone parameter loading
from unittest.mock import MagicMock
mock_module = MagicMock()
sys.modules['isaaclab.curriculums'] = mock_module
sys.modules['isaaclab.curriculums.command_bins'] = mock_module
mock_module.CommandBinCurriculumParameters = MagicMock

from isaaclab.tendons.models.analytic.tendon_data import TendonData
from isaaclab.tendons.models.analytic.constants import dummy_randomization
import isaaclab.tendons.models.analytic.indices as tids
from isaaclab.tendons.parameter_loader import load_forrest_parameter_config

from isaaclab.tendons.models.analytic_jax.tendon_data import TendonDataJIT as JAXTendonDataJIT
from isaaclab.tendons.models.analytic_jax.geometry.lengths import (
    compute_all_tendon_delta_lengths_jit as compute_delta_lengths_jax,
    compute_all_tendon_delta_lengths,
)
from isaaclab.tendons.models.analytic_jax.spring_energy import (
    compute_spring_energy_from_delta_lengths as compute_energy_jax,
    SpringEnergyModel,
)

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

def energy_and_deltas_jax(joint_angles, prev_deltas, dt, tendon_data, damping_constants):
    # joint_angles: (2, 5)
    delta_tuple = compute_delta_lengths_jax(joint_angles, tendon_data)
    
    # Compute spring energy
    energy_out = compute_energy_jax(
        delta_tuple[0], delta_tuple[1], delta_tuple[2], delta_tuple[3], delta_tuple[4], tendon_data
    )
    spring_energy = energy_out.energy
    
    # Damping
    damping = jnp.array(0.0, dtype=jnp.float32)
    
    if prev_deltas is not None:
        deltas = [delta_tuple[0], delta_tuple[1], delta_tuple[2], delta_tuple[3], delta_tuple[4]]
        stiff_names = ["gst", "dft", "kft", "edt1", "edt2"]
        
        for i in range(5):
            delta = deltas[i]
            prev = prev_deltas[i]
            delta_dot = (delta - prev) / dt
            active = (delta <= 0.0)
            
            name = stiff_names[i]
            stiffness = getattr(tendon_data, f"{name}_stiffness")
            while stiffness.ndim < delta.ndim:
                stiffness = jnp.expand_dims(stiffness, axis=-1)
                
            spring_coeff = stiffness * delta
            raw_damping_coeff = damping_constants[i] * delta_dot
            total_coeff = jnp.clip(spring_coeff + raw_damping_coeff, max=0.0)
            coeff = (total_coeff - spring_coeff) * active
            
            term = jnp.sum(coeff * delta)
            damping += term
            
    total_energy = spring_energy + damping
    return total_energy, delta_tuple


class MujocoTendonManager:
    def __init__(self, model, tendon_constants=None, damping_constants=None, randomization_ranges=None):
        # 1. Evaluate PyTorch tendon constants
        pt_data = TendonData(
            batch_size=1, 
            randomization_ranges=randomization_ranges if randomization_ranges is not None else dummy_randomization, 
            tc=tendon_constants,
            device="cpu"
        ).to_jit()
        
        # 2. Convert PyTorch tensors to JAX PyTree
        jax_kwargs = {}
        for attr in pt_data.__dict__:
            val = getattr(pt_data, attr)
            if isinstance(val, torch.Tensor):
                jax_kwargs[attr] = jnp.array(val.numpy())
            else:
                jax_kwargs[attr] = val
        self.tendon_data_jax = JAXTendonDataJIT(**jax_kwargs)
        
        if damping_constants is not None:
            damping_list = [
                damping_constants.get("gst", 20.0),
                damping_constants.get("dft", 30.0),
                damping_constants.get("kft", 30.0),
                damping_constants.get("edt1", 30.0),
                damping_constants.get("edt2", 30.0),
            ]
            self.damping_constants = jnp.array(damping_list)
        else:
            self.damping_constants = jnp.array([20.0, 30.0, 30.0, 30.0, 30.0]) # gst, dft, kft, edt1, edt2
        self.spring_energy_model = SpringEnergyModel(self.tendon_data_jax)
        
        self.qpos_ids_left = [model.joint(name).qposadr[0] for name in joint_names_left]
        self.qpos_ids_right = [model.joint(name).qposadr[0] for name in joint_names_right]
        self.dof_ids_left = [model.joint(name).dofadr[0] for name in joint_names_left]
        self.dof_ids_right = [model.joint(name).dofadr[0] for name in joint_names_right]

        self.qpos_ids_left_np = np.array(self.qpos_ids_left, dtype=np.int32)
        self.qpos_ids_right_np = np.array(self.qpos_ids_right, dtype=np.int32)

        self._prev_delta_lengths = None
        
        # Capture PyTrees in closure so JAX doesn't have to flatten them on every call
        td_jax = self.tendon_data_jax
        damp_consts = self.damping_constants
        sp_energy_model = self.spring_energy_model
        
        def compiled_fn(angles, prev_d, dt_val):
            return energy_and_deltas_jax(angles, prev_d, dt_val, td_jax, damp_consts)
            
        self._compiled_step = jax.jit(
            jax.value_and_grad(compiled_fn, argnums=0, has_aux=True)
        )

        def debug_compiled_fn(angles, prev_d, dt_val):
            delta_output = compute_all_tendon_delta_lengths(angles, td_jax, debug=True)
            deltas = delta_output.as_dict()
            spring = sp_energy_model.energy_from_deltas(deltas)
            spring_energy = spring.energy
            
            damping = jnp.array(0.0, dtype=jnp.float32)
            if prev_d is not None:
                deltas_list = [delta_output.gst, delta_output.dft, delta_output.kft, delta_output.edt1, delta_output.edt2]
                stiff_names = ["gst", "dft", "kft", "edt1", "edt2"]
                for i in range(5):
                    delta = deltas_list[i]
                    prev = prev_d[i]
                    delta_dot = (delta - prev) / dt_val
                    active = (delta <= 0.0)
                    
                    name = stiff_names[i]
                    stiffness = getattr(td_jax, f"{name}_stiffness")
                    while stiffness.ndim < delta.ndim:
                        stiffness = jnp.expand_dims(stiffness, axis=-1)
                        
                    spring_coeff = stiffness * delta
                    raw_damping_coeff = damp_consts[i] * delta_dot
                    total_coeff = jnp.clip(spring_coeff + raw_damping_coeff, max=0.0)
                    coeff = (total_coeff - spring_coeff) * active
                    
                    term = jnp.sum(coeff * delta)
                    damping += term
            
            total_energy = spring_energy + damping
            
            delta_tuple = (delta_output.gst, delta_output.dft, delta_output.kft, delta_output.edt1, delta_output.edt2)
            
            debug_info = {
                **(delta_output.debug or {}),
                "GST_not_slack": spring.active_masks["gst"],
                "DFT_not_slack": spring.active_masks["dft"],
                "KFT_not_slack": spring.active_masks["kft"],
                "EDT1_not_slack": spring.active_masks["edt1"],
                "EDT2_not_slack": spring.active_masks["edt2"],
                "GST_energy": spring.per_tendon_energy["gst"],
                "DFT_energy": spring.per_tendon_energy["dft"],
                "KFT_energy": spring.per_tendon_energy["kft"],
                "EDT1_energy": spring.per_tendon_energy["edt1"],
                "EDT2_energy": spring.per_tendon_energy["edt2"],
            }
            
            return total_energy, (delta_tuple, debug_info)

        self._compiled_debug_step = jax.jit(
            jax.value_and_grad(debug_compiled_fn, argnums=0, has_aux=True)
        )
        
    def step(self, mj_model, mj_data, debug=False):
        dt = mj_model.opt.timestep

        # Read joint angles into numpy array, then to JAX
        q_left = mj_data.qpos[self.qpos_ids_left_np]
        q_right = mj_data.qpos[self.qpos_ids_right_np]

        # Batch left and right leg: shape (2, 5)
        joint_angles = np.stack([q_left, q_right], axis=0)

        prev_deltas = self._prev_delta_lengths

        if debug:
            (total_energy, (delta_tuple, debug_info)), tendon_torques = self._compiled_debug_step(
                joint_angles, prev_deltas, dt
            )
            
            self._prev_delta_lengths = delta_tuple
            
            tendon_torques = np.array(tendon_torques)
            tendon_torques[:, tids.I_JOINT_3] *= -1.0
            tendon_torques[:, tids.I_JOINT_4] *= -1.0

            torques_left = -tendon_torques[0]
            torques_right = -tendon_torques[1]

            mj_data.qfrc_applied[self.dof_ids_left] = 0.0
            mj_data.qfrc_applied[self.dof_ids_right] = 0.0

            for i, dof_id in enumerate(self.dof_ids_left):
                mj_data.qfrc_applied[dof_id] += torques_left[i]

            for i, dof_id in enumerate(self.dof_ids_right):
                mj_data.qfrc_applied[dof_id] += torques_right[i]

            debug_info["tendon_torques_left"] = tendon_torques[0]
            debug_info["tendon_torques_right"] = tendon_torques[1]
            return debug_info

        (total_energy, delta_tuple), tendon_torques = self._compiled_step(
            joint_angles, prev_deltas, dt
        )
        
        self._prev_delta_lengths = delta_tuple

        # Reverse torque directions on J3 and J4 to match torque_mapper.py in Isaac Lab
        tendon_torques = np.array(tendon_torques)
        tendon_torques[:, tids.I_JOINT_3] *= -1.0
        tendon_torques[:, tids.I_JOINT_4] *= -1.0

        # Torques applied to joints are -dE/dq
        torques_left = -tendon_torques[0]
        torques_right = -tendon_torques[1]

        # Zero out controlled DOFs in qfrc_applied, then apply computed torques
        mj_data.qfrc_applied[self.dof_ids_left] = 0.0
        mj_data.qfrc_applied[self.dof_ids_right] = 0.0

        for i, dof_id in enumerate(self.dof_ids_left):
            mj_data.qfrc_applied[dof_id] += torques_left[i]

        for i, dof_id in enumerate(self.dof_ids_right):
            mj_data.qfrc_applied[dof_id] += torques_right[i]

        return None

def tensor_to_python(value):
    """Convert a JAX array, PyTorch tensor, or numpy array to a JSON-serializable Python value."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "device") or hasattr(value, "__jax_array__"):
        value = np.array(value)
    
    if isinstance(value, np.ndarray):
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
        elif hasattr(value, "shape") and len(value.shape) > 0:
            value_left = value[0]
            value_right = value[1]
        else:
            continue

        if hasattr(value_left, "ndim") and value_left.ndim > 1:
            continue

        data_left[key] = tensor_to_python(value_left)
        data_right[key] = tensor_to_python(value_right)

    return data_left, data_right


def main():
    parser = argparse.ArgumentParser(description="Forrest Robot MuJoCo Tendon Simulation (JAX)")
    parser.add_argument("xml", nargs="?", default=str(Path(os.environ.get("FORREST_ROBOT_MODELS", Path(__file__).resolve().parents[2] / "humanoid_robot_models")) / "forrest_urdf" / "urdf" / "scene_forrest_isaac.xml"),
                        help="Path to the MuJoCo XML file")
    parser.add_argument("--debug", action="store_true", help="Enable outputting debug information to JSONL files")
    parser.add_argument("--debug-duration", type=float, default=5.0, help="Simulation duration to log in seconds (default: 5.0)")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory for debug JSONL files (default: outputs)")
    parser.add_argument("--disable-tendon", action="store_true", help="Disable the tendon model and forces entirely")
    parser.add_argument("--headless", action="store_true", help="Run the simulation headlessly without viewer")
    parser.add_argument("--duration", type=float, default=0.05, help="Simulation duration in seconds for headless mode (default: 0.05)")
    parser.add_argument("--parameters-file", type=str, default=None,
                        help="Path to the parameters YAML file or directory")
    args = parser.parse_args()

    print(f"Loading MuJoCo model from: {args.xml}")
    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)

    # Load YAML parameters if they exist or fallback to defaults
    tendon_constants = None
    tendon_damping = None
    randomization_ranges = None
    try:
        forrest_params = load_forrest_parameter_config(args.parameters_file)
        tendon_constants = forrest_params.to_tendon_constants(device="cpu")
        tendon_damping = forrest_params.tendon_damping()
        randomization_ranges = forrest_params.to_tendon_randomization_ranges()
        print(f"Successfully loaded tendon parameters from: {args.parameters_file or 'default paths'}")
    except Exception as e:
        print(f"Warning: Failed to load YAML parameters ({e}). Falling back to code defaults.")

    tendon_manager = MujocoTendonManager(
        model, 
        tendon_constants=tendon_constants, 
        damping_constants=tendon_damping,
        randomization_ranges=randomization_ranges
    )

    if model.nkey > 0:
        try:
            key_id = model.key("stance").id
        except KeyError:
            key_id = 0
        key_name = model.key(key_id).name
        print(f"Resetting simulation to keyframe '{key_name}'")
        mujoco.mj_resetDataKeyframe(model, data, key_id)
        data.ctrl[:] = model.key_ctrl[key_id]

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
        print("Tendon plugin is active (JAX compiled).")

    if args.headless:
        print(f"Running simulation headlessly for {args.duration} seconds...")
        import time
        start_real = time.time()
        while data.time < args.duration:
            mujoco.mj_step(model, data)
        elapsed_real = time.time() - start_real
        print(f"Simulation completed. Elapsed real time: {elapsed_real:.3f}s (Realtime factor: {data.time / elapsed_real:.3f}x)")
    else:
        print("Launching interactive MuJoCo viewer...")
        mujoco.viewer.launch(model, data, show_left_ui=True, show_right_ui=True)

if __name__ == "__main__":
    main()
