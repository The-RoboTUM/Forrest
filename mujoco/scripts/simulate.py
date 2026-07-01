#!/usr/bin/env python3
import os
import sys
import argparse
import torch
import numpy as np
import mujoco
import mujoco.viewer

# Append src/ to Python path to import isaaclab.tendons
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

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
    def __init__(self, model, tendon_damping=None):
        self.device = "cpu"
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

    def step(self, mj_model, mj_data):
        dt = mj_model.opt.timestep

        # Read joint angles
        q_left = torch.tensor([mj_data.qpos[idx] for idx in self.qpos_ids_left], dtype=torch.float32, device=self.device)
        q_right = torch.tensor([mj_data.qpos[idx] for idx in self.qpos_ids_right], dtype=torch.float32, device=self.device)

        # Batch left and right leg: shape (2, 5)
        joint_angles = torch.stack([q_left, q_right], dim=0)
        joint_angles.requires_grad_(True)

        with torch.inference_mode(False), torch.enable_grad():
            output = self.model.energy(joint_angles, debug=False)
            
            # Compute damping and add to total potential energy
            damping = self._damping_potential(output.delta_lengths, dt)
            total_energy = output.energy + damping

            # Autograd joint torques (dE/dq)
            tendon_torques = torch.autograd.grad(
                outputs=total_energy,
                inputs=joint_angles,
                create_graph=False,
                allow_unused=False,
            )[0]

            self._store_delta_lengths(output.delta_lengths)

        # Torques applied to joints are -dE/dq
        torques_left = -tendon_torques[0].detach().numpy()
        torques_right = -tendon_torques[1].detach().numpy()

        # Zero out controlled DOFs in qfrc_applied, then apply computed torques
        mj_data.qfrc_applied[self.dof_ids_left] = 0.0
        mj_data.qfrc_applied[self.dof_ids_right] = 0.0

        for i, dof_id in enumerate(self.dof_ids_left):
            mj_data.qfrc_applied[dof_id] += torques_left[i]

        for i, dof_id in enumerate(self.dof_ids_right):
            mj_data.qfrc_applied[dof_id] += torques_right[i]


def main():
    parser = argparse.ArgumentParser(description="Forrest Robot MuJoCo Tendon Simulation")
    parser.add_argument("xml", nargs="?", default="/home/humanoid/robot_models/forrest_urdf/urdf/scene_forrest_isaac.xml",
                        help="Path to the MuJoCo XML file")
    args = parser.parse_args()

    print(f"Loading MuJoCo model from: {args.xml}")
    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)

    # Initialize the custom tendon manager
    tendon_manager = MujocoTendonManager(model)

    # Reset to default keyframe
    if model.nkey > 0:
        print("Resetting simulation to keyframe 'zero'")
        mujoco.mj_resetDataKeyframe(model, data, 0)
        # Apply keyframe ctrl targets to the actuators
        data.ctrl[:] = model.key_ctrl[0]

    # Set up the control callback
    def controller_callback(model, data):
        # Apply tendon torques
        tendon_manager.step(model, data)

    mujoco.set_mjcb_control(controller_callback)

    # Launch the interactive MuJoCo viewer
    print("Launching interactive MuJoCo viewer...")
    mujoco.viewer.launch(model, data, show_left_ui=True, show_right_ui=True)


if __name__ == "__main__":
    main()
