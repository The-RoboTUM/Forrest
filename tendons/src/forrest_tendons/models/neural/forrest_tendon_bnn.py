# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PyTorch neural tendon model with Bayesian head for Forrest humanoid robot.

Integrates the trained energy-based Identix tendon model weights (params.npz).
Extracts 8 active tendon joint torques and computes Monte Carlo sampled mean and variance.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Coordinate mapping:
# The full robot model has 30 DoFs; the tendon BLNN identifies elastic potential
# on 8 active joints:
# Left leg:
#   index 11: l3f_femorotibial_front
#   index 12: l4f_intertarsal_front
#   index 15: l5_metatarsophalangeal
#   index 16: l6_interphalangeal
# Right leg:
#   index 23: r3f_femorotibial_front
#   index 24: r4f_intertarsal_front
#   index 27: r5_metatarsophalangeal
#   index 28: r6_interphalangeal

ACTIVE_LEFT_DOFS = (11, 12, 15, 16)
ACTIVE_RIGHT_DOFS = (23, 24, 27, 28)
ACTIVE_8_DOFS = ACTIVE_LEFT_DOFS + ACTIVE_RIGHT_DOFS

ACTIVE_TENDON_JOINT_NAMES_LEFT = (
    "l3f_femorotibial_front",
    "l4f_intertarsal_front",
    "l5_metatarsophalangeal",
    "l6_interphalangeal",
)
ACTIVE_TENDON_JOINT_NAMES_RIGHT = (
    "r3f_femorotibial_front",
    "r4f_intertarsal_front",
    "r5_metatarsophalangeal",
    "r6_interphalangeal",
)
ACTIVE_TENDON_JOINT_NAMES = ACTIVE_TENDON_JOINT_NAMES_LEFT + ACTIVE_TENDON_JOINT_NAMES_RIGHT

DEFAULT_NPZ_PATH = "../Identix/deploy/forrest_full_robot/20260806_140556/params.npz"

# Cache for singleton instances per (path, device)
_CACHED_MODELS: dict[tuple[str, str], ForrestTendonBNN] = {}


def resolve_bnn_weights_path(path: str | Path | None = None) -> Path:
    """Resolve the location of params.npz across common workspace layouts."""
    if path is not None:
        p = Path(path).expanduser().resolve()
        if p.exists():
            return p

    env_path = os.getenv("ISAACLAB_FORREST_BNN_PARAMS")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.exists():
            return p

    # Candidate locations based on workspace structure
    file_dir = Path(__file__).resolve()
    candidates = [
        Path(DEFAULT_NPZ_PATH),
        Path.cwd() / DEFAULT_NPZ_PATH,
        file_dir.parents[5] / "Identix/deploy/forrest_full_robot/20260806_140556/params.npz",
        file_dir.parents[6] / "Identix/deploy/forrest_full_robot/20260806_140556/params.npz",
        file_dir.parents[7] / "Identix/deploy/forrest_full_robot/20260806_140556/params.npz",
        Path("/home/robotum/Documents/humanoid_workspace/Identix/deploy/forrest_full_robot/20260806_140556/params.npz"),
    ]
    for c in candidates:
        if c.exists():
            return c.resolve()

    raise FileNotFoundError(
        f"Could not find Forrest tendon BNN params.npz at {path} or standard search paths. "
        "Set environment variable ISAACLAB_FORREST_BNN_PARAMS or pass explicit npz_path."
    )


class SingleLegTendonBNN(nn.Module):
    """Sub-network modeling the 4-DoF elastic potential for one leg."""

    def __init__(self, weights: dict[str, np.ndarray], source_name: str, device: torch.device | str = "cpu"):
        super().__init__()
        self.device = torch.device(device)

        # Input layer: 12 (encoded: [q, sin(q), cos(q)]) -> 128
        self.w_in = nn.Parameter(
            torch.from_numpy(weights[f"elastic.{source_name}_in.kernel"].T).to(device=self.device, dtype=torch.float32)
        )
        self.b_in = nn.Parameter(
            torch.from_numpy(weights[f"elastic.{source_name}_in.bias"]).to(device=self.device, dtype=torch.float32)
        )

        # 3 Residual hidden layers: 128 -> 128
        self.h_w = nn.ParameterList(
            [
                nn.Parameter(
                    torch.from_numpy(weights[f"elastic.{source_name}_hidden_{i}.kernel"].T).to(
                        device=self.device, dtype=torch.float32
                    )
                )
                for i in range(3)
            ]
        )
        self.h_b = nn.ParameterList(
            [
                nn.Parameter(
                    torch.from_numpy(weights[f"elastic.{source_name}_hidden_{i}.bias"]).to(
                        device=self.device, dtype=torch.float32
                    )
                )
                for i in range(3)
            ]
        )

        # Bayesian Head: 128 -> 1
        self.w_mean = nn.Parameter(
            torch.from_numpy(weights[f"elastic.{source_name}_bayesian_head.kernel_mean"].T).to(
                device=self.device, dtype=torch.float32
            )
        )
        self.w_rho = nn.Parameter(
            torch.from_numpy(weights[f"elastic.{source_name}_bayesian_head.kernel_rho"].T).to(
                device=self.device, dtype=torch.float32
            )
        )
        self.b_mean = nn.Parameter(
            torch.from_numpy(weights[f"elastic.{source_name}_bayesian_head.bias_mean"]).to(
                device=self.device, dtype=torch.float32
            )
        )
        self.b_rho = nn.Parameter(
            torch.from_numpy(weights[f"elastic.{source_name}_bayesian_head.bias_rho"]).to(
                device=self.device, dtype=torch.float32
            )
        )

    def forward(
        self,
        q_4d: torch.Tensor,
        sample_particles: bool = False,
        num_particles: int = 8,
        posterior_std_min: float = 1e-6,
    ) -> torch.Tensor:
        """Computes scalar potential energy for 4 leg DoFs.

        Args:
            q_4d: (..., 4) tensor containing 4 joint angles in radians.
            sample_particles: Whether to sample variational Gaussian weights.
            num_particles: Number of Monte Carlo particles.
            posterior_std_min: Minimum standard deviation floor.

        Returns:
            If sample_particles=False: (..., ) scalar potential energy.
            If sample_particles=True: (num_particles, ..., ) potential energies.
        """
        # raw_sincos encoding: [q, sin(q), cos(q)] -> dim 12
        features = torch.cat([q_4d, torch.sin(q_4d), torch.cos(q_4d)], dim=-1)
        x = torch.tanh(features @ self.w_in.T + self.b_in)

        # Residual hidden blocks
        for w, b in zip(self.h_w, self.h_b):
            x = torch.tanh(x @ w.T + b) + x

        if not sample_particles:
            v = x @ self.w_mean.T + self.b_mean
            return v.squeeze(-1)

        # Variational particle sampling: W ~ N(w_mean, sigma^2)
        w_std = torch.nn.functional.softplus(self.w_rho) + posterior_std_min
        b_std = torch.nn.functional.softplus(self.b_rho) + posterior_std_min
        eps_w = torch.randn((num_particles, *self.w_mean.shape), dtype=self.w_mean.dtype, device=self.w_mean.device)
        eps_b = torch.randn((num_particles, *self.b_mean.shape), dtype=self.b_mean.dtype, device=self.b_mean.device)
        w = self.w_mean.unsqueeze(0) + w_std.unsqueeze(0) * eps_w
        b = self.b_mean.unsqueeze(0) + b_std.unsqueeze(0) * eps_b

        v = torch.einsum("...f,pof->p...", x, w) + b
        return v


class ForrestTendonBNN(nn.Module):
    """Full 8-DoF active tendon Bayesian Neural Network for Forrest.

    Computes passive tendon generalized torques via autodiff dV/dq, with support
    for deterministic evaluation or Monte Carlo particle sampling for epistemic
    mean and variance.
    """

    def __init__(self, npz_path: str | Path | None = None, device: torch.device | str = "cpu"):
        super().__init__()
        self.device = torch.device(device)
        self.weights_path = resolve_bnn_weights_path(npz_path)
        weights = dict(np.load(self.weights_path))
        self.left_net = SingleLegTendonBNN(weights, "source_0", device=self.device)
        self.right_net = SingleLegTendonBNN(weights, "source_1", device=self.device)

    def forward_torques(
        self,
        q_active: torch.Tensor,
        sample_particles: bool = False,
        num_particles: int = 8,
    ) -> torch.Tensor:
        """Calculates 8-DoF tendon torques via autodiff dV/dq.

        Args:
            q_active: (..., 8) tensor of angles in radians: [l3f, l4f, l5, l6, r3f, r4f, r5, r6].
            sample_particles: Whether to use Bayesian sampling.
            num_particles: Number of Monte Carlo particles.

        Returns:
            If sample_particles=False: (..., 8) torques in N*m.
            If sample_particles=True: (num_particles, ..., 8) torques in N*m.
        """
        was_1d = q_active.ndim == 1
        if was_1d:
            q_active = q_active.unsqueeze(0)

        with torch.inference_mode(False), torch.enable_grad():
            q_in = q_active.detach().clone().to(device=self.device, dtype=torch.float32).requires_grad_(True)
            q_left = q_in[..., :4]
            q_right = q_in[..., 4:]

            if not sample_particles:
                v_l = self.left_net(q_left, sample_particles=False)
                v_r = self.right_net(q_right, sample_particles=False)
                v_total = v_l.sum() + v_r.sum()
                (grad,) = torch.autograd.grad(v_total, q_in, create_graph=False)
                if was_1d:
                    grad = grad.squeeze(0)
                return grad

            # Batched particle sampling
            v_l = self.left_net(q_left, sample_particles=True, num_particles=num_particles)  # (P, ...)
            v_r = self.right_net(q_right, sample_particles=True, num_particles=num_particles)  # (P, ...)

            torques = []
            for p in range(num_particles):
                vp = v_l[p].sum() + v_r[p].sum()
                (gp,) = torch.autograd.grad(vp, q_in, retain_graph=(p < num_particles - 1), create_graph=False)
                if was_1d:
                    gp = gp.squeeze(0)
                torques.append(gp)
            return torch.stack(torques, dim=0)  # Shape (P, ..., 8)

    def forward_mean_var(
        self,
        q_active: torch.Tensor,
        num_particles: int = 8,
        unbiased: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mean and variance of tendon torques across Monte Carlo particles.

        Args:
            q_active: (..., 8) tensor of angles in radians.
            num_particles: Number of Monte Carlo samples.
            unbiased: Whether to use Bessel's correction (N-1 divisor).

        Returns:
            (mean, variance): Two tensors each of shape (..., 8).
        """
        torques = self.forward_torques(q_active, sample_particles=True, num_particles=num_particles)
        mean = torques.mean(dim=0)
        var = torques.var(dim=0, unbiased=unbiased)
        return mean, var

    def forward_features(
        self,
        q_active: torch.Tensor,
        num_particles: int = 8,
        include_std: bool = False,
    ) -> torch.Tensor:
        """Compute concatenated [mean, variance] (shape (..., 16)) for RL observation."""
        mean, var = self.forward_mean_var(q_active, num_particles=num_particles)
        if include_std:
            std = torch.sqrt(torch.clamp(var, min=1e-8))
            return torch.cat([mean, var, std], dim=-1)
        return torch.cat([mean, var], dim=-1)


def get_forrest_tendon_bnn(
    npz_path: str | Path | None = None,
    device: torch.device | str = "cpu",
) -> ForrestTendonBNN:
    """Return a cached ForrestTendonBNN singleton for the specified path and device."""
    resolved_path = resolve_bnn_weights_path(npz_path)
    device_str = str(device)
    key = (str(resolved_path), device_str)
    if key not in _CACHED_MODELS:
        _CACHED_MODELS[key] = ForrestTendonBNN(resolved_path, device=device)
    return _CACHED_MODELS[key]
