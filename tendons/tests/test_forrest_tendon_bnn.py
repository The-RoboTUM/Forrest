# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest
import torch

from forrest_tendons.models.neural import (
    ACTIVE_8_DOFS,
    ACTIVE_TENDON_JOINT_NAMES,
    get_forrest_tendon_bnn,
    resolve_bnn_weights_path,
)

# Reference values from Identix golden verification at q = 0
GOLDEN_TAU_Q0 = np.array(
    [18.439198, 12.489326, -4.789853, 4.055217, 26.731756, -14.796505, 35.590973, 6.357970],
    dtype=np.float32,
)


def _weights_available() -> bool:
    try:
        resolve_bnn_weights_path()
    except FileNotFoundError:
        return False
    return True


# The weights live in the Identix repository (or ISAACLAB_FORREST_BNN_PARAMS), not here.
needs_weights = pytest.mark.skipif(not _weights_available(), reason="BNN weights (params.npz) not found")


@needs_weights
def test_weights_path_resolution():
    path = resolve_bnn_weights_path()
    assert path.exists()
    assert path.name == "params.npz"


def test_active_joint_names_count():
    assert len(ACTIVE_TENDON_JOINT_NAMES) == 8
    assert len(ACTIVE_8_DOFS) == 8
    assert ACTIVE_8_DOFS == (11, 12, 15, 16, 23, 24, 27, 28)


@needs_weights
def test_golden_parity_at_q_zero():
    model = get_forrest_tendon_bnn(device="cpu")
    q0 = torch.zeros((1, 8), dtype=torch.float32)

    # Deterministic torques via posterior mean
    tau = model.forward_torques(q0, sample_particles=False)
    assert tau.shape == (1, 8)

    tau_np = tau.detach().cpu().numpy()[0]
    max_err = np.max(np.abs(tau_np - GOLDEN_TAU_Q0))
    # PyTorch matches JAX reference within < 5e-5 N*m
    assert max_err < 5e-5, f"Max error from golden reference exceeded: {max_err}"


@needs_weights
def test_particle_sampling_mean_var_shapes():
    model = get_forrest_tendon_bnn(device="cpu")
    batch_size = 4
    q = torch.zeros((batch_size, 8), dtype=torch.float32)

    mean, var = model.forward_mean_var(q, num_particles=16)
    assert mean.shape == (batch_size, 8)
    assert var.shape == (batch_size, 8)
    assert torch.all(var >= 0.0)

    # Deterministic seed test for forward_features
    torch.manual_seed(42)
    mean_expected, var_expected = model.forward_mean_var(q, num_particles=16)

    torch.manual_seed(42)
    features = model.forward_features(q, num_particles=16)
    assert features.shape == (batch_size, 16)
    torch.testing.assert_close(features[:, :8], mean_expected)
    torch.testing.assert_close(features[:, 8:], var_expected)


@needs_weights
def test_cuda_execution_if_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    device = "cuda:0"
    model = get_forrest_tendon_bnn(device=device)
    batch_size = 128
    q = torch.zeros((batch_size, 8), device=device, dtype=torch.float32)

    mean, var = model.forward_mean_var(q, num_particles=8)
    assert mean.device.type == "cuda"
    assert var.device.type == "cuda"
    assert mean.shape == (batch_size, 8)
    assert var.shape == (batch_size, 8)
