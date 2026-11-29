"""The computation behind the reference test, independent of which implementation it runs on.

`capture.py` runs it on IsaacNext's original code to produce `tendon_reference.npz`; `test_reference.py`
runs it on `forrest_tendons` and compares. Both pass in the modules to use, so the harness itself
imports neither.

Per profile it records:
  - TendonData derived tensors (wrap angles, section lengths, offsets, ...), with no randomization
  - delta lengths and energy, eager path and TorchScript path
  - joint torques dE/dq by autograd, from both paths (the Isaac manager uses both)
  - link torques from TendonTorqueMapper, eager and TorchScript
  - one randomized TendonData (seeded torch RNG, synthetic ranges because every real profile has all ranges
    at zero). This part is order-sensitive: it changes if the order of the uniform_() calls in
    TendonData.__init__ changes, even when the physics is the same. If only this part fails after a
    refactor, check that before suspecting the model.

Note: `energy` is the sum over the batch (a scalar), so that one autograd call yields every row's torque;
per-row energies are the per-tendon entries.
"""

from __future__ import annotations

import dataclasses
from types import ModuleType
from typing import NamedTuple

import numpy as np
import torch

DEVICE = "cpu"
BATCH = 256  # TendonData doubles it: rows [0, B) are the left leg, [B, 2B) the right leg
SEED_ANGLES = 0
SEED_RANDOMIZATION = 1234
RTOL, ATOL = 1e-5, 1e-6
TENDONS = ("gst", "dft", "kft", "edt1", "edt2")  # order of the TorchScript delta-length tuple


class Modules(NamedTuple):
    constants: ModuleType
    tendon_data: ModuleType
    energy_model: ModuleType
    torque_mapper: ModuleType


def close(actual: np.ndarray, expected: np.ndarray) -> bool:
    """Elementwise rtol, plus an atol scaled to the array's magnitude: float32 noise near zero (e.g. a 6e-5 Nm
    difference on a torque array whose max is 870 Nm) must not count as a change."""
    scale = float(np.nanmax(np.abs(expected))) if expected.size else 0.0
    return bool(np.allclose(actual, expected, rtol=RTOL, atol=max(ATOL, RTOL * scale), equal_nan=True))


def make_joint_angles(limits: np.ndarray) -> np.ndarray:
    """(2B, 5) radians: special poses first, then uniform samples inside the given (5, 2) joint limits."""
    lo, hi = limits[:, 0], limits[:, 1]
    special = [np.zeros(5), lo, hi, (lo + hi) / 2]
    for i in range(5):  # one joint at each limit, the others at zero
        for v in (lo[i], hi[i]):
            p = np.zeros(5)
            p[i] = v
            special.append(p)
    rng = np.random.default_rng(SEED_ANGLES)
    samples = rng.uniform(lo, hi, size=(2 * BATCH - len(special), 5))
    q = np.vstack([special, samples])
    # Interleave so both legs see special poses: left gets even rows, right gets odd rows.
    return np.concatenate([q[0::2], q[1::2]]).astype(np.float32)


def synthetic_ranges(constants: ModuleType):
    """Additive ranges for every randomized constant: stiffness +-1000 N/m, angles +-0.02 rad, lengths +-1 mm."""

    def half_width(name: str) -> float:
        if "stiffness" in name:
            return 1000.0
        if any(s in name for s in ("theta", "angle", "phi")):
            return 0.02
        return 1e-3

    base = constants.dummy_randomization
    changes = {}
    for f in dataclasses.fields(base):
        value = getattr(base, f.name)
        a = half_width(f.name)
        if isinstance(value, tuple):
            changes[f.name] = (-a, a)
        elif isinstance(value, list):
            changes[f.name] = [(-a, a) for _ in value]
        else:
            raise TypeError(f"unexpected randomization field {f.name}: {type(value)}")
    return dataclasses.replace(base, **changes)


def _tensors_of(obj, prefix: str) -> dict[str, np.ndarray]:
    return {
        f"{prefix}/{k}": v.detach().cpu().numpy() for k, v in sorted(vars(obj).items()) if isinstance(v, torch.Tensor)
    }


def run_profile(m: Modules, name: str, tc, q_np: np.ndarray, *, randomized: bool) -> dict[str, np.ndarray]:
    """All outputs for one set of constants `tc` (None = the TendonConstants class defaults)."""
    C, TD = m.constants, m.tendon_data
    tc = C.TendonConstants() if tc is None else tc
    out: dict[str, np.ndarray] = {}

    td = TD.TendonData(BATCH, randomization_ranges=C.dummy_randomization, tc=tc, device=DEVICE)
    out.update(_tensors_of(td, f"{name}/tendon_data"))
    model = m.energy_model.AnalyticTendonEnergyModel(td)
    mapper = m.torque_mapper.TendonTorqueMapper(DEVICE)

    # Eager path, with torques by autograd like TendonManager._compute_torques_from_energy.
    q = torch.tensor(q_np, device=DEVICE).requires_grad_(True)
    res = model.energy(q)
    (tau,) = torch.autograd.grad(res.energy.sum(), q)
    out[f"{name}/eager/energy"] = res.energy.detach().numpy()
    for k, v in res.delta_lengths.items():
        out[f"{name}/eager/delta_l/{k}"] = v.detach().numpy()
    for k, v in res.per_tendon_energy.items():
        out[f"{name}/eager/energy/{k}"] = v.detach().numpy()
    out[f"{name}/eager/joint_torque"] = tau.numpy()

    # TorchScript path, as used by TendonManager in training.
    q = torch.tensor(q_np, device=DEVICE).requires_grad_(True)
    deltas = model.delta_lengths_jit(q)
    energy = model.energy_from_delta_lengths_jit(deltas)
    (tau_jit,) = torch.autograd.grad(energy.sum(), q)
    for k, v in zip(TENDONS, deltas):
        out[f"{name}/jit/delta_l/{k}"] = v.detach().numpy()
    out[f"{name}/jit/energy"] = energy.detach().numpy()
    out[f"{name}/jit/joint_torque"] = tau_jit.numpy()
    with torch.no_grad():
        out[f"{name}/jit/energy_jit"] = model.energy_jit(torch.tensor(q_np, device=DEVICE)).numpy()

    left, right = tau[:BATCH], tau[BATCH:]
    out[f"{name}/link_torque/eager"] = mapper.joint_to_link_torques(left, right, batch_size=BATCH).numpy()
    out[f"{name}/link_torque/jit"] = mapper.joint_to_link_torques_jit(left, right, batch_size=BATCH).clone().numpy()

    if randomized:
        torch.manual_seed(SEED_RANDOMIZATION)
        td_r = TD.TendonData(BATCH, randomization_ranges=synthetic_ranges(C), tc=tc, device=DEVICE)
        out.update(_tensors_of(td_r, f"{name}/randomized/tendon_data"))
        model_r = m.energy_model.AnalyticTendonEnergyModel(td_r)
        out[f"{name}/randomized/energy"] = model_r.energy(torch.tensor(q_np, device=DEVICE)).energy.detach().numpy()
    return out


def compute(m: Modules, profiles: dict[str, object], q_np: np.ndarray) -> dict[str, np.ndarray]:
    """profiles: name -> TendonConstants (or None for the class defaults, which skips the randomized case)."""
    torch.set_num_threads(1)  # deterministic reductions
    arrays: dict[str, np.ndarray] = {}
    for name, tc in profiles.items():
        # The geometry is @torch.jit.script: the first calls run unoptimized, later ones fused, and the two
        # differ by float32 rounding (~3e-7 relative in the torques). Warm up so we compare the steady state.
        run_profile(m, name, tc, q_np, randomized=tc is not None)
        arrays.update(run_profile(m, name, tc, q_np, randomized=tc is not None))
    return arrays


def self_checks(arrays: dict[str, np.ndarray]) -> list[str]:
    """What must hold inside one run: finite values, eager == TorchScript, both torque mappers agree."""
    problems = []
    for k, v in arrays.items():
        if np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v)):
            problems.append(f"non-finite values in {k} ({np.sum(~np.isfinite(v))} entries)")
    for k in arrays:
        if "/jit/" in k and not k.endswith("energy_jit"):
            e = k.replace("/jit/", "/eager/")
            if e in arrays and not close(arrays[k], arrays[e]):
                problems.append(f"eager and TorchScript disagree: {k}")
        if k.endswith("/jit/energy_jit") and not close(arrays[k], arrays[k.replace("/jit/energy_jit", "/eager/energy")]):
            problems.append(f"energy_jit and eager energy disagree in {k.split('/')[0]}")
        if k.endswith("/link_torque/jit") and not close(arrays[k], arrays[k.replace("/jit", "/eager")]):
            problems.append(f"link torque mappers disagree in {k.split('/')[0]}")
    return problems
