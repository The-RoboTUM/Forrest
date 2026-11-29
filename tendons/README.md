# the Forrest tendon model

`Forrest/tendons/` computes what Forrest's passive tendon network does to the leg joints: from the joint angles
it gives each tendon's stretch, the elastic energy, and (by autograd) the joint torques.

It is plain PyTorch and **independent of any simulator**. MuJoCo (`mujoco/`) and Isaac Lab (`isaac/`) both use
it; neither is imported here, and a test enforces that.

| | |
|---|---|
| Owner | _TBD_ (see the root README) |
| Depends on | `torch>=2.7`, `numpy`, `pyyaml`; `matplotlib` for the `[viz]` extra |
| Used by | `mujoco/` (builds the native MuJoCo tendons from it, checks them against it), `isaac/` (applies its torques every step) |
| Origin | IsaacNext `source/isaaclab/isaaclab/tendons`, branch `feature/full-model` @ `8e59b54e87`, imported with history (`git log --follow` works) |

---

## Install and test

```bash
pip install -e "tendons[viz,dev]"     # from the repository root; drop [viz] if you don't draw
pytest tendons
```

The 4 BNN tests skip unless the neural model's weights are found (see [Neural model](#neural-model-bnn)).

---

## Quick start

```python
import torch
from forrest_tendons import AnalyticTendonEnergyModel, TendonData, dummy_randomization, load_tendon_parameters

params = load_tendon_parameters("path/to/profile")       # a YAML file or a folder of them (see Parameters)
tc = params.to_tendon_constants(device="cpu")             # named values -> tensors

num_robots = 4
td = TendonData(num_robots, dummy_randomization, tc=tc, device="cpu")   # 2 * num_robots rows: left legs, then right legs
model = AnalyticTendonEnergyModel(td)

q = torch.zeros(2 * num_robots, 5)        # columns j3 j4 j5 j6 j8, radians, simulator joint angles
q[:, 0] = -0.6                            # bend the knee
q.requires_grad_(True)

out = model.energy(q)
(dE_dq,) = torch.autograd.grad(out.energy, q)
tau = -dE_dq                              # tendon torque on each joint [N m], shape (2 * num_robots, 5)

out.delta_lengths["gst"]                  # (8,) stretch per leg [m]; negative = stretched (taut)
out.per_tendon_energy["gst"]              # (8,) energy per leg [J]
```

---

## How the model works

### The tendon network (per leg)

Six motors drive each leg; five tendons couple the joints passively.

| Tendon | Route | Role |
|---|---|---|
| **GST** global spring tendon | spring at the hip → j3 pulley → big j4 pulley (r 0.10) ⟂ small j4 pulley (r 0.05) → j5 → under j6 → toe tip | main elastic element |
| **DFT** disengagement flexor | back of the tarsus (above j5) → back of j5 → under j6 → toe tip | disengages the GST at the end of stance |
| **KFT** knee flexor | knee-flexor winch (coaxial with the hip, j8) → connector on the shin near j3 | lifts the leg in swing |
| **EDT-1** digit extensor | front of the shin (above j4) → front of j5 → foot link (j5–j6) | couples ankle extension to digit extension |
| **EDT-2** digit extensor | front of the shin (above j4) → front of j5 → over j6 → toe tip | same, over both distal joints |

The model's joints, in this column order everywhere:

| Column | Joint | URDF name (`l…` / `r…`) |
|---|---|---|
| 0 | j3 knee | `*3f_femorotibial_front` |
| 1 | j4 ankle | `*4f_intertarsal_front` |
| 2 | j5 MTP | `*5_metatarsophalangeal` |
| 3 | j6 toe | `*6_interphalangeal` |
| 4 | j8 knee-flexor winch | `*8_knee_flexor` |

The names are in `models/analytic/constants.py` (`joint_names_left`, `joint_names_right`), the index constants
in `models/analytic/indices.py` (`I_JOINT_3` … `I_JOINT_8`).

### From joint angles to torques

The model is **planar**: each leg is a 2-D chain in its sagittal plane, with j2 (hip flexion, also the axis of
the j8 winch) at the origin. The pipeline is:

```
YAML profile ─ load_tendon_parameters ─▶ TendonParameters        named values ("gst_3", "chain_56", ...)
                 .to_tendon_constants ─▶ TendonConstants         the same as tensors
             TendonData(batch, ranges) ─▶ TendonData              per-leg tensors + everything that does not
                                                                  depend on q (wrap angles, section lengths, offsets),
                                                                  randomized per row if ranges are non-zero
joint angles q ─ geometry/kinematics ──▶ thetas, qs              joint angles in the model's frame (sign + offset)
               ─ geometry/shared ──────▶ shared geometry          terms several tendons need, computed once
               ─ geometry/{gst,dft,...}▶ Δl per tendon           path length vs rest length, by engagement state
               ─ spring_energy ────────▶ E = Σ ½ k Δl²           only for taut tendons (Δl ≤ 0)
               ─ torch.autograd ───────▶ τ = −∂E/∂q
```

**Engagement states.** GST, DFT and EDT-2 pass the two small pulleys j5 and j6. Depending on the angles the cable
wraps both (state **A**), lifts off j5 (**B**), lifts off both (**C**) or lifts off j6 (**D**). Each tendon's
geometry file computes the length for every state and picks one per row; `energy(q, debug=True)` returns the
states (`GST_state_a` …) and ~160 intermediate tensors.

**GST compound pulley.** At j4 the upper GST cable (with the spring) winds on the big pulley and the lower cable on
the small pulley of the same free pulley; eliminating the pulley angle gives spring stretch =
upper path + 2 · lower path + const. That is why the GST has `upper_gst` and `lower_gst` lengths.

The derivation (equations, notation, states) is in the team's notes *Tendon-based Forrest Dynamics*. How the same
tendons are rebuilt natively in MuJoCo, and what was found while validating them, is in
[`mujoco/docs/tendons.md`](../mujoco/docs/tendons.md).

### Conventions to get right

These are the mistakes that are easy to make:

| What | Convention |
|---|---|
| Input `q` | shape `(2B, 5)`: rows `[0, B)` left legs, `[B, 2B)` right legs; columns j3 j4 j5 j6 j8; radians, as the simulator reports them. `joint_directions` flips signs into the model's frame internally. |
| `TendonData(B, ...)` | takes the number of **robots** and creates `2B` rows. |
| `Δl` (`delta_lengths`) | rest length − current path length [m]. **Negative = stretched.** A tendon is taut and stores energy only when `Δl ≤ 0`; otherwise it is slack and contributes nothing. |
| `energy` | a **scalar**: the sum over all rows and tendons, so one `autograd.grad` gives every row's gradient. Per-row values are in `per_tendon_energy`. |
| Torque sign | the physical tendon torque on a joint is **`τ = −∂E/∂q`**. `autograd.grad(energy, q)` returns `+∂E/∂q`, and so do Isaac's `TendonManager` and the BNN's `forward_torques`. |
| `TendonTorqueMapper` | turns `+∂E/∂q` into per-link torques `(B, 12, 3)` about the link y axis, applied to parent and child with opposite signs (which yields `−∂E/∂q` across the joint), and flips j3/j4 because their axes point along −y. This is for Isaac's link-wrench API only. **Don't** apply the j3/j4 flip to joint-space torques (e.g. MuJoCo `qfrc_applied`); that pushes j3/j4 the wrong way. |
| Damping | **not** part of this model. `TendonParameters.tendon_damping()` gives the coefficients; applying them is the simulator's job. |
| Randomization | each row is drawn independently, so a robot's left and right legs get different values. Draws use torch's global RNG; seed it for reproducibility. |
| Device | defaults to CPU. Pass `device=` to `to_tendon_constants` and `TendonData` for GPU. |

### Two execution paths

| | Eager | TorchScript |
|---|---|---|
| Call | `model.energy(q, debug=False)` | `model.energy_jit(q)`, or `model.energy_from_delta_lengths_jit(model.delta_lengths_jit(q))` to keep the Δl |
| Use for | analysis, debugging (`debug=True`), building models | the per-step loop in training |
| Torques | autograd | autograd (checked to match the eager gradient; Isaac's `TendonManager` warns against autograd through `energy_jit()`, but with torch 2.15 it works) |

Both use the same TorchScript-compiled geometry and agree to float32 precision. The first few calls run
unoptimized, so the very first result can differ from later ones by ~3e-7 relative.

---

## Parameters

A **profile** is a YAML file or folder. This package reads only its `tendons:` section; other sections (robot,
physics, training …) belong to the simulator packages and are ignored. Inside `tendons:`, **unknown keys raise an
error**, so a typo in a parameter fails loudly instead of being silently ignored. Keys you leave out keep the
typed defaults.

```yaml
tendons:
  baseline:
    stiffness:      {gst: 38100.0, dft: 100000.0, edt1: 100000.0, edt2: 100000.0, kft: 100000.0}   # N/m
    lengths:        {gst_spring_rest: 0.0352, upper_gst: 0.5722, lower_gst: 0.6646, dft: 0.2908,
                     edt1: 0.5393, edt2: 0.6034, kft: 0.4433}                                          # rest lengths, m
    joint_offsets_theta_deg: {j3: 225.066, j4: 224.484, j5: 180.0, j6: 270.0, j8: 180.0}
    joint_directions:        {j3: -1.0, j4: 1.0, j5: -1.0, j6: -1.0, j8: -1.0}
    pulley_radii:            {gst_3: 0.029, gst_4: 0.1, gst_4prime: 0.05, gst_5: 0.02, gst_6: 0.01, dft_5: 0.02,
                              dft_6: 0.01, edt1_5: 0.02, edt2_5: 0.02, edt2_6: 0.01, kft_8: 0.035}     # m
    chain_link_lengths:      {chain_23: 0.33, chain_38: 0.33, chain_34: 0.461, chain_4prime5: 0.357,
                              chain_56: 0.17, chain_67: 0.044}                                         # m
    connector_link_lengths_longitudinal: {gst_23: 0.1072, dft_c5: 0.057, edt1_c4: 0.071, edt1_5c: 0.088,
                                          edt2_c4: 0.072, kft_3c: 0.0635}                              # m
    connector_link_lengths_lateral:      {gst_23: 0.0, dft_c5: 0.022, edt1_c4: 0.006, edt1_5c: 0.007,
                                          edt2_c4: 0.017, kft_3c: 0.009}                               # m
    angles_deg: {gst_phi_23_j3: 98.874, angle_4prime5_to_j44prime: 124.069}
  randomization:            # additive [min, max] per value, same names as baseline
    stiffness: {gst: [-2000.0, 2000.0]}
  damping: {gst: 20.0, dft: 3.0, edt1: 3.0, edt2: 3.0, kft: 3.0}   # N s/m, applied by the simulator
```

(The values are the `proposed` profile, which MuJoCo training uses.)

Loading rules (`load_tendon_parameters`):

* **Folder:** `base.yaml`, `train.yaml`, `run.yaml`, `recording.yaml`, `agent.yaml` first (IsaacNext's layout),
  then every other `*.yaml` sorted by name (forrest-mujoco's one-file-per-topic layout).
* **`includes:`** (a path or list, relative to the file) is loaded before the file itself.
* **Later files override earlier ones**, key by key.

You can also build parameters in code with `TendonParameters.from_dict({...})` (the content of `tendons:`) or
`TendonParameters()` (typed defaults).

> **Where profiles live:** not in this package. For now they are in `mujoco/configs/` (`current` =
> `proposed`, `legacy/{hardware,isaac}`) and IsaacNext (`configs/forrest/default`). Where they move to in
> this repository, and who owns them (SysID), is still open. `tests/reference/profiles/` are **test fixtures**;
> don't use or edit them as real parameters.

---

## Code map

```
src/forrest_tendons/
  __init__.py               public API (below)
  parameter_loader.py       TendonParameters, load_tendon_parameters, YAML merging
  torque_mapper.py          joint torques -> Isaac link torques
  models/
    base.py                 TendonEnergyModel (interface), TendonModelOutput
    analytic/
      constants.py          TendonConstants, randomization ranges, joint/link names, sizes
      indices.py            I_JOINT_*, I_RADIUS_*, I_CHAIN_LINK_*, ... (tensor column indices)
      tendon_data.py        TendonData: batched, randomized, derived tensors; .to_jit()
      geometry/
        kinematics.py       q -> model angles (thetas, qs)
        shared.py           geometry used by several tendons
        gst.py dft.py kft.py edt1.py edt2.py   Δl per tendon, by engagement state
        lengths.py          all five Δl in one pass (eager and TorchScript)
      spring_energy.py      slack-aware ½ k Δl²
      analytic_energy_model.py   AnalyticTendonEnergyModel: the entry point
      jit_model.py          TorchScript entry points
      visualization/        matplotlib drawing of the leg and tendon paths ([viz] extra)
    neural/
      forrest_tendon_bnn.py Bayesian neural tendon model (Identix weights)
tests/
  test_reference.py         results must equal IsaacNext's (reference/)
  test_parameters.py        loader behaviour
  test_no_simulator_imports.py
  test_forrest_tendon_bnn.py
  reference/                harness.py, capture.py, tendon_reference.npz, profiles/
```

### Public API

Import these from `forrest_tendons`; everything else is internal and may change without notice.

| Name | What |
|---|---|
| `TendonParameters`, `load_tendon_parameters` | the `tendons:` section; `.to_tendon_constants(device=)`, `.to_tendon_randomization_ranges()`, `.tendon_damping()` |
| `TendonConstants`, `TendonConstantRandomizationRanges`, `dummy_randomization` | constants as tensors; ranges (all zero in `dummy_randomization`) |
| `TendonData` | `TendonData(num_robots, ranges, tc=, device=)` |
| `AnalyticTendonEnergyModel` | `.energy(q, debug=)`, `.delta_lengths(q)`, `.delta_lengths_jit(q)`, `.energy_from_delta_lengths_jit(...)`, `.energy_jit(q)` |
| `TendonEnergyModel`, `TendonModelOutput` | the interface a tendon model implements; `energy`, `per_tendon_energy`, `delta_lengths`, `debug` |
| `TendonTorqueMapper` | `.joint_to_link_torques(left, right, batch_size=)` and `_jit` |

---

## Neural model (BNN)

`forrest_tendons.models.neural` holds a Bayesian neural network trained by Identix: an alternative energy model
that also gives an uncertainty. It is **not** a drop-in for the analytic model:

* input `(..., 8)` with **both legs in the columns**: `[l3f, l4f, l5, l6, r3f, r4f, r5, r6]` (no j8);
* `forward_torques(q)` returns `+∂V/∂q` (negate for the joint torque); `forward_mean_var` / `forward_features`
  give Monte Carlo mean and variance (e.g. as an RL observation);
* weights (`params.npz`) are **not** in this repository. Pass the path, or set `ISAACLAB_FORREST_BNN_PARAMS`;
  otherwise it searches `../Identix/deploy/...`.

```python
from forrest_tendons.models.neural import get_forrest_tendon_bnn
bnn = get_forrest_tendon_bnn(device="cpu")      # cached
tau = -bnn.forward_torques(q8)
```

## Visualization

`models/analytic/visualization/` draws the leg chain and tendon paths with matplotlib (`KinematicChainAnimator`,
`TrajectoryOnlyAnimator`; recordings are loaded by `data.py`). `context.py` holds module-level `tc`/`td` that
start from the typed defaults. To draw a specific profile, replace them in `context`, `kinematics` and `paths`
(as `mujoco/src/forrest_mujoco/tendons/builder.py` does).

---

## Changing the code

* **Keep it simulator-free.** `test_no_simulator_imports.py` fails if anything imports isaaclab, omni, pxr, mujoco,
  jax or warp. Simulator glue goes into `mujoco/` or `isaac/`.
* **Refactoring must not change results.** `test_reference.py` compares 314 arrays (constants, Δl, energies,
  torques from both paths, link torques, a randomized case) for five profiles against what IsaacNext computed
  before the extraction, within rtol 1e-5. A 0.1 % change in one tendon's energy fails it.
* **When a physics change is intended** (a bug fix, new geometry): the reference test will fail. That is expected.
  Say so in the PR, tell `mujoco/` and `isaac/` (their models and policies depend on these numbers), then
  regenerate the reference on purpose. `tests/reference/capture.py` regenerates it from the original IsaacNext
  code. After an intended change, adapt it to capture from the commit that defines the new reference.
* If only the `randomized/...` arrays fail, check whether the order of the `uniform_()` calls in
  `TendonData.__init__` changed before suspecting the physics.

## Known issues

1. **Two sets of defaults.** `TendonConstants` (class defaults) and `TendonBaselineParameters` (config defaults)
   disagree, e.g. j3 offset 225.066° vs 227.671°, chain_56 0.17 vs 0.165 m. `TendonData(..., tc=None)` uses the
   class defaults, and so does Isaac's `TendonManager` when it gets no `TendonData`. Always pass
   `tc=params.to_tendon_constants(...)`. One set should be removed.
2. **All randomization ranges are zero** in every existing profile, so no tendon parameters are randomized in
   training today.
3. **`torch.jit.script` is deprecated** from torch 2.10 (the warning is silenced in pytest). Replacing it is a
   refactor the reference test can check.
4. **Model findings from the MuJoCo validation** ([`mujoco/docs/tendons.md`](../mujoco/docs/tendons.md) §6): the EDT-2 C/D decision
   uses the wrong angle (~70 % of "D" poses are geometrically C), the DFT state-B length has a constant ~16 mm
   offset, and the tendon stiffness values are still marked FIXME. None have been changed here.
5. **BNN weights** are found through hard-coded paths, one on another machine (`/home/robotum/...`).
