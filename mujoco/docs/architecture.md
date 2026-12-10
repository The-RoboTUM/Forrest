# Architecture

## Data flow

```
../models/v1/*.yaml ──► forrest-build-model ──► models/proposed.xml
  (tendons, pulleys,          (tendons/builder.py,      (MuJoCo scene with native tendons;
   actuators, PPO)             + analytic model)         committed, so nobody needs to rebuild)
         │                                                   │
         ▼                                                   ▼
   config.load_profile ─────► sim/warp_sim.WarpSim ◄─────────┘
   (actuator gains, limits)    batched MuJoCo Warp simulation, GPU tendon switcher, motor models
                                       │
                                       ▼
configs/current/      ──►  rl/env.ForrestEnv  ──► RSL-RL PPO (cli/train.py) ──► logs/rsl_rl/<run>/
  (reward weights, task)      observations, rewards,                               model_<it>.pt, env_cfg.json
                              gait clock, curriculum                                      │
                                                                                          ▼
                                                      forrest-view / forrest-play (CPU) ◄─ policies/<name>/
```

A trained run saves its full environment settings in `env_cfg.json`, so a policy always runs in exactly the
environment it was trained in. The play commands read that file. A policy folder in `policies/` is the actor
network (`policy.pt`) plus that file.

## Package

| module | responsibility |
|---|---|
| `paths.py` | where everything is: this folder, the shared robot description (`../models/complex`), profile → model mapping, resolving paths from old or foreign run configs. Repository-wide folders (`models/<v>/`, `policies/`) come from `forrest_core.paths` |
| `cfg/` | `ForrestCfg` = `forrest_core.ModelSpec` (physics) + `EnvCfg` + PPO; the shared dataclasses are re-exported from `forrest_core` |
| `legacy.py` | `stamp_policy`: backfills `params/` of old policies; delete when none is left |
| `config.py` | loads parameter profiles (YAML with `includes`); `load_tendons` reads their `tendons:` section through forrest_tendons |
| `sim/start_pose.py` | Isaac's initial state, shared by every tool so all runs start identically |
| `sim/tendon_switch.py` | picks each switched tendon's active cable version (states A–D) on the CPU |
| `sim/motors.py` | datasheet models of the real actuators (HEJ 90, HEJ 70 differential, AK10-9) |
| `sim/warp_sim.py` | `WarpSim`: thousands of robots on the GPU; actuator settings from the profile, GPU tendon switcher, motor torque-speed curves and heating, per-robot randomization, CUDA-graph stepping |
| `rl/env.py` | `ForrestEnv` and `EnvCfg`: the locomotion task as an RSL-RL `VecEnv`. Every reward term is documented at the top of the file |
| `rl/symmetry.py` | left/right mirror maps for symmetry augmentation and the mirror loss |
| `rl/checkpoint.py` | finds and loads policies and their `env_cfg.json` (actor only: no RSL-RL or GPU needed) |
| `tendons/builder.py` | builds a native-tendon model from the robot scene and a profile, and fits it to the analytic model |
| `tendons/comparison.py` | runs native and analytic tendons on the same robot (scenarios, viewer, plots) |
| `tendons/validation.py` | the pass/fail tendon checks |
| `cli/` | thin command-line front ends, installed as `forrest-*` commands |

`forrest_core` (repository `core/`) holds what Isaac and ROS 2 share with this package: model spec, policy interface, ROS 2 mapping, `sim_id` and bundles. It imports no simulator. Dependencies point one way: `cli` → `rl` → `sim` → `config`/`paths` → `forrest_core`. `tendons` uses `sim` and the analytic
model (`forrest_tendons`, the repository's `tendons/` folder). Nothing in `sim` or `rl` imports `forrest_tendons`.

## Conventions

- **One active model.** `../models/v1/` (parameters) builds `models/proposed.xml`; `configs/current/` only has `training.yaml` and `ppo.yaml`; the older `isaac` and `hardware` profiles are in `configs/legacy/`. `paths.PROFILE_DIRS` and `paths.PROFILE_MODELS`
  is the single list of them.
- **Paths in configs are repository-relative.** `paths.repo_path` also maps absolute paths from other machines
  (e.g. `/workspace/.../forrest-mujoco/...`) and names from older versions of the repository, so old run
  folders keep working.
- **Units:** SI throughout (m, rad, N, N·m). Angles in configs and docs are in degrees where stated.
- **Joint names** are the URDF's (`r3f_femorotibial_front` ...). The analytic model's joints map as j3 knee,
  j4 ankle, j5 toe base, j6 toe, j8 knee winch (`tendons.builder.LEGS`).
- **Leg order** is left, right wherever both legs are stacked (`sim.tendon_switch.SIDES`).

## Where to change things

| you want to | change |
|---|---|
| reward weights, speeds, task settings for a run | `configs/current/training.yaml`, or `--weight` / `--env` |
| add a reward term | `rl/env.py`: an entry in `EnvCfg.weights` (default 0), its computation in `ForrestEnv._rewards`, a line in the module docstring |
| add an observation | `rl/env.py` `_observations`, and its mirror rule in `rl/symmetry.py` (the symmetry test catches mismatches) |
| motor data (nominal) | `sim/motors.py` |
| parameter distributions for robust training | `../models/v1/sim2real.yaml` |
| actuator gains, effort and speed limits (Isaac model) | `../models/v1/actuators.yaml` |
| tendon parameters, pulleys, attachments | `models/v1/tendons.yaml` (repository root), then `forrest-build-model` and `forrest-check-tendons` |
| the robot itself (links, joints, meshes) | `../models/complex` (see its README), then rebuild the models |

---
← [Getting started](getting-started.md) · [README](../README.md) · Next: [Training](training.md) →
