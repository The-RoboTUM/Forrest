# forrest-mujoco

MuJoCo simulation and reinforcement learning for **Forrest**, RoboTUM's ostrich-inspired biped.

- The leg tendon network (five spring-loaded cables per leg) is simulated natively by MuJoCo, about 35× faster
  than computing the tendon forces in Python, and validated against the analytic tendon model used in Isaac Sim.
- Walking policies are trained with PPO on the GPU, with 16 384 robots in parallel on MuJoCo Warp.
- Trained policies run on a laptop CPU.

![Forrest running with the baseline policy](assets/walk.gif)

*[`policies/baseline_v2`](policies/baseline_v2/README.md) commanded to 2.0 m/s (left) and 4.0 m/s (right).*

## Quick start

```bash
# next to humanoid_robot_models/ (and IsaacNext/ for the tendon tools), see docs/getting-started.md
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build on a GPU machine
pip install -e ".[dev]"            # add ,train on the training machine

forrest-view policies/baseline_v2 --speed 2.0     # watch a trained policy (arrows: speed/turn, R: reset)
forrest-sim                                       # the robot standing, tendons visible
pytest -m "not slow"                              # check the installation (about 15 s)
```

Training (GPU machine):

```bash
forrest-train --config configs/training/baseline.yaml --run-name my_run
tensorboard --logdir logs/rsl_rl
forrest-play logs/rsl_rl/forrest_mujoco/<run>/model_3000.pt --speed 2.0   # gait statistics + video
```

## Repository layout

```
configs/            parameter profiles (tendons, pulleys, actuators, PPO) and training presets
  isaac/              IsaacNext's values (j5 pulley 40 mm, GST preload)
  hardware/           the robot as built (CAD pulley radii, attachment points from the hardware drawing)
  proposed/           hardware + 20 mm j5 pulley (design study; used for training)
  training/           baseline.yaml, real_motors.yaml
models/             MuJoCo scenes with native tendons, one per profile (+ proposed_sym.xml)
policies/           trained policies, ready to run
src/forrest_mujoco/ the Python package
  sim/                start pose, tendon-state switcher, motor models, batched GPU simulation
  rl/                 the locomotion task (observations, rewards, gait clock), symmetry, checkpoints
  tendons/            model builder and validation against the analytic model
  cli/                the forrest-* commands
tests/              pytest suite
docs/               documentation
analysis/           research scripts for the analytic tendon model
scripts/            shell helpers for training machines
assets/             images for the docs
```

## Commands

| command | what it does |
|---|---|
| `forrest-sim` | the robot in the MuJoCo viewer, standing in Isaac's start pose |
| `forrest-view <policy>` | a policy running live in the viewer (CPU is enough) |
| `forrest-play <policy>` | a policy without a viewer: gait statistics and an MP4 |
| `forrest-train` | trains a policy (GPU, needs `.[train]`) |
| `forrest-build-model` | rebuilds a model in `models/` from a profile * |
| `forrest-check-tendons` | native tendons vs the analytic model, pass/fail * |
| `forrest-compare-tendons` | native and analytic tendons side by side in two windows * |
| `forrest-derive-rest-lengths`, `forrest-symmetrize-model`, `forrest-decimate-meshes` | model maintenance * |

\* needs the IsaacNext git checkout next to this repository (any branch; the tendon code is taken from its `feature/full-model` branch). Every command takes `--help`.

## Documentation

New here? Read it in this order. Each page links to the next one at the bottom.

| | |
|---|---|
| [How it works](docs/how-it-works.md) | the whole project in plain language |
| [Getting started](docs/getting-started.md) | workspace layout, installation, first runs |
| [Architecture](docs/architecture.md) | package structure, data flow, conventions |
| [Training](docs/training.md) | the task, rewards, presets, training your own policy |
| [Policies](policies/README.md) | the trained policies, and how each run got there, reward by reward |
| [Tendons](docs/tendons.md) | how the native tendon model is built and validated |
| [Testing](docs/testing.md) | test suite and tendon validation |
| [Hardware parameters](docs/hardware-parameters.md) | simulation parameters vs Isaac Sim, open questions for the hardware team |
| [History](docs/history.md) | what was done and why, step by step |

## Status

- **The j5 pulley:** with the real 40 mm j5 pulley the toe joint collapses under the robot's weight, in Isaac Sim
  too. Training uses a proposed 20 mm pulley (`proposed` profile) until the hardware team decides.
- **The baseline policy** ([`baseline_v2`](policies/baseline_v2/README.md)) runs from 1.4 to 3.7 m/s without falling, but drifts off its heading
  at about 2 m/s. It was trained with Isaac's motor limits and needs a lot more knee-winch force than the real motor has.
- **On the real actuators** (`configs/training/real_motors.yaml`) the robot learns to walk, but with a limp.
- **KFT spool fix (v0.2):** all policies so far were trained before the knee-cable fix and should be retrained.
- **Waiting on the hardware team:** attachment points, rest lengths and the motor setup. See
  [hardware parameters](docs/hardware-parameters.md).

See [CHANGELOG.md](CHANGELOG.md) for changes and [CONTRIBUTING.md](CONTRIBUTING.md) for how to work on the code.
