# mujoco — Forrest in MuJoCo (package `forrest-mujoco`)

![Forrest running with the baseline policy](assets/walk.gif)

*[`baseline_v2`](../policies/jovanv123_baseline_v2_21_11_2026/README.md) commanded to 2.0 m/s (left) and 4.0 m/s (right).*

## What this repository does

MuJoCo simulation and reinforcement learning for **Forrest**, RoboTUM's ostrich-inspired biped. The lower legs
are driven by a network of spring-loaded tendons instead of motors, and this repository simulates that network
inside MuJoCo, trains walking and running policies for it on the GPU, and prepares those policies for the real
robot.

- **Native tendons.** The five tendons per leg are MuJoCo spatial tendons with pulleys and one-sided springs,
  built from the team's analytic tendon model. They run about 35× faster than computing the forces in Python,
  and agree with the analytic model Isaac Sim uses: forces within 1% on every state a walking policy visits.
- **GPU training.** 16 384 robots in parallel on one GPU with MuJoCo Warp and PPO (RSL-RL), with left/right
  symmetry, a gait clock that sets the step timing, and rewards that shape an ostrich-like gait: long strides,
  a tucked swing leg, a push-off from behind the hip.
- **The real actuators.** Datasheet models of the maxon HEJ 90 and HEJ 70 and the CubeMars AK10-9, all at 48 V, with torque–speed curves, heating,
  the hip differential, rotor inertia and friction.
- **Robust sim-to-real training.** Motor, joint, tendon, friction, mass and sensor parameters are drawn from
  distributions (`../models/v1/sim2real.yaml`) for every robot at every episode, so a policy can't rely on
  one exact robot. The system identification team's measured distributions go into that file.
- **Tools** to rebuild the model from parameters, and to check the native tendons against the analytic model.

## Repository layout

```
configs/            robot parameters and training settings (see configs/README.md)
  current/            the setup in use: training.yaml (rewards, task), sim2real.yaml (distributions),
                      actuators.yaml, tendons.yaml, robot.yaml, ppo.yaml
  legacy/             earlier profiles (IsaacNext values, the 40 mm robot) and presets
models/             MuJoCo scenes with native tendons: proposed.xml (training), hardware.xml, isaac.xml
policies/           trained policies, ready to run, each with the story of its run
src/forrest_mujoco/ the Python package
  sim/                start pose, tendon switching, motor models, parameter distributions, GPU simulation
  rl/                 the locomotion task (observations, rewards, gait clock), symmetry, checkpoints
  tendons/            model builder and validation against the analytic model
  cli/                the forrest-* commands
tests/              pytest suite (CI runs lint, formatting and the fast tests)
docs/               documentation
scripts/            shell helpers for training machines
```

## Documentation

New here? Read it in this order; each page links to the next one at the bottom.

| | |
|---|---|
| [How it works](docs/how-it-works.md) | the whole project in plain language |
| [Getting started](docs/getting-started.md) | workspace layout, installation, first runs |
| [Architecture](docs/architecture.md) | package structure, data flow, conventions |
| [Training](docs/training.md) | the task, rewards, parameter distributions, training your own policy |
| [Policies](../policies/README.md) | the trained policies, and how each run got there, reward by reward |
| [Tendons](docs/tendons.md) | how the native tendon model is built and validated |
| [Testing](docs/testing.md) | test suite and tendon validation |
| [Hardware parameters](docs/hardware-parameters.md) | simulation parameters vs Isaac Sim, open questions for the hardware team |
| [History](docs/history.md) | what was done and why, step by step |

[CHANGELOG.md](CHANGELOG.md) lists the changes; [CONTRIBUTING.md](CONTRIBUTING.md) how to work on the code.

## The robot

Each leg has four motors and a passive lower leg:

| | joints | driven by |
|---|---|---|
| hip | roll, swing, lateral | maxon HEJ 90 (roll); two maxon HEJ 70 on a differential share swing and lateral |
| knee winch (j8) | reels in the knee-flexor cable | CubeMars AK10-9 |
| knee, ankle, toe base, toe (j3–j6) | passive | five tendons per leg: GST (with a spring), DFT, KFT, EDT-1, EDT-2 |

The tendons run over pulleys and engage or slip off them during the stride (states A–D), storing energy at
touchdown and returning it at push-off, as in an ostrich's leg. The policy controls 8 joints at 50 Hz; everything
below the knee follows from the tendons.

## Results

| | |
|---|---|
| [`baseline_v2`](../policies/jovanv123_baseline_v2_21_11_2026/README.md) | runs 1.4–3.7 m/s without falling, about 2 m per step at 2.5 m/s, with a tucked swing leg and a push-off. Trained with Isaac's motor limits |
| [`robust_v1`](../policies/jovanv123_robust_v1_22_11_2026/README.md) | the real actuators and randomized robots, KFT spool fixed: 0 falls from 1 to 6.5 m/s commanded, tops out at about 3.8 m/s, strides up to 2.8 m with a push-off |
| tendon validation | 66 checks on the training model pass: geometry, three dynamic scenarios and a walking policy |

## Status and open issues

- **Heading:** `baseline_v2` drifts off course at about 2 m/s, `robust_v1` veers right by 55–70° in 8 s.
- **Top speed:** `robust_v1` follows commands up to about 3 m/s and tops out at 3.8 m/s. It was trained with a speed
  curriculum check that was too lenient and kept raising the commands past that; the check is fixed in 0.2.0
  ([training](docs/training.md)).
- **Knee winch load:** the baseline pulls the knee cable up to about 2300 N, around 80 N·m on the winch, while the
  real AK10-9 peaks at 53 N·m. The next policies train on the real motor models.
- **KFT spool fix (v0.2):** `baseline_v1` and `baseline_v2` were trained before the knee-cable fix; `robust_v1` after it.
- **Waiting on the hardware team:** attachment points, rest lengths, the motor setup and the j5 pulley
  ([hardware parameters](docs/hardware-parameters.md)), and on system identification for the parameter
  distributions.

## The j5 pulley

With the toe-base pulley of the real robot (40 mm), the toe joint snaps through as soon as the robot stands, in
Isaac Sim too. The balance that decides it is geometric, so no tendon preload fixes it. With a 20 mm pulley the
leg holds. Training uses that 20 mm design study (the `proposed` robot) until the hardware team decides; the
40 mm models stay available for comparison.

![IsaacNext values vs 20 mm j5 pulley](assets/j5_pulley.png)

## Setup

This is the `mujoco/` folder of the Forrest repository. It uses the robot description in `../models/complex` and
the analytic tendon model in `../tendons`; see [getting started](docs/getting-started.md) for details.

Install from the repository root (Python 3.10+; ROS users: `unset PYTHONPATH` first):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CUDA build on a GPU machine
pip install -e "./tendons[viz]" -e "./mujoco[mesh,dev]"              # add ,train on the training machine
forrest-decimate-meshes                                              # once: MuJoCo-safe meshes (~20 s)
cd mujoco && pytest -m "not slow"                                    # check the installation (~15 s)
```

Run:

```bash
forrest-view policies/robust_v1 --speed 2.0      # a trained policy live (arrows: speed/turn, R: reset)
forrest-sim                                      # the robot standing, tendons visible
forrest-train --run-name my_run                  # train with configs/current/training.yaml (GPU)
tensorboard --logdir logs/rsl_rl
forrest-play logs/rsl_rl/forrest_mujoco/<run> --speed 2.0   # gait statistics + video of a run
```

| command | what it does |
|---|---|
| `forrest-sim` | the robot in the MuJoCo viewer, standing in Isaac's start pose |
| `forrest-view <policy>` | a policy running live in the viewer (CPU is enough) |
| `forrest-play <policy>` | a policy without a viewer: gait statistics and an MP4 |
| `forrest-train` | trains a policy (GPU, needs `.[train]`); `--dry-run` shows the resolved settings |
| `forrest-build-model` | rebuilds a model in `models/` from its parameters * |
| `forrest-check-tendons` | native tendons vs the analytic model, pass/fail * |
| `forrest-compare-tendons` | native and analytic tendons side by side * |
| `forrest-derive-rest-lengths`, `forrest-symmetrize-model`, `forrest-decimate-meshes` | model maintenance * |

\* uses the analytic tendon model (`forrest_tendons`). Every command takes `--help`.
