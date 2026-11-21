# Getting started

## Workspace

This repository works with two sibling checkouts. Clone them next to each other:

```
RoboTUM/
├── forrest-mujoco/           this repository
├── humanoid_robot_models/    robot description (URDF, MJCF, meshes)  git@github.com:The-RoboTUM/humanoid_robot_models.git
├── IsaacNext/                analytic tendon model (only for the tendon tools)
└── urdfheim/                 full-resolution meshes (only to rebuild the mesh set)
```

What needs what:

| task | humanoid_robot_models | IsaacNext |
|---|---|---|
| view, play and train policies, run the simulation | yes (meshes) | no |
| rebuild a model, validate or compare tendons | yes | yes (any branch, see below) |

Different locations can be set with `FORREST_ROBOT_MODELS` and `ISAACNEXT_DIR`.

The tendon tools need the tendon code from IsaacNext's `feature/full-model` branch (`main` rejects the
profiles). The IsaacNext checkout can stay on any branch: the tools export that branch's `tendons` folder with
`git archive` into `.cache/isaacnext/` and import it from there. Run `git -C ../IsaacNext fetch` to pick up
newer commits of the branch. This is temporary, until the tendon code is merged into IsaacNext's `main`.

### Meshes (once)

MuJoCo rejects STL files with more than 200 000 faces, so the model loads a decimated copy of the meshes:

```bash
cd RoboTUM
git clone --filter=blob:none --sparse git@github.com:The-RoboTUM/urdfheim.git
(cd urdfheim && git sparse-checkout set complex/forrest_isaac_description/meshes)
ln -s "$PWD/urdfheim/complex/forrest_isaac_description/meshes" humanoid_robot_models/forrest_urdf/meshes
pip install -e "forrest-mujoco[mesh]"
forrest-decimate-meshes humanoid_robot_models/forrest_urdf/meshes humanoid_robot_models/forrest_urdf/meshes_decimated
```

## Installation

Python 3.10 or newer. Install PyTorch first, then this package in editable mode.

**Laptop (CPU):** viewer, playing policies, tendon tools, tests

```bash
cd forrest-mujoco
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

**GPU machine (training):** tested on an RTX 5090 with CUDA 12.8 and Python 3.12

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train,dev]"
```

> **ROS users:** ROS puts its own Python packages on `PYTHONPATH`, and they clash with this environment
> (pytest fails with `No module named 'lark'`, for example). Run `unset PYTHONPATH` in the shell you use here.

The pixi environment (`pixi.toml`) is the one the analysis scripts in `analysis/` were written with (it
includes JAX). The package itself doesn't need it.

## Check the installation

```bash
pytest -m "not slow"     # about 15 s: profiles, models, motors, policies, training presets
pytest                   # everything, several minutes: simulation, a policy walking, tendons vs analytic
```

The tests marked `analytic` are skipped when IsaacNext isn't found.

## First runs

```bash
forrest-sim                                   # the robot standing (press 3 for pulleys, Rendering > Tendon for cables)
forrest-sim models/hardware.xml               # the robot as built: the toe joint collapses (the j5 problem)
forrest-view policies/baseline_v2 --speed 2.0 # a trained policy: arrows change speed and heading, R resets
forrest-play policies/baseline_v2 --speed 3.0 # gait statistics and a video in policies/baseline_v2/videos/
forrest-compare-tendons --scenario winch      # native vs analytic tendons, two windows (needs IsaacNext)
```

Next: [training.md](training.md) to train a policy, [architecture.md](architecture.md) to find your way in
the code.

---
← [How it works](how-it-works.md) · [README](../README.md) · Next: [Architecture](architecture.md) →
