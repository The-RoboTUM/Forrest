# Getting started

## Workspace

This folder is `mujoco/` in the [Forrest](https://github.com/The-RoboTUM/Forrest) repository. It uses two other
folders of that repository; nothing has to be cloned next to it:

```
Forrest/
├── models/complex/   robot description: URDF, MJCF scene, meshes (see models/README.md)
├── tendons/          the analytic tendon model, package forrest_tendons
└── mujoco/           this folder
```

A different robot description can be used with `FORREST_ROBOT_MODELS` (a folder laid out like `models/complex`).

## Installation

Python 3.10 or newer, from the root of the Forrest repository. Install PyTorch first, then the tendon model and
this package in editable mode (one `pip install` for both, so pip finds `forrest-tendons` locally).

**Laptop (CPU):** viewer, playing policies, tendon tools, tests

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e "./tendons[viz]" -e "./mujoco[mesh,dev]"
```

**GPU machine (training):** tested on an RTX 5090 with CUDA 12.8 and Python 3.12

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e "./tendons[viz]" -e "./mujoco[mesh,train,dev]"
```

### Meshes (once)

MuJoCo rejects STL files with more than 200 000 faces, so the models load a decimated copy of the meshes. It is
generated, not tracked:

```bash
forrest-decimate-meshes    # models/complex/meshes -> models/complex/meshes_decimated, ~20 s
```

> **ROS users:** ROS puts its own Python packages on `PYTHONPATH`, and they clash with this environment
> (pytest fails with `No module named 'lark'`, for example). Run `unset PYTHONPATH` in the shell you use here.

## Check the installation

```bash
cd mujoco
pytest -m "not slow"     # about 15 s: profiles, models, motors, policies, training presets
pytest                   # everything, 1-2 minutes: simulation, a policy walking, tendons vs analytic
```

Tests that load a model are skipped until the decimated meshes exist.

## First runs

```bash
forrest-sim                                   # the robot standing (press 3 for pulleys, Rendering > Tendon for cables)
forrest-sim models/hardware.xml               # the robot as built: the toe joint collapses (the j5 problem)
forrest-view policies/robust_v1 --speed 2.0   # a trained policy: arrows change speed and heading, R resets
forrest-play policies/robust_v1 --speed 3.0   # gait statistics and a video in policies/robust_v1/videos/
forrest-compare-tendons --scenario winch      # native vs analytic tendons, two windows
```

Next: [training.md](training.md) to train a policy, [architecture.md](architecture.md) to find your way in
the code.

---
← [How it works](how-it-works.md) · [README](../README.md) · Next: [Architecture](architecture.md) →
