# core: the shared contract (`forrest_core`)

What every runtime agrees on, with **no simulator inside**: which model version is meant, what the policy sees and
outputs, and how a policy is tied to the sim it was trained on. `mujoco/` trains,
`isaac/` validates and ROS 2 deploys; none of them imports another, they only share this package and the
`policies/` folder.

```mermaid
flowchart LR
    models["models/ (data)"] --> core
    tendons["tendons/ (code)"] --> core
    core["core/ (shared contract)"]
    core --> mujoco["mujoco/"]
    core --> isaac["isaac/"]
    mujoco -- train --> policies[("policies/")]
    isaac -- train --> policies
    policies -- deploy --> sims["Sim2Sim in mujoco / isaac"]
    policies -- deploy --> ros2["ROS 2 (sim or real robot)"]
    core -.-> ros2
```

`core` depends on PyYAML and `forrest_tendons` only. `tests/test_core.py` fails if a simulator import sneaks in.

## Install and test

```bash
pip install -e ./tendons -e ./core[dev]     # the root requirements.txt does both
pytest core
```

## Layout

| module | what it does |
|---|---|
| `paths.py` | repository locations. `MODEL_DIRS` is every `models/v<N>/` folder, `POLICIES_ROOT` is `policies/`. `find_policy("robust_v1")` finds `policies/<author>_robust_v1_<date>/` by folder name or by the `name` in its manifest |
| `spec.py` | `ModelSpec.load("v1")`: robot, tendons, actuators and sim2real parameters of a model version, read from `models/v1/*.yaml`. `sim_dict()` is exactly what the `sim_id` hashes |
| `cfg/` | the typed dataclasses behind it: `RobotCfg`, `ActuatorsCfg`, `Sim2RealCfg` (tendons: `forrest_tendons.TendonParameters`) |
| `interface.py` | `PolicyInterface`: joint order, observation terms, action scales, PD gains, control and sim dt. The contract between a trained policy and any runtime |
| `yamlio.py` | folder-of-YAML merging (`includes`) and strict dataclass (de)serialization: unknown keys raise |
| `versioning/` | `hashing` (`sim_id`, model hash, git state), `diff` (`diff_configs`), `bundle` (`write_run_bundle`, `check_policy`, `tag_sim_version`) |

## How a policy is tied to its sim

```python
from forrest_core.spec import ModelSpec
from forrest_core.versioning import check_policy, compute_sim_id
from forrest_core.paths import find_policy

spec = ModelSpec.load("v1")                       # models/v1/
sim_id, meta = compute_sim_id(spec)               # sim-<10 hex>: physics + model files + engine versions
matches, diffs, manifest = check_policy(find_policy("robust_v1"), spec)
```

A training run writes a **bundle** next to its weights; it becomes the policy folder in `policies/`:

```
params/sim.yaml         physics (robot, tendons, actuators, sim2real): what the sim_id hashes
params/env.yaml         task settings (training only)
params/agent.yaml       PPO settings
params/interface.yaml   PolicyInterface
params/model.xml        the exact MuJoCo model it trained on
params/manifest.json    sim_id, author, date, model version + hash, engine versions, git commit, gait, evaluation
```

`check_policy` compares a policy's `sim.yaml` and `sim_id` with the current model and names every field that differs.
Policies trained before versioning (`forrest-sim-version stamp`) keep only `sim.yaml` and `manifest.json`; their
`env_cfg.json` stays the record of the task settings and the model.

## Rules

- **A model version is frozen once a policy is trained on it.** A physical change is a new `models/v2/`; editing `v1`
  changes its hash and makes every policy trained on it report a mismatch.
- **No simulator imports** here. Anything that needs MuJoCo, Warp or Isaac belongs in that adapter.
- **`write_run_bundle` is duck-typed**: it takes the run config of the caller (`mujoco/`'s `ForrestCfg`: a
  `ModelSpec` plus `env` and `ppo`), so `core` never imports the training code.
- Changing `PolicyInterface` or the bundle layout affects the Isaac and Embedded teams: tell them first.

## Not here yet

`policy.onnx` export with the `sim_id` and interface in its metadata, `evaluation` written back by the Isaac
validation, a `Manifest` dataclass (the manifest is a plain dict for now). The ROS 2 topic mapping and node go in
their own `ros2/` folder, not here.
