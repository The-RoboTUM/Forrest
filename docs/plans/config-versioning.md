# Plan: one typed config (tyro) for model + tendons + parameters + simulator, versioned with every policy

## Context
Weekly 05.12: "integrating tendon and model" (Kartik) and "Versioning: tag models so that we know which trained
policy is based on which model". Today the sim setup is spread over untyped YAML (`mujoco/configs/current/*.yaml`,
read as attribute dicts by `config.load_profile` / `load_tendons`), a separately built and committed
`mujoco/models/proposed.xml`, and argparse flags. `forrest-train` saves only *paths* in `env_cfg.json`
(`cli/train.py:225-228`), so after any edit to the YAMLs, the XML or the MuJoCo version you can't tell which sim a
policy in `policies/` was trained on.

Goal: **one typed config tree (dataclasses + tyro)** that is the single source the parameters flow downstream
from: YAML defaults → tyro CLI overrides → model build → env → training. The fully resolved config is saved
with every run, and its hash is the **sim ID**, so matching a policy to its sim is a file compare.

## Best practices this follows (web research, 05.12)
- **tyro**: nested dataclasses → dotted flags (`--tendons.baseline.stiffness.gst`); pass the loaded base config
  via `tyro.cli(Cfg, default=...)`; named presets via `tyro.extras.overridable_config_cli` (our profiles
  `current` / `hardware` / `isaac` become presets); no mutation in `__post_init__` (derived values = properties);
  `tyro.extras.to_yaml/from_yaml` are deprecated, so serialize with `dataclasses.asdict` + `yaml.safe_dump`
  and reload strictly (unknown key = error). [tyro docs: overriding configs, extras API]
- **mjlab / Isaac Lab** (the MuJoCo-Warp RL stack closest to ours, same RSL-RL): the whole config tree
  (env, scene, rewards, PPO) is one dataclass exposed via tyro, and every run dumps the resolved tree to
  `logs/rsl_rl/<exp>/<stamp>/params/{env,agent}.yaml`. We use the same `params/` layout so Isaac-side
  teammates recognise it. Robot assets are built from code (`MjSpec`), so XML is an output, not an input.
- **Reproducibility / deployment** (DRL reproducibility guides; "Same Weights, Different Robot", 2026): a run
  manifest = config hash + git commit + dirty flag + engine versions + container image digest + seed; and the
  *executable policy* is weights **plus** its interface (joint order, obs/action dims & scaling, control dt), so
  that goes in the manifest too. This feeds the ONNX export: the sim ID can go into ONNX `metadata_props`.
- Not adopted: W&B Artifacts lineage (nice later, but needs accounts and network; the manifest is the offline
  equivalent), Hydra (tyro was the team's pick and is lighter), porting to mjlab itself (out of scope).

## Status
Planned 2026-12-05, not started. Branch `feature/config-versioning` (off `main` @ ed1ce27, no code changes yet).

## Design

### 1. Config tree — new `mujoco/src/forrest_mujoco/cfg/` (dataclasses, tyro-friendly)
```python
@dataclass
class ForrestCfg:
    robot: RobotCfg          # URDF/MJCF source (models/complex), physics: timestep, substeps, njmax, foot friction
    tendons: TendonParameters   # REUSE forrest_tendons.parameter_loader.TendonParameters (already a dataclass)
    actuators: ActuatorsCfg  # per-group PD gains/limits (from actuators.yaml), motor_model
    sim2real: Sim2RealCfg    # distributions; leaves typed loosely (dict[str, Dist]) to keep it small
    env: EnvCfg              # REUSE rl/env.py EnvCfg (task, rewards, noise) — training-side, not in sim ID
    ppo: PpoCfg              # from ppo.yaml — training-side, not in sim ID
```
- Defaults come from the YAML files (`configs/current` stays the editable source; `legacy/` profiles load the
  same way): `ForrestCfg.from_profile(path)` replaces `config.load_profile` + `load_tendons` (reuse the
  `_files`/`_merge` include logic in `config.py`).
- Presets: `tyro.extras.overridable_config_cli({"current": ..., "hardware": ..., "isaac": ...})`, each built
  with `ForrestCfg.from_profile(...)`; then typed overrides for free, e.g.
  `forrest-train --tendons.baseline.stiffness.gst 40000 --robot.substeps 8 --env.weights.push_off 0.5`.
- `to_yaml()` / `from_yaml()` round-trip the resolved tree (tyro's dataclass ↔ dict helpers + PyYAML).

### 2. Parameters flow downstream (no module reads YAML on its own any more)
| consumer | today | after |
|---|---|---|
| `tendons/builder.py:139,844` | `load_tendons(path)`, `load_profile(path).training…` | takes `cfg.tendons`, `cfg.robot` |
| `sim/warp_sim.py:257` | `load_profile(profile)` | takes `cfg.actuators`, `cfg.robot` |
| `rl/env.py:285` | `load_profile(cfg.profile).get("sim2real")` | takes `cfg.sim2real` |
| `cli/train.py:46` | `load_profile(profile).agent` | takes `cfg.ppo` |
- The model XML is **built from the config at run start** into the run dir (`run_dir/params/model.xml`) using the
  existing builder, so XML and parameters can't drift. `models/proposed.xml` stays as a cached default for the
  viewer/tests, rebuilt by `forrest-build-model`.
- Thin shims keep `load_profile`/`load_tendons` working (deprecated) so nothing else breaks this week.

### 3. Versioning — new `mujoco/src/forrest_mujoco/simversion.py` + CLI `forrest-sim-version`
- Every run writes `run_dir/params/`: `sim.yaml` (robot, tendons, actuators, sim2real), `env.yaml`,
  `agent.yaml` (PPO), `model.xml`, `manifest.json` (mjlab/Isaac Lab layout + our extras).
- `manifest.json`: `sim_id = "sim-" + sha256(canonical sim.yaml, model.xml, mesh/URDF hashes,
  mujoco/mujoco_warp/warp versions)[:10]`; `env`/`ppo` hashed separately (they change the policy, not the robot);
  git commit, dirty flag, `git describe --match 'sim/*'`, docker image ID if in the container, seed; and the
  policy interface: joint/actuator order, obs/action dims, action scale, control dt.
- `forrest-sim-version show | check <policy> | diff <a> <b> | stamp <policy> | tag <name>`:
  `check` prints the differing config fields (dataclass diff, e.g. `tendons.baseline.pulley_radii.gst_5:
  0.020 → 0.040`) and exits 1; `tag` makes a local annotated git tag `sim/<name>` holding the sim ID (never pushes).
- `forrest-play` / `forrest-view` load `params/*.yaml` + `params/model.xml` from the policy folder (so an old
  policy runs on *its* sim) and print match/mismatch vs the current config. Old policies without `params/` fall
  back to `env_cfg.json` (existing `checkpoint.load_env_cfg`); `stamp` backfills the three in `policies/`.

### 4. ROS 2 config, downstream to a future `ros2/` folder
The mid-level ROS 2 nodes (not built yet, owned by the real-time team) must use the same joint order, obs/action
layout, scaling and control rate as the policy. So the config tree gets one more section, and its values are
*exported*, never re-typed by hand:
```python
@dataclass
class Ros2Cfg:
    namespace: str = "/forrest"
    topics: TopicsCfg        # joint_states, joint_commands, imu, cmd_vel, policy_obs ... (name + msg type)
    qos: dict[str, QosCfg]   # per topic: reliability, depth (sensor data = best effort)
    rates: RatesCfg          # control_hz derived from robot timestep × substeps (property, not a second copy)
    joint_map: list[str]     # policy action index → hardware joint name, derived from the model's actuator order
```
- Topic names, QoS and namespace are plain data; joint order, dims, scales and rate are **derived** from the sim
  config/model, so they cannot disagree with the trained policy.
- `forrest-sim-version export-ros2 <policy> --out ros2/config/` writes standard ROS 2 parameter files
  (`<node>: ros__parameters: ...`, one per node, loaded in a launch file via `parameters=[...]`) stamped with the
  policy's `sim_id`. The node can check that this ID matches the ONNX `metadata_props` at startup.
- Every policy's `params/` also gets `ros2.yaml`, so deploying a policy = copy its exported files.
- This turn: only the dataclass, the exporter and a test with placeholder topic names. The `ros2/` folder, the
  real topic list and the nodes are for when the ROS 2 work starts (assumption: the folder doesn't exist yet).

### 5. Portable policies: sim2sim (MuJoCo ↔ Isaac) and sim2real
A policy only transfers if every backend feeds it the same observations and interprets its actions the same way.
The usual failure points are joint order, default pose, action scale, PD gains, obs scaling/order and control dt.
So that contract becomes one simulator-agnostic, typed object stored with each policy:
```python
@dataclass(frozen=True)
class PolicyInterface:            # derived from ForrestCfg + model at train time, saved as params/interface.yaml
    joint_names: tuple[str, ...]  # action/obs joint order (canonical names, not backend indices)
    default_joint_pos: tuple[float, ...]
    action_scale: float; action_clip: float
    pd_gains: dict[str, tuple[float, float]]   # per actuator group (kp, kd), motor model name
    obs_terms: tuple[ObsTerm, ...]  # name, dim, scale, noise, order: the exact observation vector layout
    control_dt: float; sim_dt: float
    sim_id: str
```
- **Backends are adapters over the same interface**: MuJoCo env (now), Isaac Lab (sim2sim validation), and the
  real robot through ROS 2 (section 4) each map canonical joint names to their own indices and build the obs
  vector from `obs_terms`. Nothing per-backend is hard-coded in the policy.
- **Same physical parameters everywhere**: `forrest-sim-version export --target isaac` writes the sim section back
  in IsaacNext's YAML layout (we came from it: `configs/legacy/isaac`), so Isaac validates the *same* tendons,
  actuators and masses; `--target ros2` = section 4. One source of truth, many exported views.
- **Policy file carries its contract**: exported ONNX gets `sim_id` and the interface in `metadata_props`, so
  any runtime (Isaac, mid-level node, Jetson) can check compatibility without the repo.
- **sim2real links up with sysid**: measured motor/tendon parameters land in the YAML → new `sim_id` →
  `forrest-sim-version check` names exactly which policies are now stale; the sim2real section's distributions
  sit next to the nominal values, so it's clear what range each policy was trained to tolerate.
- This turn: the `PolicyInterface` dataclass, saving it, and the export hooks (`mujoco`, `ros2`; `isaac` as a stub
  with the field mapping). The full Isaac adapter and rollout comparison belong to the sim2sim task.

### 6. Docs / convention
- `mujoco/docs/sim_versions.md`: what the sim ID covers, when to tag (`sim/v1` = current proposed robot, j5 20 mm),
  how to pin a policy. `policies/README.md` table gets a "sim" column.
- Add `tyro` to `mujoco/pyproject.toml` and the root `requirements.txt`; CHANGELOG entry.

## Order of work (each step leaves tests green)
1. `cfg/` dataclasses + `from_profile` + YAML round-trip + tests (no consumers changed).
2. `forrest-train` on tyro; consumers take config objects; shims for the old loaders.
3. `simversion.py`, `sim/` bundle in runs, `forrest-sim-version`.
4. play/view load the bundle; backfill `policies/*`; docs.
5. `PolicyInterface` saved per run; env builds obs/actions through it (test: obs vector identical before/after).
6. `Ros2Cfg` + `export --target ros2|isaac` + tests (exported joint map equals the model's actuator order;
   Isaac export round-trips to the same tendon/actuator values as `configs/legacy/isaac` layout).

## Verification (in the `forrest_dev` container)
1. `pytest -m "not slow"` in `mujoco/` and `tendons/`; new tests: YAML→cfg→YAML round-trip is identical; same cfg →
   same sim ID; changing a tendon value changes the ID; changing `env.weights` doesn't.
2. Parity: `forrest-train --dry-run` resolves to the same values as on `main` (diff old vs new dump), and the XML
   built from the config is identical to `models/proposed.xml`.
3. `forrest-train --run-name smoke --num-envs 64 --max-iterations 2` → `logs/.../params/{sim,env,agent}.yaml`, `model.xml`, `manifest.json`.
4. `forrest-sim-version check <run>` passes; with `--tendons.baseline.pulley_radii.gst_5 0.04` in `show` it
   reports that one field.
5. `forrest-view policies/robust_v1` runs on its stamped bundle.

Nothing committed or pushed without asking; new branch off `main`; no co-author trailer.
