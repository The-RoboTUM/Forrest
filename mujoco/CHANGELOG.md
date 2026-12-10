# Changelog

## 0.2.0 (unreleased)

### Config versioning and ground-truth `models/v1/`
- **Typed config tree (`forrest_mujoco.cfg`) + `tyro` CLI:** `ForrestCfg` unifies `RobotCfg`, `TendonParameters`,
  `ActuatorsCfg`, `Sim2RealCfg`, `EnvCfg`, and `PpoCfg` with strict YAML round-tripping and dotted CLI overrides
  (`forrest-train --tendons.baseline.stiffness.gst ...`).
- **Ground-truth `models/v1/`:** physical parameters (`tendons.yaml`, `actuators.yaml`, `robot.yaml`, `sim2real.yaml`,
  `sensors.json`) live in `../models/v1/`.
- **Simulation versioning (`forrest-sim-version`):** training runs and stamped policies store `params/{sim,env,agent,interface,ros2}.yaml`,
  `params/model.xml`, and `params/manifest.json` with a deterministic `sim_id`. Supports `show`, `check`, `diff`, `stamp`, `tag`, and
  `export --target ros2|isaac`.

### Speed curriculum
- **vmax is raised only when the robots commanded near it keep up.** Only robots commanded in the top
  `curriculum_band` (15 %) of the range count: their mean speed along the command must reach `curriculum_speed_frac`
  (85 %) of it, with at most `curriculum_fall_max` (0.002) falls per step. Replaces `curriculum_threshold` (tracking
  above 0.6 over all commands), which let `robust_v1`'s curriculum climb to 6.5 m/s. Logged as
  `/Metrics/curriculum_speed_frac` and `/Metrics/curriculum_falls`.

### Moved into the Forrest repository
- **This is now `mujoco/` in the Forrest repository** (imported from forrest-mujoco `jovan` with its history).
  No sibling checkouts any more: the robot description comes from `../models/complex` (URDF, MJCF scene, meshes),
  the analytic tendon model from `../tendons` (package `forrest_tendons`, a dependency).
- **`tendons/analytic.py` and `ISAACNEXT_DIR` are gone.** The tendon tools import `forrest_tendons`;
  `config.load_tendons` reads a profile's `tendons:` section (strictly: unknown keys raise). Rebuilt models and the
  `forrest-check-tendons` table are identical to before.
- **`FORREST_ROBOT_MODELS`** now points at a folder laid out like `models/complex` (was `humanoid_robot_models`).
- **`forrest-decimate-meshes`** defaults to `models/complex/meshes -> models/complex/meshes_decimated`; the
  decimated meshes are generated during setup, not tracked.
- **CI** moved to the repository root (`.github/workflows/ci.yml`) and now generates the meshes, so the model tests
  run there too.

### Fixed
- **KFT spool constraint is near-rigid** (`solimp 0.9999`). Before, the virtual spool slid up to 7.5 mm under
  load, and the knee lagged the winch by up to 30°. All policies trained before this fix used the soft
  version.

### Removed
- **The `rand_*` randomization options** and the `real_motors.yaml` preset. `sim2real.yaml` replaces them.
  Old run folders that list `rand_*` settings still load; the settings are ignored.
- **`analysis/` and the pixi environment** (`pixi.toml`, `pixi.lock`): research scripts for the analytic model
  that nothing in the package used.

### Changed
- **The repository is an installable package** (`pip install -e .`), `src/forrest_mujoco/`, with `forrest-*`
  commands. They replace `scripts/*.py`, `tools/*.py` and `forrest_rl/`.
- **Shorter names:**

  | | old | new |
  |---|---|---|
  | profiles | `default`, `figure1`, `j5_20mm` | `isaac`, `hardware`, `proposed` (now in `configs/`) |
  | models | `scene_forrest_native_tendons*.xml` | `models/<profile>.xml` |
  | policies | `j5_20mm_final_it3000`, `j5_20mm_v3b_it1750` | `baseline_v1`, `baseline_v2` |

  Old paths in existing `env_cfg.json` files still resolve.
- **Training, playing and simulating no longer need Isaac Lab code.** Profiles are read by
  `forrest_mujoco.config`. Only the tendon tools need IsaacNext, and they import it from the sibling checkout
  instead of a copy in `src/isaaclab`.
- `requirements-*.txt` are replaced by `pyproject.toml` extras (`train`, `mesh`, `dev`).

### Changed (hardware)
- **Hip roll is a maxon HEJ 90** (140 N·m peak, 75 continuous, 10.4 rad/s at 48 V), confirmed by the hardware
  team; it was modelled as an AK10-9. Everything runs at 48 V.

### Added
- **Policy `robust_v1`:** trained on the real actuators and the parameter distributions, after the KFT
  spool fix. The speed cap in `configs/current/training.yaml` is now 7 m/s.
- **Parameter distributions for robust training** (`configs/current/sim2real.yaml`, `EnvCfg.sim2real`): motors, joints, tendons, foot friction, masses and sensors, as
  `{mean, std, min, max}` or `{uniform}`, drawn per robot and redrawn at every episode reset.
- **Real actuator models** (`motor_model: hardware_v1`): AK10-9, and HEJ 70 through a differential, with
  torque–speed curves, heating, inertia and friction.
- **Sim-to-real options:**
  - domain randomization;
  - foot contacts, velocity noise and bias, input and action delays;
  - a privileged critic;
  - reward terms `motor_effort`, `touchdown_vel`, `flexor_stop` and `leg_balance`.
- **Training presets** (`forrest-train --config`, `--dry-run`).
- **Tendon validation:** `forrest-check-tendons` (static, dynamic and policy layers) and
  `forrest-compare-tendons` (native vs analytic side by side).
- `forrest-symmetrize-model` and `models/proposed_sym.xml`, with matching left/right tendon pre-stretch.
- The pytest suite, CI, and the documentation in `docs/`.

## 0.1.0
- Native MuJoCo tendons and the model builder.
- GPU RL training on MuJoCo Warp with a gait clock and gait shaping.
- Motor speed limits.
- Policies `baseline_v1` and `baseline_v2`.
