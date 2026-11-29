# isaac/ — sim-to-sim validation in Isaac Lab

**Status:** not migrated yet. The code is still in [IsaacNext](https://github.com/The-RoboTUM/IsaacNext)
(branch `feature/full-model`).

**Scope:** only used for validation, not for training anymore (agreed with the Isaac team). Isaac Lab runs the
policies trained in `mujoco/` and reports how they behave in a second, independent simulator. The training code
(RSL-RL experiment tracking and profiling, curriculums, BNN warm-start, PPO configs, Tron/LimX tasks) is not ported
and stays in the archived IsaacNext.

**Interface:**

| from | to | what |
|---|---|---|
| RL policy team (`mujoco/`) | Isaac team | a policy folder: `mujoco/policies/<name>/{policy.pt, env_cfg.json}` |
| Isaac team (`isaac/`) | RL policy team, SysID | a validation report with pass/fail criteria |

## Facts to know before starting

- **The fork is not on Isaac Lab 2.3.2.** `VERSION` says 2.3.2, but IsaacNext branched from upstream `main` at
  **`47c9f95`** (2026-03-06, "Update RSL-RL configs to work with newer versions 4.0 and 5.0"), between the `v2.3.2`
  tag (2026-01-29) and 3.0.0 (2026-10-19); `v2.3.2` is not an ancestor. Pin to `47c9f95`, otherwise the
  regression check can't tell Isaac Lab changes from porting mistakes.
- **Isaac Sim 5.1.0, Python 3.11** (`environment.yml` in IsaacNext).
- **Isaac loads a USD**, generated from the MJCF by Isaac Lab's `MjcfConverter` (see `models/README.md`). In
  urdfheim the USD files are Git LFS objects (`forrest_isaac_base.usd` is 231 MB); IsaacNext expects them at
  `symlinks/forrest_ws/urdf/forrest_isaac/forrest_isaac.usd`.
- **The drop test script is not committed** in any IsaacNext branch. `reports/forrest_drop_test_comparison.md`
  (Andres Gonzalez, 2026-09-07) was made on the lab machine. No Isaac policy checkpoint is committed either.
- **The tendon model differs between the simulators today:** Isaac's default is Identix
  (`tendon_model_type: "identix_elastic"`), MuJoCo fits its native tendons to the analytic model (`tendons/`).

## TODO

### 0. Baseline (in the old IsaacNext, change nothing)
- [ ] Decide where it runs (lab machine or a laptop with Isaac Sim 5.1.0). Before and after must run on the same
      machine.
- [ ] Get the real USD (`git lfs pull` in urdfheim, or the lab machine's copy) and record the LFS `oid`s.
- [ ] Get Andres's drop test script, or write one that follows the report (boom, z0 = 1.32 m, 600 steps at 200 Hz).
- [ ] Run the drop test with the analytic tendons and with Identix; save the numbers.
- [ ] Run one fixed rollout with a fixed seed (an Isaac policy if the team has one, otherwise zero actions) and save
      the trajectory and statistics.
- [ ] Write down what was run: IsaacNext commit, Isaac Sim version, USD `oid`s, commands.

### 1. Set up the extension
- [ ] Install Isaac Lab at upstream commit `47c9f95`.
- [ ] Create an external project with `./isaaclab.sh --new` and move it here.
- [ ] Depend on `forrest_tendons` (`-e ../tendons`).
- [ ] Setup section in this README with the pinned Isaac Sim and Isaac Lab versions.

### 2. Copy the code validation needs (imports changed, nothing else)
- [ ] **Asset:** `robots/forrest.py` (actuators, start pose) and the USD, plus how it is generated from
      `models/complex/mjcf/`. Decide whether the USD is generated during setup (like the decimated meshes) or stored.
- [ ] **Tendon glue:** `tendons/manager.py`, `plugin/action_term.py`, `torque_mapper.py`, `robot_io.py`, and Identix
      (`models/identix/` and the BNN weights). The analytic model comes from `forrest_tendons`.
- [ ] **Task:** `base.py`, `rl_env_cfg.py`, `self_collision.py`, `boom.py`, the needed parts of `active_envs.py`,
      and the task registration (`__init__.py`).
- [ ] **Isaac Lab patches** (a small `patches` module, or upstream PRs if upstream hasn't fixed them since March):
  - [ ] `articulation_data.py`: `time_stamp` → `timestamp`
  - [ ] contact sensor index guard
  - [ ] `toml` → `tomllib` fallback
- [ ] **MDP terms** in the extension's own `mdp/`: `get_root_pos_w`, the tendon events from `mdp/events.py`, the
      locomotion reward changes the task uses.
- [ ] **Scripts:** `play.py`, `evaluate.py`, the drop test, without the training-only flags.
- [ ] **Parameters:** IsaacNext `configs/forrest/default/*` next to the task for now (they move to `models/` later).

### 3. Regression check
- [ ] Drop test with both tendon models: same numbers as in 0.
- [ ] Same rollout with the same seed: same numbers as in 0.
- [ ] CI for what doesn't need Isaac Sim (imports, configs, patches); simulation tests stay manual (no GPU runners).

### 4. The sim-to-sim task (new)
- [ ] Write down the MuJoCo policy interface (`mujoco/src/forrest_mujoco/rl/env.py`, `env_cfg.json`): observation
      order and scaling, observed joints and their order, action scale and default targets, control rate and
      physics time step, observation and action delays, start pose.
- [ ] New observation terms: gait clock (sin/cos of the phase) and foot contacts of the previous step. The other
      terms (base velocities, projected gravity, command, joint positions and velocities, last action) exist in
      Isaac Lab already.
- [ ] `Forrest-SimToSim-v0`: a subclass of the Forrest config with that interface, no curriculums or training
      randomization; loads `mujoco/policies/<name>/policy.pt`.
- [ ] Analytic tendons (`forrest_tendons`) by default, Identix as an option.
- [ ] First-action test: the same start state gives the same observation and the same first action in both
      simulators.
- [ ] Report the same gait statistics as `forrest-play` (speed tracking, falls, step length, joint ranges, tendon
      forces) and define pass/fail criteria.
- [ ] Run `baseline_v2` and `robust_v1`; first sim-to-sim report.

### 5. Interfaces and docs
- [ ] Root README: `isaac/` with its owner and the interface above.
- [ ] List here what was not ported and where it is (archived IsaacNext).

### Afterwards
- [ ] Archive IsaacNext on GitHub.
- [ ] Move from `47c9f95` to Isaac Lab 3.0.0, with its own before/after check.

## Open questions

**System Identification team**
- [ ] Which tendon model is the reference: the analytic model (`tendons/`) or Identix? Both simulators should use it.
- [ ] What is the deliverable of an identification run (parameter file, BNN weights, both), and in which format?
- [ ] Where are these deliverables stored (`models/`, a release, external storage) and versioned?
- [ ] Are `pso/` and `dynamics_audit/` in IsaacNext (Isaac-based parameter identification) still used? If so,
      they get ported too, owned by SysID.
- [ ] When do the system parameters (IsaacNext `configs/forrest/`, `mujoco/configs/`) move to `models/`, and which
      of the two sets of tendon defaults is right?

**Isaac / validation team**
- [ ] Owner of `isaac/`: the validation team or the locomotion team?
- [ ] Is there a current Isaac policy checkpoint worth keeping for the regression check?
- [ ] Where is the drop test script (Andres Gonzalez)?
- [ ] Which pass/fail criteria count as "the policy transfers"?

**Models**
- [ ] Which source the team uses to generate the USD (MJCF or URDF), and with which converter settings.
- [ ] Generate the USD during setup, or store it (GitHub's 100 MB file limit rules out plain git)?
