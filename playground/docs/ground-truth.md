# Ground truth

Nothing in `playground/web/` knows what the robot looks like, how heavy it is, what motors it has, or what its
tendons do. Every robot fact comes from the Forrest monorepo (`../models/` and `../mujoco/`) and reaches the
website only through `playground/bundle/`, written by `playground/adapter/build_bundle.py`.

## Robot facts and their sources

| Fact | Defined in (the only source) | Bundle field | Used by |
|---|---|---|---|
| Bodies, joints, masses, inertias, geometry, tendon routing, pulleys, springs, equalities | `mujoco/models/{proposed,hardware,proposed_sym}.xml` | `models/*.xml` (visual meshes removed, root replaced per setup) | physics |
| Tendon stiffness, damping, rest lengths | the same models (built from `mujoco/configs/`) | `robot.json › models.*.tendons`, `switch` | physics |
| Drive gains, armature, friction loss, passive damping | `mujoco/configs/<profile>/actuators.yaml` applied by `WarpSim.__init__` | `robot.json › dofs`, `actuators`, `hw.jprm` (read from a live `WarpSim`) | physics |
| Motor types: peak and continuous torque, torque-speed curve, heating time constant, rotor inertia, friction | `mujoco/src/forrest_mujoco/sim/motors.py` | `robot.json › hw.motors`, `hw.units` | physics, torque bars, timeline speed limits |
| Which joint has which motor, differential pairs | `mujoco/src/forrest_mujoco/sim/motors.py` (`SINGLE`, `DIFFERENTIAL`) | `robot.json › hw.units`, `roles` | physics, labels |
| Start pose | `mujoco/src/forrest_mujoco/sim/start_pose.py` | `robot.json › init_qpos`, `base_z0` | reset |
| Winch spool coupling (35 mm) | equality `*_kft_spool_winch` in the model | `robot.json › spool` | posing, running start |
| Foot collision shapes | collision meshes from `models/complex/meshes_decimated` | `meshes/hull_*.stl` (convex hulls, as MuJoCo collides them) | physics |
| CAD shapes shown on screen | the same decimated meshes | `visual.bin`, `visual.json` | display only |
| Mass and gravity (robot weight) | the model | `robot.json › mass`, `gravity` | support card |
| Reference gait fixture and conventions | `playground/adapter/gaits/v5e.json`, `playground/adapter/gait_player.py` (plus optional `motion_priors/gaits/*.json`) | `gaits.json`, `robot.json › conventions` | Gait tab, parity tests |
| Recorded RL runs | Rolled out live from `mujoco/policies/*` by `adapter/recordings.py` (or imported via `import_recording.py`) | `recordings/*.json` | Recorded run |
| Expected simulator behaviour | `WarpSim` at the current monorepo checkout | `reference/*.json` | `tests/parity.mjs` |

The adapter adds two playground setup choices of its own: the height of the torso in the hanging setup
(`model_export.HUNG_Z`) and the naming map from joint names to UI roles (`build_bundle.PASSIVE_ROLES`, validated
against every model).

## Owned by the website (display and tool choices, not robot facts)

Colours, label thresholds, tension colour scales, slider ranges, plot windows, camera, event-detection thresholds
for flashes, and the playground's own assistance (support from above: 20 kN/m, 1800 N·s/m) and hypothetical
overrides. None of these feed back into `models/` or `mujoco/`.

## Algorithms the website re-implements

Some logic runs in the browser and is ported to JavaScript. The ports hold no robot numbers of their own; all
parameters come from `robot.json`. They are kept honest by `tests/parity.mjs`, which replays `WarpSim` reference
traces rebuilt with every bundle.

| Source | Port in `playground/web/src/core/` |
|---|---|
| `mujoco/src/forrest_mujoco/sim/warp_sim.py`: `switch_tendons` kernel | `forrest.js › switchTendons` |
| `mujoco/src/forrest_mujoco/sim/warp_sim.py`: `hw_motors` kernel (PD, envelope, 1:1 differential, heating) | `forrest.js › motors` |
| `mujoco/src/forrest_mujoco/sim/tendon_switch.py`: `apply_pulley_lock` | `forrest.js › applyPulleyLock` |
| `playground/adapter/gait_player.py`: `KeyframeGait` (curve, ramp, contact gating, sync) | `gait.js` |
| `playground/adapter/warpsim_rig.py`: `launch`, control loop rates | `gait.js › launch`, `runner.js` |

## When something changes upstream

Example: the team updates a winch motor or tendon rest length in `models/` / `mujoco/`.

1. Rebuild `playground/bundle/`: `python playground/adapter/build_bundle.py`
2. Check provenance and physics parity: `python playground/adapter/check_bundle.py && cd playground/web && npm test`
3. If only physical numbers changed (peak torque, curve, stiffness, geometry), everything passes and the website
   shows the updated robot automatically. If an *algorithm* changed (e.g. a new derating rule in `hw_motors`),
   `tests/parity.mjs` fails until `web/src/core/forrest.js` is updated to match.
