# Where every fact comes from

The website must never be the place where a fact about the robot is decided. This page lists everything it
uses, where that is defined, and how it reaches the website. Paths under `Forrest/` are inside
`sources/forrest`; paths under `forrest-mujoco/` are inside `sources/forrest/forrest-mujoco`.

## Facts and their sources

| Fact | Defined in (the only source) | Bundle field | Used by |
|---|---|---|---|
| Bodies, joints, masses, inertias, geometry, tendon routing, pulleys, springs, equalities | `forrest-mujoco/models/{proposed,hardware,proposed_sym}.xml` | `models/*.xml` (visual meshes removed, root replaced per setup) | physics |
| Tendon stiffness, damping, rest lengths | the same models (built from `forrest-mujoco/configs/`) | `robot.json › models.*.tendons`, `switch` | physics |
| Drive gains, armature, friction loss, passive damping | `forrest-mujoco/configs/<profile>/actuators.yaml` applied by `WarpSim.__init__` | `robot.json › dofs`, `actuators`, `hw.jprm` (read from a live WarpSim) | physics |
| Motor types: peak and continuous torque, torque–speed curve, heating time constant, rotor inertia, friction | `forrest-mujoco/src/forrest_mujoco/sim/motors.py` | `robot.json › hw.motors`, `hw.units` | physics, torque bars, timeline speed limits |
| Which joint has which motor, differential pairs | `motors.py` (`SINGLE`, `DIFFERENTIAL`) | `robot.json › hw.units`, `roles` | physics, labels |
| Start pose | `forrest_mujoco/sim/start_pose.py` | `robot.json › init_qpos`, `base_z0` | reset |
| Winch spool coupling (35 mm) | equality `*_kft_spool_winch` in the model | `robot.json › spool` | posing, running start |
| Foot collision shapes | collision meshes in the model, from `Forrest/experiments/humanoid_robot_models/.../meshes_decimated` (Git LFS) | `meshes/hull_*.stl` (convex hulls, as MuJoCo collides them) | physics |
| CAD shapes shown on screen | the same meshes | `visual.bin`, `visual.json` | display only |
| Mass and gravity (robot weight) | the model | `robot.json › mass`, `gravity` | support card |
| Gait tables and their defaults | `Forrest/experiments/hwv1_motion_prior/gaits.py` (`GAITS`, `BASE`) | `gaits.json`, `robot.json › conventions.gait_defaults` | Gait tab |
| Gait motor order, control rate, curve resolution | `plant.NAMES`, `run_kf.CTRL_SUB`, `keyframes.N` | `robot.json › conventions` | gait player |
| Fall criteria (body below 0.6 m, pitch over 1 rad, non-foot contact over 2 N) | `run_kf.py` main loop and `plant.py` (inline numbers, cited in `adapter/build_bundle.py`) | `robot.json › conventions.fall` | fall detection |
| Recorded RL runs | `Forrest/experiments/hwv1_motion_prior/runs/policy_probe/*.npz` (policy_probe.py, Git LFS) | `recordings/*.json` | Recorded run |
| Expected simulator behaviour | WarpSim at the pinned commits | `reference/*.json` | `tests/parity.mjs` |

The adapter adds two things of its own, both playground setup rather than robot facts: the height of the torso
in the hanging setup (`model_export.HUNG_Z`) and the naming map from joint names to roles such as "hip" or
"toe" (`build_bundle.PASSIVE_ROLES`, checked against every model).

## Owned by the website (display and tool choices, not robot facts)

Colours, label thresholds, tension colour scales, slider ranges, plot windows, camera, event-detection
thresholds for flashes, and the playground's own assistance (the support from above: 20 kN/m, 1800 N·s/m) and
hypothetical overrides. None of these feed back into the sources.

## Algorithms the website re-implements

Some logic has to run in the browser, so it is ported to JavaScript. The ports hold no numbers of their own; all
parameters come from `robot.json`. They are kept honest by `tests/parity.mjs`, which replays WarpSim reference
traces rebuilt with every bundle.

| Source | Port in `web/src/core/` |
|---|---|
| `forrest_mujoco/sim/warp_sim.py`: `switch_tendons` kernel | `forrest.js › switchTendons` |
| `warp_sim.py`: `hw_motors` kernel (PD, envelope, 1:1 differential, heating) | `forrest.js › motors` |
| `forrest_mujoco/sim/tendon_switch.py`: `apply_pulley_lock` | `forrest.js › applyPulleyLock` |
| `experiments/hwv1_motion_prior/keyframes.py`: `KeyframeGait` (curve, ramp, contact gating, sync) | `gait.js` |
| `run_kf.py`: `launch`, control loop rates | `gait.js › launch`, `runner.js` |

## When something changes upstream

Example: the team fits a different winch motor.

1. The change is made where it belongs: `motors.py` in forrest-mujoco (and the model or profile if needed).
2. The Forrest workspace moves its forrest-mujoco pin (its own review).
3. Here: move the `sources/forrest` pin, then `python adapter/fetch_sources.py`, `python adapter/build_bundle.py`,
   `python adapter/check_bundle.py` and `npm test` (README, "Updating the data").
4. If only numbers changed (peak torque, curve, time constant), everything passes and the website shows the new
   motor. If the motor *algorithm* changed (for example a new derating rule in `hw_motors`), `tests/parity.mjs`
   fails until `forrest.js › motors` is updated to match.
5. Commit the pin and the rebuilt bundle together.

Nothing in `web/` has to be edited for a change of numbers.
