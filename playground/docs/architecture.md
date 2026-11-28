# Architecture

## Data flow

```
sources/forrest (pinned)             adapter/                     bundle/                    web/
  forrest-mujoco/models, configs  ─►  build_bundle.py          ─►  robot.json                ─►  src/core  physics, gait, history
  forrest-mujoco/src (WarpSim)        ├ model_export.py            models/*.xml, meshes/         src/view  3D, side view, plots
  experiments/.../meshes_decimated    ├ recordings.py              visual.bin/json               src/ui    curve editor, timeline
  experiments/hwv1_motion_prior       ├ reference.py               gaits.json                    tests     parity, resume, smoke
    gaits.py, keyframes.py,           └ manifest.py                recordings/, reference/
    run_kf.py, plant.py,              check_bundle.py              manifest.json
    runs/policy_probe                 run_on_warpsim.py ──────────► recordings/ (re-stamps manifest)
```

Rules:

- Only `adapter/sources.py` knows where the sources are. Only `adapter/` reads them.
- `bundle/` is written only by the adapter and checked by `check_bundle.py` (file hashes and source commits).
- `web/` reads only `bundle/` (Vite serves it as the site root) and contains no robot facts
  ([ground-truth.md](ground-truth.md)).

## Bundle format

| File | Contents |
|---|---|
| `manifest.json` | schema, build time, this repository's commit, source commits and whether they were clean, Python package versions, sha256 of every file |
| `robot.json` | `schema`; `conventions` (gait motor order, control substeps, curve samples, gait defaults, fall criteria with source); `models.<name>`: source model and profile, timestep, gravity, mass, floor, base body, start pose, leg order, joint roles per side, feet geoms, spool coupling, logical tendons, per-joint dof values, actuators, tendons, tendon-switch groups, `hw` (motor joints, PD gains, units, motor datasheets), collision meshes |
| `models/<model>_<setup>.xml` | browser physics models; setups `planar` (x/z slides), `pitch` (+ pitch hinge), `hung` (torso fixed) |
| `meshes/hull_*.stl` | foot collision convex hulls, placed at the compiled geom pose |
| `visual.bin`, `visual.json` | display meshes (vertex-clustered, about 2.5 mm) and where each sits on which body |
| `gaits.json` | every table of `gaits.py` |
| `recordings/index.json`, `recordings/*.json` | recorded motions (format in `adapter/recordings.py`) |
| `reference/<gait>_<setup>.json` | WarpSim traces plus the tolerances `tests/parity.mjs` applies |

## The website

| Module | Role |
|---|---|
| `src/core/forrest.js` | MuJoCo WASM plant; `configureRobot()` installs `robot.json`; ports of the tendon switch and the hardware_v1 motors; support from above; hypothetical tendon changes; `withView()` draws a recorded state without touching the live physics |
| `src/core/gait.js` | keyframe gait player (port of `keyframes.py`) |
| `src/core/runner.js` | control loop at the research rates, manual motor overrides, one-shot moves, pluggable motion source |
| `src/core/history.js` | every 2 ms physics step of the last 20 s: review, slow-motion interpolation, exact resume |
| `src/core/recording.js` | recorded motions: watch exactly, replay commands, stride → editable table |
| `src/core/events.js` | touchdown, lift-off, spring and release tendon, toe snap, knee cable, motor limit |
| `src/view/*` | 3D scene, 2D side view, plots, geometry and the shared colour meanings |
| `src/ui/*` | phase-table curve editor, block timeline |
| `src/main.js`, `index.html`, `src/style.css` | layout and wiring: Motors, Gait and Lab tabs, transport bar, plots drawer |

Time: the physics only advances in fixed 2 ms steps and every step is recorded. The displayed moment trails the
physics by less than one step while playing, or sits anywhere in the recorded window while reviewing. Slow
motion changes only how fast the display walks through the steps; between two steps the display interpolates,
the physics never does. Continuing from a past step restores it bit for bit (`tests/resume_exact.mjs`).

## Fidelity

Agreement with WarpSim at the pins (`tests/parity.mjs`, gait v5e): hanging 3 s, joints within 1.5°, the bistable
toe within 4.8°, tendon lengths within 2.6 mm, tendon-switch state 99.8 % equal; on the ground 0.5 s, joints
within 1.6°, toe 8.6°, tendons 5.5 mm, switch 99.7 %. The residual is float32 WarpSim against float64 WASM; on the
ground, contact dynamics make longer runs diverge in detail (comparable in character, not step for step).

## Publishing

Not published. The built site contains the robot's CAD meshes, model, motor parameters and policy rollouts, and
GitHub Pages sites are public even from private repositories. Publishing needs RoboTUM's and Jovan's agreement
first; `npm run build` already produces a static site (`web/dist`, relative paths) for when it does.
