# Architecture

## Data flow

```
../models/ & ../mujoco/               playground/src/forrest_playground/     playground/bundle/           playground/web/
  models/complex/meshes_decimated  ─►   build_bundle.py                   ─►   robot.json              ─►   src/core  physics, gait, history
  mujoco/models/*.xml                   ├ sources.py (reads mujoco paths)      models/*.xml, meshes/        src/view  3D, side view, plots
  mujoco/configs/*                      ├ model_export.py                      visual.bin/json              src/ui    curve editor, timeline
  mujoco/src/forrest_mujoco             ├ recordings.py                        gaits.json                   src/app   tab panels, capture
  mujoco/policies/*                     ├ reference.py                         recordings/, reference/      src/main  orchestrator & loop
                                        ├ gait_player.py                       manifest.json                tests     parity, resume, smoke
                                        └ manifest.py
                                        check_bundle.py
                                        run_on_warpsim.py ──────────────────►  playground/recordings/ (gitignored, preserved)
                                        import_recording.py ────────────────►  playground/recordings/ (gitignored, preserved)
```

Rules:

- Only `forrest_playground.sources` resolves upstream monorepo paths (delegating directly to `forrest_mujoco.paths`).
- `bundle/` is strictly build-only (gitignored), swapped in-place with rollback safety, and verified by
  `forrest-playground-check` using SHA-256 file hashes, upstream `models/` & `mujoco/` git trees, and live cleanliness.
- User-created recordings (`forrest-playground-record`, `run`, `import`) live in `playground/recordings/` (gitignored),
  served at `/user-recordings/` by Vite and merged with built-in `bundle/recordings/` so rebuilds never wipe user work.
- `web/` reads `bundle/` (served as Vite `publicDir`) plus optional `/user-recordings/`.

## Bundle format

| File | Contents |
|---|---|
| `manifest.json` | schema (`forrest-playground-bundle/2`), build time, git tree hashes of `models/` and `mujoco/`, package versions, SHA-256 of every file |
| `robot.json` | `schema`, `default_model`, `conventions` (motor order, control substeps, curve samples, gait defaults, gantry gains, fall criteria), `models.<name>` (plant/motor/tendon/switch/spool/feet/collision_meshes) |
| `models/<model>_<setup>.xml` | browser physics models; setups `planar` (x/z slides), `pitch` (+ pitch hinge), `hung` (torso fixed) |
| `meshes/hull_*.stl` | content-hashed foot collision convex hulls, placed at the compiled geom pose |
| `visual.bin`, `visual.json` | vertex-clustered display meshes and per-model geom lists (`geoms_by_model`) |
| `gaits.json` | built-in reference gait (`v5e`) plus any extra gait JSON files from `--gaits-dir` |
| `recordings/index.json`, `recordings/*.json` | recorded motions (live policy rollouts, WarpSim runs, or imported recordings) including `motor_model` provenance |
| `reference/<model>_<gait>_<setup>.json` | WarpSim parity traces plus tolerances checked by `tests/parity.mjs` |

## Browser application layout

| Module | Role |
|---|---|
| `src/core/forrest.js` | `ForrestSim` (MuJoCo WASM plant with instance-owned robot metadata, `hardware_v1` motors, tendon switching, gantry, overrides, `withView()` history preview) |
| `src/core/gait.js` | `KeyframeGait` evaluator matching `forrest_playground.gait_player` |
| `src/core/runner.js` | control loop (`ctrlSub(sim)` steps per tick), manual overrides, timed actions, pluggable motion source |
| `src/core/history.js` | 20 s circular buffer at 500 Hz for review, slow-motion interpolation, and bit-exact resume |
| `src/core/recording.js` | kinematic recording playback (`applyRecordedState`), open-loop `RecordingSource`, and `strideToGait` |
| `src/core/events.js` | physical event detector (touchdown/liftoff, GST/DFT/KFT transitions, toe snap, motor saturation) |
| `src/view/*` | `Scene3D` (Three.js), `Side2D`, `Plots` (`uPlot`), `FrameGeom` |
| `src/ui/*` | `CurveEditor`, `Timeline` |
| `src/app/*` | `dom.js` (safe DOM + gait shaping helpers), `motorsPanel.js`, `gaitPanel.js`, `labPanel.js`, `capture.js` |
| `src/main.js` | boot, async `buildSim()` lifecycle, time-travel/branching, animation loop, chrome wiring |

## Fidelity

Agreement with WarpSim (`tests/parity.mjs`, gait `v5e`): hanging 3 s, joints within 1.5°, bistable toe within
4.8°, tendon lengths within 2.6 mm, tendon-switch state 99.8 % equal (checked on both `proposed` and `hardware`);
planar ground 0.5 s, joints within 1.6°, toe 8.6°, tendons 5.5 mm, switch 99.7 %. The residual comes from float32
WarpSim vs float64 WASM.

## Publishing

Not published. The built bundle contains the robot's CAD meshes, model, motor parameters, and policy rollouts;
keep `bundle/` local (gitignored) and private to RoboTUM members.
