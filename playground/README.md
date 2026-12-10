# Forrest gait playground

A browser tool to look at, replay, and prototype motions of Forrest, the RoboTUM tendon-driven biped. It runs the
real MuJoCo simulation model (compiled to WebAssembly) and shows what drives each joint, which cables are under
tension, and when the release tendon and the toe snap.

**This folder holds no robot ground truth.** The robot models, motors, tendons, decimated meshes, and trained RL
policies all come directly from `../models/` and `../mujoco/` inside the `Forrest` monorepo. If the robot changes
upstream (a new motor, a new tendon routing, or a new policy), rebuild `bundle/` and run the checks — `web/` only
visualizes, replays, and prototypes. See [docs/ground-truth.md](docs/ground-truth.md).

```
../models/, ../mujoco/  ──►  adapter/ (Python)  ──►  bundle/ (generated, gitignored)  ──►  web/ (static site)
  monorepo ground truth       reads upstream paths    robot.json, models, meshes,           reads only bundle/
  (meshes, MJCF, WarpSim,     only code that knows    gaits, policy recordings, WarpSim     (Vite, Three.js,
   configs, policies)         where they live         reference traces, manifest.json        MuJoCo WASM, uPlot)
```

## Setup and Run

Prerequisites:
- Monorepo Python environment installed from the repo root (`.venv` with `forrest-mujoco` + `forrest-decimate-meshes` run; see root [README.md](../README.md)).
- Node 20 or newer.

1. Generate `playground/bundle/` (gitignored, built from `../models/` and `../mujoco/`):

```bash
python playground/adapter/build_bundle.py
python playground/adapter/check_bundle.py
```

2. Install web dependencies, run the verification tests, and launch the dev server:

```bash
cd playground/web
npm ci
npm test
npm run dev
```

Open `http://127.0.0.1:5174`. `npm run build` writes a static site to `playground/web/dist`.

If `npm test` fails after an upstream change in `models/` or `mujoco/`, the website's JavaScript ports (tendon
switch, motor model, keyframe player; listed in [docs/architecture.md](docs/architecture.md)) no longer match
`WarpSim` and must be updated.

## Checks

| Check | Command | What it guarantees |
|---|---|---|
| Bundle provenance | `python playground/adapter/check_bundle.py` | every file in `bundle/` matches its SHA-256 hash in `manifest.json` and the current monorepo `HEAD` |
| Parity with WarpSim | `cd playground/web && npm test` (`tests/parity.mjs`) | browser physics reproduces `WarpSim` on the reference gait (`v5e`) within stored tolerances |
| Exact resume | `cd playground/web && npm test` (`tests/resume_exact.mjs`) | continuing from any recorded step gives a bit-identical run (slow motion and review are exact) |
| Smoke run | `cd playground/web && npm test` (`tests/run_gait.mjs`) | the reference keyframe gait runs end to end on browser physics |

## Interfaces (for Team Viewing & Motion-Prior Iteration)

- **Record any trained RL policy:** `python playground/adapter/recordings.py mujoco/policies/<name> --speed 2.5 --seconds 8`
- **Test an exported gait on WarpSim:** `python playground/adapter/run_on_warpsim.py <export.json> [--mode planar|pitch] [--helpers V]`
- **Import an external recording (`forrest-playground-recording/1`):** `python playground/adapter/import_recording.py <recording.json>`
- **Load additional gait tables (e.g. from `motion_priors/gaits/`):** `python playground/adapter/build_bundle.py --gaits-dir <dir>` (also automatically picks up `../motion_priors/gaits/*.json` when present)
- **Save 0.1× video:** While watching a recording on the dev server, **Save 0.1× video** writes frames into `playground/captures/<id>/` (gitignored); `python playground/tools/capture_to_mp4.py playground/captures/<id>` joins them into an MP4.

## Layout

| Path | Contents | Edited by |
|---|---|---|
| `adapter/` | Python: reads `../models/` and `../mujoco/`, writes `bundle/`, runs exported gaits on WarpSim | developers |
| `adapter/gaits/` | Built-in reference gait JSON fixture (`v5e.json`) for smoke and parity tests | developers |
| `bundle/` | Generated data the website loads (**gitignored**; never edit by hand) | `build_bundle.py` only |
| `web/` | Browser app (Vite, Three.js, MuJoCo WASM, uPlot) and its Node tests | developers |
| `tools/` | Helper scripts (`capture_to_mp4.py`) | developers |
| `docs/` | Ground-truth map and architecture notes | developers |
