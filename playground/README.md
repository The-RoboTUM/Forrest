# Forrest gait playground

A browser workbench to inspect, replay, and prototype motions of Forrest, the RoboTUM tendon-driven biped. It runs the
real MuJoCo simulation model (compiled to WebAssembly) and shows what drives each joint, which cables are under
tension, and when the release tendon and the toe snap.

**All physical parameters come from upstream monorepo directories (`models/` and `mujoco/`).** The Python package
`forrest-playground` (`src/forrest_playground/`) exports them into `playground/bundle/` (gitignored), and `web/` reads
only `bundle/`. See [docs/ground-truth.md](docs/ground-truth.md).

```
../models/, ../mujoco/  ──►  forrest-playground (Python)  ──►  bundle/ (generated, gitignored)  ──►  web/ (static site)
  monorepo ground truth       reads forrest_mujoco.paths        robot.json, models, meshes,           reads only bundle/
  (meshes, MJCF, WarpSim,     exports XML/hulls/visuals,        gaits, policy recordings, WarpSim     (Vite, Three.js,
   configs, policies)         policy rollouts, parity traces    reference traces, manifest.json        MuJoCo WASM, uPlot)
```

## Setup and Run

Prerequisites:
- Monorepo Python environment installed from the repo root (`.venv` with `forrest-mujoco` and `forrest-decimate-meshes` run; see root [README.md](../README.md)).
- Node 20 or newer.

1. Install the playground Python package, build `playground/bundle/`, and check provenance:

```bash
pip install -e "./playground[dev]"
forrest-playground-build
forrest-playground-check --strict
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
| Python lint & unit tests | `cd playground && ruff check src tests && ruff format --check src tests && pytest` | adapter formatting, validation, manifest/recording/XML helpers |
| Bundle provenance | `forrest-playground-check --strict` | every file in `bundle/` matches its SHA-256 hash in `manifest.json` and the current git trees of `models/` and `mujoco/` |
| Parity with WarpSim | `cd playground/web && npm test` (`tests/parity.mjs`) | browser physics reproduces `WarpSim` on `proposed` (`hung`/`planar`) and `hardware` (`hung`) within stored tolerances |
| Exact resume | `cd playground/web && npm test` (`tests/resume_exact.mjs`) | continuing from any recorded step gives a bit-identical run (`qpos`, `qvel`, `hw.heat`) |
| Smoke run & core invariants | `cd playground/web && npm test` (`tests/run_gait.mjs`, `tests/core_checks.mjs`) | `v5e` walks 5 s without falling; multi-instance isolation, `ctrlSub`, `withView` motor forces, and Watch torque reset hold |

## CLI Commands

- **Build bundle:** `forrest-playground-build [--skip-reference] [--skip-recordings] [--gaits-dir DIR]`
- **Check bundle:** `forrest-playground-check [--strict]`
- **Record a trained RL policy (writes to `playground/recordings/`):** `forrest-playground-record mujoco/policies/<name> --speed 2.5 --seconds 8`
- **Evaluate an exported gait on WarpSim (writes to `playground/recordings/`):** `forrest-playground-run <export.json> [--mode planar|pitch] [--helpers V]`
- **Import an external recording into `playground/recordings/`:** `forrest-playground-import <recording.json>`
- **Stitch dev-mode slow-motion capture (requires `pip install -e "./playground[video]"`):** `forrest-playground-video playground/captures/<id>`

## Layout

| Path | Contents | Edited by |
|---|---|---|
| `pyproject.toml` | `forrest-playground` Python package metadata, dependencies, CLI scripts, pytest/ruff config | developers |
| `src/forrest_playground/` | Python adapter reading `forrest_mujoco.paths`, building `bundle/`, running exported gaits on WarpSim, stitching videos | developers |
| `src/forrest_playground/gaits/` | Built-in reference gait JSON fixture (`v5e.json`) for smoke and parity tests | developers |
| `tests/` | Python `pytest` suite for adapter modules | developers |
| `bundle/` | Generated data the website loads (**gitignored**; never edit by hand) | `forrest-playground-build` only |
| `recordings/` | User-created recordings from `record` / `run` / `import` (**gitignored**; preserved across rebuilds and merged in Vite) | user CLIs |
| `web/` | Browser app (`src/core/`, `src/view/`, `src/ui/`, `src/app/`, `src/main.js`) and Node tests | developers |
| `docs/` | Ground-truth map and architecture notes | developers |
