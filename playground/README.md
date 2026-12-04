# Forrest gait playground

A browser tool to look at, replay and prototype motions of Forrest, the RoboTUM tendon-driven biped. It runs the
real simulation model (MuJoCo, compiled to WebAssembly) and shows what drives each joint, which cables are under
tension, and when the release tendon and the toe snap.

**This repository holds no ground truth.** The robot model, motors, tendons, gait tables and recorded runs all
come from one pinned source, the Forrest research workspace, which pins the simulator forrest-mujoco. If the
robot changes (a new motor, a new tendon routing), it changes there; this repository picks it up by moving its
pin and rebuilding its data bundle. The website only visualises, replays and prototypes. See
[docs/ground-truth.md](docs/ground-truth.md).

Status: an unfinished prototyping tool for visual inspection. Private; nothing is published.

```
sources/forrest  ──►  adapter/ (Python)  ──►  bundle/ (generated, stamped)  ──►  web/ (static site)
  pinned submodule      reads the sources       robot.json, models, meshes,       reads only bundle/
  (Forrest + its        the only code that      gaits, recordings, WarpSim
   forrest-mujoco)      knows where they are    reference traces, manifest
```

## Run the website

Needs Node 20 or newer. The sources are not needed: the bundle is committed.

```bash
cd web
npm ci
npm run dev
```

Open http://127.0.0.1:5174. `npm test` runs the checks (below); `npm run build` writes a static site to `web/dist`.

## Updating the data

When the pinned sources move (for example forrest-mujoco gets a new motor model and Forrest pins it):

```bash
git -C sources/forrest fetch && git -C sources/forrest checkout <new Forrest commit>
```

```bash
python adapter/fetch_sources.py
```

```bash
python adapter/build_bundle.py
```

```bash
python adapter/check_bundle.py
```

```bash
cd web && npm test
```

Then commit the new pin together with the rebuilt `bundle/`. The Python environment is in
`adapter/requirements.txt` (the same versions as the Forrest workspace `.venv`). `fetch_sources.py` needs read
access to BambooTheBear/Forrest and The-RoboTUM/forrest-mujoco and downloads about 110 MB of Git LFS files.

If `npm test` fails after an upstream change, the website's JavaScript ports (tendon switch, motor model,
keyframe player; listed in [docs/architecture.md](docs/architecture.md)) no longer match the source and must be
updated before the bundle is committed.

## Checks

| Check | Command | What it guarantees |
|---|---|---|
| Bundle provenance | `python adapter/check_bundle.py` | every bundle file is exactly what the adapter wrote, from the commits this repository pins, from clean checkouts |
| Parity with WarpSim | `npm test` (`tests/parity.mjs`) | the browser physics reproduces WarpSim on the reference gait within stored tolerances |
| Exact resume | `npm test` (`tests/resume_exact.mjs`) | continuing from any recorded step gives a bit-identical run (slow motion and review are exact) |
| Smoke run | `npm test` (`tests/run_gait.mjs`) | a hand-made gait runs end to end on the browser physics |

## Repository layout

| Path | Contents | Edited by |
|---|---|---|
| `sources/forrest` | Git submodule: BambooTheBear/Forrest (with forrest-mujoco inside), read-only | moving the pin |
| `adapter/` | Python: reads the sources, writes `bundle/`; WarpSim runner for exported gaits | developers |
| `bundle/` | generated data the website loads; never edit by hand (`check_bundle.py` refuses it) | `build_bundle.py` only |
| `web/` | the website (Vite, three.js, MuJoCo WASM, uPlot) and its Node tests | developers |
| `docs/` | ground-truth map, architecture, bundle format | developers |

## Using the website

The app opens with the robot hanging in the air. Drag a motor slider (Motors tab) and watch which cables tighten.
The Gait tab plays and edits hand-made gait tables from `gaits.py`, or watches and replays recorded RL runs. The
Lab tab holds hypothetical changes (tendon length, stiffness, an extra pull), which are always marked as such.
The bar above the 3D view plays, steps (2 ms), reviews the last 20 s and sets the speed (0.1×–1×); slow motion
plays the same fixed physics steps slower. Details: [docs/architecture.md](docs/architecture.md#the-website).

While watching a recording on the dev server, **Save 0.1× video** renders it frame by frame (3D view, side
view, the open chart, events) into `captures/<id>/`; `python tools/capture_to_mp4.py captures/<id>` joins the
frames into an MP4. `--helpers V` on `run_on_warpsim.py` adds the prior-v2 rig helpers, shown in the Rig helpers
chart.

Exported gaits can be checked on WarpSim with `python adapter/run_on_warpsim.py <export.json>`, which adds the
result to `bundle/recordings/` so the website can show what WarpSim did.
