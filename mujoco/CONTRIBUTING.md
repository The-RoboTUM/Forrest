# Contributing

## Setup

Follow [docs/getting-started.md](docs/getting-started.md), then install the development tools:

```bash
pip install -e ".[dev]"
```

## Before you push

```bash
ruff check src tests          # lint (ruff check --fix for the automatic fixes)
ruff format src tests         # formatting (CI checks it)
pytest -m "not slow"          # fast tests, also run by CI
pytest                        # all tests, if you touched the simulation, the environment or the tendons
forrest-check-tendons         # if you changed a profile's tendon parameters or rebuilt a model
```

## Guidelines

- **Keep behaviour reproducible.** The settings that define a training run belong in a preset in
  `configs/current/training.yaml` (or a copy), not in shell scripts. New `EnvCfg` options default to "off", so existing presets and
  policies keep behaving the same.
- **Models are generated.** Don't edit `models/*.xml` by hand. Change the profile or
  `tendons/builder.py`, rebuild with `forrest-build-model`, and check with `forrest-check-tendons`.
- **Physical values come from the hardware.** Pulley radii come from the CAD and motor data from datasheets.
  Mark anything assumed as an assumption, next to the value.
- **Import `forrest_tendons` only in `forrest_mujoco/tendons/` and the tendon CLIs.** Training and playing don't
  need the analytic model.
- **Docs live next to what they describe.** Every reward term is in the `rl/env.py` docstring. Update
  `docs/` and `CHANGELOG.md` with every change that affects users.
- **Policies in `policies/`** (repository root, `<author>_<name>_<dd_mm_yyyy>/`) are folders with `policy.pt` (actor only) and `params/`, plus a line in
  `policies/README.md`. Keep only policies worth comparing against; training logs stay out of git.

## Branches and commits

- Work on a feature branch and open a pull request to `main`.
- Commit messages: a short imperative summary line, then the why in the body.
