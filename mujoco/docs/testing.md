# Testing

## Test suite

```bash
pytest -m "not slow"   # unit tests, about 15 s
pytest                 # everything, several minutes on a laptop CPU
```

| file | covers |
|---|---|
| `test_config.py` | profiles load; `includes` and overrides merge key by key |
| `test_paths.py` | config paths from other machines and from older repository versions resolve to this checkout |
| `test_models.py` | every model loads; KFT spool rigidity (regression); start pose consistent; the training model stands for 0.5 s with the GST fully wrapped |
| `test_motors.py` | datasheet values and the actuator layout (single motors, differential pairs) |
| `test_checkpoint.py` | every policy in `policies/` loads with the settings it was trained with |
| `test_training_presets.py` | presets resolve; the command line overrides them; unknown names are rejected |
| `test_env.py` (slow) | the training environment resets and steps; mirroring obs/actions twice is the identity; `baseline_v2` walks 4 s without falling |
| `test_tendons.py` (slow, analytic) | a reduced run of the tendon validation below |

Markers:
- `slow`: runs the simulation.
- `analytic`: compares the native tendons with the analytic model (`forrest_tendons`).
- `meshes`: loads a robot model. Tests with `meshes`, `analytic` or `slow` are skipped until the decimated meshes
  exist (`forrest-decimate-meshes`).

ROS users: `unset PYTHONPATH` first (see getting-started.md).

## Tendon validation

`forrest-check-tendons` checks the native MuJoCo tendons against the analytic model that Isaac Sim uses, in
three layers. Each layer catches a different kind of bug.

| layer | what it does | catches |
|---|---|---|
| static | 1500 random poses per leg: length, moment arms (dL/dq), engagement state A–D | geometry errors: attachment points, pulley radii, wrap sides, rest lengths |
| dynamic | stand, winch and swing scenarios simulated with both models. The driven joints must stay within 3° for 1 s, and tendon forces are compared on identical states | physics errors: constraint slip, damping, switching, integration |
| policy | `baseline_v2` walks; both models give the tendon forces at every visited state | errors in the poses training actually visits |

Forces are compared spring-only. The error measure is rms(native − analytic) / max(analytic peak, 50 N),
with a limit of 10%.

The force check uses identical states on purpose. When a cable goes slack the lower leg swings freely, and
that chaotic pendulum turns tiny differences into degrees within a second or two. Comparing trajectories alone
would hide real errors or report false ones.

Two known differences are reported as "known" rather than FAIL:
- **left leg:** the CAD legs are not mirror images, so the left tendons start up to 1 mm pre-stretched. The
  analytic model is symmetric.
- **GST anchors:** where a GST cable runs straight to its anchor bar on the j4 pulley instead of along the
  ring, the native path is shorter. This is deliberate: it follows the real part.

Example: the KFT spool bug fixed in v0.2 fails the dynamic layer with a 40–48% force error.

```bash
forrest-check-tendons                          # all three layers, proposed model, about 5 min
forrest-check-tendons --only static dynamic --profile hardware
forrest-compare-tendons --scenario swing       # watch both models side by side
forrest-compare-tendons --headless --scenario winch --duration 3   # numbers + plot in outputs/
```

Run it after every change to a profile's tendon parameters and every model rebuild.

## Linting

```bash
ruff check src tests
ruff format src tests
```

The configuration is in `pyproject.toml`. CI runs the linter and the fast tests on every push
(`.github/workflows/ci.yml`).

---
← [Tendons](tendons.md) · [README](../README.md) · Next: [Hardware parameters](hardware-parameters.md) →
