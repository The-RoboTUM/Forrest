# analysis

Research scripts for the analytic tendon model, kept as their authors wrote them. They aren't part of the
`forrest_mujoco` package. They import the analytic model from the IsaacNext checkout next to this repository
(the tendon code of its `feature/full-model` branch, whatever branch is checked out), through `forrest_mujoco.tendons.analytic`.

| script | what it does |
|---|---|
| `simulate_jax.py` | MuJoCo simulation with the analytic tendon forces computed in JAX (needs `jax`, see `pixi.toml`) |
| `profile_simulate.py` | the torch analytic tendon simulation with timing and JSONL debug output |
| `plot_states.py` | plots tendon states and stretch from the JSONL logs in `outputs/` |
| `draw_tendon_action.py` | animates the analytic tendon geometry from a JSONL log (MP4 with `--save`) |

Run them from the repository root, e.g. `python analysis/simulate_jax.py --help`.
