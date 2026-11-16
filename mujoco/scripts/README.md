# scripts

Run from the repo root.

## simulate.py
Opens the robot in the MuJoCo viewer, standing in Isaac's start pose with the native tendons.

```bash
python scripts/simulate.py                                          # default model
python scripts/simulate.py models/scene_forrest_native_tendons.xml  # IsaacNext values
```

## train.py
Trains a policy with PPO on the GPU. Reward weights and env settings can be changed with `--weight` and
`--env`. Logs and checkpoints go to `logs/rsl_rl/forrest_mujoco/`.

```bash
python scripts/train.py --num-envs 16384 --max-iterations 3000 --symmetry --mirror-loss 0.1
```

## play_viewer.py
Runs a trained policy live in the viewer; works on a laptop CPU. Arrow keys change speed and turn, R
resets. Takes a folder from `policies/` or any training checkpoint.

```bash
python scripts/play_viewer.py policies/j5_20mm_final_it3000 --speed 2.0
```

## play.py
Runs a policy without a viewer, prints gait stats (speed, steps/s, step length, foot lift) and saves an
MP4 into a `videos/` folder next to the policy.

```bash
python scripts/play.py policies/j5_20mm_final_it3000 --speed 2.0
```

## native_tendons.py
Helper module. GST, EDT-2 and DFT exist in three versions (wrapped, j5-only, j6-only), and
`TendonStateSwitcher` switches each step to the one that matches the cable's state (A–D).
`apply_pulley_lock` keeps the free j4 pulley consistent when you set a pose by hand.

## start_pose.py
Helper module with Isaac's start pose (base at 1.32 m, j5 −19.9°, j6 +25°, rest 0) and the motor
targets that hold it.

## Analytic-model scripts
`simulate_jax.py` and `profile_simulate.py` simulate with the analytic tendon model and log to
`outputs/gst_data_*.jsonl`. `plot_states.py` plots those logs; `draw_tendon_action.py` animates them.
