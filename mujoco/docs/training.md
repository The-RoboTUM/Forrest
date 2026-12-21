# Training

## The task

`forrest_mujoco/rl/env.py` mirrors Isaac Lab's Forrest velocity task on MuJoCo Warp, plus a few additions
(gait clock, gait shaping, real motor models, sim-to-real options). Every term is explained in the module
docstring; this is the overview.

**Control:** 50 Hz. The physics runs at 2 ms, 10 substeps per action.

**Actions (8):** joint position targets around the start pose for hip roll, hip lateral, hip flexion and
the knee-flexor winch, per leg. The passive leg joints (knee, ankle, toes) are moved only by the tendons.

**Policy inputs:**
- torso velocity and angular velocity, gravity direction (IMU)
- velocity command
- joint positions and velocities (encoders)
- last action
- gait clock

Optional inputs:
- foot contacts (`obs_contacts`)
- separate, noise-free critic inputs (`critic_obs`): body height, tendon states, motor heat

**Commands:** forward speed with a curriculum up to `lin_vel_x[1]`, plus heading. 2% of the robots are
asked to stand.

**Episode:** 8 s. It ends early when the torso touches the ground or drops below 0.5 m.

**Gait clock:** a phase oscillator at f = `gait_freq_base` + `gait_freq_per_mps`·v strides per second, with
the legs half a period apart. It says when each foot should be down or up, and so sets the stride the robot
needs: v / f per foot.

### Rewards

The weight of each term is set per run in a preset. The baseline values:

| term | baseline weight | rewards / penalises |
|---|---|---|
| `track_lin_vel_xy_exp` | 5.0 | following the commanded speed |
| `track_ang_vel_z_exp` | 1.0 | following the commanded heading |
| `track_base_height_exp` | 2.0 | torso at `base_height_target` |
| `gait_clock` | 4.0 | foot planted when the clock says stance, unloaded in swing |
| `step_length` | 5.0 | each step as long as the clock asks, paid once per step |
| `swing_clearance` | 1.0 | foot lifted in swing, counted only under the body |
| `swing_fold` | 5.0 | swing leg shorter than the stance leg (tuck); a straight swing leg is penalised |
| `push_off` | 3.0 | foot well behind the hip at lift-off, once per step |
| `swing_overlift` | −10 | foot higher than `swing_lift_max` (anti-kick) |
| `hip_deviation_l1` | −3.0 | hip roll and lateral away from neutral |
| `joint_deviation_l1` | −0.5 | other joints away from neutral |
| `flat_orientation_l2`, `ang_vel_xy_l2` | −5.0, −0.1 | torso tilt and wobble |
| `feet_width` | −5.0 | feet closer than `feet_min_width` (crossed legs) |
| `action_rate_l2` | −0.005 | jerky actions |
| `termination_penalty` | −100 | falling |
| `motor_effort`, `touchdown_vel`, `flexor_stop`, `leg_balance` | 0 (used in `current/training.yaml`) | motor load, hard landings, winch at its end stop, limping |

Every term is multiplied by the control period, as in Isaac Lab.

### Motors

`motor_model` selects the actuator model:

- **`isaac`** (default): IsaacNext's position actuators (kp 400, kd 2), with a DC-motor torque–speed limit
  from the profile: 100 N·m / 28 rad/s on hip swing and lateral, 140 N·m / 13 rad/s on hip roll and the knee
  winch. These are IsaacNext's numbers, kept for comparison with Isaac Sim.
- **`hardware_v1`**: datasheet models of the real actuators (`sim/motors.py`):
  - maxon HEJ 90 on hip roll;
  - CubeMars AK10-9 on the knee winch;
  - two maxon HEJ 70 driving hip swing and lateral through a differential.

  All at 48 V.

  Each motor follows its torque–speed curve and heats up (it loses peak torque when overloaded). The model
  also includes rotor inertia and gearbox friction. The open assumptions (HEJ 70, 1:1 differential, no
  gearing after the AK10-9) are marked in the file.

### Robustness: parameter distributions (`sim2real`)

The system identification team's parameter distributions go into `../models/v1/sim2real.yaml`. With
`sim2real: true` (on in `configs/current/training.yaml`), every simulated robot gets its own draw of every parameter, and a new
draw at every episode reset (`sim2real_resample: once` keeps one draw per robot instead).

| section | parameters |
|---|---|
| `motors` (real-motor model only) | per motor type (`hej90`, `hej70`, `ak10_9`): `peak`, `cont`, `no_load_speed`, `friction`, `armature`, `tau_th`; per joint: `kp_scale`, `kd_scale` |
| `joints` | `passive_damping`, `passive_friction` (passive leg joints) |
| `tendons` | per cable and leg (`gst`, `dft`, `kft`, `edt1`, `edt2`): `stiffness`, `rest_offset` |
| `contact` | `foot_friction` |
| `body` | `mass_scale` (every body), `torso_com` (centre-of-mass offset) |
| `sensors` | noise levels and delays (fixed values) |

Each value is a number (fixed), `{mean, std, min, max}` (normal, clipped) or `{uniform: [lo, hi]}`:

```yaml
sim2real:
  motors:
    ak10_9:
      peak: {mean: 53.0, std: 4.0, min: 40.0}
      armature: 0.0081
  contact:
    foot_friction: {uniform: [0.6, 1.4]}
```

- A misspelled key is an error, not silently ignored.
- `sim2real_spread` scales every width: 0 trains on the means only, and values below 1 make an easy start.
- `forrest-play` and `forrest-view` always show the robot with the means.
- The spreads in the file are placeholders until system identification delivers measured ones.
- `base_com_range` (the torso centre-of-mass randomization `baseline_v2` was trained with) can't be combined
  with `sim2real`, which covers it with `body.torso_com`.

### Sensor realism

The `sensors` section of `sim2real.yaml` sets these `EnvCfg` fields; without `sim2real`, set them in the preset:

- velocity estimate noise and bias (`lin_vel_noise`, `lin_vel_bias`)
- wrong foot-contact readings (`contact_flip_prob`)
- input and action delays of up to one step (`obs_delay_steps`, `action_delay_steps`)

## Presets

A training run is described by a YAML preset. The current one is `configs/current/training.yaml`, which
`forrest-train` uses by default; earlier ones are in `configs/legacy/training/`:

| preset | what it is |
|---|---|
| `current/training.yaml` | the current setup: real motors, randomized from `current/sim2real.yaml`, redrawn every episode |
| `legacy/training/baseline.yaml` | the recipe of [`policies/baseline_v2`](../../policies/jovanv123_baseline_v2_21_11_2026/README.md): Isaac's motor limits, gait shaping, torso mass randomization |

```yaml
num_envs: 16384
max_iterations: 3000
symmetry: true            # left/right data augmentation
mirror_loss: 0.1          # penalises pi(mirror(s)) != mirror(pi(s))
weights: {gait_clock: 4.0, push_off: 3.0, ...}
env: {motor_model: hardware_v1, lin_vel_x: [0, 5], ...}   # any EnvCfg field
```

The command line overrides the preset:

```bash
forrest-train --weight push_off=5 --env lin_vel_x=0,3 --run-name test
forrest-train --dry-run     # print the resolved settings, no GPU needed
```

## Running a training

```bash
forrest-train --run-name my_run
scripts/periodic_videos.sh logs/rsl_rl/forrest_mujoco/<run> 180 "1.0 2.0 3.0"   # a video of every new checkpoint
tensorboard --logdir logs/rsl_rl
```

- The first start compiles the GPU kernels (1–2 min).
- On an RTX 5090, 16 384 robots run at about 4 s per iteration, so 3000 iterations take about 3.5 h.
- Each run folder (`logs/rsl_rl/forrest_mujoco/<date>_<name>/`) holds the checkpoints, `env_cfg.json`,
  `train_cfg.json` and the TensorBoard logs.
- Continue a run with `--resume <checkpoint>`. Use the same preset, or change it on purpose.

What to watch in TensorBoard:
- `Episode_Reward/*`: each reward term, per second
- `Metrics/*`: speed vs command, base height, step length (`touchdown_advance_m`), foot lift, foot spacing,
  motor heat, the left/right ground-time difference
- `Episode/length_s`: 8 s means no falls

## Evaluating

```bash
forrest-play logs/rsl_rl/forrest_mujoco/<run> --speed 2.0          # newest checkpoint: gait statistics + MP4
forrest-play logs/rsl_rl/forrest_mujoco/<run>/model_1500.pt --no-video
forrest-view logs/rsl_rl/forrest_mujoco/<run>/model_1500.pt        # live, on a laptop
```

`forrest-play` prints the achieved speed, falls, heading drift, steps per second, stance fraction, step length
and foot lift per leg. Most reward hacks are visible in these numbers before they show in a video.

To share a policy, copy it into `policies/<name>/`:
- `policy.pt`: just the actor, `{"actor_state_dict": ...}` from the checkpoint
- the run's `env_cfg.json`

Then add a line to [`policies/README.md`](../../policies/README.md) and a `README.md` in the folder telling how the run went (rewards at the start, the stages, rewards at the end), like the existing ones.

## Training your own policy

1. Edit `configs/current/training.yaml` (or copy it and pass `--config <copy>`) and change weights or settings.
2. **A new reward term:**
   - add it to `EnvCfg.weights` in `rl/env.py` with weight 0, so existing presets don't change;
   - compute it in `ForrestEnv._rewards` (a value per robot, roughly 0..1, the weight sets its sign and size);
   - document it in the module docstring.

   Add a metric too if it helps to see it in TensorBoard.
3. **A new observation:**
   - add it in `_observations`;
   - add its left/right mirror rule in `rl/symmetry.py`. Run `pytest tests/test_env.py`; the involution test
     fails if the mirror maps don't fit the observation.
4. Run `forrest-train --config <preset> --dry-run`, then a short run (`--num-envs 1024 --max-iterations 50`)
   before the full one.
5. Watch for reward hacks: the robot will find any loophole. [history.md](history.md) lists the ones found so far
   (kicking, tapping, crouching) and how they were closed, and the policy READMEs
   ([baseline_v1](../../policies/jovanv123_baseline_v1_21_11_2026/README.md), [baseline_v2](../../policies/jovanv123_baseline_v2_21_11_2026/README.md)) show
   when each appeared during a run and which reward change fixed it.

## Known issues

- **Heading:** `baseline_v2` drifts off course at about 2 m/s.
- **Speed curriculum (fixed in 0.2.0):** in [`robust_v1`](../../policies/jovanv123_robust_v1_22_11_2026/README.md) the curriculum reached
  6.5 m/s while the robot tops out at 3.8 m/s. The old check averaged the tracking reward over every command in
  [0, vmax] with a 1 m/s kernel, so easy low commands carried it. Re-scored on `robust_v1` (deterministic, 512
  robots): the old check passes at every level up to 6.5 m/s, where the robots commanded near the top reach only
  43 % of their command. The check now counts only robots commanded in the top 15 % of the range and raises vmax
  when they reach 85 % of their command with at most 0.002 falls per step (`curriculum_band`,
  `curriculum_speed_frac`, `curriculum_fall_max`); on `robust_v1` it stops between 3.0 and 3.5 m/s.
- **Real motors:** the first real-motor runs limped. `robust_v1` (current preset) still has a left/right
  ground-time difference of about 0.13, and steps per leg differ at some speeds. Suspects for the limp:
  - the CAD left/right tendon asymmetry (try `--model models/proposed_sym.xml`);
  - training before the KFT spool fix.
- **KFT load:** policies pull the knee cable up to about 2300 N, around 80 N·m on the winch, while the AK10-9
  peaks at 53 N·m. A tendon-force penalty would keep gaits within what the hardware can take.

---
← [Architecture](architecture.md) · [README](../README.md) · Next: [Policies](../../policies/README.md) →
