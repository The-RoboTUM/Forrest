# forrest-mujoco

MuJoCo simulation and RL training of **Forrest**, RoboTUM's ostrich-inspired biped. The leg tendon network is
simulated natively by MuJoCo, and walking policies are trained with PPO on the GPU with MuJoCo Warp
(16 384 robots in parallel).

![Forrest walking and running with the current policy](assets/forrest_final.gif)

*The current policy (`policies/j5_20mm_v3b_it1750`) with realistic motor speed limits, commanded 2.0 m/s (left)
and 4.0 m/s (right): 2.05 and 3.89 m/s along its heading, no falls. The camera turns with the robot; at 2 m/s it
still veers off course (see open issues).*

## What was done, from A to Z

**1. Tendons simulated by MuJoCo itself.** The original scripts computed the tendon forces in Python every step
and pushed them in as joint torques, at about half real time. The five tendons per leg (GST, DFT, KFT, EDT-1,
EDT-2) are now MuJoCo spatial tendons with pulleys and one-sided springs, built from the analytic model by
`tools/build_native_tendons.py`. Tendons that can lift off a pulley exist in three versions, and a switcher picks
the one matching the cable's engagement state (A–D) each step. The result matches the analytic model and runs
about 35× faster. Full write-up: [`tools/native_tendons.md`](tools/native_tendons.md).

**2. Real pulley geometry.** Pulley radii come from the CAD meshes (j4 100/50 mm, j5 40 mm, j6 10 mm, knee winch
~35 mm) and match the IsaacNext config. The GST cables are anchored on the actual bars of the j4 compound
pulley, and the free pulley is held by a constraint so its angle always agrees with the leg.

**3. The toe collapse and the 20 mm j5 pulley.** With the hardware j5 pulley (40 mm) the toe joint snaps through
as soon as the robot stands, in every configuration tried and in Isaac too. The balance that decides it is
geometric, so tendon preload can't fix it. With a 20 mm pulley the leg holds. This is a proposed hardware change,
discussed with the mentor; the hardware values stay available as separate models.

![IsaacNext values vs 20 mm j5 pulley](assets/j5_pulley_comparison.png)

**4. RL on the GPU.** `forrest_rl/` mirrors Isaac Lab's Forrest task (observations, actions, PD gains, noise,
terminations) on MuJoCo Warp, including a GPU version of the tendon switcher. Training runs 16 384 robots on
one RTX 5090 with left-right symmetry augmentation, a mirror loss and a speed curriculum up to 5 m/s.

**5. A gait clock.** A phase oscillator tells each leg when to be on the ground and sets the target stride
(v / f). Its tempo grows with the commanded speed and was retuned so the target strides are reachable.

**6. Fixing reward hacks.** Each hack showed up in the videos and gait statistics and got a targeted fix:
- Foot-height reward → the robot kicked a straight leg forward. Fix: count height only mid-swing, penalise
  lifts above 35 cm, and add a leg-fold reward.
- Many tiny steps → the target stride was out of reach. Fix: faster clock, stronger step-length reward.
- Leg-fold reward → the robot crouched 25 cm and shuffled. Fix: measure the swing leg against the other leg.
- In a fresh run the straight-leg kick came back (feet up to 1 m high). Fix: a swing leg longer than the
  supporting leg now costs reward, and lifts above 35 cm cost 5× more.
- No push from the rear leg → new push-off reward: the foot should leave the ground well behind the hip, like a
  sprinting ostrich. Its first version could be farmed by tapping; it now pays once per step.

**7. Realism for the real robot.** The MuJoCo port had no motor speed limits, and the knee-flexor winch was
spinning at 169 rad/s against a real limit of 13 rad/s. The motors now follow a DC-motor torque–speed curve with
the IsaacNext limits, and each simulated robot gets a randomly shifted torso centre of mass, as in Isaac. The
final policy stays within the torque limits and only exceeds a speed limit briefly when an impact pushes a joint; it uses full hip torque most of the time and runs the knee
flexor at its speed limit, which is worth checking against the real motors.

**8. Result.** `policies/j5_20mm_v3b_it1750` runs with long, clock-timed strides (about 1.5–2 m per step at
2 m/s), a folded swing leg and a push-off from behind the hip, at a steady 1.2 m body height. It runs straight from
the repo on a laptop:

```bash
python scripts/play_viewer.py policies/j5_20mm_v3b_it1750 --speed 2.0
```

## Repository layout

| Path | Purpose |
|---|---|
| `scripts/simulate.py` | **Spawn the robot** in the MuJoCo viewer (native tendons, Isaac start pose) |
| `scripts/train.py` | **Train** a policy (PPO, MuJoCo Warp, GPU) |
| `scripts/play_viewer.py` | **Run a trained policy live** in the MuJoCo viewer (laptop CPU is enough) |
| `scripts/play.py` | Evaluate a policy without a viewer: gait statistics + MP4 video |
| `policies/` | **Trained policies**, ready to run (see `policies/README.md`) |
| `tools/periodic_videos.sh` | During training: video + gait statistics of every new checkpoint |
| `forrest_rl/env.py` | RL task (velocity tracking, gait clock, rewards, curriculum) |
| `forrest_rl/warp_sim.py` | Batched GPU simulation: tendon-state switcher kernel, Isaac actuator gains, motor speed limits |
| `forrest_rl/symmetry.py` | Left-right mirror maps for symmetry augmentation / mirror loss |
| `scripts/native_tendons.py`, `scripts/start_pose.py` | Engagement-state switcher (CPU) and Isaac's initial state, shared by all scripts |
| `tools/build_native_tendons.py` | **Converter:** robot MJCF (humanoid_robot_models) + tendon parameters → native-tendon MJCF in `models/` |
| `tools/derive_rest_lengths.py` | Recomputes tendon rest lengths when attachment points change |
| `tools/decimate_meshes.py` | Builds the MuJoCo-safe mesh set (setup step) |
| `tools/native_tendons.md` | How the native tendon model works, design decisions, validation |
| `assets/` | Images used in this README |
| `models/` | Generated native-tendon scenes (see below) |
| `src/configs/forrest/` | Parameter profiles (tendons, pulleys, actuators, PPO) |
| `scripts/simulate_jax.py`, `plot_states.py`, `draw_tendon_action.py`, `profile_simulate.py` | Original analytic-model scripts |

### Models and parameter profiles

| Model | Profile | What it is |
|---|---|---|
| `scene_forrest_native_tendons_j5_20mm.xml` | `j5_20mm` | **Default for training and all scripts.** Figure-1 attachments, j5 pulley 20 mm (design study, see below), no GST preload |
| `scene_forrest_native_tendons_figure1.xml` | `figure1` | Hardware pulley radii (j5 40 mm), attachments measured from Figure 1 of the tendon notes, no GST preload |
| `scene_forrest_native_tendons.xml` | `default` | Exactly the IsaacNext values (j5 40 mm, GST 26 mm preload), for comparison |

**j5 pulley design study:** with the hardware j5 pulley (40 mm) the toe joint snaps through under the robot's own
weight in every configuration we tried (also in Isaac). The ratio that decides it is geometric (≈ r5/r6 × lever
arms), so tendon preload cannot fix it; at 20 mm the leg holds. 20 mm is a proposed hardware change, not a
measured value; the hardware radii stay in `figure1` / `default`.

## Setup

The repo uses three other repositories, placed next to each other:

```
~/Documents/RoboTUM/
├── forrest-mujoco/            this repo
├── humanoid_robot_models/     robot MJCF/URDF  (git@github.com:The-RoboTUM/humanoid_robot_models.git)
├── urdfheim/                  full-resolution STL meshes (sparse checkout is enough)
└── IsaacNext/                 parameter loader + analytic tendon model (branch feature/full-model)
```

```bash
cd ~/Documents/RoboTUM
git clone git@github.com:The-RoboTUM/humanoid_robot_models.git
git clone --filter=blob:none --sparse git@github.com:The-RoboTUM/urdfheim.git
(cd urdfheim && git sparse-checkout set complex/forrest_isaac_description/meshes)

# 1. meshes: link the STLs and build the MuJoCo-safe set (MuJoCo rejects STLs > 200k faces)
ln -s ~/Documents/RoboTUM/urdfheim/complex/forrest_isaac_description/meshes humanoid_robot_models/forrest_urdf/meshes
python forrest-mujoco/tools/decimate_meshes.py humanoid_robot_models/forrest_urdf/meshes \
                                               humanoid_robot_models/forrest_urdf/meshes_decimated

# 2. IsaacNext tendon package (gitignored here, REQUIRED for training, play and the converter:
#    the parameter loader reads src/configs, the converter uses the analytic tendon model)
(cd IsaacNext && git archive origin/feature/full-model source/isaaclab/isaaclab/tendons | tar -x -C /tmp)
mkdir -p forrest-mujoco/src/isaaclab && cp -r /tmp/source/isaaclab/isaaclab/tendons forrest-mujoco/src/isaaclab/
```

**Laptop (CPU): viewer, playing policies, building models**
```bash
python3 -m venv .venvs/forrest-mujoco
.venvs/forrest-mujoco/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venvs/forrest-mujoco/bin/pip install -r forrest-mujoco/requirements-cpu.txt
source .venvs/forrest-mujoco/bin/activate && unset PYTHONPATH   # ROS puts clashing packages on PYTHONPATH
cd forrest-mujoco
```

**GPU machine (training):** Python 3.12, CUDA 12.8
```bash
python3 -m venv venv && venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
venv/bin/pip install -r requirements-gpu.txt
```

## Run

```bash
# spawn the robot (viewer; press 3 for pulleys, Rendering -> Tendon for the cables)
python scripts/simulate.py
python scripts/simulate.py models/scene_forrest_native_tendons.xml     # IsaacNext values

# watch a trained policy live (arrows: speed / turn, R reset, P pause); trained policies are in policies/
python scripts/play_viewer.py policies/j5_20mm_v3b_it1750 --speed 2.0

# train (GPU); the settings of the current policy (trained in stages: fresh run, resumed at 800 and 1200
# while the push-off and anti-kick terms were added; this command uses the final settings from the start):
python scripts/train.py --num-envs 16384 --max-iterations 3000 --symmetry --mirror-loss 0.1 \
  --weight track_lin_vel_xy_exp=5.0 --weight track_ang_vel_z_exp=1.0 --weight track_base_height_exp=2.0 \
  --weight gait_clock=4.0 --weight step_length=5.0 --weight swing_fold=5.0 --weight swing_clearance=1.0 \
  --weight push_off=3.0 --weight hip_deviation_l1=-3.0 --weight joint_deviation_l1=-0.5 \
  --weight flat_orientation_l2=-5.0 --weight ang_vel_xy_l2=-0.1 --weight feet_width=-5.0 --weight swing_overlift=-10.0 \
  --weight lin_vel_z_l2=0.0 --weight dof_acc_l2=0.0 --weight dof_torques_l2=0.0 \
  --env motor_velocity_limits=true --env base_com_range=0.05,0.05,0.01 \
  --env swing_fold_relative=true --env swing_fold_signed=true --env push_off_dist=0.55 \
  --env swing_height=0.05 --env swing_clearance_hip_sigma=0.3 --env swing_lift_max=0.35 \
  --env lin_vel_x=0,5.0 --env curriculum_start=2.6 --env gait_freq_base=0.8 --env gait_freq_per_mps=0.15 \
  --env feet_min_width=0.10 --env lin_vel_std=1.0 --run-name v3b
tools/periodic_videos.sh logs/rsl_rl/forrest_mujoco/<run> 180 "1.0 2.5 4.0"    # videos while training
tensorboard --logdir logs/rsl_rl

# evaluate without a viewer: gait statistics + video (works on CPU too)
python scripts/play.py policies/j5_20mm_v3b_it1750 --speed 2.0
```

Both play scripts take a policy folder or a checkpoint file and read the `env_cfg.json` next to it. Paths in
that file are repo-relative, so a run folder copied from another machine works as is. No paths need editing
anywhere, as long as `humanoid_robot_models/` (and `IsaacNext/` for the analytic tools) sit next to this repo;
otherwise set `FORREST_ROBOT_MODELS` / `ISAACNEXT_DIR`.

### Training setup in short

- **Task:** track a commanded forward speed (curriculum up to 5 m/s) and heading; 50 Hz control, 8 joint-position
  actions (hip roll / lateral / flexion, knee flexor per leg), Isaac's PD gains and effort limits.
- **Gait clock:** a phase oscillator, f = 0.8 + 0.15·v Hz, legs half a period apart; it sets stance/swing timing
  and the target stride (v / f per foot).
- **Rewards** (16 terms, weights above): speed, heading and height tracking; gait clock, stride length, foot
  height and leg fold in swing (measured against the other leg, so crouching doesn't count, and a straight leg is
  penalised), push-off behind the hip at lift-off; posture (hip twist, hip abduction, torso tilt and wobble, foot spacing); falling, action smoothness and an
  over-lift guard. Definitions: `forrest_rl/env.py`.
- **Symmetry:** left-right data augmentation + mirror loss.
- **Motor speed limits:** DC-motor torque-speed curve with the profile's limits (hip swing / lateral 28 rad/s,
  hip roll / knee flexor 13 rad/s); without them the knee-flexor winch ran 13× faster than the real motor.
- **Randomization:** torso centre of mass shifted per robot (±5, ±5, ±1 cm, as in Isaac).

## Rebuild the model after changing parameters

```bash
# edit src/configs/forrest/<profile>/base.yaml (if attachments moved: tools/derive_rest_lengths.py)
python tools/build_native_tendons.py --parameters-file src/configs/forrest/j5_20mm \
       --out models/scene_forrest_native_tendons_j5_20mm.xml
```
The converter prints a validation report; every taut engagement state should be ≈ 0 mm. See
`python tools/build_native_tendons.py --help` for all options. The native-vs-analytic validation tools
(`compare_tendon_dynamics.py`, `plot_tendon_*.py`, `simulate_analytic.py`) are in the git history (commit `7e65c5e`).

More detail: how the native tendons work in [`tools/native_tendons.md`](tools/native_tendons.md), the tendon physics
and notation in `.claude/skills/forrest-tendon-model/SKILL.md`, and every
reward term is explained at the top of `forrest_rl/env.py`.

## Status / open issues

- Hardware j5 pulley (40 mm) collapses under body weight; training uses the 20 mm design study (above).
- Real attachment points and rest lengths from the hardware team are still pending.
- Heading: at around 2 m/s `j5_20mm_v3b_it1750` veers right (about 135° within 7.5 s) and doesn't follow the
  turn command back; at 4 m/s it holds its course. Turning tracking needs work (heading reward, hip twist penalty).
- The policy uses the torso's linear velocity and the passive joint angles as inputs; check with the hardware
  team which of these the real robot can measure.
- With realistic motor speed limits, the knee curl in swing is limited by the knee-flexor motor (13 rad/s);
  if the trained gait cannot tuck enough, that points at the flexor speed / KFT spool radius.
