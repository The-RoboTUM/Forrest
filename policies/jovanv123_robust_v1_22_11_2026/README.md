[README](../../mujoco/README.md) › [Policies](../README.md) › robust_v1

# robust_v1

The first policy trained on the real actuators and the parameter distributions. Every robot has its own draw of
motor strength, friction, masses, tendon stiffness, rest lengths and sensor noise, and gets a new draw at every
episode. Iteration 2200 of a two-stage run, trained 21–22 Nov 2026 on the `proposed` model (j5 pulley 20 mm,
fixed KFT spool), 16 384 robots on an RTX 5090. `configs/current/training.yaml` holds its settings.

**Result** (mean robot, 8 s, `forrest-play`):
- **Speed:** 0 falls from 1 to 6.5 m/s commanded. It follows the command up to about 3 m/s, and tops out at
  about **3.8 m/s**.
- **Stride:** 1.9 m per step at 2 m/s and 2.5 m at 3 m/s (on the clock's target), and 2.8 m at 4–5 m/s.
- **Push-off:** the foot leaves the ground 0.42 m behind the hip.
- **Body height:** 1.21 m.

```
robust1 (fresh, 0 → 1200) ──► robust1b (resumed, 1200 → 2200) = robust_v1
speeds up to 5 m/s             speed cap raised to 7 m/s
```

## Starting rewards

A fresh run (iteration 0) with `configs/current/training.yaml`:
- **Rewards:** the `baseline_v2` gait-shaping terms, with the gait clock at double weight and four terms for
  the real hardware.
- **Motors:** the real actuator models (`hardware_v1`, all at 48 V).
- **Randomization:** the parameter distributions in `configs/current/sim2real.yaml`.
- **Sensors:** foot contacts and a one-step delay in the inputs, and a privileged critic.
- **Speeds:** commanded 0–5 m/s, with the curriculum starting at 1.5 m/s.

| term | weight | what it rewards / penalises |
|---|---|---|
| `track_lin_vel_xy_exp` | 5 | follow the commanded speed |
| `track_ang_vel_z_exp` | 3 | follow the commanded heading |
| `track_base_height_exp` | 2 | torso at the target height |
| `gait_clock` | 8 | feet down / up when the clock says |
| `step_length` | 5 | step as long as the clock asks, once per step |
| `swing_fold` | 5 | swing leg tucked (signed: a straight leg scores negative) |
| `swing_clearance` | 1 | foot lifted in swing, under the hip only |
| `push_off` | 3 | foot behind the hip at lift-off, once per step |
| `swing_overlift` | −10 | foot higher than 35 cm |
| `hip_deviation_l1` | −2 | hip twist (roll) |
| `joint_deviation_l1` | −0.5 | sideways hip swing |
| `flat_orientation_l2` | −5 | torso tilt |
| `ang_vel_xy_l2` | −0.1 | torso wobble |
| `feet_width` | −5 | feet closer than 10 cm (crossing) |
| `action_rate_l2` | −0.005 | jerky actions |
| `motor_effort` | −0.5 | motor load relative to each motor's continuous torque |
| `touchdown_vel` | −0.1 | hard landings |
| `flexor_stop` | −2 | knee winch held at its end stop |
| `leg_balance` | −3 | one leg on the ground longer than the other (limp) |
| `termination_penalty` | −100 | falling |

## Starting point

The earlier real-motor runs (preset `real_motors.yaml`, removed in 0.2) learned to walk with a limp. Since
then:
- the KFT spool fix;
- hip roll modelled as the HEJ 90;
- the parameter distributions in place of the older `rand_*` randomization.

This run tests whether the gait from [`baseline_v2`](../jovanv123_baseline_v2_21_11_2026/README.md) survives on the real motors
and a randomized robot.

## Stage 1: robust1 (fresh, iterations 0 → 1200)

**Speed curriculum: 1.5 → 4.3 m/s.**

**It learned to stand and walk first.** Episodes grew from 0.9 s to 6.9 s by iteration 900. The curriculum
held at 1.5 m/s until about 600, then rose quickly.

| | it 10 | it 600 | it 1200 |
|---|---|---|---|
| episode length | 0.9 s | 4.5 s | 6.7 s |
| speed (command) | 0.24 (0.73) m/s | 0.80 (0.76) m/s | 1.41 (1.90) m/s |
| foot travel per step | 0.07 m | 0.27 m | 0.62 m |
| lift-off behind the hip | 0.08 m | 0.19 m | 0.33 m |
| swing leg shorter than stance leg | 0.01 m | 0.06 m | 0.10 m |
| motor heat (max, of the limit) | 42% | 83% | 79% |

**None of the earlier reward hacks came back:**
- **Kick:** foot lift at touchdown 17 cm, and over-lift almost zero.
- **Tapping:** the push-off is paid once per step, as in `baseline_v2`.
- **Crouching:** the torso is at 1.22 m.
- **Winch on its end stop:** 6% of the time.

The run was stopped overnight at iteration 1229.

## Stage 2: robust1b (resumed from 1200 → 2200)

| change | from → to |
|---|---|
| speed cap `lin_vel_x[1]` | 5 → **7 m/s** |
| curriculum start (on resume) | 1.5 → **4.5 m/s**, where stage 1 had reached |

**Speed curriculum: 4.5 → 6.5 m/s.**

**The strides kept growing:**
- foot travel per step 0.65 → 1.03 m;
- lift-off behind the hip 0.34 → 0.42 m;
- gait-clock reward 2.5 → 4.3 per second;
- mean training speed 1.46 → 2.03 m/s.

**The curriculum outran the robot.** vmax reached 6.5 m/s, but the robot tops out at about 3.8 m/s. Above that,
it shortens its steps instead (2.8 m at 5 m/s, 1.9 m at 6.5 m/s). The curriculum check (tracking above 0.6)
is too lenient to notice. At the end, the mean command in training was 2.9 m/s and the mean speed 2.0 m/s.

Training was stopped at 2209. `robust_v1` is checkpoint 2200.

**Gait at checkpoint 2200** (mean robot, 8 s):

| command | speed | falls | steps/s (l / r) | foot travel per step (target) | foot lift (median) | heading drift |
|---|---|---|---|---|---|---|
| 1.0 m/s | 0.88 m/s | 0 | 1.75 / 1.62 | 0.35–0.50 m (1.05) | 20–35 cm | −9° |
| 2.0 m/s | 1.89 m/s | 0 | 1.38 / 1.25 | 1.85 m (1.82) | 37–39 cm | −60° |
| 3.0 m/s | 2.82 m/s | 0 | 1.25 / 1.62 | 2.51 m (2.40) | 37 cm | −54° |
| 4.0 m/s | 3.53 m/s | 0 | 1.62 / 1.62 | 2.85 m (2.86) | 35 cm | −58° |
| 5.0 m/s | 3.84 m/s | 0 | 1.62 / 1.75 | 2.6–2.75 m (3.23) | 34–37 cm | −61° |
| 6.0 m/s | 3.46 m/s | 0 | 1.88 / 1.88 | 2.0–2.1 m (3.53) | 35 cm | −71° |
| 6.5 m/s | 3.06 m/s | 0 | 1.88 / 1.88 | 1.8–1.9 m (3.66) | 34–35 cm | −44° |

## Known issues

- **Top speed is about 3.8 m/s.**
  - Above that it slows down rather than speeding up.
  - A stricter curriculum check would keep the commands where the robot can follow.
- **Heading:** it veers right, about 55–70° in 8 s at 2–6 m/s, and doesn't steer back.
- **Feet at the over-lift line:**
  - median lift 35–39 cm, peaks up to 48 cm;
  - this is not the straight-leg kick: the swing leg stays folded 11 cm shorter than the stance leg.
- **Slow steps at 1 m/s:** 0.35–0.50 m per step against a 1.05 m target, about half of them shuffles.
- **Falls on a randomized robot:** in training the episodes last 6.9 s of 8 on average, so some of the drawn
  robots still fall. The mean robot doesn't.
- **Limp:** the left/right ground-time difference held at 0.12–0.13 through the run, and steps per leg differ
  at some speeds (1.25 / 1.62 at 3 m/s).
- **Distributions are placeholders** until system identification delivers measured ones.

## Final rewards

At checkpoint 2200. The weights didn't change during the run; only the speed cap did. These are the weights in
`configs/current/training.yaml`.

| term | weight | vs start | what it rewards / penalises |
|---|---|---|---|
| `track_lin_vel_xy_exp` | 5 |  | follow the commanded speed |
| `track_ang_vel_z_exp` | 3 |  | follow the commanded heading |
| `track_base_height_exp` | 2 |  | torso at the target height |
| `gait_clock` | 8 |  | feet down / up when the clock says |
| `step_length` | 5 |  | step as long as the clock asks, once per step |
| `swing_fold` | 5 |  | swing leg tucked (signed) |
| `swing_clearance` | 1 |  | foot lifted in swing, under the hip only |
| `push_off` | 3 |  | foot behind the hip at lift-off, once per step |
| `swing_overlift` | −10 |  | foot higher than 35 cm |
| `hip_deviation_l1` | −2 |  | hip twist (roll) |
| `joint_deviation_l1` | −0.5 |  | sideways hip swing |
| `flat_orientation_l2` | −5 |  | torso tilt |
| `ang_vel_xy_l2` | −0.1 |  | torso wobble |
| `feet_width` | −5 |  | feet closer than 10 cm (crossing) |
| `action_rate_l2` | −0.005 |  | jerky actions |
| `motor_effort` | −0.5 |  | motor load |
| `touchdown_vel` | −0.1 |  | hard landings |
| `flexor_stop` | −2 |  | knee winch at its end stop |
| `leg_balance` | −3 |  | limp |
| `termination_penalty` | −100 |  | falling |
| speed cap `lin_vel_x` | 0–7 m/s | 0–5 → 0–7 | (task setting) |

Reward definitions: [docs/training.md](../../mujoco/docs/training.md#rewards). The reward hacks across all runs:
[docs/history.md](../../mujoco/docs/history.md).

---
← Previous: [baseline_v2](../jovanv123_baseline_v2_21_11_2026/README.md) · [All policies](../README.md)
