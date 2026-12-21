[README](../../mujoco/README.md) › [Policies](../README.md) › baseline_v2

# baseline_v2

The current baseline: long, clock-timed strides, a tucked swing leg and a push-off from behind the hip, with
little hip twist. Iteration 1750 of a three-stage run, trained 17 Nov 2026 on the `proposed` model (j5 pulley
20 mm), 16 384 robots on an RTX 5090. `configs/legacy/training/baseline.yaml` holds its final settings.

**Result:**
- **Speed:** 1.4–3.7 m/s without falls. 1.41 m/s at a 1.5 command, 1.88 at 2.0, 2.20 at 2.5, 3.89 at 4.0.
- **Stride:** about 2 m per step at 2.5 m/s, close to the clock's target, and 67–78% of swings are real steps.
- **Body height:** 1.2 m.

```
v2 (fresh, 0 → 800) ──► v3 (resumed, 800 → 1200) ──► v3b (resumed, 1200 → 1750) = baseline_v2
hip twist −3, fold 5     anti-kick, push-off           push-off paid once per step
```

## Starting rewards

v2 started fresh (iteration 0) from `baseline_v1`'s final weights, with stronger hip-twist and leg-fold terms. Gait clock f = 0.8 + 0.15·v Hz, speeds 0–5 m/s, motor speed limits, torso centre-of-mass randomization.

| term | weight | what it rewards / penalises |
|---|---|---|
| `track_lin_vel_xy_exp` | 5 | follow the commanded speed |
| `track_ang_vel_z_exp` | 1 | follow the commanded heading |
| `track_base_height_exp` | 2 | torso at the target height |
| `gait_clock` | 4 | feet down / up when the clock says |
| `step_length` | 5 | step as long as the clock asks, once per step |
| `swing_fold` | 5 | swing leg tucked (shorter than the other leg) |
| `swing_clearance` | 1 | foot lifted in swing, under the hip only |
| `push_off` | 0 | foot behind the hip at lift-off, once per step |
| `swing_overlift` | −2 | foot higher than 35 cm |
| `hip_deviation_l1` | −3 | hip twist (roll) |
| `joint_deviation_l1` | −0.5 | sideways hip swing |
| `flat_orientation_l2` | −5 | torso tilt |
| `ang_vel_xy_l2` | −0.1 | torso wobble |
| `feet_width` | −5 | feet closer than 10 cm (crossing) |
| `lin_vel_z_l2` | 0 | torso bouncing |
| `action_rate_l2` | −0.005 | jerky actions |
| `dof_acc_l2` | 0 | joint accelerations |
| `dof_torques_l2` | 0 | joint torques |
| `termination_penalty` | −100 | falling |

## Starting point

[`baseline_v1`](../jovanv123_baseline_v1_21_11_2026/README.md)'s final settings, which already had:
- motor speed limits, centre-of-mass randomization;
- the crouch-proof leg fold, foot height under the hip only;
- clock 0.8 + 0.15·v Hz, speeds 0–5 m/s.

Two changes were asked for: the hips should not roll inward or outward, and the leg should tuck more.

## Stage 1: v2 (fresh, iterations 0 → 800 kept)

| change | from → to |
|---|---|
| hip twist `hip_deviation_l1` | −1 → **−3** |
| leg fold `swing_fold` | 3 → **5** |
| curriculum start | 3.0 → 2.6 m/s |

**The hips straightened right away:** twist about 4–5° per hip (7–18° in earlier runs) and sideways swing
about 8° (14–17°).

**From about iteration 1000 the straight-leg kick came back.** At 2250:
- the swing leg was thrown forward almost horizontally;
- median foot lift 66–72 cm, up to 1.05 m;
- the swing leg was 0.6 cm *longer* than the stance leg.

The reasons:
- the step-length reward pays for distance, and a stiff leg swung far forward is the easy way to get it;
- the fold reward only paid for folding, so a straight leg simply scored 0;
- the over-lift penalty (−2 per metre) was too weak: a 70 cm kick cost only about 0.7 per second.

The kick grew steadily from iteration 1000 (foot lift 14 cm at 800, 19 at 1000, 28 at 1600, 36 at 2350), so
the run was continued from **checkpoint 800**, before the habit started.

## Stage 2: v3 (resumed from 800 → 1200)

| change | what it does |
|---|---|
| `swing_fold_signed` | the fold term goes down to −1 when the swing leg is longer than the stance leg: a straight leg now costs reward |
| over-lift `swing_overlift` −2 → **−10** | a 70 cm kick costs about 3.5 per second, as much as good speed tracking earns |
| new **push-off** reward `push_off` 3 | at each clock-timed lift-off, pays for how far the foot is behind the hip (full at 0.55 m): a sprinting ostrich's backward leg sweep |

**The kick disappeared:** foot lift 13–15 cm, the swing leg folded 3 cm shorter than the stance leg, and the
foot left the ground 0.37 m behind the hip (−0.05 m at the start).

**But the push-off reward was being farmed.** It paid 3.9 per second against a maximum of 3, because a foot
that tapped down and up again mid-swing was paid again. At 1100 only 40–47% of swings were real steps, moving
the foot 11–30 cm.

## Stage 3: v3b (resumed from 1200 → 1750)

**The push-off now pays only the first lift-off per leg per clock swing,** the same rule as the step-length
reward. Nothing else changed.

**The tapping stopped.** At checkpoint 1750, 2.5 m/s command:

| | v3b 1750 | v3 1100 |
|---|---|---|
| speed | 2.20 m/s | 2.01 m/s |
| steps per leg | 1.5/s (clock: 1.18 Hz) | about 3/s (tapping) |
| foot travel per step | 2.0 m (target 2.13 m) | 0.25–0.30 m |
| real steps | 67–78% | 40–47% |
| falls | 0 | 0 |

Training was stopped at 1788. `baseline_v2` is checkpoint 1750.

## Known issues

- **Heading:** at about 2 m/s it veers off course (about 135° within 7.5 s) and doesn't follow turn commands
  back. At 4 m/s it holds its course.
- **High foot lift at speed:** median 43–47 cm, peaks around 78 cm, over the 35 cm over-lift line.
- **Motors:** trained with Isaac's motor limits (140 / 100 N·m). It pulls the knee cable up to about 2300 N,
  around 80 N·m on the winch, while the real AK10-9 peaks at 53 N·m.
- **KFT spool fix:** trained before the fix (see `CHANGELOG.md`). On the fixed model it still walks without
  falling (1.78 m/s at 2.0), but the right leg takes shorter, choppier steps. Retrain or fine-tune on the
  fixed model.

## Final rewards

At checkpoint 1750. These are the weights in `configs/legacy/training/baseline.yaml`. The leg fold is signed (a straight swing leg scores negative), and the push-off pays once per leg per clock cycle.

| term | weight | vs start | what it rewards / penalises |
|---|---|---|---|
| `track_lin_vel_xy_exp` | 5 |  | follow the commanded speed |
| `track_ang_vel_z_exp` | 1 |  | follow the commanded heading |
| `track_base_height_exp` | 2 |  | torso at the target height |
| `gait_clock` | 4 |  | feet down / up when the clock says |
| `step_length` | 5 |  | step as long as the clock asks, once per step |
| `swing_fold` | 5 |  | swing leg tucked (shorter than the other leg) |
| `swing_clearance` | 1 |  | foot lifted in swing, under the hip only |
| `push_off` | 3 | 0 → 3 | foot behind the hip at lift-off, once per step |
| `swing_overlift` | −10 | −2 → −10 | foot higher than 35 cm |
| `hip_deviation_l1` | −3 |  | hip twist (roll) |
| `joint_deviation_l1` | −0.5 |  | sideways hip swing |
| `flat_orientation_l2` | −5 |  | torso tilt |
| `ang_vel_xy_l2` | −0.1 |  | torso wobble |
| `feet_width` | −5 |  | feet closer than 10 cm (crossing) |
| `lin_vel_z_l2` | 0 |  | torso bouncing |
| `action_rate_l2` | −0.005 |  | jerky actions |
| `dof_acc_l2` | 0 |  | joint accelerations |
| `dof_torques_l2` | 0 |  | joint torques |
| `termination_penalty` | −100 |  | falling |

Reward definitions: [docs/training.md](../../mujoco/docs/training.md#rewards). The reward hacks across all runs:
[docs/history.md](../../mujoco/docs/history.md).

---
← Previous: [baseline_v1](../jovanv123_baseline_v1_21_11_2026/README.md) · [All policies](../README.md) · Next: [robust_v1](../jovanv123_robust_v1_22_11_2026/README.md) →
