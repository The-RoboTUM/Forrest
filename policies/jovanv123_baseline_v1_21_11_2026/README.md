[README](../../mujoco/README.md) › [Policies](../README.md) › baseline_v1

# baseline_v1

The first policy that walks and runs properly with realistic motor speed limits. Iteration 3000 of a two-stage
run, trained 15 Nov 2026 on the `proposed` model (j5 pulley 20 mm), 16 384 robots on an RTX 5090.

**Result:** tracks 0.9–3.4 m/s without falls (0.91 m/s at a 1.0 command, 2.68 at 2.5, 3.39 at 3.5), body
height 1.21 m, swing leg tucked. Steps are shorter than the clock asks for, and there's no push-off.
[`baseline_v2`](../jovanv123_baseline_v2_21_11_2026/README.md) replaced it.

```
exploration runs ──► stride run (fresh, 0 → 2450) ──► final run (resumed, 2450 → 3000) = baseline_v1
                     no motor limits                   motor limits, CoM randomization, crouch-proof fold
```

## Starting rewards

The weights the stride run started from (fresh, iteration 0), the outcome of the exploration below. The terms Isaac's task defines start at Isaac's values unless the exploration changed them. Gait clock f = 0.9 + 0.15·v Hz, speeds 0–4 m/s, no motor speed limits.

| term | weight | what it rewards / penalises |
|---|---|---|
| `track_lin_vel_xy_exp` | 6 | follow the commanded speed |
| `track_ang_vel_z_exp` | 0.1 | follow the commanded heading |
| `track_base_height_exp` | 2 | torso at the target height |
| `gait_clock` | 2 | feet down / up when the clock says |
| `step_length` | 5 | step as long as the clock asks, once per step |
| `swing_fold` | 6 | swing leg tucked (shorter than the other leg) |
| `swing_clearance` | 1 | foot lifted in swing, under the hip only |
| `push_off` | 0 | foot behind the hip at lift-off, once per step |
| `swing_overlift` | −2 | foot higher than 35 cm |
| `hip_deviation_l1` | −1 | hip twist (roll) |
| `joint_deviation_l1` | −0.5 | sideways hip swing |
| `flat_orientation_l2` | −1 | torso tilt |
| `ang_vel_xy_l2` | −0.05 | torso wobble |
| `feet_width` | −5 | feet closer than 10 cm (crossing) |
| `lin_vel_z_l2` | −0.3 | torso bouncing |
| `action_rate_l2` | −0.005 | jerky actions |
| `dof_acc_l2` | −1.25e−8 | joint accelerations |
| `dof_torques_l2` | −1.5e−8 | joint torques |
| `termination_penalty` | −100 | falling |

## Before this run: what the exploration taught

Seven shorter runs on the same day set up the reward recipe. Most of them were resumed with one change at a time:

| change | what happened |
|---|---|
| start: step length 4, foot height 4.5 | stuck at 1.5–1.6 m/s with short shuffling steps; the GST locked 45% of the time (under 1% on the 40 mm model) |
| slower gait clock (0.55 + 0.12·v Hz) | the target stride became 2.2 m at 1.6 m/s; still shuffling |
| leg-fold reward `swing_fold` 3, then 6, foot height off | 2.35 m/s, but the foot rose 0.5 m while the leg folded only 6 cm: **a straight-leg kick**, paid by the foot-height reward |
| fresh run: fold 6, foot height 1 (capped at 5 cm, only counted under the hip), over-lift penalty −2 | the kick shrank |
| speed reward 4 → 6, hip twist −0.3 → −1 | 3.11 m/s at a 3.2 command, but pigeon-toed (18° twist) and feet crossing 14% of the time at 1 m/s |
| hip twist −2, sideways hip swing −0.1 → −0.5 | twist down to 7–10°, feet still crossing |
| hip twist back to −1, top speed 3.2 → 4 m/s, new `feet_width` −5 | 3.66 m/s at a 4.0 command, no falls, but 2–3 short steps per clock cycle (0.38 m at 1 m/s, target 1.49 m) |

The last row was the key lesson: the stride targets were so far out of reach that the step-length reward gave
almost no gradient, so the robot ignored the clock.

## Stage 1: stride run (fresh, iterations 0 → 2450)

The clock was made faster so the target strides were reachable: f = 0.9 + 0.15·v Hz, which gives 1.67 m per
step at 2 m/s instead of 2.53 m.

| reward | weight |
|---|---|
| speed / heading / height | 6 / 0.1 / 2 |
| gait clock / step length | 2 / 5 |
| leg fold / foot height / over-lift | 6 / 1 / −2 |
| hip twist / sideways hip swing / feet width | −1 / −0.5 / −5 |
| speed range | 0–4 m/s, curriculum from 2.6 |

At 2450 it tracked 2.13 m/s at a 2.0 command and 3.80 at 4.0 with no falls. The step-length score rose from
0.35 to 0.64. Two problems showed up:
- **Tapping at walking speed:** about three lift-offs per clock cycle, the foot lifted 30 cm but travelling
  only 30 cm.
- **Unrealistic motors:** the simulation had no motor speed limits, so the knee winch spun at 169 rad/s
  against the real motor's 13 rad/s. The hip swing ran at its torque limit 84% of the time.

## A dead end: the "clean" run

A fresh run tried a cleaner reward set together with the new DC-motor speed limits:
- clock 4, fold 3, foot height off;
- torso tilt −1 → −5, wobble −0.05 → −0.1, heading 0.1 → 1.

**The leg-fold reward got hacked.** It measured the swing leg against a *standing* leg, so the robot crouched to
0.95 m and shuffled 6–11 cm steps with 1 cm foot lift. Crouching shortened both legs and collected the reward.
It was stopped at about iteration 750.

The test that ruled out the motor limits as the cause: the stride policy with limits on still walked at 2.57 m/s
and 1.22 m height.

## Stage 2: final run (resumed from stride 2450 → 3000)

The stride policy's gait was kept, and everything learned since was added:
- **Motor speed limits:** DC-motor torque–speed curve, 28 rad/s hip swing and lateral, 13 rad/s hip roll and
  knee winch.
- **Torso centre-of-mass randomization:** ±5 / ±5 / ±1 cm, as in Isaac.
- **Crouch-proof leg fold** (`swing_fold_relative`): the swing leg is measured against the *other* leg.
- **Foot height back:** weight 1, 5 cm cap, counted only under the hip.
- **The clean weights:** speed 5, heading 1, height 2, clock 4, step length 5, fold 3, hip twist −1, sideways
  −0.5, tilt −5, wobble −0.1, feet width −5, over-lift −2, falling −100.
- **Clock and command:** clock 0.8 + 0.15·v Hz; speeds 0–5 m/s, curriculum from 3.0.

It recovered immediately: at 2476 the height was 1.21 m, foot lift 15 cm and step advance 0.47 m. At 2750:
- **Speed:** 0.91 / 2.68 / 3.39 m/s at 1.0 / 2.5 / 3.5 commands, no falls.
- **Motors:** no torque limit exceeded, and speed overshoots stayed below 2% (pushed by impacts, not the motors).
- **Hip swing:** at full torque about 80% of the time (bang-bang).
- **Knee winch:** pinned at its 13 rad/s limit 90–95% of the time, and sitting at its ±180° end 98% of the
  time. The policy just commands "full winch".

`baseline_v1` is checkpoint 3000.

## Known issues

- Steps shorter than the clock asks for; no push from the rear leg.
- The hip swing and knee winch are used flat out, which the real motors couldn't sustain.
- Trained with Isaac's motor limits and before the KFT spool fix (see `CHANGELOG.md`).

## Final rewards

At checkpoint 3000. Gait clock f = 0.8 + 0.15·v Hz, speeds 0–5 m/s, motor speed limits, torso centre-of-mass randomization, leg fold measured against the other leg.

| term | weight | vs start | what it rewards / penalises |
|---|---|---|---|
| `track_lin_vel_xy_exp` | 5 | 6 → 5 | follow the commanded speed |
| `track_ang_vel_z_exp` | 1 | 0.1 → 1 | follow the commanded heading |
| `track_base_height_exp` | 2 |  | torso at the target height |
| `gait_clock` | 4 | 2 → 4 | feet down / up when the clock says |
| `step_length` | 5 |  | step as long as the clock asks, once per step |
| `swing_fold` | 3 | 6 → 3 | swing leg tucked (shorter than the other leg) |
| `swing_clearance` | 1 |  | foot lifted in swing, under the hip only |
| `push_off` | 0 |  | foot behind the hip at lift-off, once per step |
| `swing_overlift` | −2 |  | foot higher than 35 cm |
| `hip_deviation_l1` | −1 |  | hip twist (roll) |
| `joint_deviation_l1` | −0.5 |  | sideways hip swing |
| `flat_orientation_l2` | −5 | −1 → −5 | torso tilt |
| `ang_vel_xy_l2` | −0.1 | −0.05 → −0.1 | torso wobble |
| `feet_width` | −5 |  | feet closer than 10 cm (crossing) |
| `lin_vel_z_l2` | 0 | −0.3 → 0 | torso bouncing |
| `action_rate_l2` | −0.005 |  | jerky actions |
| `dof_acc_l2` | 0 | −1.25e−8 → 0 | joint accelerations |
| `dof_torques_l2` | 0 | −1.5e−8 → 0 | joint torques |
| `termination_penalty` | −100 |  | falling |

Reward definitions: [docs/training.md](../../mujoco/docs/training.md#rewards). The reward hacks across all runs:
[docs/history.md](../../mujoco/docs/history.md).

---
[All policies](../README.md) · Next: [baseline_v2](../jovanv123_baseline_v2_21_11_2026/README.md) →
