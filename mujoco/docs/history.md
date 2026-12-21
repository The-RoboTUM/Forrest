# History

What was done, in order, and why.

**1. Tendons simulated by MuJoCo itself.** The original scripts computed the tendon forces in Python every
step and pushed them in as joint torques, at about half real time. The five tendons per leg (GST, DFT, KFT,
EDT-1, EDT-2) are now MuJoCo spatial tendons with pulleys and one-sided springs, built from the analytic model.
Tendons that can lift off a pulley exist in three versions, and a switcher picks the one matching the cable's
engagement state (A–D) each step. The result matches the analytic model and runs about 35× faster.
Details: [tendons.md](tendons.md).

**2. Real pulley geometry.** Pulley radii come from the CAD meshes (j4 100/50 mm, j5 40 mm, j6 10 mm, knee winch
about 35 mm) and match the IsaacNext config. The GST cables are anchored on the actual bars of the j4 compound
pulley. A constraint holds the free pulley, so its angle always agrees with the leg.

**3. The toe collapse and the 20 mm j5 pulley.** With the hardware j5 pulley (40 mm) the toe joint snaps through
as soon as the robot stands, in every configuration tried and in Isaac Sim too. The balance that decides it is
geometric, so tendon preload can't fix it. With a 20 mm pulley the leg holds. This is a proposed hardware
change, discussed with the mentor. The hardware values stay available as the `hardware` and `isaac` models.

![IsaacNext values vs 20 mm j5 pulley](../assets/j5_pulley.png)

**4. RL on the GPU.** The RL environment mirrors Isaac Lab's Forrest task (observations, actions, PD gains, noise,
terminations) on MuJoCo Warp, including a GPU version of the tendon switcher. Training runs 16 384 robots on
one RTX 5090, with left/right symmetry augmentation, a mirror loss and a speed curriculum up to 5 m/s.

**5. A gait clock.** A phase oscillator tells each leg when to be on the ground and sets the target stride
(v / f). Its tempo grows with the commanded speed, and it was retuned so the target strides are reachable.

**6. Reward hacks found and closed.** Each one showed up in the videos and gait statistics:
- **Kicking.** The foot-height reward made the robot kick a straight leg forward. Fix: height only counts
  mid-swing, lifts above 35 cm are penalised, and a leg-fold reward was added.
- **Tiny steps.** The target stride was out of reach, so the robot took many small steps. Fix: a faster clock
  and a stronger step-length reward.
- **Crouching.** The leg-fold reward made the robot crouch 25 cm and shuffle. Fix: measure the swing leg
  against the other leg.
- **The kick came back** in a fresh run, with feet up to 1 m high. Fix: a swing leg longer than the stance
  leg costs reward, and lifts above 35 cm cost five times more.
- **No push from the rear leg.** A push-off reward was added: the foot should leave the ground well behind
  the hip, like a sprinting ostrich. Its first version could be farmed by tapping; it now pays once per step.

**7. Motor speed limits.** The port had no motor speed limits, and the knee winch spun at 169 rad/s against a
13 rad/s limit. Clamping joint speeds directly blows the simulation up: the joints are coupled through the mass
matrix, so a clamp injects energy. Instead the motors produce torque along a DC-motor torque–speed curve.
Result: [`baseline_v1`](../../policies/jovanv123_baseline_v1_21_11_2026/README.md), then [`baseline_v2`](../../policies/jovanv123_baseline_v2_21_11_2026/README.md) with long strides, a tucked swing leg and a push-off. Their READMEs follow each run stage by stage, with the reward weights before and after.

**8. The real actuators.** Datasheet models of the actual motors:
- maxon HEJ 90 on hip roll (first modelled as an AK10-9, corrected once the hardware team confirmed it);
- CubeMars AK10-9 on the knee winch;
- two maxon HEJ 70 driving hip swing and lateral through a differential.

They include torque–speed curves, heating, rotor inertia and friction. Realism was added at the same time:
- domain randomization: motor strength, gains, friction, masses, tendon lengths and stiffness;
- realistic sensors: velocity noise and bias, foot contacts, delays;
- a privileged critic.

The robot learns to walk under these conditions, but with a limp.

**9. Native vs analytic, checked properly.** A side-by-side comparison and a three-layer test suite showed that
the KFT's virtual spool was held by a soft constraint. Under load it slid up to 7.5 mm, so the knee lagged the
winch by up to 30°. Making that constraint near-rigid fixed it; native and analytic now agree within 0.5°.
All policies before this fix were trained with the soft knee.

**10. Restructure (v0.2).** The repository became an installable package with:
- commands, training presets, tests, CI and documentation;
- short names for profiles, models and policies;
- no dependency on Isaac Lab for training.

**11. Robust training.** The first randomization options (`rand_*`, per-setting uniform ranges) were replaced
by parameter distributions
(`../models/v1/sim2real.yaml`), redrawn for every robot at every episode. On the real motors and the fixed
KFT spool, [`robust_v1`](../../policies/jovanv123_robust_v1_22_11_2026/README.md) runs without falls from 1 to 6.5 m/s commanded, tops
out at 3.8 m/s and takes strides up to 2.8 m.

---
← [Hardware parameters](hardware-parameters.md) · [README](../README.md)
