# configs

`current/` is the setup everything uses by default. `legacy/` keeps the earlier profiles and presets for
comparison; nothing loads them unless you point a tool at them.

## current/

| file | what to edit there |
|---|---|
| `training.yaml` | the training run: reward weights (`weights:`) and task settings (`env:`). `forrest-train` uses it |
| `sim2real.yaml` | parameter distributions for robust training (motors, joints, tendons, friction, masses, sensors) |
| `actuators.yaml` | PD gains, effort and speed limits of the Isaac motor model |
| `tendons.yaml` | tendon stiffness, rest lengths, pulley radii, attachment points; rebuild the model after a change |
| `robot.yaml` | robot asset, physics settings, foot friction of the model |
| `ppo.yaml` | PPO algorithm and network |

This is the "proposed" robot (j5 pulley 20 mm), built into `models/proposed.xml`.

## legacy/

| folder | what it is |
|---|---|
| `isaac/` | IsaacNext's original files (j5 40 mm, 26 mm GST preload); `models/isaac.xml` |
| `hardware/` | the robot as built (j5 40 mm, attachment points from the hardware drawing); `models/hardware.xml` |
| `training/` | earlier presets: `baseline.yaml` (recipe of `baseline_v2`), `real_motors.yaml` |
