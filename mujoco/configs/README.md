# configs

`current/` is the setup everything uses by default. `legacy/` keeps the earlier profiles and presets for
comparison; nothing loads them unless you point a tool at them.

## current/

| file | what to edit there |
|---|---|
| `training.yaml` | the training run: reward weights (`weights:`) and task settings (`env:`). `forrest-train` uses it |
| `ppo.yaml` | PPO algorithm and network |

The **robot parameters are not here any more**: they are ground truth and live in
[`../../models/v1/`](../../models/v1/README.md) (`tendons.yaml`, `actuators.yaml`, `robot.yaml`, `sim2real.yaml`,
`sensors.json`). `v1` is the "proposed" robot (j5 pulley 20 mm), built into `models/proposed.xml`. A physical change
is a new model version (`models/v2/`), never an edit of `v1` once a policy is trained on it.

## legacy/

| folder | what it is |
|---|---|
| `isaac/` | IsaacNext's original files (j5 40 mm, 26 mm GST preload); `models/isaac.xml` |
| `hardware/` | the robot as built (j5 40 mm, attachment points from the hardware drawing); `models/hardware.xml` |
| `training/` | earlier presets: `baseline.yaml` (recipe of `baseline_v2`) |
