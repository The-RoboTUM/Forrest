# Policies

Trained policies, ready to run from the repository: the hand-off between training (`mujoco/`) and validation
(`isaac/`, ROS 2). One folder per policy, named `<author>_<name>_<dd_mm_yyyy>/`:

```
policy.pt        the actor network (policy.onnx follows with the ONNX export)
README.md        the story of the run
params/          sim.yaml, env.yaml, agent.yaml, interface.yaml, model.xml: the exact sim it was trained on
  manifest.json  sim_id, author, date, model version + hash, training and gait settings, evaluation
env_cfg.json     legacy policies only: their task settings and model; params/ holds just sim.yaml + manifest.json
```

```bash
forrest-view robust_v1 --speed 2.0     # live viewer; the short name, the folder name or a path all work
forrest-play robust_v1 --speed 2.0     # gait statistics + video
```

| policy | sim | trained with | notes |
|---|---|---|---|
| [`robust_v1`](jovanv123_robust_v1_22_11_2026/README.md) | `v1` (`proposed`) | [`configs/current/training.yaml`](../mujoco/configs/current/training.yaml) | First policy on the real actuators and the parameter distributions, with the KFT spool fix. 0 falls from 1 to 6.5 m/s commanded, tops out at about 3.8 m/s, strides up to 2.8 m with a push-off. Veers right by 55–70° in 8 s. |
| [`baseline_v2`](jovanv123_baseline_v2_21_11_2026/README.md) | `legacy/isaac` | [`configs/legacy/training/baseline.yaml`](../mujoco/configs/legacy/training/baseline.yaml) | Baseline on Isaac's motor limits. Long, clock-timed strides, a tucked swing leg, a push-off from behind the hip, little hip twist. 1.4–3.7 m/s without falls; drifts off its heading at about 2 m/s. |
| [`baseline_v1`](jovanv123_baseline_v1_21_11_2026/README.md) | `legacy/isaac` | the baseline before the push-off and anti-kick terms | Shorter steps; reaches about 3.4 m/s when commanded 3.5 m/s. |

Each folder's `README.md` tells the story of its run: the reward weights it started with, the stages,
which rewards changed and why, what each change did, and the weights it ended with. Read
[baseline_v1](jovanv123_baseline_v1_21_11_2026/README.md) first; [baseline_v2](jovanv123_baseline_v2_21_11_2026/README.md) continues from it, and
[robust_v1](jovanv123_robust_v1_22_11_2026/README.md) moves its gait to the real motors. The reward
terms themselves are defined in [docs/training.md](../mujoco/docs/training.md#rewards).

The two baselines were trained with Isaac's motor limits, torso mass randomization, and the old (soft) KFT
spool. The files only contain the actor, so they can't be used with `forrest-train --resume`. Full checkpoints stay in `logs/`
on the training machine.

New policies train on the current setup (`forrest-train`, `mujoco/configs/current/training.yaml`: real motors and the
parameter distributions). To train your own and add it here (copy the run folder to `policies/<author>_<name>_<dd_mm_yyyy>/`), see
[docs/training.md](../mujoco/docs/training.md#training-your-own-policy).

---
← [Training](../mujoco/docs/training.md) · [README](../mujoco/README.md) · Next: [Tendons](../mujoco/docs/tendons.md) →
