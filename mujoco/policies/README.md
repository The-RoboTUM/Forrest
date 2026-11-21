# Policies

Trained policies, ready to run from the repository. Each folder holds the actor network (`policy.pt`) and the
exact environment settings it was trained with (`env_cfg.json`).

```bash
forrest-view policies/baseline_v2 --speed 2.0   # live viewer
forrest-play policies/baseline_v2 --speed 2.0   # gait statistics + video
```

| policy | trained with | notes |
|---|---|---|
| [`baseline_v2`](baseline_v2/README.md) | [`configs/legacy/training/baseline.yaml`](../configs/legacy/training/baseline.yaml) | Current baseline. Long, clock-timed strides, a tucked swing leg, a push-off from behind the hip, little hip twist. 1.4–3.7 m/s without falls; drifts off its heading at about 2 m/s. |
| [`baseline_v1`](baseline_v1/README.md) | the baseline before the push-off and anti-kick terms | Shorter steps; reaches about 3.4 m/s when commanded 3.5 m/s. |

Each folder's `README.md` tells the story of its run: the reward weights it started with, the stages,
which rewards changed and why, what each change did, and the weights it ended with. Read
[baseline_v1](baseline_v1/README.md) first; [baseline_v2](baseline_v2/README.md) continues from it. The reward
terms themselves are defined in [docs/training.md](../docs/training.md#rewards).

Both were trained with Isaac's motor limits, torso mass randomization, and the old (soft) KFT spool. The files
only contain the actor, so they can't be used with `forrest-train --resume`. Full checkpoints stay in `logs/`
on the training machine.

New policies train on the current setup (`forrest-train`, `configs/current/training.yaml`: real motors and the
parameter distributions). To train your own and add it here, see
[docs/training.md](../docs/training.md#training-your-own-policy).

---
← [Training](../docs/training.md) · [README](../README.md) · Next: [Tendons](../docs/tendons.md) →
