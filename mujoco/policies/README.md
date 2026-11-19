# policies

Trained walking policies for the j5 20 mm model, ready to run from the repo. Each folder holds the actor
network (`policy.pt`) and the exact environment settings it was trained with (`env_cfg.json`).

```bash
python scripts/play_viewer.py policies/j5_20mm_v3b_it1750 --speed 2.0   # live viewer
python scripts/play.py policies/j5_20mm_v3b_it1750 --speed 2.0          # gait stats + video
```

| policy | notes |
|---|---|
| `j5_20mm_v3b_it1750` | Current. Long clock-timed strides, folded swing leg, push-off from behind the hip, hip twist kept small. Tested 1.4–3.7 m/s without falls |
| `j5_20mm_final_it3000` | Previous. Same motor limits and mass randomization, shorter steps, no push-off reward. Runs about 3.4 m/s when commanded 3.5 m/s |

Both were trained with realistic motor speed limits and torso mass randomization. The files only contain the
actor, so they can't be used with `train.py --resume`. Full training checkpoints stay in `logs/` on the
training machine.
