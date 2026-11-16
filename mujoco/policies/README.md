# policies

Trained walking policy for the j5 20 mm model, ready to run from the repo. The folder holds the actor
network (`policy.pt`) and the exact environment settings it was trained with (`env_cfg.json`).

```bash
python scripts/play_viewer.py policies/j5_20mm_final_it3000 --speed 2.0   # live viewer
python scripts/play.py policies/j5_20mm_final_it3000 --speed 2.0          # gait stats + video
```

`j5_20mm_final_it3000` was trained with realistic motor speed limits, torso mass randomization and a leg-fold
reward that can't be gamed by crouching. It was warm-started from an earlier run without motor limits and
runs about 3.4 m/s when commanded 3.5 m/s.

The file only contains the actor, so it can't be used with `train.py --resume`. Full training checkpoints stay
in `logs/` on the training machine.
