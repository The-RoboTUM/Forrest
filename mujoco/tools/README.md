# tools

## build_native_tendons.py
Converts the robot scene from `humanoid_robot_models` plus a parameter profile into a model in
`models/` where MuJoCo handles all tendon physics. It prints a validation report against the analytic
model.

```bash
python tools/build_native_tendons.py --parameters-file src/configs/forrest/j5_20mm \
       --out models/scene_forrest_native_tendons_j5_20mm.xml
```

## derive_rest_lengths.py
Recomputes tendon rest lengths after attachment points move. `--write` saves them to the profile; re-add
the `upper_gst` line afterwards.

## decimate_meshes.py
One-time setup: shrinks meshes over MuJoCo's 200k-face limit into `meshes_decimated/`.

## periodic_videos.sh
Runs alongside training: renders a video and gait stats for every new checkpoint.

```bash
tools/periodic_videos.sh logs/rsl_rl/forrest_mujoco/<run> 180 "1.0 2.5 4.0"
```
