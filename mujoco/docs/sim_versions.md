# Simulation versions (`sim_id`)

Every training run and stamped policy stores its resolved configuration in `params/`:

```
params/
  sim.yaml        # robot, tendons, actuators, sim2real (defines the physics)
  env.yaml        # task, rewards, noise (training-side)
  agent.yaml      # PPO hyperparameters (training-side)
  model.xml       # MuJoCo XML built from the resolved config
  interface.yaml  # simulator-agnostic PolicyInterface (joint order, obs terms, scales, dt)
  ros2.yaml       # ROS 2 namespace, topics, QoS, derived joint map & rate
  manifest.json   # sim_id, model version & hash, git commit, container, seed, evaluation
```

## What `sim_id` covers

`sim_id` (`sim-<10 hex chars>`) hashes:
1. Canonical `sim.yaml` (`robot`, `tendons`, `actuators`, `sim2real`)
2. `models/<version>/` contents (`urdf`, `mjcf`, `tendons.yaml`, `actuators.yaml`, `sensors.json`)
3. Built `model.xml`
4. Installed versions of `mujoco`, `mujoco-warp`, `warp-lang`, and `forrest-tendons`

Changing `env.weights` or `ppo` changes `env_hash` / `agent_hash` in `manifest.json`, **not** `sim_id`.

## Commands

```bash
forrest-sim-version show                        # print current v1 sim_id and package versions
forrest-sim-version check policies/robust_v1    # diff a policy against the current config
forrest-sim-version diff v1 hardware            # diff two policies, runs, or model versions
forrest-sim-version stamp policies/robust_v1    # backfill params/ from env_cfg.json
forrest-sim-version tag v1                      # create local annotated git tag sim/v1
forrest-sim-version export policies/robust_v1 --target ros2 --out ros2/config/
```

## Tagging convention

Tag a frozen physical model locally with `forrest-sim-version tag v1` (for example `sim/v1` = current `proposed` robot, j5 20 mm).
