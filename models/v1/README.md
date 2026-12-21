# Forrest `v1` (`proposed`, j5 pulley 20 mm)

Ground-truth physical model `v1` of the Forrest biped, matching the `proposed` setup (`mujoco/configs/current/`).

- **Date:** 2026-12-08
- **Robot geometry:** `../complex/` (`humanoid_robot_models` @ `6881f71`, URDF + MJCF + meshes)
- **Tendon parameters:** `tendons.yaml` (j5 pulley = 20 mm, fixed KFT spool)
- **Actuators:** `actuators.yaml` (PD gains, effort/speed limits)
- **Robot & physics defaults:** `robot.yaml` (initial base height, boom/solver settings, foot friction)
- **SysID distributions:** `sim2real.yaml` (placeholder spreads until SysID measurements replace them)
- **Sensors & topics:** `sensors.json` (AS5600 encoders, BNO080/BNO085 IMU, plus estimator/contact gaps)

> **Frozen once used:** do not edit `v1/` after a policy is trained on it; create `models/v2/` for physical changes.
