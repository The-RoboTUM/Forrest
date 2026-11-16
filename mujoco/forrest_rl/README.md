# forrest_rl

The RL environment used by `train.py`, `play.py` and `play_viewer.py`.

## warp_sim.py
Simulates thousands of robots in parallel on the GPU with MuJoCo Warp. On top of plain MuJoCo it uses
Isaac's motor gains, switches the tendon states on the GPU and limits motor speed with a DC-motor
torque–speed curve (28 rad/s hip swing/lateral, 13 rad/s hip roll/knee flexor).

## env.py
The locomotion task: follow a commanded speed and heading. A gait clock sets the step timing, and the
rewards cover speed, step length, leg tuck, posture and staying upright. Each reward term is explained
at the top of the file, and every setting lives in `EnvCfg`.

## symmetry.py
Mirrors observations and actions between the left and right leg, for symmetry augmentation and the
mirror loss in training.

## policy.py
Loads a trained policy for the play scripts and resolves paths relative to the repo, so run folders and
configs from another machine work without editing anything.
