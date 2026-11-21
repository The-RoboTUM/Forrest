# How Forrest learns to walk, explained

This page explains, without assuming any robotics or machine-learning background, how we teach the
Forrest robot to walk in simulation and what we changed along the way. For commands and setup, see
`README.md`.

## The robot

Forrest is a two-legged robot built like an ostrich leg. Each leg has a few motors at the hip and knee,
and a set of cables with springs (tendons) that run over pulleys down to the foot. The tendons do much of
the work in the lower leg: they store energy when the foot lands and give it back when it pushes off, the
way an ostrich's tendons do. The lower leg joints have no motors at all; the tendons move them.

## The simulation

Before trying anything on the real robot we train it in a physics simulator, MuJoCo. The simulator knows
every part's mass, every joint, the tendons, the pulleys and the motors, and calculates how the robot moves
when the motors push. We run 16 384 copies of the robot at once on a graphics card, so a few hours of
computer time give the robot years of practice.

The tendons used to be calculated by separate Python code every simulation step, which was slow. They are now
built into the simulator itself (spatial tendons wrapping around pulleys), about 35× faster, and give the same
forces as the original model.

## How the robot learns: trial and error with points

The robot's "brain" (the policy) is a small neural network. Fifty times a second it looks at what its
sensors report and decides where each motor should move next.

At the start it knows nothing and flails. After every attempt it receives **points (reward)** for things we
like and **loses points (penalties)** for things we don't. A learning algorithm (PPO) nudges the network
toward actions that earned more points. Repeated millions of times, flailing turns into walking.

Everything therefore depends on what we give points for. The robot exploits any loophole in the points
system it can find, so a large part of the work was finding and closing those loopholes (see below).

## What the robot sees

These are the policy's inputs, the same things the real robot's sensors can provide:

- the tilt and turning speed of its body (IMU)
- how fast its body is moving forward and sideways (an estimate, deliberately noisy)
- the angle and speed of every joint (encoders)
- whether each foot is touching the ground (foot pressure sensors)
- the speed and direction it's asked to go
- what it did a moment ago
- a **gait clock** (below)

During training a second network, the critic, judges how well things are going. It only exists in the
simulator, so it may cheat: it also sees the exact speed, the body height, the tendon states and how hot each
motor is. That helps learning and costs nothing on the real robot, which only runs the policy.

## What the robot controls

Eight motors: on each leg, the hip swinging forward/back, the hip moving out sideways, the hip twisting, and
the knee winch that pulls a tendon to fold the knee. The policy gives each motor a target angle, and the
motor's controller pushes toward it as hard as the motor is able.

## The gait clock

Without any guidance the robot invents strange ways to move, like tapping or shuffling in place. So we give it
a metronome: a clock that ticks once per stride, with the two legs half a beat apart. For each leg it says
"now you should be on the ground" or "now you should be in the air". The faster it is asked to go, the faster
the clock ticks. The clock also sets how long a step should be: speed ÷ tempo.

## The points system (rewards)

Positive points, what we want:

| reward | in plain words |
|---|---|
| speed | go as fast as you're told |
| heading | go in the direction you're told |
| height | keep your body at a normal running height |
| gait clock | feet down and planted when the clock says so, up when it says so |
| step length | each step as long as the clock asks, paid once per step |
| foot clearance | lift the swinging foot a little, about 5 cm, under the body |
| leg fold | tuck the swinging leg, shorter than the standing leg, like an ostrich |
| push-off | leave the ground with the foot well behind the hip, a proper sprinting push |

Penalties, what we don't want:

| penalty | in plain words |
|---|---|
| falling | the body touches the ground or drops too low |
| body tilt and wobble | keep the torso upright and steady |
| hip twist and sideways swing | keep the legs pointing straight |
| feet too close | don't cross your legs |
| foot too high | no kicking the foot up above 35 cm |
| jerky movement | smooth commands from one moment to the next |
| motor effort | don't overwork the motors (they heat up) |
| hard landings | put the foot down softly |
| knee winch at its stop | don't rest the knee winch against its end stop |

## Loopholes the robot found, and how we closed them

Every one of these was spotted in the training videos or the gait statistics:

- **Kicking a straight leg forward.** It earned "foot height" points without really stepping. Fix: foot height
  only counts under the body, and lifting the foot too high costs points.
- **Many tiny steps.** The target step length was out of reach, so it tapped instead. Fix: a faster clock and
  stronger step-length points.
- **Crouching.** The leg-fold points compared the leg with a standing leg, so simply sinking the whole body
  counted as "folding". Fix: compare the swinging leg with the *other* leg.
- **The kick came back** in a later fresh run. Fix: a straight swinging leg now loses points, and high feet
  cost five times more.
- **Push-off by tapping.** The first version paid every time a foot left the ground, so it tapped to collect
  more. Fix: paid once per step.
- **Resting the knee winch against its stop.** The simulated end stop held the tendon for free. Fix: a penalty
  for sitting there, until we know the real winch's range.

## Making the simulated motors match the real ones

Early on, the simulated motors were much stronger and faster than the real ones. The knee winch, for example,
spun about 13 times faster than its real motor. A gait learned with superpowers would fail on the real robot.
The simulation now uses the real motors' datasheets:

| joint | real motor | strongest push | fastest speed |
|---|---|---|---|
| hip twist | maxon HEJ 90 | 140 N·m (75 continuous) | 10.4 rad/s |
| knee winch | CubeMars AK10-9 | 53 N·m (18 continuous) | about 33 rad/s |
| hip swing + sideways | two maxon HEJ 70, sharing the work through a differential | 126 N·m for one joint alone (54 continuous) | 17.8 rad/s |

What that adds to the simulation:

- **A motor gets weaker as it spins faster.** Each motor follows its datasheet curve, so near top speed it can
  barely push.
- **Two hip motors are shared.** They drive both hip swing and sideways movement through a differential, so
  effort spent on one movement isn't available for the other.
- **Motors heat up.** Peak force only lasts a few seconds. The simulation tracks each motor's heat and reduces
  its strength when it runs hot, as the real drives protect themselves.
- **Inertia and friction.** The motors' own spinning mass and gearbox friction are included.

Everything runs at 48 V, and the HEJ 90 on hip twist is confirmed. Still to be confirmed by the hardware team: the
HEJ 70s, a 1:1 differential and no extra gearing after the AK10-9. Each is a single number in
`src/forrest_mujoco/sim/motors.py`.

## Preparing for the real world

A policy trained on one perfect simulated robot often fails on the real one, because no simulation is exact.
So every simulated robot is made a little different, and the policy has to work for all of them:

- motor strength and controller stiffness ±15%
- ground friction anywhere from slippery to grippy (0.6–1.4)
- every part's mass ±10%, and the torso's centre of mass shifted by up to 5 cm
- tendon lengths ±5 mm and tendon stiffness ±20%
- joint friction ±50%

The sensors are made realistic too:

- the speed estimate is noisy and slightly off
- foot sensors are occasionally wrong (2% of readings)
- inputs and commands arrive up to 20 ms late

## Where we are now

- [`policies/baseline_v2`](../policies/baseline_v2/README.md) is the best policy so far. It runs with long strides, a tucked swing leg and a
  push-off, but it was trained before the real motor limits and the randomization. On the real motors its hip
  swing would be too fast, and it pulls the knee cable much harder than the real winch could.
- With the real motors and all the randomization (`configs/legacy/training/real_motors.yaml`) the robot learns to
  walk, but so far with a limp: it skips on one leg. A likely cause is a small left/right difference in the
  simulated tendons that comes from the CAD; a mirrored model (`models/proposed_sym.xml`) removes it.
- The knee cable connection was too soft in the simulation until recently (fixed, see `docs/tendons.md`).
  Every policy so far learned with the soft version, so the next ones need to be trained on the fixed model.
- **The robot isn't too weak.** A standing test shows the motors need under 10 N·m just to hold it up.

## Glossary

- **Policy**: the neural network that decides what the motors do.
- **Critic**: a second network, used only during training, that estimates how good a situation is.
- **Reward / penalty**: points the robot gets or loses; learning maximises the total.
- **Iteration**: one round of practice across all 16 384 robots plus one learning update (about 4 seconds).
- **Checkpoint**: a saved copy of the policy at some iteration.
- **Torque**: a motor's turning force, in newton-metres (N·m).
- **rad/s**: rotation speed; 1 rad/s is about 9.5 rpm.
- **Domain randomization**: making every simulated robot slightly different so the policy works on the real one.

---
[README](../README.md) · Next: [Getting started](getting-started.md) →
