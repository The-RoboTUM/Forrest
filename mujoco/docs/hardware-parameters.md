# Forrest: hardware parameters in simulation (MuJoCo vs Isaac Sim)

Physical parameters of the leg as the two simulations use them, so the hardware team can check them against the
robot.

- **Isaac Sim** = the IsaacNext config (profile `isaac`, `configs/legacy/isaac/base.yaml` here).
- **MuJoCo** = the model we currently train on (profile `proposed`, `models/proposed.xml`).

Rows marked **changed** differ between the two; the reason is given underneath. Lengths are in mm unless stated
otherwise. Joint names: j3 knee, j4 ankle (intertarsal), j5 toe base (metatarsophalangeal), j6 toe
(interphalangeal), j8 knee-flexor winch.

## Tendon stiffness

| tendon | Isaac Sim | MuJoCo |
|---|---|---|
| GST spring | 38 100 N/m | 38 100 N/m |
| DFT | 100 000 N/m | 100 000 N/m |
| EDT-1 | 100 000 N/m | 100 000 N/m |
| EDT-2 | 100 000 N/m | 100 000 N/m |
| KFT | 100 000 N/m | 100 000 N/m |

## Pulley radii

| pulley | Isaac Sim | MuJoCo | |
|---|---|---|---|
| GST at j3 | 29 | 29 | |
| GST at j4, outer ring | 100 | 100 | |
| GST at j4, inner ring | 50 | 50 | |
| j5 (shared by GST, DFT, EDT-1, EDT-2) | 40 | **20** | **changed** |
| j6 (GST, DFT, EDT-2) | 10 | 10 | |
| KFT winch at j8 | 35 | 35 | |

The j4, j5, j6 and winch radii in Isaac match the CAD meshes. **Why j5 is changed:** with the 40 mm j5 pulley the
toe joint snaps through as soon as the robot stands, in both simulators, whatever the tendon preload. The balance
that decides it is geometric (roughly the ratio of the j5 and j6 pulley radii times the lever arms), so preload
can't fix it. With 20 mm the leg holds. This is a proposed hardware change, not a measurement.

## Tendon attachment points

Offsets of each tendon's attachment from the joint it sits near, along the link (longitudinal) and across it
(lateral).

| attachment | Isaac Sim: along / across | MuJoCo: along / across | |
|---|---|---|---|
| GST, between j2 and j3 | 107.2 / 0 | 107.2 / 0 | |
| DFT, near j5 | 130 / 40 | **57 / 22** | **changed** |
| EDT-1, near j4 | 170 / 40 | **71 / 6** | **changed** |
| EDT-1, near j5 | 88 / 7 | 88 / 7 | |
| EDT-2, near j4 | 220 / 40 | **72 / 17** | **changed** |
| KFT, near j3 | 63.5 / 9 | 63.5 / 9 | |

**Why:** the MuJoCo values were measured from Figure 1 of the tendon notes (the hardware team's drawing):
- **DFT:** a hole on the back edge of the tarsus bar, about 6 cm above j5.
- **EDT-1:** a hole on the front shin bar, about 7 cm above j4.
- **EDT-2:** the same hole, about 1 cm further along.

The Isaac values don't match the drawing.

## Tendon rest lengths and state at the standing pose

Measured at Isaac's start pose (base 1.32 m above the ground, j5 −19.9°, j6 +25°, all other joints 0). Positive
stretch = taut, negative = slack.

| tendon | Isaac Sim rest length | Isaac Sim at standing | MuJoCo rest length | MuJoCo at standing | |
|---|---|---|---|---|---|
| upper GST | 562.6 | **+26.0 mm, about 990 N** | **572.2** | **0 mm (just taut)** | **changed** |
| lower GST | 664.6 | (inextensible) | 664.6 | (inextensible) | |
| GST spring rest | 35.2 | | 35.2 | | |
| DFT | 422.5 | **49.5 mm slack** | **290.8** | **0 mm (just taut)** | **changed** |
| EDT-1 | 597.3 | 55.2 mm slack | **539.3** | 55.2 mm slack | **changed** |
| EDT-2 | 696.6 | 41.8 mm slack | **603.4** | 41.8 mm slack | **changed** |
| KFT | 442.9 | +0.4 mm, about 40 N | 443.3 | 0 mm (just taut) | |

**Why:**
- **GST:** calibrated as in the BirdBot paper (Badri-Spröwitz 2022): zero slack with the legs in the air. Isaac's
  26 mm preload (about 990 N) is removed. The 20 mm j5 pulley shortens the GST path, so its rest length differs
  from the 40 mm version (588.6 mm).
- **DFT and KFT:** set exactly taut at the standing pose. In Isaac the DFT hangs 49.5 mm slack, so it does nothing
  while standing.
- **EDT-1 and EDT-2:** recomputed for the new attachment points so they keep the same slack as in Isaac.

## Leg segment lengths (identical)

| segment | length |
|---|---|
| j2 to j3 (thigh) | 330 |
| j3 to j8 | 330 |
| j3 to j4 (shin) | 461 |
| j4′ to j5 | 357 |
| j5 to j6 | 170 |
| j6 to toe tip | 44 |

## Motors

| joint | Isaac Sim | MuJoCo (real actuators) |
|---|---|---|
| hip roll | 140 N·m, 13 rad/s, PD kp 400, kd 2 | maxon HEJ 90: 140 N·m peak (4–5 s), 75 continuous, 10.4 rad/s top speed at 48 V, same PD gains |
| knee flexor (winch) | 140 N·m, 13 rad/s, kp 400, kd 2 | CubeMars AK10-9: 53 N·m peak, 18 continuous, about 33.5 rad/s top speed (full torque up to about 28) |
| hip swing + hip lateral | 100 N·m and 28 rad/s each, independent | two maxon HEJ 70 through a differential: per motor 63 N·m peak, 27 continuous, 17.8 rad/s at 48 V; the two joints share the motors |
| pantograph | kp 128 000, kd 480, held at 0 | same |
| passive joints (j3–j6) | damping 0.1 N·m·s/rad | same |

What MuJoCo also models:
- **Torque–speed curves:** datasheet points at 48 V. HEJ 90: 140 N·m up to 5 rad/s, 135 at 6, 100 at 8, 0 at 10.4.
  HEJ 70: 63 N·m at 0 rad/s, 50 at 10, 30 at 15, 0 at 17.8.
- **Heating:** derating when a motor runs above its continuous torque for a while (winding time constants: HEJ 90
  21 s, HEJ 70 12 s, AK10-9 20 s assumed).
- **Rotor inertia at the joint:** HEJ 90 0.045 kg·m²; AK10-9 0.0081 kg·m²; HEJ 70 0.0112 kg·m² per motor, 0.0224
  per joint through the differential.
- **Gearbox friction (backdrive torque):** HEJ 90 1.5 N·m; HEJ 70 1.0 N·m per motor; AK10-9 0.5 N·m assumed.

**Confirmed:** 48 V supply; maxon HEJ 90 on hip roll. **Still to confirm:** HEJ 70 on hip swing and lateral; a 1:1
differential; no extra reduction between the AK10-9 and the knee winch.

## Rest of the model

| | Isaac Sim | MuJoCo |
|---|---|---|
| total mass | 42.21 kg (from the URDF) | 42.21 kg (same URDF) |
| link masses and inertias | URDF | URDF (checked: masses within 3·10⁻⁶, inertias within 5·10⁻⁵) |
| start height | 1.32 m | 1.32 m |
| foot friction | 1.4 static / 1.1 dynamic | 1.1 |
| collision shapes | meshes | 19 boxes for the links, meshes for the feet |
| control rate | 50 Hz | 50 Hz |
| physics step | 5 ms | 2 ms |

## Left/right differences in the CAD

The CAD legs are not exact mirror images:
- **Left leg axes:** tilted 0.3° relative to the mirror of the right leg.
- **Joint anchors and centres of mass:** 1–3 mm off the mirror image.

When the tendon rest lengths are fitted per leg, this leaves the left leg slightly pre-stretched at the standing
pose (GST +1.0 mm, about 38 N; DFT +0.4 mm, about 36 N; KFT +0.1 mm). Is the real robot symmetric, or is the
asymmetry in the CAD only?

## Questions for the hardware team

1. **j5 pulley:** is 40 mm final, or can a smaller one (about 20 mm) be fitted?
2. **Attachment points:** are the Figure-1 values in the attachment table correct?
3. **As-built tendons:** rest lengths or preload of GST, DFT, EDT-1, EDT-2 and KFT, and how they are calibrated.
4. **Cable stiffness:** GST spring rate, and the stiffness of the other cables (we assume 100 kN/m).
5. **Motors:** which HEJ is on hip swing and lateral (70 or 90)? The differential ratio? (Supply 48 V and the
   HEJ 90 on hip roll are confirmed.)
6. **AK10-9 transmission:** any reduction between the AK10-9 and the knee winch? How far can the winch rotate?
7. **Encoders:** which joints have them (motor joints only, or also j3–j6 and the j4 pulley)?
8. **Other sensors:** the IMU model and rate; what the foot pressure sensors output (on/off or force).
9. **Mass:** measured total mass and torso centre of mass.
10. **Foot sole:** material and friction.

---
← [Testing](testing.md) · [README](../README.md) · Next: [History](history.md) →
