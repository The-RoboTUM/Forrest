# Native MuJoCo tendons for Forrest

This document explains how Forrest's leg tendon network is simulated in this repository, how the MuJoCo
model is built, how it was validated, and what is still open. For the underlying tendon physics
(engagement states, equations, notation) see `.claude/skills/forrest-tendon-model/SKILL.md` and the
notes *Tendon-based Forrest Dynamics*.

---

## 1. Why native tendons

Forrest drives a full leg with six motors; a network of five tendons per leg couples the joints passively.
Simulators do not model these tendons out of the box, so the team wrote an **analytic tendon model**
(`forrest_tendons`, the repository's `tendons/` folder; originally IsaacNext's `isaaclab/tendons`): a planar geometric model that computes each tendon's stretch
from the joint angles, an elastic energy `V = ½ k Δl²` (only when taut), and joint torques `τ = −∂V/∂q`
by autograd. In Isaac Lab and in the original MuJoCo scripts these torques are injected every step.

The native approach rebuilds the same tendons **inside the MuJoCo model** (spatial tendons wrapping
pulley cylinders, with pull-only springs). MuJoCo then computes cable paths, engagement/disengagement,
forces and joint torques itself:

* ~30–50× faster than running the PyTorch model every step, and no Python in the physics loop;
* runs on MuJoCo Warp (GPU) for RL training;
* tendon forces are consistent with the rest of the physics (integrated with the constraint solver,
  damping handled by the implicit integrator).

---

## 2. The tendon network (per leg)

| Tendon | Route | Role |
|---|---|---|
| **KFT** knee flexor | knee-flexor winch (coaxial with the hip, j8) → connector on the shin near j3 | lifts the leg in swing |
| **GST** global spring tendon | spring at the hip → j3 pulley → big j4 pulley (r 0.10) ⟂ small j4 pulley (r 0.05) → j5 → under j6 → toe tip | main elastic element |
| **DFT** disengagement flexor | back of the tarsus (above j5) → back of j5 → under j6 → toe tip | switch that disengages the GST at end of stance |
| **EDT-1** digit extensor | front of the shin (above j4) → front of j5 → foot link (j5–j6) | couples ankle extension to digit extension |
| **EDT-2** digit extensor | front of the shin (above j4) → front of j5 → over j6 → toe tip | same, over both distal joints |

Joints: j3 knee (`*3f_femorotibial_front`), j4 ankle (`*4f_intertarsal_front`), j5 MTP
(`*5_metatarsophalangeal`), j6 toe (`*6_interphalangeal`), j8 knee-flexor winch (`*8_knee_flexor`).

---

## 3. How the analytic model becomes an MJCF (`forrest_mujoco/tendons/builder.py`, `forrest-build-model`)

### 3.1 Coordinate frames
The analytic model is planar: its 2-D frame has J2 (hip flexion / knee-flexor axis) at the origin. This
frame coincides exactly with each leg's x–z plane in the MJCF (thigh direction −80°, link lengths
0.330 / 0.461 / 0.357 / 0.170 m identical to the joint spacing in the MJCF), so analytic points map to
world points directly. Every point is then stored in the frame of the **body it belongs to**, so it moves
with that link.

### 3.2 Element mapping
| Analytic concept | MJCF element |
|---|---|
| attachment point | `<site>` on the link the tendon is fixed to |
| pulley | wrap-only `<geom type="cylinder">` on the joint axis (`contype=0`, no mass), group 3 |
| side of the pulley the cable runs on | `sidesite`, placed on the bisector of the arc the tendon uses over the **whole** joint range (sampled from the analytic paths) |
| straight span between two pulleys | via `<site>` (MuJoCo needs a site between two wrap geoms) |
| one-sided spring | tendon `stiffness` with dead band `springlength="0 L0"`: no force when `L < L0`, `−k (L − L0)` above |
| damping | tendon `damping` |

Geometry comes from the analytic model's own path construction
(`models/analytic/visualization/paths.py`) evaluated at poses where the tendon is fully wrapped.

### 3.3 GST: the 2:1 compound pulley
At j4 the upper cable (which carries the spring) winds on the big pulley and the inextensible lower cable
on the small pulley of the same freely spinning pulley body. Eliminating the pulley angle gives

```
spring stretch = upper path + 2 · lower path + const
```

which is exactly a MuJoCo spatial tendon with two branches separated by `<pulley divisor="0.5"/>`
(the second branch counts twice).

The cables end on the pulley as on the hardware (Figure 1 of the notes): the upper cable on the outer ring
at the middle outer bar, the lower cable on the inner ring at the 2nd bar from its free end, 72° apart. The
builder finds the bars in the CAD mesh and places the anchor sites `*_gst_anchor_big/small` there. Both ring
cylinders are on the pulley body. The pulley turns with the inextensible lower cable: the fixed tendon
`*_gst_pulley_lock` (`r4p − r4f + 0.8·r5 + 0.2·r6`) is held constant by an equality (exact while the lower
cable is on j5 and j6). While both cables are on their rings, the stretch above is independent of the pulley
angle and equals the analytic model's. When a cable would unwind past its anchor, it runs straight to it
(shorter lever), which the analytic model ignores. Every hand-written qpos must set the pulley angle with
`forrest_mujoco.sim.tendon_switch.apply_pulley_lock` (`forrest_mujoco.sim.start_pose.isaac_init_qpos` does).

### 3.4 KFT: the winch spool
The knee-flexor winch can hold more than 180° of cable, but MuJoCo's cylinder wrapping is limited to
< 180°. Because the winch is coaxial with the hip, the KFT length splits into

```
L_KFT = −r8 · q8   (linear, unbounded)   +   f(q3)   (depends only on the knee angle)
```

The linear part is a small virtual **spool slider** on the thigh (`*_kft_spool_slide`) tied to the winch
by a joint equality `slide = −r8 · q8`. The spatial tendon starts on the spool, wraps a thigh-fixed
cylinder (wrap angle depends only on the knee, always far below 180°) and ends on the shin. The equality
uses `solimp="0.9999 0.9999 …"`: with MuJoCo's default impedance the 1 g spool slid up to 7.5 mm along it
under load, so a taut KFT carried only a fraction of its force and the knee lagged the winch by up to 30°.
Now the slip is < 0.3 mm and winch-driven knee motion matches the analytic model to 0.5°. Note: the two
spool joints shift the `qpos` addresses of all later joints; address joints by name, not index.

### 3.5 Engagement states A–D and the switcher (`forrest_mujoco/sim/tendon_switch.py`; GPU version in `sim/warp_sim.py`)
GST, EDT-2 and DFT pass the consecutive small pulleys j5 and j6. Depending on the joint angles the cable
wraps both (state **A**) or lifts off j5 (**B**), both (**C**) or j6 (**D**). MuJoCo's via site between j5
and j6 is exact only in A; in B/C/D it would force a kink into what should be a straight line.

GST and EDT-2 carry force in all four states, so each exists in **three versions** with the same rest
length:

| Version | Path | Exact in |
|---|---|---|
| `<side>_<tendon>` | … → j5 → via → j6 → … | A |
| `<side>_<tendon>_j5` | … → j5 → end | D, C |
| `<side>_<tendon>_j6` | … → j6 → end | B, C |

Every step, `TendonStateSwitcher` reads MuJoCo's own wrapping result and moves the stiffness, damping and
visibility onto one version:

* the wrapped version touches both j5 and j6 → state A;
* otherwise → the **longer** of `_j5` / `_j6` (the version that ignores a pulley the cable should touch
  cuts through it and is therefore too short).

A cable lifts off a pulley with zero wrap angle, so at the switching instant both versions have the same
length and moment arms: forces stay continuous. In `simulate.py` the switch is applied in the control
callback, i.e. one step (2 ms) late, which causes no jump for the same reason.

In the XML only the wrapped version carries stiffness, so a model used **without** the switcher behaves
like the plain wrapped model and never counts a spring twice.

**The DFT is switched too; EDT-1 needs no switching.** EDT-1 has a single pulley (MuJoCo lifts it off
natively). The analytic DFT is only ever taut in state A (notes §3.3), so a single wrapped version used to be
enough. With the hardware profile's shorter DFT, though, the wrapped version's j5-j6 via site (the visible
"corner" after lift-off) made it taut in ~4 % of the lifted-off poses (up to ~450 N) where the real tendon is
slack. It therefore has the same three versions as GST/EDT-2 and is in `SWITCHED`.

### 3.6 Rest lengths and springs
Stiffness and damping come from the parameter profile. Rest lengths `L0` are **fitted** so that
`L_mujoco(q) − L0 = −Δl_analytic(q)` on taut, fully wrapped poses, i.e. the native stretch equals the
analytic stretch.

### 3.7 Start pose (`forrest_mujoco/sim/start_pose.py`)
All scripts start from Isaac Lab's `init_state` (IsaacNext `robots/forrest.py`): j5 = −19.9°, j6 = +25°,
pantograph slide 0, every other joint 0, base 1.32 m above the ground. The builder stores this as the
`isaac_init` keyframe. The pantograph actuators hold **0.0** as in Isaac. (The original MuJoCo scripts held
0.04 and started from the `stance` keyframe, which tears the pantograph loop open by 40 mm per leg at t = 0
and preloads the linkage with ~5 kN; available via `--keyframe stance --pantograph-target 0.04`.)

---

## 4. Parameter profiles

Profiles live in `configs/current/` (the `proposed` robot, split into topic files) and `configs/legacy/<name>/`, and are loaded by `forrest_mujoco.config.load_profile` (same format as
IsaacNext's loader); the `tendons:` section is read by `forrest_tendons.load_tendon_parameters`, which rejects unknown keys. A profile may `include` another and override only what
changes. Each profile has a model of the same name in `models/`.

* **`isaac`**: the team's parameters, copied unchanged from IsaacNext.
* **`hardware`**: `isaac` plus the changes below. This is the robot as built.
* **`proposed`** (`configs/current/`): `hardware` with a 20 mm j5 pulley instead of 40 mm (design study, see
  the README), flattened into one file per topic. This is the model training uses.

`hardware` differs from `isaac` in:
  * **Tendon start points measured from Figure 1** of the tendon notes (hardware drawing, to scale at
    2.57 mm/px, ±≈3 mm). The `isaac` values put these points 25–28 mm outside the parts; the measured
    ones lie on the CAD (3–7 mm from the surface):

    | Attachment | `isaac` (along, sideways) | `hardware` |
    |---|---|---|
    | DFT start c5, tarsus above j5 | 0.130 m, 0.040 m behind | 0.057 m, 0.022 m behind |
    | EDT-1 start c4, shin above j4 | 0.170 m, 0.040 m front | 0.071 m, 0.006 m front |
    | EDT-2 start c4, shin above j4 | 0.220 m, 0.040 m front | 0.072 m, 0.017 m front |

  * **Rest lengths re-derived** with `forrest-derive-rest-lengths` at the Isaac start pose:
    EDT-1/EDT-2 keep the team's slack at that pose; **DFT is set exactly taut** at that pose
    (`0.4225 → 0.3030 m`), following the notes ("tensioned by j6 flexion through stance"). With the team's
    value the DFT could never become taut anywhere in the joint range.

Changing attachments: edit the profile, run `forrest-derive-rest-lengths --reference configs/legacy/isaac
--profile configs/current --tendons edt1 edt2 --engage dft --write`, then rebuild
(`forrest-build-model --parameters-file configs/current --out models/proposed.xml`) and run
`forrest-check-tendons`.

---

## 5. Validation

Numbers for the `hardware` model, from the builder's report and the comparison tools. To re-check any
model: `forrest-check-tendons` (pass/fail table, see [testing.md](testing.md)); to watch both models side
by side: `forrest-compare-tendons`.

**Geometry vs the analytic model** (stretch error on taut poses, right leg):

| Tendon | A | B | C | D | switcher state = analytic state |
|---|---|---|---|---|---|
| GST | 0.01 mm | 0.02 mm | 0.06 mm | 0.01 mm | 98–100 % |
| EDT-2 | 0.00 mm | 0.00 mm | 0.00 mm | 0.04 mm | 100 % (D: 84 %, see §6) |
| DFT | 0.00 mm (only taut in A) | – | – | – | – |
| EDT-1, KFT | exact (< 0.01 mm) in all states | | | | |

The left leg is 0.2–0.5 mm off because its joint axes are tilted 0.3° while the analytic model is planar.

**Joint torques** at random poses, native vs analytic: relative RMS error 0.0 % (j3, j4, j8), 0.1 % (j6),
0.2 % (j5). The dead-band spring matches `Jᵀ(−k·max(0, L − L0))` to machine precision.

**Rollouts** from the Isaac start pose (springs only on both sides): base height within 0.08 cm and joints
within 5.5° (toe) over 1 s. Contact-rich motion amplifies tiny differences afterwards.

**Robot model** (checked once against the URDF): the MJCF matches the URDF exactly — body frames, joint
anchors 0 mm, axes 5e-6°, limits, masses 3e-6, inertias 5e-5 (rounding), meshes 0.03 mm, and the
pantograph loop closure lands on the URDF's double-parent virtual link with a 0.000 mm gap.

---

## 6. Findings about the existing model and parameters

Found while building and validating; none of these were changed in the analytic code.

1. **J3/J4 torque sign flip (old `simulate.py`).** The analytic torques were negated on J3/J4 before
   writing them to `qfrc_applied`. That flip is correct only for Isaac's `torque_mapper.py`, which applies
   torques to links about +y (J3/J4 axes point along −y). In joint space it pushes J3/J4 the wrong way
   (correlation with the correct torque: −1.000). (Fixed in the MuJoCo scripts; the old script is in the git history.)
2. **EDT-2 C/D decision** (notes eq. 56b, `shared.py: EDT2_h5_C`). The clearance of j5 from the straight
   cable is projected with a j4-j5-j6 triangle angle instead of the angle to the cable line, so ~70 % of
   poses labelled D are geometrically C (cable 41–64 mm from a 40 mm pulley). The native model uses the
   real geometry.
3. **DFT state-B length** (`geometry/dft.py`, a state the notes do not model): constant ~16 mm offset, so
   the analytic DFT length jumps at A↔B. No effect while the DFT is only taut in A.
4. **Tendon connector offsets in `isaac`** put the DFT/EDT start points 25–28 mm in the air (§4).
5. **DFT never engages and EDT-1 almost never** with the `isaac` rest lengths.
6. **Start pose / pantograph** of the original MuJoCo scripts differs from Isaac (§3.7).
7. **Actuator gains are hand-written in the MJCF** (all motors kp 100, kd 10, ±100 Nm) and differ from
   Isaac's `base.yaml` (hips/knee flexor kp 400, kd 2). Not part of the URDF port.
8. **Notes errata**: eq. 31c/d sign, eqs. 47a/55a mix `cos` and `atan2`, eq. 49b labelled h6^C belongs to
   state B, Algorithm 2 line 10 sets V_GST instead of V_EDT1.

---

## 7. Limitations and next steps

* **Values to confirm with the hardware team:** attachment points (Figure 1 estimates, ±3 mm), rest
  lengths (EDT-1/EDT-2 slack, DFT engagement pose), tendon stiffness (marked FIXME in `constants.py`).
* **Tendon damping** acts in MuJoCo also when a tendon is slack (the analytic model applies it only when
  taut). With 3–20 N·s/m this is a fraction of a newton.
* **MJX (JAX)** rejects the scene's `implicit` integrator; MuJoCo Warp is used instead (the switcher runs
  there as a Warp kernel, `sim/warp_sim.py`).
* **Health checks** worth automating: energy conservation (fixed base, no damping), continuity of tension
  across state switches, direction of each tendon's pull, stiffness check, hanging stability; and an
  open-loop gait (CPG controllers in `tendons/runner.py`) to confirm the GST state sequence A→B→C→D and
  that the DFT engages in late stance.
* **Left/right asymmetry:** the CAD legs are not exact mirror images, so the per-leg fit leaves the left
  tendons up to 1 mm pre-stretched at the start pose. `forrest-symmetrize-model` writes a model with
  matching left/right stretch (`models/proposed_sym.xml`).

---
← [Policies](../policies/README.md) · [README](../README.md) · Next: [Testing](testing.md) →
