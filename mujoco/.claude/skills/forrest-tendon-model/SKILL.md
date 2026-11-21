---
name: forrest-tendon-model
description: Physics and geometry of Forrest's leg tendon network (KFT, GST, DFT, EDT-1, EDT-2): elastic potential energies, engagement states A–D, h-distance switching conditions, wrapping angles, and pulley-pair geometric constants. Use when reading, debugging, extending or validating the analytic tendon model (IsaacNext: isaaclab/tendons/models/analytic, analytic_jax), the native MuJoCo tendons (src/forrest_mujoco/tendons/builder.py (forrest-build-model), src/forrest_mujoco/sim/tendon_switch.py, models/isaac.xml), or comparing the two. Also covers the real pulley radii measured from the CAD meshes (tools/measure_pulley_profiles.py (archived in git history)), the j5 snap-through / leg-collapse problem, and the history of earlier sessions.
---

# Forrest tendon model

Source: *Tendon-based Forrest Dynamics* (Locomotion Cluster, Humanoid Project, 7 Nov 2026, work in progress).
This skill condenses those notes and maps them onto this repo. The notes' figures are not reproduced; where
geometry is ambiguous, read the code (it is the executable version of the notes) rather than guessing.

## 1. Big picture

Forrest is an ostrich-inspired leg (BirdBot lineage) driven by only six actuators. A per-leg tendon network
couples the joints passively. Simulators (IsaacSim, MuJoCo with plain joints) lack elastic tendons, so the
tendons enter as an **elastic potential energy plugin**:

```
M(q) q̈ + C(q,q̇) q̇ + ∂V*_g/∂q = τ − ∂V_e/∂q
V_e = V_KFT + V_GST + V_DFT + V_EDT1 + V_EDT2
```

- `V*_g` (gravity + pantograph spring) is handled by the simulator itself.
- Actuated joints: `τ_a − ∂V_e/∂q_a`. Passive joints (e.g. j5): `τ_p = 0`, so their motion comes only from `−∂V_e/∂q_p`.
- Each tendon is a **one-sided spring**: `V = ½ K Δl²` only when taut, `0` when slack.
- Generalized tendon torques are `−dV_e/dq`, obtained via autograd (torch / jax) in this repo, then written
  to `qfrc_applied` (see `forrest_mujoco/tendons/comparison.py: AnalyticTendons`, `analysis/simulate_jax.py`).

### Tendons (per leg)

| Tendon | Spans | Role | Stiffness |
|---|---|---|---|
| KFT – knee flexor | j8 (knee-flexor motor, coaxial with hip j2) → j3 | Lifts/shortens leg in swing. Slack at touchdown. | K_KFT |
| GST – global spring tendon | j3 … j7, split at j4 into proximal (r4) and distal (r4′ = r4/2) parts | Main elastic element; drives a physical spring Ks below the hip. | Ks (tendon K_T neglected) |
| DFT – disengagement flexor | j5, j6 (parallel to GST) | Mechanical switch: tensioned by j6 flexion in stance, collapses j5 → disengages GST at end-stance. | K_DFT |
| EDT-1, EDT-2 – digit extensors | j4 → j5 (EDT-1), j4 → j5, j6 (EDT-2) | Couple ankle j4 extension to digit extension in late swing. | K_EDT1, K_EDT2 |

## 2. Notation

- `j_i` joint, `q_i` its tendon-pulley **wrapping angle**, `θ_i` inter-link joint angle, `φ` auxiliary geometric angle.
- `l_αβ` free tendon span between pulleys α, β (no pulley contact); `l^j_αβ` center-to-center distance (constant).
- `r_i` pulley radius. `4′` = the small (distal-GST) pulley at j4.
- Hat = complement: `θ̂ = 2π − θ`. Tilde (`θ̃`) = shifted angle used in EDT-2 state C.
- `φ^{jα}_{αβ}` constant tangency angle at pulley α for span α→β (Appendix, §6).
- Notes' `q4` = hardware team's `P1` (hardware calls the pantograph DOF `q4`). Don't mix the conventions.
- In code, `lcα`/`lαc` = attachment-to-pulley spans, `L0_*` = rest lengths.

## 3. Engagement states (GST, EDT-2, and DFT in code)

A tendon passing over the consecutive small pulleys j5, j6 can lift off either one:

| State | j5 | j6 | Gait phase (GST) | Lower-GST length L_LT |
|---|---|---|---|---|
| A | engaged | engaged | stance (also E ≡ A, next touchdown) | `l67 + q6 r6 + l56 + q5 r5 + l4′5 + q4′ r4′` |
| B | **off** | engaged | late stance (short, but crucial: lets j6 disengage) | `l67 + q6 r6 + l4′6 + q4′ r4′` |
| C | **off** | **off** | swing (GST effectively slack in practice) | `l4′7 + q4′ r4′` |
| D | engaged | **off** | end of swing (short) | `l57 + q5 r5 + l4′5 + q4′ r4′` |

**Switching rule**: a pulley is disengaged when the orthogonal distance `h` from its center to the straight
tendon line exceeds its radius (`h_i > r_i`). The state-specific h-values are `h5^B, h5^C, h6^C, h6^D`.

Algorithm (identical for GST and EDT-2):
```
if   h5^B > r5:  state = C if h6^C > r6 else B
elif h6^D > r6:  state = C if h5^C > r5 else D
else:            state = A
```
(`h5^B > r5 ⇒ h5^C > r5`, so the C check in branch 1 only needs h6; symmetric for branch 2.)
Code form (vectorized, `geometry/gst.py`, `edt2.py`, `dft.py`):
```
C = (h5B & h6C) | (h6D & h5C);  B = ~C & h5B;  D = ~C & h6D;  A = ~(B|C|D)
```
All per-state quantities are computed every step and selected with `torch.where` / `jnp.where`.

## 4. Per-tendon equations

### 4.1 KFT (eqs 2–3)
Assumptions: r3 ≪ l^j_3c ⇒ never wraps j3; always wrapped on j8 when taut.
```
V_KFT = ½ K_KFT (q8 r8 + l8c − L0_KFT)²,   q8 = θ8 − φ8 + φa8
(l8c^j)² = (l83^j)² + (l3c^j)² − 2 l83^j l3c^j cos θ̂3     # winch-center → attachment
(l8c^j)² = l8c² + r8²                                       # → free span l8c
φ8  = atan2(l8c, r8)
φa8 = atan2(l3c^j sin θ̂3, l83^j − l3c^j cos θ̂3)
```
Code: `geometry/kft.py`, `KFT_delta_L_s = kft_length − KFT_q8·r8 − KFT_l_8c`.

### 4.2 GST (eqs 4–29)
Upper cable with spring: `L_UT = q4 r4 + l34 + q3 r3 + l23 + L_SS` (L_SS = current spring length).
```
V_GST = ½ Ks (L_SS − L0_S)² = ½ Ks (L_UT − q4 r4 − l34 − q3 r3 − l23 − L0_S)²
```
Tendon stretch is neglected (K_T ≫ Ks but tiny elongation). Lower cable is **inextensible** (fixed length
`L_LT`), so the state-dependent L_LT formula determines `q4′ = (L_LT − L_LT,after-4′(state)) / r4′`, and
the compound pulley at j4 links the two wrap angles:
```
q4 = θ4 − q4′ − φ4′ − φ^{j4}_{34}
φ4′ = φ^{j4}_{4′5} (constant) in states A and D;  φ4′^B, φ4′^C computed below.
```
GST engaged only if `L0_S ≥ L_SS` (spring compressed side), else `V_GST = 0`.

**State B** (j5 off): 
```
x²4′6 = (l^j_4′5)² + (l^j_56)² − 2 l^j_4′5 l^j_56 cos θ5
l²4′6 = x²4′6 − (r4′ − r6)²
q6 = θ6 − φ6 − φ^{j6}_{67},   φ4′ + φ6 + θ5 = 2π
l²r4′6 = r6² + l²4′6
φa4′ = atan2(l^j_56 sin θ5, l^j_4′5 − l^j_56 cos θ5)     # flips sign when θ5 > π (intended)
l²r4′6 = r4′² + x²4′6 − 2 r4′ x4′6 cos φb4′  → φb4′
φ4′ = φa4′ + φb4′
h5^B = r4′ − l^j_4′5 cos φ4′
```
**State C** (j5, j6 off):
```
x4′6, φa4′ as in B;  θ6a = π − θ5 − φa4′ (may be negative, correct);  θ6b = θ6 − θ6a
x²4′7 = x²4′6 + (l^j_67)² − 2 x4′6 l^j_67 cos θ6b
φd4′ = atan2(l^j_67 sin θ6b, x4′6 − l^j_67 cos θ6b)
l²4′7 = x²4′7 − r4′²
cos φc4′ = r4′ / x4′7;    φ4′ = φa4′ + φc4′ + φd4′
h5^C = r4′ − l^j_4′5 cos φ4′
h6^C = r4′ − x4′6 cos(φc4′ + φd4′)
```
**State D** (j6 off):
```
x²57 = (l^j_56)² + (l^j_67)² − 2 l^j_56 l^j_67 cos θ6;   l²57 = x²57 − r5²
q5 = θ5 − φ5 − φ^{j5}_{4′5}
φa5 = atan2(l^j_67 sin θ6, x57 − l^j_67 cos θ6);  cos φb5 = r5 / x57;  φ5 = φa5 + φb5
h6^D = r5 − l^j_56 cos φ5
```
Note: V_GST is **not** a clean quadratic in q — the state switching makes it piecewise and intricate.
Code: `geometry/shared.py` (`GST_*` fields: `GST_h5_B`, `GST_phi_4prime_B`, `GST_x_4prime7`, `GST_h6_D`, …)
and `geometry/gst.py` (state selection, `GST_q4prime`, `GST_q4`, `GST_delta_L_s`).

### 4.3 DFT (eqs 30–31)
Notes' assumptions: no radial force on tendon catches; when taut always wrapped on both j5 and j6
(single configuration):
```
V_DFT = ½ K_DFT (lc5 + q5 r5 + l56 + q6 r6 + l6c − L0_DFT)²
q5 = θ5 − φc5 − φ^{j5}_{56},  φc5 = arcsin(r5 / l^j_c5),   lc5² = (l^j_c5)² − r5²*
q6 = θ6 − φ6c − φ^{j6}_{56},  φ6c = arcsin(r6 / l^j_6c),   l6c² = (l^j_6c)² − r6²*
```
\*The notes print `+ r²`; geometrically the tangent length is `√(d² − r²)`. Trust the code.
**Code divergence**: `geometry/dft.py` implements a full GST-style A/B/C/D state machine
(`DFT_h5_B`, `DFT_h6_D`, …) rather than the single-state assumption. Treat the code as the newer model.

### 4.4 EDT-1 (eqs 32–37) — states A (j5 engaged) / B (j5 off). No wrapping at j4 (θ4 hard limit).
```
V_EDT1 = ½ K (L_EDT1 − L0)²  if L_EDT1 ≥ L0 else 0
A:  L = lc5 + q5 r5 + l5c,   θ5 + θ̂5a + φ^{j5}_{c5} + q5 + φ45 = 2π
    x²c5 = (l^j_45)² + (l^j_c4)² − 2 l^j_45 l^j_c4 cos θ̂4;   x²c5 = lc5² + r5²;   φ45 = atan2(lc5, r5)
    l5c = l^j_5c cos φ5c,  φ5c = arcsin(r5 / l^j_5c)
B:  L = lcc
    φa4 = atan2(l^j_45 sin θ̂4, l^j_c4 − l^j_45 cos θ̂4);   θ̂5a = π − θ̂4 − φa4;   θ̂5b = θ̂5 − θ̂5a
    φb4 = atan2(l^j_5c sin θ̂5b, xc5 − l^j_5c cos θ̂5b)
    h5 = xc5 sin φb4;   l²cc = x²c5 + (l^j_5c)² − 2 xc5 l^j_5c cos θ̂5b
state = B if h5 > r5 else A
```
Code: `geometry/edt1.py`, `EDT1_*` fields in `shared.py`.

### 4.5 EDT-2 (eqs 38–62) — four states, same algorithm as GST
EDT-2 attaches to the same rod as EDT-1 but at a different point, so `l^j_c4` differs (same symbol in notes).
```
A: L = lc5 + q5 r5 + l56 + q6 r6 + l6c     (q5, lc5 as EDT-1 A with EDT-2's l^j_c4)
   θ6 + φ^{j5}_{66} + q6 + φ^{j6}_{c6} = 2π;   l6c = l^j_6c sin φ^{j5}_{66}
B: L = lc6 + q6 r6 + l6c       (geometry = GST state C flipped vertically, with complementary angles)
   x²64 = (l^j_45)² + (l^j_56)² − 2 l^j_45 l^j_56 cos θ̂5
   φa6 = atan2(l^j_45 sin θ̂5, l^j_56 − l^j_45 cos θ̂5);   θ̂4a = π − θ̂5 − φa6;  θ̂4b = θ̂4 − θ̂4a
   x²6c = x²64′ + (l^j_c4)² − 2 x64′ l^j_c4 cos θ̂4b;   φd6 = atan2(l^j_c4 sin θ̂4b, x64′ − l^j_c4 cos θ̂4b)
   l²c6 = x²6c − r6²;   φc6 from (lc6, r6);   φ6 = φa6 + φc6 + φd6;   θ6 = φ6 + q6 + φ^{j6}_{c6}
   h5^B = r6 − l^j_56 cos φ6;   h6^B = r6 − x64 cos(φc6 + φd6)
C: L = lcc                     (GST state C with zero upper pulley radius)
   (l^j_46)² = (l^j_45)² + (l^j_56)² − 2 l^j_45 l^j_56 cos θ5;   γ4 = atan2(l^j_56 sin θ5, l^j_45 − l^j_56 cos θ5)
   θ̃4 = θ̂4 + γ4;   x²c6 = (l^j_c4)² + (l^j_46)² − 2 l^j_c4 l^j_46 cos θ̃4
   φac = atan2(l^j_46 sin θ̃4, l^j_c4 − l^j_46 cos θ̃4);   θ̃6a = π − θ̃4 − φac;   θ̃6b = θ̃6 − θ̃6a
   l²cc = x²c6 + (l^j_6c)² − 2 xc6 l^j_6c cos θ̃6b;   φdc = atan2(l^j_6c sin θ̃6b, xc6 − l^j_6c cos θ̃6b);   φc = φac + φdc
   h4^C = l^j_4 sin φc;   h5^C = h4^C − h4^C sin γ4;   h6^C = xc6 sin φdc
D: L = lc5 + q5 r5 + l5c       (two mirrored GST-D geometries; reuse lc5, φ54 from EDT-1 A)
   x²56 = (l^j_56)² + (l^j_6c)² − 2 l^j_56 l^j_6c cos θ̂6;   l²5c = x²56 − r5²
   q5 = 2π − θ5 − φ54 − φ56,   φ54 = θ̃5a + φ45
   φa56 = atan2(l^j_6c sin θ̂6, x56 − l^j_6c cos θ̂6);   cos φb56 = r5 / x56;   φ56 = φa56 + φb56
   h6^D = r5 − l^j_56 cos φ56
```
Code: `geometry/edt2.py`, `EDT2_*` fields in `shared.py` (`EDT2_gamma_4`, `EDT2_thetatilde_*`, `EDT2_h6_D`, …).

## 5. Geometric constants (Appendix A)
`φ^{jα}_{αβ}` (angle at pulley α between radius-to-tangent-point and the α→β center line) and `l_αβ` are
constant over the gait and depend only on `r_α, r_β, l^j_αβ`:

- **Same-sided wrap**: `sin φ0 = (rβ − rα)/l^j_αβ`; `φ^{jα}_{αβ} = π/2 + φ0` (and `π/2 − φ0` at β); `l_αβ = l^j_αβ cos φ0`.
- **Opposite-sided (crossed) wrap**: `sin φ0 = (rβ + rα)/l^j_αβ`; `φ^{jα}_{αβ} = π/2 − φ0` (both ends); `l_αβ = l^j_αβ cos φ0`.

Code: `same_sided_wrap`, `opposite_sided_wrap` in `models/analytic/tendon_data.py` (precomputed into
`tendon_tangency_angles`, `tendon_section_lengths`). Raw parameters: `models/analytic/constants.py`,
`configs/legacy/isaac/*.yaml` (current setup: `configs/current/`), loaded via `IsaacNext: isaaclab/tendons/parameter_loader.py`.

## 6. Repo map

Profile names: `isaac` (was `default`), `hardware` (was `figure1`), `proposed` (was `j5_20mm`); each builds
`models/<name>.xml`. Validation now: `forrest-check-tendons` and `forrest-compare-tendons` (docs/testing.md).
The analytic model is imported from the sibling IsaacNext checkout (branch feature/full-model) via
`forrest_mujoco.tendons.analytic`; the old copy in `src/isaaclab` is gone.


| Concern | Location |
|---|---|
| Analytic model (torch, TorchScript) | `IsaacNext: isaaclab/tendons/models/analytic/` — `geometry/kinematics.py` (Isaac joint angles → θ, q, θ̂ with per-tendon offsets and `joint_directions`), `geometry/shared.py` (all auxiliary φ, x, h), `geometry/{gst,dft,kft,edt1,edt2}.py` (state selection + Δl), `spring_energy.py`, `analytic_energy_model.py`, `jit_model.py` |
| Same model in JAX | `IsaacNext: isaaclab/tendons/models/analytic_jax/` — must stay numerically identical to the torch version; mirror any change in both |
| Index constants | `models/analytic*/indices.py` (`I_THETA_*`, `I_Q_*`, `I_RADIUS_*`, `I_TENDON_SECTION_LENGTH_*`, `I_TENDON_TANGENCY_ANGLE_*`) |
| Torques into the sim | `IsaacNext: isaaclab/tendons/torque_mapper.py`, `manager.py`, `plugin/action_term.py` |
| Native MuJoCo tendons | `src/forrest_mujoco/tendons/builder.py (forrest-build-model)` → `models/hardware.xml` (recommended; `models/isaac.xml` = team `default` profile); runtime state switch `src/forrest_mujoco/sim/tendon_switch.py`; sim `forrest-sim`; full explanation `docs/native_tendons.md` |
| Parameter profiles | `configs/current/` (proposed robot, topic files), `configs/legacy/isaac/` (team), `configs/legacy/hardware/` (default + Figure-1 attachments + derived rest lengths); `forrest-derive-rest-lengths` |
| Start pose | `src/forrest_mujoco/sim/start_pose.py` (Isaac `init_state`: j5 −19.9°, j6 +25°, pantograph 0); keyframe `isaac_init` |
| Analytic sims | `forrest-compare-tendons` (torch, same robot as native), `analysis/simulate_jax.py` |
| Validation | `forrest-check-tendons` (static / dynamic / policy layers, pass/fail), `tests/test_tendons.py`, `analysis/plot_states.py` |

### Sign conventions in code (easy to get wrong)
- `delta_l` = `L0 − L` for KFT/DFT/EDT (`*_length − L_s`) and `L_SS − L0_S` style for GST. In all cases the
  tendon is **active when `delta_l ≤ 0`** (`spring_energy.py`), energy = `½ K delta_l²`.
- Plots/compare tools show **stretch = L − L0 = −delta_l** (+ taut, − slack).
- Native rest lengths are fitted so `L_mujoco(q) − L0 == −delta_analytic(q)`.

### Native MuJoCo realisation (how notes map to MJCF)
- Pulleys → wrap-only cylinders on joint axes; wrap side → `sidesite`; one-sided spring → tendon
  `stiffness` with dead-band `springlength="0 L0"`; plus `damping`.
- GST compound pulley at j4 (r4 = 0.10, r4′ = 0.05): eliminating the pulley angle gives
  `spring stretch = upper path + 2·lower path + const` → two-branch spatial tendon with `<pulley divisor="0.5"/>`.
- KFT winch can wind > 180°: split into linear `−r8·q8` (virtual spool slider tied by joint equality)
  + a bounded-wrap spatial tendon.
- GST and EDT-2 have three versions each (`<side>_<tendon>`, `_j5`, `_j6`) because MuJoCo needs a fixed
  via site between j5 and j6 (exact only in state A). Exactly one version carries spring/damping: wrapped
  if it touches both pulleys, else the **longer** of `_j5`/`_j6`. Switching happens at zero wrap angle,
  so length and moment arms stay continuous.

## 6b. Hardware geometry: pulleys are real parts, read them from the CAD
The pulleys exist on the robot and are in the leg meshes (`../humanoid_robot_models/forrest_urdf/meshes`,
full resolution; `meshes_decimated` is what the MJCF loads). **Never choose, tune or "dimension" a
pulley radius**. Measure it with `tools/measure_pulley_profiles.py (archived in git history)`, which cuts the STL with a half-plane
through the joint axis. A groove is a rectangular notch between flanges, and its bottom is the wrap radius.

| pulley (what it looks like) | mesh | measured groove radius | config (`default/base.yaml`) |
|---|---|---|---|
| j4 compound GST pulley: rotating profile with an **outer and an inner ring** (sectors, not full circles; outer ~−95…−25°, inner ~−95…+65° about the axis) | `main_gst_pully_assy_*` (own body, joint `r4p_intertarsal_pulley`) | outer **100.0 mm**, inner **50.0 mm** (3 mm grooves, 4 mm flanges) | `gst_4` 0.10, `gst_4prime` 0.05 ✔ |
| j5 lower pulley: **one ring** radius (two parallel 3 mm grooves side by side over part of the arc, one elsewhere) | `s34_foot_connector_assy_*` about `r5_metatarsophalangeal` | **40.0 mm** (flanges 44 mm) | `gst_5`, `dft_5`, `edt1_5`, `edt2_5` 0.04 ✔ (one shared radius is physically right) |
| j6 drum on the digit | `s45_digit_assy_*` about `r6_interphalangeal` | **10.0 mm** (flanges 13 mm) | `gst_6`, `dft_6`, `edt2_6` 0.01 ✔ |
| j8 KFT winch | `knee_motor_winch_big_motor_*` | semicircular channel, bottom 32.2 mm, rim 40 mm → cable centre ≈ 35–36 mm | `kft_8` 0.035 ✔ |
| j3 GST pulley | not identified in `outside_hip_v2_assy_axial_*` / `s12_front_assy_*` | – | `gst_3` 0.029 (unverified) |

The URDF has no tendons, springs or radii. Only the meshes carry the radii.

**GST anchors on the j4 pulley (Figure 1 of the notes + CAD; implemented 2026-11-15).** The GST is two cables
ending on the free-turning compound pulley (`*4p_intertarsal_pulley`). Each cable is anchored at the **2nd-to-last
bar** of its ring. The incoming cable (from hip/j3) is on the outer ring (r4 = 100 mm), on the middle of the three
outer bars. The outgoing cable (to j5/j6/toe) is on the inner ring (r4′ = 50 mm), on the 2nd bar from the inner
ring's free end. The two anchors are **72° apart**, not on one spoke. In the right pulley's world frame at r4p = 0:
outer sector −95…−23°, bars −92/**−57**/−25 (knob); inner sector −95…+65°, bars −92/−57/−25/**+15**/+58. In
Figure 1 (reference stance = Isaac start pose) both cables leave their anchors tangentially, with zero wrap.
Native model (`src/forrest_mujoco/tendons/builder.py (forrest-build-model)`, `pulley_anchors`, `add_pulley_lock`):
- Both ring cylinders sit on the pulley body, centred on its own joint axis. The anchor sites `*_gst_anchor_big/small`
  are the real bar points, detected from the mesh.
- The GST is still one spring tendon: upper branch → outer anchor, `<pulley divisor="0.5"/>`, inner anchor → toe.
- The pulley angle follows the inextensible lower cable through a fixed tendon `*_gst_pulley_lock`
  (`r4p − r4f + 0.8·r5 + 0.2·r6 = C`, coefficients = analytic dq4′/dq = r5/r4′, r6/r4′; exact in state A) held by
  a tendon equality. At the reference the inner wrap is 0 and the pulley angle is −3.7° (≈ CAD pose); the outer
  cable reaches its anchor 10° short of tangency, so it runs straight to it.
- **Any qpos written by hand must go through `native_tendons.apply_pulley_lock`.** `start_pose.isaac_init_qpos`,
  keyframes and the builder's sampling already do.
- The rest length is fitted only where both cables are on their rings. There, native = analytic (Isaac) to
  0.0–0.5 mm. Elsewhere a cable runs straight to its anchor (shorter lever) and native differs from analytic **by
  design** (about 40–60% of random poses; GST j4/j5 moment-arm rms "errors" of 20–25 mm in the build report).
  Not modelled: a cable running off a ring end (outer 38° beyond the anchor, inner 50°).
- Result: the stand test is unchanged (j5 still flips at ~0.2 s, GST state A 11% of the first second, verdict tipping
  at 2.0 s). The anchors do not cause or fix the j5 problem. MJWarp handles the equality (checked on the CPU device).

## 6c. Session history and open problems (keep up to date)
Carried over from the RL/porting sessions:
- **j5 snap-through at stance (main open problem).** At the start pose the GST torque on j5 (2 × r5 per
  newton of spring force, because the 2:1 j4 split doubles the lower-cable tension) beats the load moment
  (foot contact ≈ 0.09 m in front of j5) by ~1.3–1.75×. j5 flips to +20° right after touchdown, the GST sits
  in state B, and `the stand test (archived; tests/test_models.py::test_stands_for_half_a_second)` reports LEG COLLAPSE (state A ~4% of the first second).
- A 20 mm j5 radius (from scaled BirdBot table S2: GST 2.5 mm, DFT/EDT 5 mm at the bistable joint) made
  the leg hold. **It was reverted on 2026-11-15** because the CAD shows 40 mm. The `figure1` profile now
  inherits all radii from `default`, and the DFT rest length was re-derived (0.3030 m). Don't reintroduce
  radius tuning. Look for the cause in what is *not* measured from the CAD: tendon attachment points
  (the `figure1` ones were read off a drawing), which side of j5 is the stance stop, foot contact
  position, GST preload/rest length, the KFT/j3 path, or a sign/offset error in `kinematics.py`.
- **Isaac has the same j5 flip (checked 2026-11-15).** Isaac (`~/Documents/RoboTUM/IsaacNext`) uses the identical
  analytic tendon code and the same `default/base.yaml`, except `boom.lock_x_angle: true`. Its body-torque mapping
  (`tendons/torque_mapper.py`, ±τ about link +y, j3/j4 flipped because their axes are −y) equals −dE/dq in joint
  space, as in `forrest_mujoco/tendons/comparison.py`. Recreating Isaac's setup in MuJoCo (analytic model, `default`
  profile, planar boom with pitch locked, 5 ms step, tendon torque held 4 substeps) flips j5 at 0.01 s, as does
  every other variant (free base, 2 ms, `figure1`). Isaac's own zero-action run on the pod also sagged and fell
  at about 1.2–1.4 s, with the knees bending about 35° and r6 folding 144°. The cause is upstream, in the shared
  model or parameters, not in the MuJoCo port.
- Cable stiffness: DFT/EDT/KFT are 100 kN/m springs (300–500 kN/m commented out in the config; real cables are
  ≳1 MN/m). Stiffening them to 2 MN/m is stable at 2 ms but doesn't stop the flip. Neither does removing the 26 mm GST preload.
- Swing does reset j5 (a 0.6 rad forward hip swing brings it to −17°, GST in A), but j5 flips again within 0.4 s of landing.
- **BirdBot calibration applied to `figure1` (2026-11-15).** Paper Methods: GST "zero slack, legs in the air, all
  segments extended"; DFT "100 N just before j3 snap-through" on the standing robot, femur vertical; KFT slack
  removed with femur vertical; ETs set so ankle extension extends the digits. Hanging with the GST slack, the leg
  settles at the start pose, so `upper_gst` 0.56264 → 0.58861 would give 0 N there. **Applied (2026-11-15; briefly
  reverted to Isaac's 26 mm preload, then removed again on user request): `figure1` has `upper_gst` 0.58861.** KFT is
  exactly taut. The DFT rule can't be met because j5 is past snap-through on the GST alone, so the DFT stays
  exactly taut. `derive_rest_lengths.py --write` drops `upper_gst`: re-add it after running.
- **Balance (paper Eq. 1–4: GST/load = 1 at balanced and bistable joints, 0.5 at the distal joint) cannot be
  reached by any tension.** Measured on the boom with j5 held: j5 GST/load 1.3–2.6, j6 ≈ 0.95–1.0. j6 is free, so it
  rotates until GST·2r6 = F·d6, which pins F_GST to the load. Then j5's ratio ≈ (r5/r6)(d6/d5) = 4·d6/d5,
  independent of GST/DFT tension, cable length or Ks. Sweeps of GST cable −10…+80 mm and Ks ×0.25…×4 all flip j5
  within 0.25 s. Fixing it needs geometry: the r5/r6 ratio, the foot contact (d6/d5), or the digit reaching a flat-foot stop
  (BirdBot's underbalanced distal joint). Note j6 is limited to −45° in the MJCF but ±180° in urdfheim.
- BirdBot comparison (Sci. Robotics abg4055 + table S2, scale ×4.48): j4 2:1 split and KFT radius match.
  BirdBot's GST pulley at its bistable joint is half its DFT/EDT pulley, while Forrest's CAD has one 40 mm ring.
- Analytic DFT state B has a constant +15.7 mm length offset (jump at the A→B switch). The native model
  is continuous there. Reported, not patched.
- Native DFT now has three versions (wrapped, `_j5`, `_j6`) and is in `SWITCHED` in `src/forrest_mujoco/sim/tendon_switch.py`.
- URDF versions: urdfheim 2025-10-01 vs `forrest_isaac.urdf` (what MJCF uses) differ in knee (−70…+40° vs
  −90…+20°) and toe limits (±180° vs −45…+150°). The pantograph is fixed in urdfheim and a 0–7 cm slider
  held at 0 here. Hip and knee flexor share two motors via a differential on hardware, but are independent
  actuators in sim. Ask the hardware team which version is current.
- Still for the hardware team: j5 stance-stop side, current knee/toe limits, attachment points, j3 pulley.

## 6d. j5 design study and tools (2026-11-15)
- `configs/current` → `models/proposed.xml`: hardware model (`figure1`) with
  the j5 ring at 20 mm (mentor-approved design study; hardware/IsaacNext = 40 mm). It is now the **default** in
  `src/forrest_mujoco/sim/warp_sim.py` (RL env, stand test) and `forrest-sim`. The hardware model stays `*_figure1.xml`.
  Stand test with the j5 ring at 40 / 30 / 20 / 11 mm: GST state A in the first second 11 / 20 / 100 / 100 %. At 20 and
  11 mm, j5 holds −20° and the robot tips instead of collapsing.
- `scripts/tendon_playground.py (archived)`: viewer with the base pinned (`--air` to lift it) and a "tighten [mm]" slider per
  tendon and leg (±60 mm rest-length shift). Prints forces, stretch, states and passive joint angles.
- j6 is free (no actuator or spring, Isaac's 0.1 damping). In a policy rollout it moves −46…+156° (zero GST
  preload) or −30…+62° (26 mm preload). EDT-1 does not cross j6. EDT-1/EDT-2 are 55/42 mm slack at the start
  pose, so they are too long, not too short, and engage rarely (EDT-1 never in random poses).

## 7. Working rules for agents
1. Treat the code as ground truth and the notes as the derivation; when they disagree, report it rather
   than "fixing" code to match the notes.
2. Any change to analytic geometry must be applied to **both** `analytic/` and `analytic_jax/`, then
   re-validated with `forrest-check-tendons`. If it changes
   lengths, rebuild the native MJCF with `src/forrest_mujoco/tendons/builder.py (forrest-build-model)` and check its residual report.
3. Keep everything branch-free/vectorized (`torch.where`, `jnp.where`); TorchScript and `jax.jit` both
   depend on it. Use the existing safe helpers (`_safe_sqrt`, `_safe_acos`, `angle_from_sws`) — energies
   are differentiated, so NaN gradients at `sqrt(0)` / `acos(±1)` propagate into torques.
4. `atan2`-based auxiliary angles intentionally flip sign when the reference joint passes π (θ5, θ6, θ6b).
   Do not "normalise" these; cosine-law lengths are unaffected.
5. Run Python via the pixi env (`pixi run python …`) on GPU machines, or the CPU venv from the README
   (`requirements-cpu.txt`, run with `unset PYTHONPATH` if ROS is installed); scripts add `src/` to `sys.path`.

## 8. Known errata in the notes (v. 7 Nov 2026)
- Eq 31c/d: `l² = (l^j)² + r²` should be `(l^j)² − r²` (tangent length).
- Eq 47a and 55a read `cos φ = atan2(…)`; intended is `φ = atan2(…)` (or `cos φ = r/x`).
- Eq 49b is labelled `h6^C` but belongs to state B (`h6^B`).
- Algorithm 2 line 10 sets `V_GST = 0`; should be `V_EDT1 = 0`.
- State-D recap cites eq (62) for the GST condition; it should be (29).
- GST engagement condition in Algorithm 1 is written `L_S^R ≥ L_S^S` (rest ≥ stance spring length).
- In practice B and D are very short and GST is always slack in C; all four states are still modelled
  because the transition checks are needed anyway and B is what lets j6 disengage.
