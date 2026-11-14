---
name: forrest-tendon-model
description: Physics and geometry of Forrest's leg tendon network (KFT, GST, DFT, EDT-1, EDT-2): elastic potential energies, engagement states A–D, h-distance switching conditions, wrapping angles, and pulley-pair geometric constants. Use when reading, debugging, extending or validating the analytic tendon model (src/isaaclab/tendons/models/analytic, analytic_jax), the native MuJoCo tendons (tools/build_native_tendons.py, scripts/native_tendons.py, models/scene_forrest_native_tendons.xml), or comparing the two.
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
  to `qfrc_applied` (see `scripts/simulate_analytic.py`, `scripts/simulate_jax.py`).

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
`src/configs/forrest/default/*.yaml`, loaded via `src/isaaclab/tendons/parameter_loader.py`.

## 6. Repo map

| Concern | Location |
|---|---|
| Analytic model (torch, TorchScript) | `src/isaaclab/tendons/models/analytic/` — `geometry/kinematics.py` (Isaac joint angles → θ, q, θ̂ with per-tendon offsets and `joint_directions`), `geometry/shared.py` (all auxiliary φ, x, h), `geometry/{gst,dft,kft,edt1,edt2}.py` (state selection + Δl), `spring_energy.py`, `analytic_energy_model.py`, `jit_model.py` |
| Same model in JAX | `src/isaaclab/tendons/models/analytic_jax/` — must stay numerically identical to the torch version; mirror any change in both |
| Index constants | `models/analytic*/indices.py` (`I_THETA_*`, `I_Q_*`, `I_RADIUS_*`, `I_TENDON_SECTION_LENGTH_*`, `I_TENDON_TANGENCY_ANGLE_*`) |
| Torques into the sim | `src/isaaclab/tendons/torque_mapper.py`, `manager.py`, `plugin/action_term.py` |
| Native MuJoCo tendons | `tools/build_native_tendons.py` → `models/scene_forrest_native_tendons.xml`; runtime state switch `scripts/native_tendons.py`; sim `scripts/simulate.py` |
| Analytic sims | `scripts/simulate_analytic.py` (torch), `scripts/simulate_jax.py` |
| Validation | `tools/compare_tendon_dynamics.py`, `tools/plot_tendon_comparison.py`, `tools/plot_tendon_states.py`, `scripts/compare_live.py`, `scripts/plot_states.py` |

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

## 7. Working rules for agents
1. Treat the code as ground truth and the notes as the derivation; when they disagree, report it rather
   than "fixing" code to match the notes.
2. Any change to analytic geometry must be applied to **both** `analytic/` and `analytic_jax/`, then
   re-validated with `tools/compare_tendon_dynamics.py` / `tools/plot_tendon_comparison.py`. If it changes
   lengths, rebuild the native MJCF with `tools/build_native_tendons.py` and check its residual report.
3. Keep everything branch-free/vectorized (`torch.where`, `jnp.where`); TorchScript and `jax.jit` both
   depend on it. Use the existing safe helpers (`_safe_sqrt`, `_safe_acos`, `angle_from_sws`) — energies
   are differentiated, so NaN gradients at `sqrt(0)` / `acos(±1)` propagate into torques.
4. `atan2`-based auxiliary angles intentionally flip sign when the reference joint passes π (θ5, θ6, θ6b).
   Do not "normalise" these; cosine-law lengths are unaffected.
5. Run Python via the pixi env (`pixi run python …`); scripts add `src/` to `sys.path` themselves.

## 8. Known errata in the notes (v. 7 Nov 2026)
- Eq 31c/d: `l² = (l^j)² + r²` should be `(l^j)² − r²` (tangent length).
- Eq 47a and 55a read `cos φ = atan2(…)`; intended is `φ = atan2(…)` (or `cos φ = r/x`).
- Eq 49b is labelled `h6^C` but belongs to state B (`h6^B`).
- Algorithm 2 line 10 sets `V_GST = 0`; should be `V_EDT1 = 0`.
- State-D recap cites eq (62) for the GST condition; it should be (29).
- GST engagement condition in Algorithm 1 is written `L_S^R ≥ L_S^S` (rest ≥ stance spring length).
- In practice B and D are very short and GST is always slack in C; all four states are still modelled
  because the transition checks are needed anyway and B is what lets j6 disengage.
