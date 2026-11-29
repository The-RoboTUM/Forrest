# models — robot description files

The one copy of the robot description used by every team: URDF (Isaac), MJCF (MuJoCo) and meshes.

### complex model
- last updated:

### simple model
- last updated:

---

## Layout

```
complex/
  urdf/
    forrest_isaac.urdf            URDF; intentionally spec-violating (see below). Meshes: ../meshes
    forrest_isaac_materials.csv   material assignments per link
  mjcf/
    forrest_isaac.xml             MJCF robot, meshdir ../meshes_decimated
    scene_forrest_isaac.xml       MuJoCo scene: includes forrest_isaac.xml, floor, lighting, 'stance' keyframe.
                                  Input of forrest-build-model, which adds the native tendons (mujoco/models/*.xml)
    forrest_isaac_isaac.xml       MJCF variant for Isaac's MJCF importer, meshdir ../meshes
  meshes/                         full-resolution STL (tracked)
  meshes_decimated/               generated, not tracked (see Setup)
simple/
```

The URDF and the MJCF come from `humanoid_robot_models` @ `6881f71` (the URDF there is byte-identical apart from
Windows line endings). Isaac's `MjcfConverter` settings (`forrest_isaac/config.yaml`) are generated Isaac output
with machine-specific paths and belong to `isaac/`.

## Setup: generate the decimated meshes

MuJoCo's STL decoder refuses meshes above **200 000 faces**, and 7 of the 23 meshes exceed that. The MJCF therefore
points at `meshes_decimated/`, which is generated once after cloning:

```bash
forrest-decimate-meshes models/complex/meshes models/complex/meshes_decimated   # from mujoco/ ([mesh] extra), ~20 s
```

Each oversized mesh is halved (repeatedly if needed), the other 16 are copied unchanged. The result is
deterministic: two runs give identical triangles. Only the 80-byte STL header differs (it holds a timestamp).

| mesh | full | decimated |
|---|---:|---:|
| `base_assy_v2_1.stl` | 395 652 | 197 826 |
| `differential_cage_assy_small_motor_1.stl` | 358 274 | 179 136 |
| `differential_cage_assy_small_motor_2.stl` | 358 274 | 179 136 |
| `outside_hip_v2_assy_axial_1.stl` | 331 206 | 165 602 |
| `outside_hip_v2_assy_axial_left_1.stl` | 331 198 | 165 598 |
| `s23_assy_1.stl` | 313 510 | 156 754 |
| `s23_assy_2.stl` | 313 942 | 156 970 |
| *(16 others)* | ≤ 161 098 | unchanged |

## Why the URDF and the MJCF differ

The two files are **not** redundant copies, and the URDF is **not** broken by accident. They describe the same
robot but encode its closed-loop kinematics in two incompatible ways.

### The mechanism

Each leg contains a **closed-loop four-bar linkage** (the pantograph). Starting from the hip, two chains leave the
same link and rejoin at the far end:

```
outside_hip_v2_assy_axial_1                     <- shared base ("ground" bar)
├── r3b_femorotibial_back (revolute)
│     └── s12p_pantograph_spring_assy_top_1
│           └── rp1_pantograph (prismatic)       <- sprung side of the linkage
│                 └── s12p_pantograph_spring_assy_bot_1  ─┐
│                                                         │  loop closes here
└── r3f_femorotibial_front (revolute)                      │
      └── s12_front_assy_1                                 │
            └── r4f_intertarsal_front (revolute)           │
                  └── s23_assy_1  ─────────────────────────┘
```

### MuJoCo: an explicit constraint

MJCF keeps a strict body tree and closes the loop with an equality constraint in `forrest_isaac.xml`:

```xml
<equality>
  <connect name="close_s23_assy_1_virtual"
    site1="s12p_pantograph_spring_assy_bot_1_s23_assy_1_virtual_site1"
    site2="s23_assy_1_s23_assy_1_virtual_site2" />
  <!-- ... and the same for the left leg -->
</equality>
```

### URDF/Isaac: a deliberately malformed tree

URDF has no equality constraints; it assumes every link has exactly one parent. So `forrest_isaac.urdf` adds a
virtual link per leg with **two parents**, closing the loop through the tree itself:

```
s23_assy_1_virtual
  ├── parent s12p_pantograph_spring_assy_bot_1   via r4b_intertarsal_back
  └── parent s23_assy_1                          via virtual_s23_assy_1_anchor
```

This violates the URDF specification and strict parsers reject it, but Isaac's URDF importer handles it better
than any spec-compliant workaround.

| | `forrest_isaac.urdf` | `forrest_isaac.xml` (MJCF) |
|---|---|---|
| links / bodies | 25 | 23 |
| joints | 26 | 22 |
| extra links | `s23_assy_1_virtual`, `s23_assy_2_virtual` | — |
| extra joints | `r4b_intertarsal_back`, `l4b_intertarsal_back`, `virtual_s23_assy_1_anchor`, `virtual_s23_assy_2_anchor` | — |
| loop closure | double-parent virtual link | 2 × `equality/connect` |

> **Do not "fix" the double parents in the URDF.** Removing them silently opens the kinematic loop and the leg
> comes apart. If you change the linkage geometry, update **both** files (the URDF joints above and the MJCF
> constraint sites), then rebuild the MuJoCo models (`forrest-build-model`), or the two simulators will no longer
> agree.

## Isaac Sim USD

USD files are generated from the MJCF by Isaac Lab's `MjcfConverter` and are not tracked (`*_base.usd` is
145–231 MB, over GitHub's 100 MB file limit; `*.usd*` is in `.gitignore`).
