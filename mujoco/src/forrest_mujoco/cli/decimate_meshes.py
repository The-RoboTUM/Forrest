"""Create the MuJoCo-safe mesh set (meshes_decimated/) from the full-resolution Forrest STLs.

Used by: `forrest-decimate-meshes`, once when setting up the meshes.

MuJoCo refuses binary STLs with more than 200 000 faces. This halves every mesh above that limit
(repeatedly if needed) with fast-simplification and copies the others unchanged -- the same result as
humanoid_robot_models/scripts/decimate_meshes.py, but without Blender.

Usage:
    forrest-decimate-meshes            # models/complex/meshes -> models/complex/meshes_decimated
    forrest-decimate-meshes SRC DST
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import fast_simplification
import numpy as np
from stl import mesh as stlmesh

from forrest_mujoco.paths import ROBOT_MESHES, ROBOT_MESHES_DECIMATED

MUJOCO_FACE_LIMIT = 200_000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, nargs="?", default=ROBOT_MESHES, help="directory with the full-resolution STLs")
    ap.add_argument(
        "dst", type=Path, nargs="?", default=ROBOT_MESHES_DECIMATED, help="output directory (created if missing)"
    )
    args = ap.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(args.src.glob("*.stl")):
        m = stlmesh.Mesh.from_file(str(f))
        n = len(m.vectors)
        if n <= MUJOCO_FACE_LIMIT:
            shutil.copy(f, args.dst / f.name)
            continue
        verts, inv = np.unique(m.vectors.reshape(-1, 3), axis=0, return_inverse=True)
        faces = inv.reshape(-1, 3)
        while len(faces) > MUJOCO_FACE_LIMIT:
            verts, faces = fast_simplification.simplify(
                verts.astype(np.float32), faces.astype(np.int32), target_reduction=0.5
            )
        out = stlmesh.Mesh(np.zeros(len(faces), dtype=stlmesh.Mesh.dtype))
        out.vectors = verts[faces]
        out.save(str(args.dst / f.name))
        print(f"{f.name}: {n} -> {len(faces)} faces")


if __name__ == "__main__":
    main()
