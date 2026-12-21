"""Checks out the pinned sources the adapter reads (only needed to rebuild the bundle, not to run the website).

    python adapter/fetch_sources.py

1. `sources/forrest` (BambooTheBear/Forrest) at the commit this repository pins, without downloading its
   Git LFS files;
2. its `forrest-mujoco` submodule (The-RoboTUM/forrest-mujoco) at the commit Forrest pins;
3. only the Git LFS files the adapter reads (LFS_INCLUDE below, about 110 MB).

Needs read access to both private repositories. If you reach GitHub through an SSH host alias, set it once for
this repository, e.g. `git config url.git@github-bamboo:.insteadof https://github.com/`; it is passed on to the
nested clones.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import REPO  # noqa: E402

# Git LFS files inside sources/forrest that the adapter reads
LFS_INCLUDE = [
    "experiments/humanoid_robot_models/forrest_urdf/meshes_decimated/*",  # CAD meshes (visual + foot collision)
    "experiments/hwv1_motion_prior/runs/policy_probe/*",                  # frozen-policy rollouts -> recordings
    "experiments/spike1_video_cpg/A_video_shape_reference.csv",           # read by gaits.py
    "experiments/hwv1_motion_prior/runs/kf/cpg_v1_keys.json",             # read by gaits.py
]


def run(*args: str, cwd: Path = REPO, env: dict | None = None) -> None:
    print("+", " ".join(args))
    subprocess.run(args, cwd=cwd, check=True, env={**os.environ, **(env or {})})


def main() -> None:
    # pass this repository's url rewrites (e.g. an SSH alias) on to the nested clones
    cfg = subprocess.run(["git", "-C", str(REPO), "config", "--get-regexp", r"^url\..*\.insteadof$"],
                         capture_output=True, text=True).stdout.split("\n")
    passthrough = []
    for line in filter(None, cfg):
        key, val = line.split(" ", 1)
        passthrough += ["-c", f"{key}={val}"]
    no_lfs = {"GIT_LFS_SKIP_SMUDGE": "1"}
    run("git", *passthrough, "submodule", "update", "--init", "sources/forrest", env=no_lfs)
    forrest = REPO / "sources" / "forrest"
    run("git", *passthrough, "submodule", "update", "--init", "forrest-mujoco", cwd=forrest, env=no_lfs)
    run("git", *passthrough, "lfs", "pull", "--include", ",".join(LFS_INCLUDE), cwd=forrest)
    print("Sources ready. Build the bundle with: python adapter/build_bundle.py")


if __name__ == "__main__":
    main()
