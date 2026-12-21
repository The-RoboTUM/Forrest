"""Where the playground's ground truth comes from. This is the only module that knows source paths.

Everything the website shows about the robot is read from one pinned source, the Forrest research workspace
(git submodule `sources/forrest`, BambooTheBear/Forrest), which itself pins the simulator
(`sources/forrest/forrest-mujoco`, The-RoboTUM/forrest-mujoco):

    forrest-mujoco   models/*.xml, configs/ (profile), src/forrest_mujoco (WarpSim, hardware_v1 motors, tendon switch,
                     start pose)
    Forrest          experiments/humanoid_robot_models/.../meshes_decimated (CAD meshes, Git LFS),
                     experiments/hwv1_motion_prior (gaits.py tables, keyframes.py player, run_kf.py conventions,
                     runs/policy_probe frozen-policy rollouts, Git LFS)

To develop against a local checkout instead of the submodule, set FORREST_SOURCE=/path/to/Forrest; the bundle
manifest then records that path, its commits and whether it had uncommitted changes.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUNDLE = REPO / "bundle"


@dataclass(frozen=True)
class Sources:
    forrest: Path

    @property
    def sim(self) -> Path:
        return self.forrest / "forrest-mujoco"

    @property
    def meshes(self) -> Path:
        return self.forrest / "experiments/humanoid_robot_models/forrest_urdf/meshes_decimated"

    @property
    def research(self) -> Path:
        return self.forrest / "experiments/hwv1_motion_prior"

    @property
    def rollouts(self) -> Path:
        return self.research / "runs/policy_probe"

    def model(self, name: str) -> Path:
        return self.sim / "models" / f"{name}.xml"

    def profile(self, name: str) -> Path:
        return self.sim / "configs" / PROFILES[name]


# model file name -> parameter profile folder inside forrest-mujoco/configs (forrest_mujoco.paths.PROFILE_DIRS)
PROFILES = {"proposed": "current", "hardware": "legacy/hardware", "proposed_sym": "current"}


def locate() -> Sources:
    env = os.environ.get("FORREST_SOURCE")
    src = Sources(Path(env).resolve() if env else REPO / "sources" / "forrest")
    problems = []
    for what, p in [("simulator (forrest-mujoco)", src.sim / "src" / "forrest_mujoco"), ("meshes", src.meshes),
                    ("research code", src.research / "gaits.py")]:
        if not p.exists():
            problems.append(f"missing {what}: {p}")
    if src.meshes.exists():
        probe = next(src.meshes.glob("*.stl"), None)
        if probe is not None and probe.stat().st_size < 1000 and probe.read_bytes().startswith(b"version https://git-lfs"):
            problems.append(f"meshes are Git LFS pointers, not files: run `git -C {src.forrest} lfs pull` (see README)")
    if problems:
        sys.exit("Sources are not ready:\n  " + "\n  ".join(problems) + "\nSee README, 'Updating the data'.")
    return src


def use_imports(src: Sources) -> None:
    """Make forrest_mujoco and the research modules importable, exactly as the source workspace does."""
    for p in (src.sim / "src", src.research):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    os.environ.setdefault("FORREST_ROBOT_MODELS", str(src.forrest / "humanoid_robot_models"))


def _git(path: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=True).stdout.strip()


def describe(src: Sources) -> dict:
    """Commits of every source repository, and whether its working tree had changes."""
    out = {"mode": "override FORREST_SOURCE" if os.environ.get("FORREST_SOURCE") else "submodule sources/forrest"}
    for name, path in (("forrest", src.forrest), ("forrest-mujoco", src.sim)):
        try:
            out[name] = {"commit": _git(path, "rev-parse", "HEAD"),
                         "dirty": bool(_git(path, "status", "--porcelain", "--untracked-files=no")),
                         "url": _git(path, "remote", "get-url", "origin")}
        except (subprocess.CalledProcessError, FileNotFoundError):
            out[name] = {"commit": None, "dirty": None, "url": None}
    return out


def pinned() -> dict:
    """Commits this repository pins (what a clean bundle must have been built from)."""
    out = {}
    try:
        out["forrest"] = _git(REPO, "ls-tree", "HEAD", "sources/forrest").split()[2]
    except (subprocess.CalledProcessError, IndexError):
        out["forrest"] = None
    try:
        out["forrest-mujoco"] = _git(REPO / "sources/forrest", "ls-tree", "HEAD", "forrest-mujoco").split()[2]
    except (subprocess.CalledProcessError, IndexError, FileNotFoundError):
        out["forrest-mujoco"] = None  # submodule not checked out: only the outer pin can be checked
    return out
