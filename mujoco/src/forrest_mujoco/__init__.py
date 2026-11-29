"""Forrest biped in MuJoCo: native tendon model and GPU reinforcement learning.

Used by: Installed with `pip install -e .`; the forrest-* commands live in `cli/` and `tendons/`.
How: Subpackages: `sim` (simulation), `rl` (locomotion task), `tendons` (model builder and checks), `cli` (commands).
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("forrest-mujoco")
except PackageNotFoundError:
    __version__ = "0.0.0"
