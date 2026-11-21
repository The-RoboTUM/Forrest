"""Forrest biped (RoboTUM) in MuJoCo: native tendon model and GPU reinforcement learning on MuJoCo Warp.

Subpackages: ``sim`` (simulation), ``rl`` (locomotion task), ``tendons`` (model builder and validation against
the analytic tendon model), ``cli`` (the forrest-* commands). See docs/architecture.md.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("forrest-mujoco")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0"
