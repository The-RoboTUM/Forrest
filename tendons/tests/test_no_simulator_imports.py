"""forrest_tendons must stay importable without any simulator installed.

Imports every module in a fresh interpreter in which the simulator packages cannot be imported, so this
fails even on a machine that has Isaac Lab or MuJoCo installed.
"""

from __future__ import annotations

import subprocess
import sys

FORBIDDEN = ("isaaclab", "isaacsim", "omni", "pxr", "carb", "warp", "mujoco", "mujoco_warp", "mjx", "jax")

SCRIPT = f"""
import importlib, importlib.abc, pkgutil, sys

FORBIDDEN = {FORBIDDEN!r}

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in FORBIDDEN:
            raise ImportError(f"forrest_tendons imported simulator package {{name!r}}")
        return None

sys.meta_path.insert(0, Block())
import forrest_tendons

optional = {{"matplotlib"}}  # the [viz] extra
skipped = []
for info in pkgutil.walk_packages(forrest_tendons.__path__, "forrest_tendons."):
    try:
        importlib.import_module(info.name)
    except ModuleNotFoundError as e:
        if e.name.split(".")[0] in optional:
            skipped.append(info.name)
        else:
            raise
for name in forrest_tendons.__all__:
    getattr(forrest_tendons, name)
print("skipped (optional dependency missing):", skipped)
"""


def test_no_simulator_imports():
    r = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
