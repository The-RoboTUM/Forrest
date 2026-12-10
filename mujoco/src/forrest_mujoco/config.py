"""Loads a parameter profile (configs/<name>/*.yaml) into nested attribute dicts.

Used by: `sim/warp_sim.py` (actuator settings), `cli/train.py` (PPO settings), the tendon tools
(`load_tendons`), tests.
How: `forrest_core.yamlio` resolves `includes` depth-first and merges the YAML mappings key by key in IsaacNext's order.
The `tendons:` section is read by forrest_tendons instead (`load_tendons`), which checks it strictly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from forrest_core.yamlio import load_merged

from forrest_mujoco.paths import repo_path


class Section(dict):
    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"profile has no entry '{key}'") from None


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Section({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


# Unlike IsaacNext's loader, unknown keys are accepted; a missing key fails only when read.
def load_profile(path: str | Path) -> Section:
    return _wrap(load_merged(repo_path(path)))


def load_tendons(path: str | Path):
    """The profile's `tendons:` section as forrest_tendons.TendonParameters (typed; unknown keys raise)."""
    from forrest_tendons import load_tendon_parameters

    return load_tendon_parameters(repo_path(path))
