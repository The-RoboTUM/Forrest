"""Loads a parameter profile (configs/<name>/*.yaml) into nested attribute dicts.

Used by: `sim/warp_sim.py` (actuator settings), `cli/train.py` (PPO settings), the tendon tools
(`load_tendons`), tests.
How: Resolves `includes` depth-first, then merges the YAML mappings key by key in IsaacNext's order.
The `tendons:` section is read by forrest_tendons instead (`load_tendons`), which checks it strictly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from forrest_mujoco.paths import repo_path

# IsaacNext's file order first (their profiles override in that order), then any other topic file.
PROFILE_FILES = ("base.yaml", "train.yaml", "run.yaml", "recording.yaml", "agent.yaml")
TRAINING_PRESET = "training.yaml"  # a training run, not robot parameters; read by forrest-train only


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


def _merge(target: dict, values: dict) -> None:
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = value


def _files(path: Path) -> list[Path]:
    if path.is_dir():
        files = [path / name for name in PROFILE_FILES if (path / name).exists()]
        files += sorted(p for p in path.glob("*.yaml") if p.name not in PROFILE_FILES + (TRAINING_PRESET,))
        if not files:
            raise FileNotFoundError(f"profile folder contains no YAML files: {path}")
        return files
    return [path]


def _load_file(path: Path, visited: set[Path]) -> list[dict]:
    path = path.resolve()
    # Shared by all includes of one file, so a diamond include also counts as cyclic (as in IsaacNext).
    if path in visited:
        raise ValueError(f"cyclic 'includes' in {path}")
    visited.add(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    includes = data.pop("includes", [])
    includes = [includes] if isinstance(includes, str) else includes
    out = []
    for inc in includes:
        inc_path = Path(inc).expanduser()
        if not inc_path.is_absolute():
            inc_path = path.parent / inc_path
        for f in _files(inc_path):
            out.extend(_load_file(f, visited))
    out.append(data)
    return out


# Unlike IsaacNext's loader, unknown keys are accepted; a missing key fails only when read.
def load_profile(path: str | Path) -> Section:
    merged: dict = {}
    for f in _files(repo_path(path)):
        for part in _load_file(f, set()):
            _merge(merged, part)
    return _wrap(merged)


def load_tendons(path: str | Path):
    """The profile's `tendons:` section as forrest_tendons.TendonParameters (typed; unknown keys raise)."""
    from forrest_tendons import load_tendon_parameters

    return load_tendon_parameters(repo_path(path))
