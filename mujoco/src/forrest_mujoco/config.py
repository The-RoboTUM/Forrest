"""Parameter profiles (``configs/<name>/*.yaml``).

A profile is a folder with any of ``base.yaml``, ``train.yaml``, ``run.yaml``, ``recording.yaml`` and
``agent.yaml``. A file may start with ``includes: <path>`` (a file, a folder or a list); included files are
loaded first and later values override earlier ones, key by key. This is the same format and merge rule as
IsaacNext's ``isaaclab.tendons.parameter_loader``, so profiles can be shared between the two projects, but this
loader has no dependency on Isaac Lab.

    >>> p = load_profile("configs/proposed")
    >>> p.actuation.knee_flex.effort_limit_sim
    140.0
    >>> p.tendons.baseline.stiffness.gst
    38100.0
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from forrest_mujoco.paths import repo_path

PROFILE_FILES = ("base.yaml", "train.yaml", "run.yaml", "recording.yaml", "agent.yaml")


class Section(dict):
    """A dict whose keys can also be read as attributes (``p.actuation.hip_swing.stiffness``)."""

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
        if not files:
            raise FileNotFoundError(f"profile folder contains none of {PROFILE_FILES}: {path}")
        return files
    return [path]


def _load_file(path: Path, visited: set[Path]) -> list[dict]:
    path = path.resolve()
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


def load_profile(path: str | Path) -> Section:
    """Merged contents of a profile folder (or a single YAML file), with ``includes`` resolved.

    Sections are read as attributes: ``profile.actuation``, ``profile.tendons``, ``profile.agent`` ...
    """
    merged: dict = {}
    for f in _files(repo_path(path)):
        for part in _load_file(f, set()):
            _merge(merged, part)
    return _wrap(merged)
