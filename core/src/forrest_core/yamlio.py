"""YAML reading for parameter folders (`includes`, key-by-key merge) and strict dataclass (de)serialization.

Used by: `spec.ModelSpec`, `versioning`, `forrest_mujoco.config` / `forrest_mujoco.cfg`.
How: Folders are merged file by file in IsaacNext's order; dataclasses are rebuilt from plain dicts and unknown keys raise.
"""

from __future__ import annotations

from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

# IsaacNext's file order first (their profiles override in that order), then any other topic file.
PROFILE_FILES = ("base.yaml", "train.yaml", "run.yaml", "recording.yaml", "agent.yaml")
TRAINING_PRESET = "training.yaml"  # a training run, not robot parameters; read by forrest-train only


def merge(target: dict, values: dict) -> None:
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value


def yaml_files(path: Path) -> list[Path]:
    if path.is_dir():
        files = [path / name for name in PROFILE_FILES if (path / name).exists()]
        files += sorted(p for p in path.glob("*.yaml") if p.name not in PROFILE_FILES + (TRAINING_PRESET,))
        if not files:
            raise FileNotFoundError(f"profile folder contains no YAML files: {path}")
        return files
    return [path]


def load_file(path: Path, visited: set[Path]) -> list[dict]:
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
        for f in yaml_files(inc_path):
            out.extend(load_file(f, visited))
    out.append(data)
    return out


def load_merged(path: Path) -> dict[str, Any]:
    """All YAML files of a folder (or one file), `includes` resolved, merged key by key."""
    merged: dict[str, Any] = {}
    for f in yaml_files(path):
        for part in load_file(f, set()):
            merge(merged, part)
    return merged


def to_plain(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_plain(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    return obj


def _unwrap_optional(tp: Any) -> Any:
    origin = get_origin(tp)
    if origin is Union or str(origin) == "types.UnionType":
        args = [a for a in get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return tp


def _coerce(value: Any, tp: Any, path: str) -> Any:
    if value is None:
        return None
    tp = _unwrap_optional(tp)
    if is_dataclass(tp) and isinstance(tp, type):
        if not isinstance(value, dict):
            raise ValueError(f"{path}: expected mapping for {tp.__name__}, got {type(value).__name__}")
        return from_dict(tp, value, path)
    origin = get_origin(tp)
    if (tp is tuple or origin is tuple) and isinstance(value, (list, tuple)):
        args = get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(v, args[0], f"{path}[{i}]") for i, v in enumerate(value))
        if args and len(args) == len(value):
            return tuple(_coerce(v, a, f"{path}[{i}]") for i, (v, a) in enumerate(zip(value, args)))
        return tuple(value)
    if origin is list and isinstance(value, list):
        args = get_args(tp)
        if args:
            return [_coerce(v, args[0], f"{path}[{i}]") for i, v in enumerate(value)]
        return list(value)
    if origin is dict and isinstance(value, dict):
        args = get_args(tp)
        if len(args) == 2:
            return {k: _coerce(v, args[1], f"{path}.{k}") for k, v in value.items()}
        return dict(value)
    return value


def from_dict(cls: type, data: dict[str, Any], path: str = "") -> Any:
    """Build dataclass `cls` from a plain dict; unknown keys raise ValueError."""
    hints = get_type_hints(cls)
    valid = {f.name for f in fields(cls)}
    unknown = set(data.keys()) - valid
    if unknown:
        loc = f" in {path}" if path else ""
        raise ValueError(f"Unknown keys{loc}: {sorted(unknown)}")
    kwargs = {}
    for f in fields(cls):
        if f.name in data:
            sub_path = f"{path}.{f.name}" if path else f.name
            kwargs[f.name] = _coerce(data[f.name], hints.get(f.name, Any), sub_path)
    return cls(**kwargs)


def coerce(value: Any, tp: Any, path: str) -> Any:
    return _coerce(value, tp, path)


def to_yaml(cfg: Any) -> str:
    """Serialize a config dataclass to canonical YAML (no python-specific tags)."""
    return yaml.safe_dump(to_plain(cfg), sort_keys=False)


def from_yaml(raw: str | Path, cls: type) -> Any:
    """Parse YAML text or file into `cls` strictly (unknown keys raise ValueError)."""
    text = raw.read_text(encoding="utf-8") if isinstance(raw, Path) else raw
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at root, got {type(data).__name__}")
    return from_dict(cls, data)
