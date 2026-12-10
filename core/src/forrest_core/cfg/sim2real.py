"""Sim2real parameter distributions dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any


@dataclass
class Sim2RealCfg:
    """Domain randomization / SysID parameter distributions (from sim2real.yaml)."""

    motors: dict[str, Any] = field(default_factory=dict)
    joints: dict[str, Any] = field(default_factory=dict)
    tendons: dict[str, Any] = field(default_factory=dict)
    contact: dict[str, Any] = field(default_factory=dict)
    body: dict[str, Any] = field(default_factory=dict)
    sensors: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_profile_dict(cls, data: dict[str, Any]) -> Sim2RealCfg:
        """Build from a merged profile dictionary (`sim2real:` section)."""
        s2r = data.get("sim2real", {})
        if not s2r:
            return cls()
        valid = {f.name for f in fields(cls)}
        unknown = set(s2r.keys()) - valid
        if unknown:
            raise ValueError(f"Unknown keys in sim2real: {sorted(unknown)}")
        return cls(**{k: dict(v) for k, v in s2r.items()})
