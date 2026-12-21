"""Config diffing."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any


def diff_configs(a: Any, b: Any, prefix: str = "") -> list[tuple[str, Any, Any]]:
    """Return list of `(dotted_path, val_a, val_b)` where two configs/dicts differ."""
    if is_dataclass(a) and not isinstance(a, type):
        a = asdict(a)
    if is_dataclass(b) and not isinstance(b, type):
        b = asdict(b)
    if isinstance(a, dict) and isinstance(b, dict):
        diffs: list[tuple[str, Any, Any]] = []
        for k in sorted(set(a) | set(b)):
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in a:
                diffs.append((p, "<missing>", b[k]))
            elif k not in b:
                diffs.append((p, a[k], "<missing>"))
            else:
                diffs.extend(diff_configs(a[k], b[k], p))
        return diffs
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and list(a) == list(b):
        return []
    if a != b:
        return [(prefix, a, b)]
    return []
