"""Where the shared folders of the Forrest repository are: ground-truth models and the policy hand-off folder.

Used by: every package. Folders are derived from this file's location (editable install, `pip install -e core`).
"""

from __future__ import annotations

import json
from pathlib import Path

FORREST_ROOT = Path(__file__).resolve().parents[3]
MODELS_ROOT = FORREST_ROOT / "models"
POLICIES_ROOT = FORREST_ROOT / "policies"
DEFAULT_MODEL_VERSION = "v1"


def _discover_models() -> dict[str, Path]:
    """`models/v1`, `models/v2`, ...: every folder named `v<N>` is a ground-truth model version."""
    if not MODELS_ROOT.is_dir():
        return {}
    return {
        p.name: p for p in sorted(MODELS_ROOT.iterdir()) if p.is_dir() and p.name[:1] == "v" and p.name[1:].isdigit()
    }


MODEL_DIRS = _discover_models()


def find_policy(name: str | Path) -> Path | None:
    """Resolve a policy folder: an existing path, a folder name in `policies/`, or a policy's short name.

    `robust_v1` finds `policies/<author>_robust_v1_<dd_mm_yyyy>/` (matched on the folder name or on the `name`
    in its `params/manifest.json`). Returns None if nothing matches.
    """
    p = Path(str(name)).expanduser()
    if p.exists():
        return p.resolve()
    if not POLICIES_ROOT.is_dir():
        return None
    key = p.name
    folders = sorted(d for d in POLICIES_ROOT.iterdir() if d.is_dir())
    for d in folders:
        if d.name == key:
            return d
    for d in folders:
        manifest = d / "params" / "manifest.json"
        if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("name") == key:
            return d
    return None
