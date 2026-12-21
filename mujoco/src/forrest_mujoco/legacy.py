"""Backfilling the bundle (`params/`, `manifest.json`) of policies trained before versioning existed.

Used by: `forrest-sim-version stamp`. Delete this module once no policy without `params/` is left.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from forrest_core.versioning import write_run_bundle

from forrest_mujoco.cfg import ForrestCfg
from forrest_mujoco.paths import DEFAULT_MODEL, PROFILE_DIRS, PROFILE_MODELS, repo_path

# Bundle files a backfilled policy does not keep (see `stamp_policy`).
LEGACY_DROP = ("env.yaml", "agent.yaml", "interface.yaml", "model.xml")


def stamp_policy(
    policy_dir: Path,
    *,
    author: str | None = None,
    date: str | None = None,
) -> dict[str, Any]:
    """Backfill `params/sim.yaml` and `params/manifest.json` for a legacy policy that only has `env_cfg.json`."""
    env_cfg_path = policy_dir / "env_cfg.json"
    if not env_cfg_path.is_file():
        raise FileNotFoundError(f"No env_cfg.json found in {policy_dir}")
    raw = json.loads(env_cfg_path.read_text(encoding="utf-8"))
    profile_path = repo_path(raw.get("profile", "configs/current"))
    model_path = repo_path(raw.get("model", str(DEFAULT_MODEL)))

    # Infer model_version from profile/model name
    model_ver = "v1"
    for name, pdir in PROFILE_DIRS.items():
        if profile_path.resolve() == pdir.resolve():
            model_ver = "v1" if name == "proposed" else name
            break
    if not model_path.is_file():
        model_path = PROFILE_MODELS.get(model_ver, DEFAULT_MODEL)

    cfg = ForrestCfg.from_profile(profile_path, model_version=model_ver)
    # Apply the saved EnvCfg fields (the actuators follow the saved motor model)
    for k, v in raw.items():
        if hasattr(cfg.env, k):
            old = getattr(cfg.env, k)
            setattr(cfg.env, k, tuple(v) if isinstance(old, tuple) and isinstance(v, list) else v)
    cfg.actuators.motor_model = cfg.env.motor_model

    manifest = write_run_bundle(
        policy_dir,
        cfg,
        model_xml=model_path if model_path.is_file() else None,
        author=author,
        name=policy_dir.name,
        date=date,
        extra_manifest={"stamped_from": "env_cfg.json"},
    )
    # Keep only the record: env_cfg.json stays the source for the task settings and the model, so the policy still
    # replays exactly as trained. The other files would be today's reconstruction presented as the training input.
    for name in LEGACY_DROP:
        (policy_dir / "params" / name).unlink(missing_ok=True)
    return manifest
