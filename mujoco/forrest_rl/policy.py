"""Paths and policy loading shared by the scripts, so nothing depends on where the repo lives.

- Paths in run configs (``env_cfg.json``) are stored relative to the repo. Absolute paths written on another
  machine (e.g. ``/workspace/.../forrest-mujoco/models/x.xml``) are mapped onto this checkout.
- A policy can be given as a checkpoint file (``model_2950.pt`` or ``policy.pt``) or as its folder; the folder must
  contain the run's ``env_cfg.json``.
- Only the actor network is loaded, so playing a policy needs neither RSL-RL nor a GPU.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import fields
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
REPO_NAME = REPO.name  # "forrest-mujoco"
# sibling checkout with the robot description (README: Setup); override with FORREST_ROBOT_MODELS
ROBOT_MODELS = Path(os.environ.get("FORREST_ROBOT_MODELS", REPO.parent / "humanoid_robot_models"))


def repo_path(p: str | Path) -> Path:
    """Resolve a path from a config: relative -> repo, absolute from another machine -> same file in this repo."""
    p = Path(str(p)).expanduser()
    if not p.is_absolute():
        return REPO / p
    if p.exists():
        return p
    parts = p.parts
    for marker in (REPO_NAME, "forrest-mujoco"):
        if marker in parts:
            return REPO.joinpath(*parts[len(parts) - parts[::-1].index(marker):])
    return p


def to_repo_relative(p: str | Path) -> str:
    """Path inside the repo -> repo-relative string (for configs that other machines read)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def find_checkpoint(path: str | Path) -> Path:
    """A checkpoint file, or a folder -> its policy.pt / newest model_<it>.pt."""
    p = repo_path(path) if not Path(str(path)).expanduser().exists() else Path(str(path)).expanduser().resolve()
    if p.is_file():
        return p
    if (p / "policy.pt").exists():
        return p / "policy.pt"
    cks = sorted(p.glob("model_*.pt"), key=lambda c: int(re.search(r"model_(\d+)", c.name).group(1)))
    if not cks:
        raise FileNotFoundError(f"no policy.pt or model_*.pt in {p}")
    return cks[-1]


def load_env_cfg(run_dir: Path):
    """(EnvCfg, raw dict) from the run's env_cfg.json, with model/profile resolved for this checkout."""
    from forrest_rl.env import EnvCfg

    saved = json.loads((run_dir / "env_cfg.json").read_text())
    cfg = EnvCfg(**{f.name: saved[f.name] for f in fields(EnvCfg) if f.name in saved})
    cfg.model, cfg.profile = str(repo_path(cfg.model)), str(repo_path(cfg.profile))
    cfg.motor_velocity_limits = bool(saved.get("motor_velocity_limits", False))  # older runs had none
    return cfg, saved


def load_actor(ckpt: Path, n_obs: int, n_act: int) -> torch.nn.Sequential:
    """The deterministic actor (MLP, ELU) from an RSL-RL checkpoint or a stripped policy.pt."""
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    mlp = {k[4:]: v for k, v in sd.items() if k.startswith("mlp.")}
    idx = sorted(int(k.split(".")[0]) for k in mlp if k.endswith(".weight"))
    sizes = [mlp[f"{i}.weight"].shape[0] for i in idx]
    if mlp[f"{idx[0]}.weight"].shape[1] != n_obs:
        raise ValueError(f"{ckpt.name} expects {mlp[f'{idx[0]}.weight'].shape[1]} observations, the env gives {n_obs}")
    layers, last = [], n_obs
    for i, h in enumerate(sizes):
        layers.append(torch.nn.Linear(last, h))
        if i < len(sizes) - 1:
            layers.append(torch.nn.ELU())
        last = h
    net = torch.nn.Sequential(*layers)
    net.load_state_dict(mlp)
    if last != n_act:
        raise ValueError(f"{ckpt.name} outputs {last} actions, the env expects {n_act}")
    return net.eval()
