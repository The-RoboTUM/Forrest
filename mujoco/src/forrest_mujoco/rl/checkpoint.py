"""Finds a policy checkpoint and loads its actor and the environment settings it was trained with.

Used by: `cli/play.py`, `cli/view.py`, the policy layer of `forrest-check-tendons`, tests.
How: Reads `env_cfg.json` into an `EnvCfg` and rebuilds the actor MLP from the checkpoint's weights, without RSL-RL.
"""

from __future__ import annotations

import json
import re
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from forrest_mujoco.paths import repo_path, to_repo_relative

if TYPE_CHECKING:
    from forrest_mujoco.rl.env import EnvCfg

__all__ = ["find_checkpoint", "load_actor", "load_env_cfg", "repo_path", "to_repo_relative"]


def find_checkpoint(path: str | Path) -> Path:
    p = repo_path(path) if not Path(str(path)).expanduser().exists() else Path(str(path)).expanduser().resolve()
    if p.is_file():
        return p
    if (p / "policy.pt").exists():
        return p / "policy.pt"
    cks = sorted(p.glob("model_*.pt"), key=lambda c: int(re.search(r"model_(\d+)", c.name).group(1)))
    if not cks:
        raise FileNotFoundError(f"no policy.pt or model_*.pt in {p}")
    return cks[-1]


def load_env_cfg(run_dir: Path) -> tuple[EnvCfg, dict]:
    from forrest_mujoco.rl.env import EnvCfg

    saved = json.loads((run_dir / "env_cfg.json").read_text())
    cfg = EnvCfg(**{f.name: saved[f.name] for f in fields(EnvCfg) if f.name in saved})
    cfg.model, cfg.profile = str(repo_path(cfg.model)), str(repo_path(cfg.profile))
    # Runs older than the speed limits had none; the EnvCfg default is on.
    cfg.motor_velocity_limits = bool(saved.get("motor_velocity_limits", False))
    return cfg, saved


def load_actor(ckpt: Path, n_obs: int, n_act: int) -> torch.nn.Sequential:
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    # mlp.* is the whole actor: the profiles train without observation normalization.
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
