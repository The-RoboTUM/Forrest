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
from forrest_core.paths import find_policy

from forrest_mujoco.paths import repo_path, to_repo_relative

if TYPE_CHECKING:
    from forrest_mujoco.rl.env import EnvCfg

__all__ = ["find_checkpoint", "load_actor", "load_env_cfg", "load_run_bundle", "repo_path", "to_repo_relative"]


def find_checkpoint(path: str | Path) -> Path:
    p = Path(str(path)).expanduser()
    p = p.resolve() if p.exists() else (find_policy(path) or repo_path(path))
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

    params_env = run_dir / "params" / "env.yaml"
    if params_env.is_file():
        from forrest_mujoco.cfg import from_yaml

        cfg = from_yaml(params_env, EnvCfg)
        cfg.profile = str(repo_path(cfg.profile))
        bundle_xml = run_dir / "params" / "model.xml"
        if bundle_xml.is_file():
            cfg.model = str(bundle_xml)
        else:
            cfg.model = str(repo_path(cfg.model))
        return cfg, {}

    saved = json.loads((run_dir / "env_cfg.json").read_text())
    cfg = EnvCfg(**{f.name: saved[f.name] for f in fields(EnvCfg) if f.name in saved})
    cfg.model, cfg.profile = str(repo_path(cfg.model)), str(repo_path(cfg.profile))
    # Runs older than the speed limits had none; the EnvCfg default is on.
    cfg.motor_velocity_limits = bool(saved.get("motor_velocity_limits", False))
    return cfg, saved


def load_run_bundle(run_dir: Path) -> tuple[EnvCfg, dict]:
    """Load `EnvCfg` plus optional `{actuators, robot, sim2real, sim_status}` from `params/`."""
    cfg, saved = load_env_cfg(run_dir)
    extras: dict = {"actuators": None, "robot": None, "sim2real": None, "sim_status": None}
    sim_yaml = run_dir / "params" / "sim.yaml"
    if sim_yaml.is_file():
        import yaml
        from forrest_core.cfg import ActuatorsCfg, RobotCfg, Sim2RealCfg
        from forrest_core.versioning import check_policy
        from forrest_core.yamlio import from_dict

        sim_data = yaml.safe_load(sim_yaml.read_text(encoding="utf-8")) or {}
        if "robot" in sim_data:
            extras["robot"] = from_dict(RobotCfg, sim_data["robot"], "robot")
        if "actuators" in sim_data:
            extras["actuators"] = from_dict(ActuatorsCfg, sim_data["actuators"], "actuators")
        if "sim2real" in sim_data:
            extras["sim2real"] = from_dict(Sim2RealCfg, sim_data["sim2real"], "sim2real")
        bundle_xml = run_dir / "params" / "model.xml"
        matches, diffs, manifest = check_policy(run_dir, model_xml=bundle_xml if bundle_xml.is_file() else None)
        extras["sim_status"] = (manifest.get("sim_id", "?"), matches, diffs)
    return cfg, extras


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
