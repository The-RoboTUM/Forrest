"""Run/policy bundles: `params/{sim,env,agent,interface,ros2}.yaml`, `params/model.xml`, `params/manifest.json`.

The writers take a full run config (`forrest_mujoco.cfg.ForrestCfg`: a `ModelSpec` plus `env` and `ppo`), duck-typed so
this package never imports a simulator. Readers and `check_policy` only need the policy folder and a `ModelSpec`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from forrest_core.interface import PolicyInterface
from forrest_core.paths import FORREST_ROOT
from forrest_core.ros2 import Ros2Cfg
from forrest_core.spec import ModelSpec
from forrest_core.versioning.diff import diff_configs
from forrest_core.versioning.hashing import compute_hash, compute_sim_id, docker_image, git_info
from forrest_core.yamlio import to_yaml


def write_run_bundle(
    run_dir: Path,
    cfg: Any,
    model_xml: Path | None = None,
    *,
    author: str | None = None,
    name: str | None = None,
    date: str | None = None,
    gait: dict[str, Any] | None = None,
    evaluation: dict[str, Any] | None = None,
    extra_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write `params/{sim,env,agent,interface,ros2}.yaml`, `params/model.xml` and `params/manifest.json`."""
    params_dir = run_dir / "params"
    params_dir.mkdir(parents=True, exist_ok=True)

    dst_xml = params_dir / "model.xml"
    if model_xml is not None and Path(model_xml).is_file():
        if Path(model_xml).resolve() != dst_xml.resolve():
            shutil.copy2(model_xml, dst_xml)
    xml_for_hash = dst_xml if dst_xml.is_file() else model_xml

    (params_dir / "sim.yaml").write_text(yaml.safe_dump(cfg.sim_dict(), sort_keys=False), encoding="utf-8")
    (params_dir / "env.yaml").write_text(to_yaml(cfg.env), encoding="utf-8")
    (params_dir / "agent.yaml").write_text(to_yaml(cfg.ppo), encoding="utf-8")

    sim_id, meta = compute_sim_id(cfg, xml_for_hash)

    interface = PolicyInterface.from_parts(
        robot=cfg.robot,
        actuators=cfg.actuators,
        env=cfg.env,
        sim_id=sim_id,
    )
    ros2_cfg = Ros2Cfg.from_model(cfg.robot.model_version, robot=cfg.robot, interface=interface)
    (params_dir / "interface.yaml").write_text(to_yaml(interface), encoding="utf-8")
    (params_dir / "ros2.yaml").write_text(
        yaml.safe_dump(ros2_cfg.to_ros2_parameters(sim_id=sim_id, interface=interface), sort_keys=False),
        encoding="utf-8",
    )

    manifest: dict[str, Any] = {
        "sim_id": sim_id,
        "name": name or run_dir.name,
        "author": author or os.environ.get("USER") or os.environ.get("USERNAME") or "unknown",
        "date": date or time.strftime("%Y-%m-%d"),
        "model": {
            "version": cfg.robot.model_version,
            "hash": meta["model_hash"],
            "tendon_model": "analytic",
            "forrest_tendons": meta["versions"]["forrest_tendons"],
        },
        "training": {
            "simulator": "mujoco-warp",
            "mujoco": meta["versions"]["mujoco"],
            "mujoco_warp": meta["versions"]["mujoco_warp"],
            "warp": meta["versions"]["warp"],
            "docker_image": docker_image(),
            "seed": cfg.env.seed,
            "num_envs": cfg.env.num_envs,
            "iterations": cfg.ppo.runner.max_iterations,
            "env_hash": compute_hash(cfg.env),
            "agent_hash": compute_hash(cfg.ppo),
            **git_info(),
        },
        "gait": gait
        or {
            "clock": True,
            "freq_base": cfg.env.gait_freq_base,
            "duty_base": cfg.env.gait_duty_base,
        },
        "evaluation": evaluation,
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    (params_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_bundle_sim(policy_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load `(sim_dict, manifest)` from `<policy_dir>/params/`."""
    params_dir = policy_dir / "params"
    sim_path = params_dir / "sim.yaml"
    manifest_path = params_dir / "manifest.json"
    if not sim_path.is_file():
        raise FileNotFoundError(f"No params/sim.yaml in {policy_dir} (run `forrest-sim-version stamp` to backfill)")
    sim_dict = yaml.safe_load(sim_path.read_text(encoding="utf-8")) or {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    return sim_dict, manifest


def check_policy(
    policy_dir: Path,
    current: Any | None = None,
    model_xml: Path | None = None,
) -> tuple[bool, list[tuple[str, Any, Any]], dict[str, Any]]:
    """Compare a policy's `params/sim.yaml` + `sim_id` against `current` (default: `ModelSpec` of `v1`)."""
    if current is None:
        current = ModelSpec.load("v1")
    sim_dict, manifest = load_bundle_sim(policy_dir)
    diffs = diff_configs(sim_dict, current.sim_dict())
    cur_sim_id, _ = compute_sim_id(current, model_xml)
    recorded_id = manifest.get("sim_id")
    matches = (not diffs) and (recorded_id == cur_sim_id if model_xml is not None else True)
    return matches, diffs, manifest


def tag_sim_version(name: str, cfg: Any, model_xml: Path | None = None) -> str:
    """Create a local annotated git tag `sim/<name>` holding the `sim_id` (never pushes)."""
    sim_id, meta = compute_sim_id(cfg, model_xml)
    tag = name if name.startswith("sim/") else f"sim/{name}"
    msg = f"{sim_id}\nmodel_version: {meta['model_version']}\nmodel_hash: {meta['model_hash']}\n"
    subprocess.check_call(["git", "tag", "-a", tag, "-m", msg], cwd=FORREST_ROOT)
    return tag
