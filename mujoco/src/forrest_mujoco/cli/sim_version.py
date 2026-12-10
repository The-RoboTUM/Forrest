"""CLI for inspecting, comparing, stamping, and tagging simulation versions (`forrest-sim-version`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from forrest_core.interface import PolicyInterface
from forrest_core.paths import find_policy
from forrest_core.ros2 import Ros2Cfg, export_isaac_dict
from forrest_core.spec import ModelSpec
from forrest_core.versioning import (
    check_policy,
    compute_sim_id,
    diff_configs,
    load_bundle_sim,
    tag_sim_version,
)
from forrest_core.yamlio import from_dict

from forrest_mujoco.cfg import ForrestCfg
from forrest_mujoco.legacy import stamp_policy
from forrest_mujoco.paths import DEFAULT_MODEL, DEFAULT_MODEL_VERSION, MODEL_DIRS, PROFILE_DIRS, repo_path


def _resolve_dir(p: Path) -> Path:
    return p.resolve() if p.exists() else (find_policy(p) or repo_path(p))


def _load_target(target: str) -> tuple[ForrestCfg, Path | None]:
    p = _resolve_dir(Path(target))
    if (p / "params" / "sim.yaml").is_file():
        sim_dict, _ = load_bundle_sim(p)
        cfg = ForrestCfg.from_model(sim_dict.get("robot", {}).get("model_version", DEFAULT_MODEL_VERSION))
        cfg_sim = from_dict(
            ModelSpec, {k: sim_dict[k] for k in ("robot", "tendons", "actuators", "sim2real") if k in sim_dict}
        )
        cfg.robot, cfg.tendons, cfg.actuators, cfg.sim2real = (
            cfg_sim.robot,
            cfg_sim.tendons,
            cfg_sim.actuators,
            cfg_sim.sim2real,
        )
        xml = p / "params" / "model.xml"
        return cfg, xml if xml.is_file() else None
    if target in MODEL_DIRS:
        return ForrestCfg.from_model(target), DEFAULT_MODEL
    if target in PROFILE_DIRS:
        return ForrestCfg.from_profile(PROFILE_DIRS[target], model_version=target), DEFAULT_MODEL
    raise FileNotFoundError(f"Unknown policy dir, model version, or profile: {target}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="forrest-sim-version", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_show = sub.add_parser("show", help="Print the current sim ID and metadata")
    p_show.add_argument("--model", default=DEFAULT_MODEL_VERSION)
    p_show.add_argument("--xml", type=Path, default=DEFAULT_MODEL)

    p_check = sub.add_parser("check", help="Check if a policy/run matches the current sim config")
    p_check.add_argument("policy", type=Path)
    p_check.add_argument("--model", default=DEFAULT_MODEL_VERSION)
    p_check.add_argument("--xml", type=Path, default=None)

    p_diff = sub.add_parser("diff", help="Diff two policies, runs, or model versions")
    p_diff.add_argument("a")
    p_diff.add_argument("b")

    p_stamp = sub.add_parser("stamp", help="Backfill params/ and manifest.json on a legacy policy")
    p_stamp.add_argument("policy", type=Path)
    p_stamp.add_argument("--author", default=None)
    p_stamp.add_argument("--date", default=None)

    p_tag = sub.add_parser("tag", help="Create a local annotated git tag sim/<name>")
    p_tag.add_argument("name")
    p_tag.add_argument("--model", default=DEFAULT_MODEL_VERSION)
    p_tag.add_argument("--xml", type=Path, default=DEFAULT_MODEL)

    p_exp = sub.add_parser("export", help="Export policy/model config for ros2 or isaac")
    p_exp.add_argument("target_src", help="policy dir or model version (e.g. v1)")
    p_exp.add_argument("--target", choices=("ros2", "isaac"), required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    args = ap.parse_args(argv)

    if args.cmd == "show":
        cfg = ForrestCfg.from_model(args.model)
        xml = _resolve_dir(args.xml) if args.xml else None
        sim_id, meta = compute_sim_id(cfg, xml)
        print(json.dumps({"sim_id": sim_id, **meta}, indent=2))
    elif args.cmd == "check":
        cfg = ForrestCfg.from_model(args.model)
        xml = _resolve_dir(args.xml) if args.xml else None
        matches, diffs, manifest = check_policy(_resolve_dir(args.policy), cfg, xml)
        print(f"Policy: {args.policy} (sim_id={manifest.get('sim_id', '?')})")
        if matches:
            print("MATCHES current config.")
        else:
            print("MISMATCH vs current config:")
            for field_path, old_v, new_v in diffs:
                print(f"  {field_path}: {old_v} -> {new_v}")
            sys.exit(1)
    elif args.cmd == "diff":
        cfg_a, _ = _load_target(args.a)
        cfg_b, _ = _load_target(args.b)
        diffs = diff_configs(cfg_a.sim_dict(), cfg_b.sim_dict())
        if not diffs:
            print("No differences.")
        else:
            for field_path, va, vb in diffs:
                print(f"{field_path}: {va} -> {vb}")
    elif args.cmd == "stamp":
        manifest = stamp_policy(_resolve_dir(args.policy), author=args.author, date=args.date)
        print(f"Stamped {args.policy} -> {manifest['sim_id']}")
    elif args.cmd == "tag":
        cfg = ForrestCfg.from_model(args.model)
        xml = _resolve_dir(args.xml) if args.xml else None
        tag = tag_sim_version(args.name, cfg, xml)
        print(f"Created local git tag {tag}")
    elif args.cmd == "export":
        cfg, xml = _load_target(args.target_src)
        sim_id, _ = compute_sim_id(cfg, xml)
        args.out.mkdir(parents=True, exist_ok=True)
        if args.target == "ros2":
            iface = PolicyInterface.from_parts(robot=cfg.robot, actuators=cfg.actuators, env=cfg.env, sim_id=sim_id)
            ros2 = Ros2Cfg.from_model(cfg.robot.model_version, robot=cfg.robot, interface=iface)
            out_file = args.out / "forrest_policy_node.yaml"
            out_file.write_text(
                yaml.safe_dump(ros2.to_ros2_parameters(sim_id=sim_id, interface=iface), sort_keys=False),
                encoding="utf-8",
            )
            print(f"Exported ROS 2 params -> {out_file}")
        elif args.target == "isaac":
            out_file = args.out / "isaac_params.yaml"
            out_file.write_text(yaml.safe_dump(export_isaac_dict(cfg), sort_keys=False), encoding="utf-8")
            print(f"Exported Isaac params -> {out_file}")


if __name__ == "__main__":
    main()
