"""Regenerate tendon_reference.npz and profiles/*.yaml from the original IsaacNext code.

    python tests/reference/capture.py [--robotum-dir ~/code/RoboTUM]

Only rerun this on purpose. The reference pins down what the model computed *before* the extraction,
so regenerating it from forrest_tendons would make the test check the code against itself.

Needs, next to each other in --robotum-dir:
  IsaacNext/        on branch feature/full-model (the model, and configs/forrest/default)
  forrest-mujoco/   (its profiles: configs/current, configs/legacy/{hardware,isaac})
  Forrest/          (models/complex/urdf/forrest_isaac.urdf, for the joint limits)
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import os
import subprocess
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # IsaacNext's constants.py picked its device at import time

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from reference import harness  # noqa: E402

REQUIRED_BRANCH = "feature/full-model"
TENDONS_IN_REPO = "source/isaaclab/isaaclab/tendons"
# Joint order of the model input (indices.I_JOINT_*): j3, j4, j5, j6, j8; right-leg names, for the limits.
URDF_JOINTS = (
    "r3f_femorotibial_front",
    "r4f_intertarsal_front",
    "r5_metatarsophalangeal",
    "r6_interphalangeal",
    "r8_knee_flexor",
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def isaacnext_modules(isaacnext: Path) -> tuple[harness.Modules, types.ModuleType]:
    """`isaaclab.tendons` from the checkout, as a bare namespace (isaaclab/__init__ needs Omniverse)."""
    branch = _git(isaacnext, "rev-parse", "--abbrev-ref", "HEAD")
    if branch != REQUIRED_BRANCH:
        sys.exit(f"IsaacNext is on {branch!r}; check out {REQUIRED_BRANCH} first.")
    pkg = types.ModuleType("isaaclab")
    pkg.__path__ = [str(isaacnext / "source" / "isaaclab" / "isaaclab")]
    sys.modules["isaaclab"] = pkg
    for name in ("isaaclab.curriculums", "isaaclab.curriculums.command_bins"):  # imported, never used here
        sys.modules[name] = MagicMock()
    m = lambda name: importlib.import_module(f"isaaclab.tendons.{name}")  # noqa: E731
    mods = harness.Modules(
        m("models.analytic.constants"),
        m("models.analytic.tendon_data"),
        m("models.analytic.analytic_energy_model"),
        m("torque_mapper"),
    )
    return mods, m("parameter_loader")


def load_profiles(pl, isaacnext: Path, forrest_mujoco: Path) -> dict[str, tuple[object, list[Path]]]:
    """name -> (ForrestParameterConfig, parameter dirs it was read from)."""
    profiles = {"isaacnext_default": (pl.load_forrest_parameter_config(isaacnext / "configs/forrest/default"),
                                      [isaacnext / "configs/forrest/default"])}
    # forrest-mujoco's profiles, merged exactly like forrest_mujoco/tendons/analytic.py:load_parameters does.
    sys.path.insert(0, str(forrest_mujoco / "src"))
    from forrest_mujoco.config import load_profile
    from forrest_mujoco.paths import PROFILE_DIRS

    for name, path in PROFILE_DIRS.items():
        config = pl.ForrestParameterConfig()
        known = {f.name for f in dataclasses.fields(config)}
        pl._merge_dataclass(config, {k: v for k, v in load_profile(path).items() if k in known}, path="forrest")
        dirs = [path] + ([PROFILE_DIRS["isaac"]] if name == "hardware" else [])  # hardware includes ../isaac
        profiles[f"mujoco_{name}"] = (config, dirs)
    return profiles


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def write_fixture(path: Path, name: str, config, sources: list[Path], robotum: Path, commit: str) -> None:
    header = (
        f"# Resolved `tendons:` section of profile {name!r}, written by tests/reference/capture.py.\n"
        f"# Source: {', '.join(str(s.relative_to(robotum)) for s in sources)} (IsaacNext {commit[:10]}).\n"
        "# Test fixture: do not edit by hand; real parameters live with their owners, not here.\n"
    )
    body = yaml.safe_dump({"tendons": _plain(dataclasses.asdict(config.tendons))}, sort_keys=False)
    path.write_text(header + body)


def joint_limits(urdf: Path) -> np.ndarray:
    limits = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        lim = j.find("limit")
        if lim is not None:
            limits[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
    return np.array([limits[n] for n in URDF_JOINTS])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robotum-dir", type=Path, default=HERE.parents[3])
    ap.add_argument("--out", type=Path, default=HERE / "tendon_reference.npz")
    args = ap.parse_args()
    robotum = args.robotum_dir.resolve()
    isaacnext, forrest_mujoco = robotum / "IsaacNext", robotum / "forrest-mujoco"
    urdf = robotum / "Forrest/models/complex/urdf/forrest_isaac.urdf"

    mods, pl = isaacnext_modules(isaacnext)
    commit = _git(isaacnext, "rev-parse", "HEAD")
    loaded = load_profiles(pl, isaacnext, forrest_mujoco)
    profiles = {"builtin_defaults": None, **{n: cfg.to_tendon_constants(device="cpu") for n, (cfg, _) in loaded.items()}}

    limits = joint_limits(urdf)
    q = harness.make_joint_angles(limits)
    arrays = harness.compute(mods, profiles, q)
    again = harness.compute(mods, profiles, q)
    unstable = [k for k in arrays if not np.array_equal(arrays[k], again[k])]
    if unstable:
        print("NOT deterministic between two runs:", *unstable, sep="\n  ")
        return 1
    problems = harness.self_checks(arrays)

    fixtures = HERE / "profiles"
    fixtures.mkdir(exist_ok=True)
    for name, (cfg, sources) in loaded.items():
        write_fixture(fixtures / f"{name}.yaml", name, cfg, sources, robotum, commit)

    files = sorted({f for _, srcs in loaded.values() for d in srcs for f in Path(d).glob("*.yaml")})
    meta = {
        "isaacnext": {"branch": REQUIRED_BRANCH, "commit": commit,
                      "tendons_dirty": bool(_git(isaacnext, "status", "--porcelain", TENDONS_IN_REPO))},
        "forrest_mujoco": {"commit": _git(forrest_mujoco, "rev-parse", "HEAD"),
                           "branch": _git(forrest_mujoco, "rev-parse", "--abbrev-ref", "HEAD")},
        "torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0],
        "batch": harness.BATCH, "seeds": {"angles": harness.SEED_ANGLES, "randomization": harness.SEED_RANDOMIZATION},
        "joint_limits_from": str(urdf.relative_to(robotum)),
        "parameter_files_sha256": {str(f.relative_to(robotum)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "profiles": list(profiles),
        "self_check_problems": problems,
    }
    arrays = {"input/joint_angles": q, "input/joint_limits": limits.astype(np.float32), **arrays}
    np.savez_compressed(args.out, __meta__=np.array(json.dumps(meta, indent=2)), **arrays)
    print(f"wrote {args.out.name}: {len(arrays)} arrays; IsaacNext {commit[:10]}"
          f"{' (tendons dir DIRTY)' if meta['isaacnext']['tendons_dirty'] else ''}; fixtures in {fixtures.name}/")
    for p in problems:
        print("  self-check:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
