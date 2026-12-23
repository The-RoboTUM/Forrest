"""Upstream monorepo path discovery and git tree provenance for the Forrest playground.

Reads robot paths directly from `forrest_mujoco.paths` rather than duplicating upstream path tables.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from forrest_mujoco import paths as mj_paths

PLAYGROUND = Path(__file__).resolve().parents[2]
REPO = PLAYGROUND.parent  # The-RoboTUM/Forrest monorepo root
BUNDLE = PLAYGROUND / "bundle"
GAITS_DIR = Path(__file__).resolve().parent / "gaits"

# Built models exposed in the browser workbench (`isaac.xml` is omitted because the browser plant implements hardware_v1).
MODEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("proposed", "proposed", "proposed (20 mm toe pulley)"),
    ("hardware", "hardware", "as built (40 mm toe pulley)"),
    ("proposed_sym", "proposed", "proposed, mirrored legs"),
)

# Default committed policies rolled out by `forrest-playground-build`.
DEFAULT_ROLLOUTS: list[tuple[str, float, float]] = [
    ("robust_v1", 2.5, 6.0),
    ("robust_v1", 4.0, 6.0),
    ("baseline_v2", 2.5, 6.0),
]

# Upstream directories whose git tree hashes determine whether `bundle/` is up to date.
UPSTREAM_DIRS: tuple[str, ...] = ("models", "mujoco")


@dataclass(frozen=True)
class ModelEntry:
    id: str
    xml: Path
    profile: Path
    meshes: Path
    label: str


@dataclass(frozen=True)
class Sources:
    monorepo: Path
    models_dir: Path
    meshes: Path
    sim: Path
    policies: Path
    gaits: Path

    def discover_models(self) -> list[ModelEntry]:
        """Discover built MuJoCo models from `forrest_mujoco.paths`."""
        entries: list[ModelEntry] = []
        for model_id, profile_key, label in MODEL_SPECS:
            xml = self.sim / "models" / f"{model_id}.xml"
            if not xml.is_file():
                continue
            entries.append(
                ModelEntry(
                    id=model_id,
                    xml=xml,
                    profile=mj_paths.PROFILE_DIRS[profile_key],
                    meshes=self.meshes,
                    label=label,
                )
            )
        return entries

    def entry(self, model_id: str) -> ModelEntry:
        for e in self.discover_models():
            if e.id == model_id:
                return e
        raise KeyError(f"unknown model {model_id!r}")

    def find_policy(self, name: str) -> Path | None:
        direct = self.policies / name
        if (direct / "policy.pt").is_file():
            return direct
        return None


def locate() -> Sources:
    src = Sources(
        monorepo=REPO,
        models_dir=mj_paths.ROBOT_MODELS,
        meshes=mj_paths.ROBOT_MESHES_DECIMATED,
        sim=mj_paths.REPO,
        policies=mj_paths.POLICIES,
        gaits=GAITS_DIR,
    )
    problems = []
    if not src.meshes.exists() or not any(src.meshes.glob("*.stl")):
        problems.append(f"missing decimated meshes: {src.meshes} (run `forrest-decimate-meshes` from repo root)")
    if not src.discover_models():
        problems.append(f"no built MuJoCo models found under {src.sim / 'models'}")
    if problems:
        sys.exit("Monorepo sources are not ready:\n  " + "\n  ".join(problems))
    return src


def git(path: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=True).stdout.strip()


def repo_rel(path: Path, root: Path = REPO) -> str:
    """Repo-relative POSIX path if `path` is inside `root`, else filename only."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def upstream_trees(repo: Path = REPO, dirs: tuple[str, ...] = UPSTREAM_DIRS) -> dict[str, str | None]:
    """Git tree object SHA for each upstream directory (independent of unrelated commits elsewhere in the repo)."""
    out: dict[str, str | None] = {}
    for d in dirs:
        if not (repo / d).exists():
            continue
        try:
            out[d] = git(repo, "rev-parse", f"HEAD:{d}")
        except (subprocess.CalledProcessError, FileNotFoundError):
            out[d] = None
    return out


def describe(src: Sources) -> dict:
    """Git tree hashes and dirty status of upstream directories (no private remote URLs)."""
    trees = upstream_trees(src.monorepo)
    watch_dirs = [d for d in UPSTREAM_DIRS if (src.monorepo / d).exists()]
    try:
        dirty = bool(git(src.monorepo, "status", "--porcelain", "--", *watch_dirs)) if watch_dirs else False
    except (subprocess.CalledProcessError, FileNotFoundError):
        dirty = None
    return {"trees": trees, "dirty": dirty}
