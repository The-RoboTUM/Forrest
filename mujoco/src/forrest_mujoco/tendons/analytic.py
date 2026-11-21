"""Access to the analytic tendon model, which lives in the IsaacNext repository next to this one.

Only the tendon tools need it (building native models, comparing and validating them). Training, playing and
simulating don't.

The model is imported straight from the IsaacNext checkout, without Isaac Lab itself: ``isaaclab`` is
registered as a bare namespace pointing at ``IsaacNext/source/isaaclab/isaaclab``, so its ``__init__`` (which
needs the Omniverse install) never runs, and the one Isaac Lab module the parameter loader touches
(``isaaclab.curriculums``) is stubbed.

Location: ``../IsaacNext`` next to this repository, or ``$ISAACNEXT_DIR``. The parameter profiles in
``configs/`` need the tendon code of IsaacNext's branch ``feature/full-model`` (tested with commit 8e59b54e);
``main`` rejects them with "Unknown Forrest parameter". The checkout can stay on any branch: unless it is on
``feature/full-model`` itself, that branch's ``tendons`` folder is exported with ``git archive`` into
``.cache/isaacnext/<commit>/`` (gitignored) and imported from there. Temporary until the branches are merged.

    from forrest_mujoco.tendons.analytic import isaaclab_tendons
    tendons = isaaclab_tendons()          # the isaaclab.tendons package
    from isaaclab.tendons.models.analytic.tendon_data import TendonData   # works from here on
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

from forrest_mujoco.paths import ISAACNEXT, REPO

REQUIRED_BRANCH = "feature/full-model"
TENDONS_IN_REPO = "source/isaaclab/isaaclab/tendons"
CACHE = REPO / ".cache" / "isaacnext"


class AnalyticModelNotFound(ImportError):
    pass


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ISAACNEXT), *args], capture_output=True, text=True, check=True).stdout.strip()


def _branch_export() -> Path | None:
    """``isaaclab`` folder holding the tendon code of REQUIRED_BRANCH, exported into the cache if needed."""
    try:
        if _git("rev-parse", "--abbrev-ref", "HEAD") == REQUIRED_BRANCH:
            return None  # the checkout itself is on the right branch: use it (local edits included)
        commit = ""
        for ref in (f"origin/{REQUIRED_BRANCH}", REQUIRED_BRANCH):
            try:
                commit = _git("rev-parse", "--short", ref)
                break
            except subprocess.CalledProcessError:
                continue
        if not commit:
            return None
    except (OSError, subprocess.CalledProcessError):
        return None  # not a git checkout
    out = CACHE / commit
    target = out / "source" / "isaaclab" / "isaaclab"
    if not (target / "tendons").is_dir():
        out.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(["git", "-C", str(ISAACNEXT), "archive", commit, TENDONS_IN_REPO],
                                 capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(out)], input=archive, check=True)
    return target


def isaaclab_source() -> Path:
    """Folder that plays the role of the ``isaaclab`` package (it contains ``tendons/``)."""
    export = _branch_export()
    return export if export is not None else ISAACNEXT / "source" / "isaaclab" / "isaaclab"


def available() -> bool:
    return (isaaclab_source() / "tendons" / "models" / "analytic").is_dir()


def isaaclab_tendons() -> types.ModuleType:
    """Make ``isaaclab.tendons`` importable from the IsaacNext checkout and return it."""
    src = isaaclab_source()
    if not available():
        raise AnalyticModelNotFound(
            f"analytic tendon model not found at {src / 'tendons'}.\n"
            f"Clone IsaacNext next to this repository (branch {REQUIRED_BRANCH}) or set ISAACNEXT_DIR."
        )
    pkg = sys.modules.get("isaaclab")
    if pkg is None:
        pkg = types.ModuleType("isaaclab")
        pkg.__path__ = [str(src)]
        sys.modules["isaaclab"] = pkg
    elif str(src) not in list(getattr(pkg, "__path__", [])):
        pkg.__path__ = [str(src), *pkg.__path__]
    for name in ("isaaclab.curriculums", "isaaclab.curriculums.command_bins"):
        sys.modules.setdefault(name, MagicMock())
    import isaaclab.tendons as tendons

    return tendons


def load_parameters(profile):
    """IsaacNext's typed parameter object for a profile (tendon constants, damping, randomization ranges)."""
    isaaclab_tendons()
    from isaaclab.tendons.parameter_loader import load_forrest_parameter_config

    from forrest_mujoco.paths import repo_path

    try:
        return load_forrest_parameter_config(str(repo_path(profile)))
    except ValueError as e:
        if "Unknown Forrest parameter" in str(e):
            raise AnalyticModelNotFound(
                f"{e}\nThe IsaacNext checkout at {ISAACNEXT} is on the wrong branch: check out {REQUIRED_BRANCH}."
            ) from e
        raise
