"""Adds an external recording (format `forrest-playground-recording/1`, e.g. from `motion_priors/`) to
`playground/bundle/recordings/` and updates `bundle/manifest.json` incrementally, so the website can
watch or replay it without altering the bundle's original build provenance.

    python playground/adapter/import_recording.py <path/to/recording.json> [...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import update_manifest_files
from recordings import index_add, sanitize_stem, validate_recording
from sources import BUNDLE, git, locate, repo_rel


def _commit(path: Path) -> str | None:
    try:
        return git(path if path.is_dir() else path.parent, "rev-parse", "--short", "HEAD")
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("Usage: python playground/adapter/import_recording.py <recording.json> [...]")
    src = locate()
    monorepo_head = _commit(src.monorepo)
    out_dir = BUNDLE / "recordings"
    out_dir.mkdir(parents=True, exist_ok=True)
    updated: list[Path] = []
    notes: dict[str, str] = {}
    for arg in sys.argv[1:]:
        f = Path(arg).resolve()
        if f.name == "index.json":
            sys.exit(f"{f}: index.json is a recordings index, not an individual recording")
        rec = json.loads(f.read_text(encoding="utf-8"))
        try:
            validate_recording(rec, label=str(f))
        except ValueError as err:
            sys.exit(str(err))
        stem = sanitize_stem(f.stem)
        dest = out_dir / f"{stem}.json"
        rec["provenance"] = {
            **rec.get("provenance", {}),
            "source_file": repo_rel(f, src.monorepo),
            "source_commit": _commit(f),
            "monorepo_commit": monorepo_head,
        }
        dest.write_text(json.dumps(rec, separators=(",", ":")))
        idx_path = index_add(stem, rec)
        updated.extend([dest, idx_path])
        notes[f"recordings/{dest.name}"] = f"imported by import_recording.py from {repo_rel(f, src.monorepo)}"
        print(f"imported {dest.name}")
    update_manifest_files(BUNDLE, updated, notes=notes)


if __name__ == "__main__":
    main()
