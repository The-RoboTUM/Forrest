"""Adds an external recording (format `forrest-playground-recording/1`, e.g. from `motion_priors/`) to
`playground/bundle/recordings/` and re-stamps `bundle/manifest.json`, so the website can watch or replay it.

    python playground/adapter/import_recording.py <path/to/recording.json> [...]
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import stamp  # noqa: E402
from recordings import FORMAT, OUT, _index_add  # noqa: E402
from sources import BUNDLE, locate  # noqa: E402


def _commit(path: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(path.parent), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("Usage: python playground/adapter/import_recording.py <recording.json> [...]")
    src = locate()
    notes = json.loads((BUNDLE / "manifest.json").read_text()).get("notes", {}) if (BUNDLE / "manifest.json").exists() else {}
    monorepo_head = _commit(src.monorepo / "README.md")
    for arg in sys.argv[1:]:
        f = Path(arg).resolve()
        rec = json.loads(f.read_text())
        if rec.get("format") != FORMAT:
            sys.exit(f"{f}: not a {FORMAT} file")
        made_at = _commit(f)
        rec["provenance"] = {
            **rec.get("provenance", {}),
            "source_file": str(f),
            "source_commit": made_at,
            "monorepo_commit": monorepo_head,
        }
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f.name).write_text(json.dumps(rec, separators=(",", ":")))
        _index_add(f.stem, rec)
        notes[f"recordings/{f.name}"] = f"imported by import_recording.py from {f}"
        print(f"imported {f.name}")
    stamp(BUNDLE, src, notes=notes)


if __name__ == "__main__":
    main()
