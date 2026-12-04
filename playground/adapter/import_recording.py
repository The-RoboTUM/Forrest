"""Adds a recording written by the Forrest research code (format forrest-playground-recording/1, e.g. from
experiments/hwv1_motion_prior/rig.py) to bundle/recordings/ and re-stamps the manifest, so the website can show it.

    python adapter/import_recording.py <path/to/recording.json> [...]

The file's provenance is kept and the source path is added. A file from a Forrest working tree that is ahead of the
pinned sources/forrest is labelled as such in the manifest notes.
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
        return subprocess.run(["git", "-C", str(path.parent), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    src = locate()
    notes = json.loads((BUNDLE / "manifest.json").read_text()).get("notes", {}) if (BUNDLE / "manifest.json").exists() else {}
    pinned = _commit(src.research / "gaits.py")
    for arg in sys.argv[1:]:
        f = Path(arg).resolve()
        rec = json.loads(f.read_text())
        if rec.get("format") != FORMAT:
            sys.exit(f"{f}: not a {FORMAT} file")
        made_at = _commit(f)
        rec["provenance"] = {**rec.get("provenance", {}), "source_file": str(f), "source_commit": made_at,
                             "pinned_sources_commit": pinned}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f.name).write_text(json.dumps(rec, separators=(",", ":")))
        _index_add(f.stem, rec)
        notes[f"recordings/{f.name}"] = ("imported by import_recording.py from " + str(f)
                                         + ("" if made_at == pinned else f" (Forrest working tree at {made_at}, pinned {pinned})"))
        print(f"imported {f.name}")
    stamp(BUNDLE, src, notes=notes)


if __name__ == "__main__":
    main()
