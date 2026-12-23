"""Unit tests for `forrest_playground.manifest` and `check_bundle`."""

from __future__ import annotations

import json

from forrest_playground.check_bundle import check_bundle
from forrest_playground.manifest import SCHEMA, stamp, update_manifest_files
from forrest_playground.sources import REPO, locate


def test_stamp_update_and_check_bundle(tmp_path):
    (tmp_path / "robot.json").write_text('{"ok": true}', encoding="utf-8")
    src = locate()
    m0 = stamp(tmp_path, src)
    assert m0["schema"] == SCHEMA
    assert "models" in m0["sources"]["trees"]
    assert "mujoco" in m0["sources"]["trees"]
    assert "url" not in m0["sources"]

    errors, _, _ = check_bundle(tmp_path, REPO, strict=False)
    assert errors == []

    # Incremental update preserves built_at & sources.trees while recording new file hash
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    rec_file = rec_dir / "extra.json"
    rec_file.write_text("{}", encoding="utf-8")
    m1 = update_manifest_files(tmp_path, [rec_file], notes={"recordings/extra.json": "test"})
    assert m1["built_at"] == m0["built_at"]
    assert m1["sources"] == m0["sources"]
    assert "recordings/extra.json" in m1["files"]

    errors, _, _ = check_bundle(tmp_path, REPO, strict=False)
    assert errors == []

    # Tampering with a file is detected
    (tmp_path / "robot.json").write_text('{"ok": false}', encoding="utf-8")
    errors, _, _ = check_bundle(tmp_path, REPO, strict=False)
    assert any("changed after the build: robot.json" in e for e in errors)

    # Stale upstream tree hash is detected
    (tmp_path / "robot.json").write_text('{"ok": true}', encoding="utf-8")
    m_bad = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    m_bad["sources"]["trees"]["models"] = "0000000deadbeef"
    (tmp_path / "manifest.json").write_text(json.dumps(m_bad), encoding="utf-8")
    errors, _, _ = check_bundle(tmp_path, REPO, strict=False)
    assert any("models/" in e for e in errors)
