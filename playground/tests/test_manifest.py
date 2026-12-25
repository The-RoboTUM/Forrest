"""Unit tests for `forrest_playground.manifest` and `check_bundle`."""

from __future__ import annotations

import json

from forrest_playground import check_bundle as cb
from forrest_playground.check_bundle import check_bundle
from forrest_playground.manifest import SCHEMA, stamp
from forrest_playground.sources import GAITS_DIR, REPO, Sources


def test_stamp_and_check_bundle(tmp_path, monkeypatch):
    (tmp_path / "robot.json").write_text('{"ok": true}', encoding="utf-8")
    src = Sources(
        monorepo=REPO,
        models_dir=REPO / "models",
        meshes=tmp_path,
        sim=REPO / "mujoco",
        policies=REPO / "mujoco" / "policies",
        gaits=GAITS_DIR,
    )
    m0 = stamp(tmp_path, src)
    assert m0["schema"] == SCHEMA
    assert "models" in m0["sources"]["trees"]
    assert "mujoco" in m0["sources"]["trees"]
    assert "url" not in m0["sources"]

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

    # Restore valid manifest and verify live post-build dirty detection
    (tmp_path / "manifest.json").write_text(json.dumps(m0), encoding="utf-8")
    monkeypatch.setattr(cb, "upstream_dirty", lambda _repo: True)
    errors, notes, _ = check_bundle(tmp_path, REPO, strict=False)
    assert errors == []
    assert any("currently present" in n for n in notes)
    errors_strict, _, _ = check_bundle(tmp_path, REPO, strict=True)
    assert any("currently present" in e for e in errors_strict)

    # Builder tree drift is reported as a note
    monkeypatch.setattr(cb, "upstream_dirty", lambda _repo: False)
    monkeypatch.setattr(cb, "builder_state", lambda _repo: {"tree": "9999999deadbeef", "dirty": False})
    errors, notes, _ = check_bundle(tmp_path, REPO, strict=True)
    assert errors == []
    assert any("playground/src/" in n for n in notes)

    # Partial builds are flagged as errors under --strict
    stamp(tmp_path, src, notes={"partial_build": "skipped: reference"})
    errors_p, notes_p, _ = check_bundle(tmp_path, REPO, strict=False)
    assert errors_p == []
    assert any("partial bundle build" in n for n in notes_p)
    errors_ps, _, _ = check_bundle(tmp_path, REPO, strict=True)
    assert any("partial bundle build" in e for e in errors_ps)
