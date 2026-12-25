"""Unit tests for `forrest_playground.recordings`."""

from __future__ import annotations

import json

import pytest

from forrest_playground.recordings import FORMAT, INDEX_FORMAT, sanitize_stem, validate_recording, write_recording


def test_sanitize_stem():
    assert sanitize_stem("robust_v1 at 2.5 m/s!") == "robust_v1_at_2.5_m_s"
    assert sanitize_stem("../evil") == "evil"
    with pytest.raises(ValueError):
        sanitize_stem("...")
    with pytest.raises(ValueError):
        sanitize_stem("..index.")


def test_validate_recording():
    valid = {
        "format": FORMAT,
        "title": "demo",
        "kind": "test",
        "time": [0.0, 0.02],
        "base": {"x": [0.0, 0.1], "z": [1.0, 1.0], "pitch": [0.0, 0.0]},
        "joints": {"l2_pseudo_acetabulofemoral_flexion": [0.1, 0.2]},
    }
    validate_recording(valid)

    with pytest.raises(TypeError):
        validate_recording(["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected format"):
        validate_recording({**valid, "format": "wrong/1"})
    with pytest.raises(ValueError, match="length"):
        validate_recording({**valid, "base": {"x": [0.0], "z": [1.0, 1.0], "pitch": [0.0, 0.0]}})
    with pytest.raises(TypeError, match="dict"):
        validate_recording({**valid, "joints": []})


def test_write_recording_updates_index_with_model_and_motor(tmp_path):
    path = write_recording(
        "demo run",
        title="Demo Run",
        kind="RL policy (recorded)",
        provenance={"model": "/some/path/proposed.xml", "motor_model": "isaac", "note": "test note"},
        time=[0.0, 0.5],
        base_x=[0.0, 1.0],
        base_z=[1.2, 1.2],
        pitch=[0.0, 0.05],
        joints={"l2_pseudo_acetabulofemoral_flexion": [0.0, 0.1]},
        recordings_dir=tmp_path,
    )
    assert path == tmp_path / "demo_run.json"
    rec = json.loads(path.read_text(encoding="utf-8"))
    validate_recording(rec)

    idx = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert idx["format"] == INDEX_FORMAT
    assert len(idx["recordings"]) == 1
    assert idx["recordings"][0]["model"] == "proposed"
    assert idx["recordings"][0]["motor_model"] == "isaac"
    assert idx["recordings"][0]["seconds"] == pytest.approx(0.5)
