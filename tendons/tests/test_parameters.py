"""Loading the `tendons:` section of a parameter profile."""

from __future__ import annotations

from pathlib import Path

import pytest

from forrest_tendons import TendonParameters, load_tendon_parameters

PROFILES = Path(__file__).parent / "reference" / "profiles"


def test_defaults_without_overrides():
    assert TendonParameters.from_dict(None) == TendonParameters()


def test_single_file():
    p = load_tendon_parameters(PROFILES / "mujoco_proposed.yaml")
    assert p != TendonParameters()
    assert set(p.baseline.stiffness) == {"gst", "dft", "edt1", "edt2", "kft"}


def test_directory_with_includes_and_other_sections(tmp_path: Path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "base.yaml").write_text("robot: {anything: 1}\ntendons:\n  baseline:\n    stiffness: {gst: 1.0}\n")
    (tmp_path / "tendons.yaml").write_text("includes: base\ntendons:\n  baseline:\n    stiffness: {dft: 2.0}\n")
    (tmp_path / "training.yaml").write_text("num_envs: 16\n")  # no tendons section: ignored
    p = load_tendon_parameters(tmp_path)
    assert p.baseline.stiffness["gst"] == 1.0  # from the include
    assert p.baseline.stiffness["dft"] == 2.0
    assert p.baseline.stiffness["kft"] == TendonParameters().baseline.stiffness["kft"]


def test_later_file_overrides_earlier(tmp_path: Path):
    (tmp_path / "base.yaml").write_text("tendons: {damping: {gst: 1.0}}\n")
    (tmp_path / "zz_override.yaml").write_text("tendons: {damping: {gst: 5.0}}\n")
    assert load_tendon_parameters(tmp_path).tendon_damping()["gst"] == 5.0


@pytest.mark.parametrize(
    "yaml_text",
    [
        "tendons: {baseline: {stifness: {gst: 1.0}}}\n",  # typo in a section name
        "tendons: {baseline: {stiffness: {gstt: 1.0}}}\n",  # typo in a tendon name
    ],
)
def test_unknown_keys_raise(tmp_path: Path, yaml_text: str):
    f = tmp_path / "p.yaml"
    f.write_text(yaml_text)
    with pytest.raises(ValueError, match="Unknown Forrest parameter"):
        load_tendon_parameters(f)


def test_missing_path_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_tendon_parameters(tmp_path / "nope")
