"""Unit tests for `forrest_playground.gait_player`."""

from __future__ import annotations

import numpy as np
import pytest

from forrest_playground.gait_player import KeyframeGait, curve, sample, validate_gait


class _FakeSim:
    hw_units: list = []


class _FakePlant:
    def __init__(self):
        self.sim = _FakeSim()

    def vx(self) -> float:
        return 0.0


def _sample_gait(**overrides) -> dict:
    base = {
        "T": 0.8,
        "T_start": 1.0,
        "t_hold": 0.2,
        "ramp_cycles": 2,
        "hip": [[0.0, 0.2], [0.5, -0.2]],
        "winch": [[0.0, 0.5], [0.5, -1.0]],
    }
    base.update(overrides)
    return base


def test_validate_gait_accepts_valid_and_rejects_bad():
    validate_gait(_sample_gait())
    with pytest.raises(TypeError):
        validate_gait("not a dict")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing required field"):
        validate_gait({"T": 0.8, "hip": [[0, 0], [0.5, 1]]})
    with pytest.raises(ValueError, match="positive"):
        validate_gait(_sample_gait(T=0.0))
    with pytest.raises(ValueError, match="at least 2"):
        validate_gait(_sample_gait(hip=[[0.0, 0.1]]))
    with pytest.raises(ValueError, match="sorted ascending"):
        validate_gait(_sample_gait(hip=[[0.5, 0.1], [0.2, 0.2]]))
    with pytest.raises(ValueError, match="T_start"):
        validate_gait(_sample_gait(T_start=-1.0))


def test_minimal_gait_without_T_start_defaults_to_T():
    minimal = {
        "T": 0.8,
        "hip": [[0.0, 0.2], [0.5, -0.2]],
        "winch": [[0.0, 0.5], [0.5, -1.0]],
    }
    validate_gait(minimal)
    kg = KeyframeGait(_FakePlant(), minimal)
    assert kg.period(0.0) == pytest.approx(0.8)
    assert kg.period(0.4) == pytest.approx(0.8)
    out = kg.targets(0.4)
    assert out.shape == (8,) and np.isfinite(out).all()


def test_curve_is_periodic_and_smooth():
    c, dc = curve([[0.0, 0.0], [0.5, 1.0]], smooth=0.025)
    assert len(c) == len(dc) == 2000
    assert np.isfinite(c).all() and np.isfinite(dc).all()
    assert abs(sample((c, dc), 0.0)[0] - sample((c, dc), 1.0)[0]) < 1e-12


def test_keyframe_gait_phase0_consistency_and_zero_ramp():
    kg = KeyframeGait(_FakePlant(), _sample_gait(ramp_cycles=0, phase0=0.25))
    assert kg.period(0.0) == pytest.approx(0.8)
    assert kg.blend(0.0) == pytest.approx(1.0)
    assert kg._leg_phase(0) == pytest.approx(0.25)
    assert kg._leg_phase(1) == pytest.approx(0.75)
    out = kg.targets(0.0)
    assert out.shape == (8,) and np.isfinite(out).all()


def test_gate_contact_freezes_before_touchdown_and_resets_on_contact():
    gait = _sample_gait(
        ramp_cycles=0,
        phase0=0.0,
        gate={"td": 0.5, "hold": 0.1, "accept": [-0.15, 0.15], "fz": 20.0},
    )
    kg = KeyframeGait(_FakePlant(), gait)
    kg.phase = 0.45
    kg.contact(np.array([0.0, 0.0]), 0.002)
    assert kg.frozen is True

    # Hold contact >= 10 ms to trigger debounced touchdown reset
    for _ in range(6):
        kg.contact(np.array([30.0, 0.0]), 0.002)
    assert kg.loaded[0] is True
    assert kg.phase == pytest.approx(0.5)
    assert kg.frozen is False
