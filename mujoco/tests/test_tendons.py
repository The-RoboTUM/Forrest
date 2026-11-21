"""Native MuJoCo tendons against the analytic model from IsaacNext (forrest_mujoco/tendons/validation.py).

These are the same checks as ``forrest-check-tendons``, reduced so they run in a couple of minutes.
"""

import numpy as np
import pytest

pytestmark = [pytest.mark.analytic, pytest.mark.slow]


@pytest.fixture(autouse=True)
def _fresh_rows():
    from forrest_mujoco.tendons import validation

    validation.rows.clear()
    yield
    validation.rows.clear()


def _failures(validation):
    return [r for r in validation.rows if not r[5] and not r[6]]  # outside the limit without a known reason


def test_static_geometry():
    from forrest_mujoco.tendons import validation

    validation.static("proposed", 300, np.random.default_rng(0))
    assert len(validation.rows) > 20
    assert not _failures(validation), _failures(validation)


@pytest.mark.parametrize("scenario,duration,window", [("stand", 1.0, 1.0), ("winch", 2.0, 2.0)])
def test_dynamic_scenarios(scenario, duration, window):
    from forrest_mujoco.tendons import validation

    validation.dynamic("proposed", scenario, duration, window)
    assert not _failures(validation), _failures(validation)
