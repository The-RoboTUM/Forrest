"""forrest_tendons must compute what IsaacNext's tendon code computed before the extraction.

The expected values are in reference/tendon_reference.npz (see reference/harness.py for what is covered and
reference/capture.py for how it was made); the parameter profiles are in reference/profiles/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from forrest_tendons import load_tendon_parameters
from forrest_tendons.models.analytic import analytic_energy_model, constants, tendon_data
from forrest_tendons import torque_mapper
from reference import harness

REFERENCE = Path(__file__).parent / "reference"
MODULES = harness.Modules(constants, tendon_data, analytic_energy_model, torque_mapper)


@pytest.fixture(scope="module")
def reference():
    data = np.load(REFERENCE / "tendon_reference.npz")
    meta = json.loads(str(data["__meta__"]))
    return meta, {k: data[k] for k in data.files if k != "__meta__"}


@pytest.fixture(scope="module")
def actual(reference):
    meta, expected = reference
    profiles = {}
    for name in meta["profiles"]:
        if name == "builtin_defaults":
            profiles[name] = None
        else:
            profiles[name] = load_tendon_parameters(REFERENCE / "profiles" / f"{name}.yaml").to_tendon_constants(
                device="cpu"
            )
    return harness.compute(MODULES, profiles, expected["input/joint_angles"])


def test_same_arrays(reference, actual):
    _, expected = reference
    outputs = {k for k in expected if not k.startswith("input/")}
    assert sorted(outputs - set(actual)) == [], "outputs missing from forrest_tendons"
    assert sorted(set(actual) - outputs) == [], "new outputs: recapture the reference on purpose"


def test_matches_reference(reference, actual):
    _, expected = reference
    failed = []
    for k in sorted(set(expected) & set(actual)):
        a, e = actual[k], expected[k]
        if a.shape != e.shape:
            failed.append(f"{k}: shape {a.shape} != {e.shape}")
        elif not harness.close(a, e):
            d = np.abs(a - e)
            failed.append(f"{k}: max |diff| {d.max():.3e}")
    assert not failed, f"{len(failed)} arrays differ from the IsaacNext reference:\n" + "\n".join(failed[:40])


def test_self_consistent(actual):
    assert harness.self_checks(actual) == []
