"""Forrest tendon model, independent of any simulator (needs only torch and numpy).

Public API (everything else is internal and may change):

    TendonParameters, load_tendon_parameters   the `tendons:` section of a parameter profile
    TendonConstants, TendonData                constants and batched, derived tensors (2 rows per robot: L, R)
    dummy_randomization                        all randomization ranges zero
    AnalyticTendonEnergyModel                  energy(q) and delta lengths; torques are dE/dq by autograd
    TendonEnergyModel, TendonModelOutput       interface every tendon model implements
    TendonTorqueMapper                         per-joint torques -> per-link torques

Imports are lazy so that `import forrest_tendons` does not compile the TorchScript functions.
"""

from importlib import import_module

_EXPORTS = {
    "TendonParameters": "forrest_tendons.parameter_loader",
    "load_tendon_parameters": "forrest_tendons.parameter_loader",
    "TendonConstants": "forrest_tendons.models.analytic.constants",
    "TendonConstantRandomizationRanges": "forrest_tendons.models.analytic.constants",
    "dummy_randomization": "forrest_tendons.models.analytic.constants",
    "TendonData": "forrest_tendons.models.analytic.tendon_data",
    "AnalyticTendonEnergyModel": "forrest_tendons.models.analytic.analytic_energy_model",
    "TendonEnergyModel": "forrest_tendons.models.base",
    "TendonModelOutput": "forrest_tendons.models.base",
    "TendonTorqueMapper": "forrest_tendons.torque_mapper",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
