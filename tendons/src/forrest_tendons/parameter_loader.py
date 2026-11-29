# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tendon parameters: the typed `tendons:` section of a Forrest parameter profile.

The YAML uses descriptive names (``gst_3``, ``chain_56``) instead of tensor indices; this module owns the
translation to the tensors the analytic model uses (`TendonConstants`, `TendonConstantRandomizationRanges`).

Only the ``tendons:`` section is read. A profile may contain other sections (robot, physics, training, ...):
they belong to the simulator packages and are ignored here. Inside ``tendons:`` unknown keys are an error, so a
typo in a tuning parameter does not silently do nothing.

Before the extraction from IsaacNext this file also held the Isaac training config (``ForrestParameterConfig``:
rewards, agent, curriculum, ...); that part stays with the Isaac extension.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

# Read first and in this order when a profile is a directory; any other *.yaml follows, sorted by name.
PROFILE_CONFIG_FILENAMES = ("base.yaml", "train.yaml", "run.yaml", "recording.yaml", "agent.yaml")

TENDON_NAMES = ("gst", "dft", "edt1", "edt2", "kft")
JOINT_INDEX = {
    "j3": 0,
    "j4": 1,
    "j5": 2,
    "j6": 3,
    "j8": 4,
}
PULLEY_RADIUS_INDEX = {
    "gst_3": 0,
    "gst_4": 1,
    "gst_4prime": 2,
    "gst_5": 3,
    "gst_6": 4,
    "dft_5": 5,
    "dft_6": 6,
    "edt1_5": 7,
    "edt2_5": 8,
    "edt2_6": 9,
    "kft_8": 10,
}
CHAIN_LINK_INDEX = {
    "chain_23": 0,
    "chain_34": 1,
    "chain_4prime5": 2,
    "chain_56": 3,
    "chain_67": 4,
    "chain_38": 5,
}
CONNECTOR_LINK_INDEX = {
    "gst_23": 0,
    "dft_c5": 1,
    "edt1_c4": 2,
    "edt1_5c": 3,
    "edt2_c4": 4,
    "kft_3c": 5,
}


def _range() -> tuple[float, float]:
    return (0.0, 0.0)


def _constant_range_dict(
    keys: tuple[str, ...] | list[str],
    value: tuple[float, float],
) -> dict[str, tuple[float, float]]:
    return {key: value for key in keys}




@dataclass
class TendonBaselineParameters:
    stiffness: dict[str, float] = field(
        default_factory=lambda: {
            "gst": 2.0e5,
            "dft": 5.0e4,
            "edt1": 5.0e5,
            "edt2": 5.0e5,
            "kft": 5.0e5,
        }
    )
    lengths: dict[str, float] = field(
        default_factory=lambda: {
            "gst_spring_rest": 0.06,
            "upper_gst": 0.6917,
            "lower_gst": 0.6314,
            "dft": 0.384,
            "edt1": 0.54,
            "edt2": 0.65,
            "kft": 0.452,
        }
    )
    joint_offsets_theta_deg: dict[str, float] = field(
        default_factory=lambda: {
            "j3": 227.671,
            "j4": 225.931,
            "j5": 180.0,
            "j6": 270.0,
            "j8": 180.0,
        }
    )
    joint_directions: dict[str, float] = field(
        default_factory=lambda: {
            "j3": -1.0,
            "j4": 1.0,
            "j5": -1.0,
            "j6": -1.0,
            "j8": -1.0,
        }
    )
    pulley_radii: dict[str, float] = field(
        default_factory=lambda: {
            "gst_3": 0.029,
            "gst_4": 0.1,
            "gst_4prime": 0.05,
            "gst_5": 0.04,
            "gst_6": 0.01,
            "dft_5": 0.04,
            "dft_6": 0.01,
            "edt1_5": 0.04,
            "edt2_5": 0.04,
            "edt2_6": 0.01,
            "kft_8": 0.035,
        }
    )
    chain_link_lengths: dict[str, float] = field(
        default_factory=lambda: {
            "chain_23": 0.33,
            "chain_38": 0.33,
            "chain_34": 0.461,
            "chain_4prime5": 0.357,
            "chain_56": 0.165,
            "chain_67": 0.044,
        }
    )
    connector_link_lengths_longitudinal: dict[str, float] = field(
        default_factory=lambda: {
            "gst_23": 0.1072,
            "dft_c5": 0.13,
            "edt1_c4": 0.17,
            "edt1_5c": 0.088,
            "edt2_c4": 0.22,
            "kft_3c": 0.0635,
        }
    )
    connector_link_lengths_lateral: dict[str, float] = field(
        default_factory=lambda: {
            "gst_23": 0.0,
            "dft_c5": 0.04,
            "edt1_c4": 0.04,
            "edt1_5c": 0.007,
            "edt2_c4": 0.04,
            "kft_3c": 0.009,
        }
    )
    angles_deg: dict[str, float] = field(
        default_factory=lambda: {
            "gst_phi_23_j3": 98.874,
            "angle_4prime5_to_j44prime": 124.069,
        }
    )


@dataclass
class TendonRandomizationParameters:
    stiffness: dict[str, tuple[float, float]] = field(
        default_factory=lambda: _constant_range_dict(TENDON_NAMES, _range())
    )
    lengths: dict[str, tuple[float, float]] = field(
        default_factory=lambda: _constant_range_dict(
            ("gst_spring_rest", "upper_gst", "lower_gst", "dft", "edt1", "edt2", "kft"), _range()
        )
    )
    joint_offsets_theta: dict[str, tuple[float, float]] = field(
        default_factory=lambda: _constant_range_dict(tuple(JOINT_INDEX), _range())
    )
    pulley_radii: dict[str, tuple[float, float]] = field(
        default_factory=lambda: _constant_range_dict(tuple(PULLEY_RADIUS_INDEX), _range())
    )
    chain_link_lengths: dict[str, tuple[float, float]] = field(
        default_factory=lambda: _constant_range_dict(tuple(CHAIN_LINK_INDEX), _range())
    )
    connector_link_lengths_longitudinal: dict[str, tuple[float, float]] = field(
        default_factory=lambda: _constant_range_dict(tuple(CONNECTOR_LINK_INDEX), _range())
    )
    connector_link_lengths_lateral: dict[str, tuple[float, float]] = field(
        default_factory=lambda: _constant_range_dict(tuple(CONNECTOR_LINK_INDEX), _range())
    )
    angles: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "gst_phi_23_j3": (0.0, 0.0),
            "angle_4prime5_to_j44prime": (0.0, 0.0),
        }
    )


@dataclass
class TendonParameters:
    baseline: TendonBaselineParameters = field(default_factory=TendonBaselineParameters)
    randomization: TendonRandomizationParameters = field(default_factory=TendonRandomizationParameters)
    damping: dict[str, float] = field(
        default_factory=lambda: {
            "gst": 20.0,
            "dft": 30.0,
            "edt1": 30.0,
            "edt2": 30.0,
            "kft": 30.0,
        }
    )

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> TendonParameters:
        """Typed defaults, overridden by the given ``tendons:`` mapping (unknown keys raise)."""
        params = cls()
        if values:
            _merge_dataclass(params, values, path="tendons")
        return params

    def to_tendon_constants(self, *, device: Any | None = None):
        import torch

        from forrest_tendons.models.analytic.constants import (
            DEFAULT_DEVICE,
            N_CHAIN_LINKS_PER_LEG,
            N_CONNECTOR_OFFSETS,
            N_JOINTS,
            N_RADII,
            TendonConstants,
        )

        baseline = self.baseline
        constants = TendonConstants()
        target_device = DEFAULT_DEVICE if device is None else device

        for name in TENDON_NAMES:
            setattr(constants, f"{name}_stiffness", float(baseline.stiffness[name]))

        constants.gst_spring_rest_length = float(baseline.lengths["gst_spring_rest"])
        constants.upper_gst_length = float(baseline.lengths["upper_gst"])
        constants.lower_gst_length = float(baseline.lengths["lower_gst"])
        constants.dft_length = float(baseline.lengths["dft"])
        constants.edt1_length = float(baseline.lengths["edt1"])
        constants.edt2_length = float(baseline.lengths["edt2"])
        constants.kft_length = float(baseline.lengths["kft"])

        constants.joint_offsets_theta = torch.deg2rad(
            _named_tensor(baseline.joint_offsets_theta_deg, JOINT_INDEX, N_JOINTS, device=target_device)
        )
        constants.joint_directions = _named_tensor(
            baseline.joint_directions, JOINT_INDEX, N_JOINTS, device=target_device
        )
        constants.pulley_radii = _named_tensor(
            baseline.pulley_radii, PULLEY_RADIUS_INDEX, N_RADII, device=target_device
        )
        constants.chain_link_lengths = _named_tensor(
            baseline.chain_link_lengths, CHAIN_LINK_INDEX, N_CHAIN_LINKS_PER_LEG, device=target_device
        )
        constants.connector_link_lengths_longitudinal = _named_tensor(
            baseline.connector_link_lengths_longitudinal,
            CONNECTOR_LINK_INDEX,
            N_CONNECTOR_OFFSETS,
            device=target_device,
        )
        constants.connector_link_lengths_lateral = _named_tensor(
            baseline.connector_link_lengths_lateral,
            CONNECTOR_LINK_INDEX,
            N_CONNECTOR_OFFSETS,
            device=target_device,
        )
        constants.gst_phi_23_j3 = math.radians(float(baseline.angles_deg["gst_phi_23_j3"]))
        constants.angle_4prime5_to_j44prime = math.radians(float(baseline.angles_deg["angle_4prime5_to_j44prime"]))
        return constants

    def to_tendon_randomization_ranges(self):
        from forrest_tendons.models.analytic.constants import TendonConstantRandomizationRanges

        randomization = self.randomization
        return TendonConstantRandomizationRanges(
            gst_stiffness=_as_range(randomization.stiffness["gst"]),
            dft_stiffness=_as_range(randomization.stiffness["dft"]),
            edt1_stiffness=_as_range(randomization.stiffness["edt1"]),
            edt2_stiffness=_as_range(randomization.stiffness["edt2"]),
            kft_stiffness=_as_range(randomization.stiffness["kft"]),
            gst_spring_rest_length=_as_range(randomization.lengths["gst_spring_rest"]),
            upper_gst_length=_as_range(randomization.lengths["upper_gst"]),
            lower_gst_length=_as_range(randomization.lengths["lower_gst"]),
            dft_length=_as_range(randomization.lengths["dft"]),
            edt1_length=_as_range(randomization.lengths["edt1"]),
            edt2_length=_as_range(randomization.lengths["edt2"]),
            kft_length=_as_range(randomization.lengths["kft"]),
            joint_offsets_theta=_named_range_list(randomization.joint_offsets_theta, JOINT_INDEX, len(JOINT_INDEX)),
            pulley_radii=_named_range_list(randomization.pulley_radii, PULLEY_RADIUS_INDEX, len(PULLEY_RADIUS_INDEX)),
            chain_link_lengths=_named_range_list(
                randomization.chain_link_lengths, CHAIN_LINK_INDEX, len(CHAIN_LINK_INDEX)
            ),
            connector_link_lengths_longitudinal=_named_range_list(
                randomization.connector_link_lengths_longitudinal, CONNECTOR_LINK_INDEX, len(CONNECTOR_LINK_INDEX)
            ),
            connector_link_lengths_lateral=_named_range_list(
                randomization.connector_link_lengths_lateral, CONNECTOR_LINK_INDEX, len(CONNECTOR_LINK_INDEX)
            ),
            gst_phi_23_j3=_as_range(randomization.angles["gst_phi_23_j3"]),
            angle_4prime5_to_j44prime=_as_range(randomization.angles["angle_4prime5_to_j44prime"]),
        )

    def tendon_damping(self) -> dict[str, float]:
        return {name: _as_damping_value(value) for name, value in self.damping.items()}


def load_tendon_parameters(path: str | os.PathLike[str]) -> TendonParameters:
    """Load the ``tendons:`` section of a profile: one YAML file, or a directory of them.

    Files are merged in order (``includes:`` first, then the file itself), so later files override earlier ones.
    Works for both IsaacNext's layout (``base.yaml``, ``train.yaml``, ...) and forrest-mujoco's (one file per
    topic, e.g. ``tendons.yaml``).
    """
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Forrest parameter file or directory does not exist: {path}")
    params = TendonParameters()
    for file_path, parameters in iter_forrest_config_items(path):
        section = parameters.get("tendons")
        if section is None:
            continue
        if not isinstance(section, dict):
            raise ValueError(f"'tendons' must be a mapping: {file_path}")
        _merge_dataclass(params, section, path=f"tendons ({file_path.name})")
    return params


def iter_forrest_config_items(path: Path) -> list[tuple[Path, dict[str, Any]]]:
    items = []
    for file_path in iter_forrest_config_files(path):
        items.extend(_load_forrest_config_file(file_path, visited=set()))
    return items


def iter_forrest_config_files(path: Path) -> list[Path]:
    if path.is_dir():
        files = [path / filename for filename in PROFILE_CONFIG_FILENAMES if (path / filename).exists()]
        files += sorted(p for p in path.glob("*.yaml") if p.name not in PROFILE_CONFIG_FILENAMES)
        if not files:
            raise FileNotFoundError(f"Forrest config directory contains no YAML files: {path}")
        return files
    return [path]


def _load_forrest_config_file(file_path: Path, *, visited: set[Path]) -> list[tuple[Path, dict[str, Any]]]:
    file_path = file_path.resolve()
    if file_path in visited:
        raise ValueError(f"Cyclic Forrest config include detected: {file_path}")
    visited.add(file_path)

    with file_path.open("r", encoding="utf-8") as file:
        parameters = yaml.safe_load(file) or {}
    if not isinstance(parameters, dict):
        raise ValueError(f"Forrest parameter file must contain a mapping at top level: {file_path}")

    includes = parameters.pop("includes", [])
    if isinstance(includes, (str, os.PathLike)):
        includes = [includes]
    if not isinstance(includes, list):
        raise ValueError(f"Forrest config 'includes' must be a string or list: {file_path}")

    items = []
    for include in includes:
        include_path = Path(include).expanduser()
        if not include_path.is_absolute():
            include_path = file_path.parent / include_path
        if include_path.is_dir():
            for include_file_path in iter_forrest_config_files(include_path):
                items.extend(_load_forrest_config_file(include_file_path, visited=visited))
        else:
            items.extend(_load_forrest_config_file(include_path, visited=visited))
    if parameters:
        items.append((file_path, parameters))
    return items



def _merge_dataclass(target: Any, values: dict[str, Any], *, path: str) -> None:
    field_names = {field_.name for field_ in fields(target)}
    for key, value in values.items():
        if key not in field_names:
            raise ValueError(f"Unknown Forrest parameter '{path}.{key}'")

        current = getattr(target, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge_dataclass(current, value, path=f"{path}.{key}")
        elif isinstance(current, dict) and isinstance(value, dict):
            _merge_dict(current, value, path=f"{path}.{key}")
        else:
            setattr(target, key, value)


def _merge_dict(target: dict[str, Any], values: dict[str, Any], *, path: str) -> None:
    for key, value in values.items():
        if key not in target:
            raise ValueError(f"Unknown Forrest parameter '{path}.{key}'")
        target[key] = value


def _named_tensor(
    values: dict[str, float],
    index_map: dict[str, int],
    length: int,
    *,
    device: Any | None = None,
):
    import torch

    missing = sorted(set(index_map) - set(values))
    unknown = sorted(set(values) - set(index_map))
    if missing:
        raise ValueError(f"Missing named tendon constants: {missing}")
    if unknown:
        raise ValueError(f"Unknown named tendon constants: {unknown}")

    indexed = {index_map[name]: float(value) for name, value in values.items()}
    kwargs = {"dtype": torch.float32}
    if device is not None:
        kwargs["device"] = device
    return torch.tensor(_list_from_index_dict(indexed, length), **kwargs)


def _named_range_list(
    values: dict[str, tuple[float, float] | list[float]],
    index_map: dict[str, int],
    length: int,
) -> list[tuple[float, float]]:
    missing = sorted(set(index_map) - set(values))
    unknown = sorted(set(values) - set(index_map))
    if missing:
        raise ValueError(f"Missing named tendon randomization ranges: {missing}")
    if unknown:
        raise ValueError(f"Unknown named tendon randomization ranges: {unknown}")

    indexed = {index_map[name]: _as_range(value) for name, value in values.items()}
    return _list_from_index_dict(indexed, length)


def _list_from_index_dict(values: dict[int, Any], length: int) -> list[Any]:
    if set(values) != set(range(length)):
        raise ValueError(f"Expected consecutive indices 0..{length - 1}, got: {sorted(values)}")
    return [values[index] for index in range(length)]


def _as_range(value: tuple[float, float] | list[float]) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"Expected a two-value range, got: {value}")
    return (float(value[0]), float(value[1]))


def _as_damping_value(value: float | tuple[float, float] | list[float]) -> float:
    if isinstance(value, (tuple, list)):
        if len(value) != 2 or float(value[0]) != float(value[1]):
            raise ValueError(f"Tendon damping must be a scalar or fixed two-value range, got: {value}")
        return float(value[0])
    return float(value)
