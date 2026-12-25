"""Unit tests for `forrest_playground.model_export`."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from forrest_playground.model_export import HUNG_Z, cluster, find_free_root, replace_root_for_mode

_MINIMAL_MJCF = """<mujoco>
  <size nkey="1"/>
  <worldbody>
    <body name="base_assy_v2_1" pos="0 0 1.3">
      <joint name="root_joint" type="free"/>
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <keyframe><key name="home" qpos="0 0 1.3 1 0 0 0"/></keyframe>
</mujoco>"""


def test_find_free_root_and_replace_modes():
    for mode, expected_joints in [
        ("free", ["root_joint"]),
        ("hung", []),
        ("planar", ["base_tx", "base_tz"]),
        ("pitch", ["base_tx", "base_tz", "base_ry"]),
    ]:
        root = ET.fromstring(_MINIMAL_MJCF)
        body, j = find_free_root(root)
        assert body.get("name") == "base_assy_v2_1" and j.get("type") == "free"
        base = replace_root_for_mode(root, mode)
        assert base == "base_assy_v2_1"
        jnames = [el.get("name") for el in body.findall("joint")]
        assert jnames == expected_joints
        if mode == "hung":
            assert body.get("pos") == f"0 0 {HUNG_Z}"
            assert root.find("keyframe") is None

    with pytest.raises(ValueError, match="unknown setup mode"):
        replace_root_for_mode(ET.fromstring(_MINIMAL_MJCF), "invalid")


def test_cluster_deduplicates_close_vertices():
    tris = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.0001, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        ]
    )
    pos, faces = cluster(tris, cell=0.01)
    assert len(pos) == 3
    assert len(faces) == 2
