"""ROS 2 configuration derived from `models/<v>/sensors.json` and `PolicyInterface`, plus Isaac export."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from forrest_core.cfg.robot import RobotCfg
from forrest_core.interface import PolicyInterface
from forrest_core.paths import DEFAULT_MODEL_VERSION, MODEL_DIRS


@dataclass
class QosCfg:
    reliability: str = "best_effort"
    depth: int = 10


@dataclass
class TopicCfg:
    topic: str = ""
    msg: str = ""
    qos: str = "sensor_data"
    rate_hz: float = 200.0


@dataclass
class Ros2Cfg:
    """ROS 2 node parameters derived from `sensors.json` + `PolicyInterface`."""

    namespace: str = "/forrest"
    control_hz: float = 50.0
    joint_map: list[str] = field(default_factory=list)
    topics: dict[str, TopicCfg] = field(default_factory=dict)
    qos: dict[str, QosCfg] = field(
        default_factory=lambda: {
            "sensor_data": QosCfg(reliability="best_effort", depth=10),
            "reliable": QosCfg(reliability="reliable", depth=10),
        }
    )

    @classmethod
    def from_model(
        cls,
        model_version: str = DEFAULT_MODEL_VERSION,
        *,
        robot: RobotCfg | None = None,
        interface: PolicyInterface | None = None,
    ) -> Ros2Cfg:
        mdir = MODEL_DIRS.get(model_version)
        sensors_path = mdir / "sensors.json" if mdir is not None else None
        topics: dict[str, TopicCfg] = {}
        namespace = "/forrest"
        if sensors_path is not None and sensors_path.is_file():
            raw = json.loads(sensors_path.read_text(encoding="utf-8"))
            namespace = str(raw.get("namespace", namespace))
            for s in raw.get("sensors", []):
                r = s.get("ros", {})
                topics[s["name"]] = TopicCfg(
                    topic=str(r.get("topic", "")),
                    msg=str(r.get("msg", "")),
                    qos=str(r.get("qos", "sensor_data")),
                    rate_hz=float(r.get("rate_hz", 200.0)),
                )
            act = raw.get("actuators", {}).get("ros")
            if act:
                topics["joint_commands"] = TopicCfg(
                    topic=str(act.get("topic", "")),
                    msg=str(act.get("msg", "")),
                    qos=str(act.get("qos", "reliable")),
                    rate_hz=float(act.get("rate_hz", 200.0)),
                )
        control_hz = 1.0 / robot.control_dt if robot is not None else 50.0
        joint_map = list(interface.joint_names) if interface is not None else []
        return cls(namespace=namespace, control_hz=control_hz, joint_map=joint_map, topics=topics)

    def to_ros2_parameters(self, *, sim_id: str, interface: PolicyInterface | None = None) -> dict[str, Any]:
        """Standard ROS 2 YAML parameter structure (`<node>: ros__parameters: ...`)."""
        params: dict[str, Any] = {
            "sim_id": sim_id,
            "namespace": self.namespace,
            "control_hz": self.control_hz,
            "joint_map": list(self.joint_map),
            "topics": {k: asdict(v) for k, v in self.topics.items()},
            "qos": {k: asdict(v) for k, v in self.qos.items()},
        }
        if interface is not None:
            params["action_scale"] = list(interface.action_scale)
            params["default_joint_pos"] = list(interface.default_joint_pos)
            params["obs_dim"] = interface.obs_dim
            params["action_dim"] = interface.action_dim
        return {"forrest_policy_node": {"ros__parameters": params}}


def export_isaac_dict(cfg: Any) -> dict[str, Any]:
    """Export `ForrestCfg` simulation parameters into IsaacNext's YAML layout."""
    from forrest_core.yamlio import to_plain

    sim = cfg.sim_dict()
    act = dict(sim["actuators"])
    act.pop("motor_model", None)
    return to_plain(
        {
            "tendons": sim["tendons"],
            "actuation": act,
            "training": {
                "events": {
                    "foot_dynamic_friction_range": [
                        float(cfg.robot.foot_friction),
                        float(cfg.robot.foot_friction),
                    ]
                }
            },
            "sim2real": sim["sim2real"],
        }
    )
