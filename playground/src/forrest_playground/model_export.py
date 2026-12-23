"""Model export and shared MuJoCo XML / geom / actuator helpers for the playground adapter."""

from __future__ import annotations

import hashlib
import re
import struct
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

import numpy as np

MODES = ("planar", "pitch", "hung")
HUNG_Z = 0.12  # torso origin height when hung (feet clear the floor by ~0.1 m)


def find_free_root(root: ET.Element) -> tuple[ET.Element, ET.Element]:
    """Find the floating-base body and its `<joint type='free'/>` (or `root_joint`)."""
    worldbody = root.find("worldbody")
    if worldbody is not None:
        for body in worldbody.findall("body"):
            for j in body.findall("joint"):
                if j.get("type") == "free" or j.get("name") == "root_joint":
                    return body, j
    raise ValueError("MJCF has no floating-base body with a free joint")


def replace_root_for_mode(root: ET.Element, mode: str, *, torso_spring: float = 0.0) -> str:
    """Replace the floating root joint with `hung`, `planar` (x/z), or `pitch` (x/z/ry). Returns base body name."""
    body, free_joint = find_free_root(root)
    if mode == "free":
        return body.get("name") or ""
    body.remove(free_joint)
    key = root.find("keyframe")
    if key is not None:
        root.remove(key)
    size = root.find("size")
    if size is not None and size.get("nkey"):
        del size.attrib["nkey"]
    if mode == "hung":
        body.set("pos", f"0 0 {HUNG_Z}")
    elif mode in ("planar", "pitch"):
        joints = [("base_tx", "slide", "1 0 0"), ("base_tz", "slide", "0 0 1")]
        if mode == "pitch":
            joints.append(("base_ry", "hinge", "0 1 0"))
        for i, (n, t, axis) in enumerate(joints):
            el = ET.Element("joint", name=n, type=t, axis=axis, limited="false")
            if n == "base_ry" and torso_spring:
                el.set("stiffness", str(torso_spring))
            body.insert(i, el)
    else:
        raise ValueError(f"unknown setup mode: {mode!r}")
    return body.get("name") or ""


def side_of_body(m, b: int) -> str | None:
    """Return `'l'` or `'r'` by walking up `m`'s kinematic tree to the first leg joint, else `None`."""
    import mujoco

    jo = mujoco.mjtObj.mjOBJ_JOINT
    while b > 0:
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            n = mujoco.mj_id2name(m, jo, j) or ""
            if re.match(r"^[lr](\d|p\d)", n):
                return n[0]
        b = int(m.body_parentid[b])
    return None


def discover_leg_geoms(m, leg_order: Sequence[str] = ("l", "r")) -> np.ndarray:
    """Map each geom id in `m` to its leg index (`0`/`1`) if it is a mesh collision geom on a leg, else `-1`."""
    import mujoco

    side_to_idx = {s: i for i, s in enumerate(leg_order)}
    leg_of = np.full(m.ngeom, -1, dtype=np.int32)
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] != 0:
            side = side_of_body(m, int(m.geom_bodyid[g]))
            if side in side_to_idx:
                leg_of[g] = side_to_idx[side]
    return leg_of


def actuator_ids_for_joints(m, joint_names: Sequence[str]) -> list[int]:
    """Resolve MuJoCo joint actuator indices corresponding to `joint_names` in order."""
    import mujoco

    return [
        next(
            a
            for a in range(m.nu)
            if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a, 0] == m.joint(n).id
        )
        for n in joint_names
    ]


def write_hulls(src: Path, meshdir: Path, out: Path) -> dict:
    """Convex hull of each collision mesh as MuJoCo computes it (`mesh_graph`), in the compiled mesh frame."""
    import mujoco

    root = ET.parse(src).getroot()
    root.find("compiler").set("meshdir", str(meshdir))
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    hulls = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] == 0:
            continue
        gname = m.geom(g).name
        mid = m.geom_dataid[g]
        mname = m.mesh(mid).name
        vadr, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        verts = m.mesh_vert[vadr : vadr + nv]
        gr = m.mesh_graph[m.mesh_graphadr[mid] :]
        numvert, numface = int(gr[0]), int(gr[1])
        faces = np.array(gr[2 + 3 * numvert + 3 * numface : 2 + 3 * numvert + 6 * numface], dtype=np.int64).reshape(
            -1, 3
        )
        tri = verts[faces].astype(np.float32)
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        rec = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        rec["n"], rec["v"] = nrm, tri
        payload = b"forrest playground convex hull".ljust(80, b" ") + struct.pack("<I", len(tri)) + rec.tobytes()
        digest = hashlib.sha256(payload).hexdigest()[:8]
        hname = f"hull_{mname}_{digest}"
        fname = f"{hname}.stl"
        dest = out / fname
        if not dest.exists():
            dest.write_bytes(payload)
        hulls[gname] = {
            "mesh": hname,
            "file": fname,
            "pos": " ".join(f"{x:.9g}" for x in m.geom_pos[g]),
            "quat": " ".join(f"{x:.9g}" for x in m.geom_quat[g]),
        }
    return hulls


def strip_and_root(
    src: Path, mode: str, collision_meshes: set[str], hulls: dict | None = None
) -> tuple[str, list[dict]]:
    root = ET.parse(src).getroot()
    root.find("compiler").set("meshdir", "../meshes")
    visual = []
    asset = root.find("asset")
    mesh_file = {m.get("name"): (m.get("file"), m.get("scale", "1 1 1")) for m in asset.findall("mesh")}

    def walk(body):
        for g in list(body.findall("geom")):
            if g.get("type") == "mesh" and g.get("contype") == "0":
                f, sc = mesh_file[g.get("mesh")]
                visual.append(
                    {
                        "body": body.get("name"),
                        "mesh": g.get("mesh"),
                        "file": f,
                        "scale": [float(x) for x in sc.split()],
                        "pos": [float(x) for x in g.get("pos", "0 0 0").split()],
                        "quat": [float(x) for x in g.get("quat", "1 0 0 0").split()],
                    }
                )
                body.remove(g)
        for b in body.findall("body"):
            walk(b)

    for b in root.find("worldbody").findall("body"):
        walk(b)
    for m in list(asset.findall("mesh")):
        if m.get("name") not in collision_meshes or hulls:
            asset.remove(m)
    if hulls:
        for g in root.iter("geom"):
            h = hulls.get(g.get("name"))
            if h:
                g.set("mesh", h["mesh"])
                g.set("pos", h["pos"])
                g.set("quat", h["quat"])
        added: set[str] = set()
        for h in hulls.values():
            if h["mesh"] not in added:
                ET.SubElement(asset, "mesh", name=h["mesh"], file=h["file"])
                added.add(h["mesh"])
    replace_root_for_mode(root, mode)
    return ET.tostring(root, encoding="unicode"), visual


def read_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    if 84 + 50 * n != len(data):
        raise ValueError(f"{path} is not a binary STL")
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    return rec["v"].astype(np.float64)


def cluster(tris: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    v = tris.reshape(-1, 3)
    key = np.floor(v / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    nv = inv.max() + 1
    pos = np.zeros((nv, 3))
    cnt = np.zeros(nv)
    np.add.at(pos, inv, v)
    np.add.at(cnt, inv, 1)
    pos = (pos / cnt[:, None]).astype(np.float32)
    f = inv.reshape(-1, 3)
    keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    return pos, f[keep].astype(np.uint32)
