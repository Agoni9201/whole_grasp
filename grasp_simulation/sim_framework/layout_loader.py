"""Build editable tabletop layouts using the existing Nero scene and object catalog."""
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from sim_backend.env import NeroSimEnv
from sim_backend.scenes import TARGET_OBJECTS, _add_catalog_object, _extent_on_axis, _numbers, _scene_xml


def _vector(value, size, label):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite numbers")
    return result


def load_layout(path, *, scene_seed=0, q_init=None, viewer=False):
    """Load YAML into a NeroSimEnv. XY offsets use the tabletop axes."""
    path = Path(path).resolve()
    layout = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(layout, dict):
        raise ValueError("Expected a YAML layout mapping")
    table = layout.get("table", "tilted")
    if table not in ("tilted", "horizontal"):
        raise ValueError("table must be tilted or horizontal")
    target = layout.get("target")
    obstacles = layout.get("obstacles", [])
    if not isinstance(target, dict) or target.get("object") not in TARGET_OBJECTS:
        raise ValueError(f"target.object must be one of {TARGET_OBJECTS}")
    if not isinstance(obstacles, list):
        raise ValueError("obstacles must be a list")
    entries = {"target": target}
    for entry in obstacles:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name.strip() or name in entries:
            raise ValueError(f"Expected a unique obstacle name, got {name!r}")
        entries[name] = entry

    root, assets, world, surface = _scene_xml(table)
    origin = np.fromstring(surface.get("pos"), sep=" ")
    normal = np.fromstring(surface.get("zaxis"), sep=" ")
    tilt = Rotation.align_vectors(normal[None, :], [[0., 0., 1.]])[0]
    up = tilt.apply([0., 0., 1.])
    bodies, positions, records = {}, {}, {}

    def add_entry(name, ancestors=()):
        if name in bodies:
            return
        if name in ancestors:
            raise ValueError(f"Cyclic stack_on reference: {' -> '.join((*ancestors, name))}")
        entry = entries[name]
        support = entry.get("stack_on")
        if support is None:
            if "xy_offset_m" in entry:
                raise ValueError(f"{name}.xy_offset_m requires stack_on")
            xy = _vector(entry.get("xy_m"), 2, f"{name}.xy_m")
        else:
            if name == "target" or not isinstance(support, str) or support not in entries or "xy_m" in entry:
                raise ValueError(f"Invalid stack_on reference for {name}")
            add_entry(support, (*ancestors, name))
            xy = positions[support] + _vector(entry.get("xy_offset_m", [0, 0]), 2, f"{name}.xy_offset_m")
        positions[name] = xy
        if "rpy_deg" in entry:
            if any(k in entry for k in ("roll_deg", "pitch_deg", "yaw_deg")):
                raise ValueError(f"{name} cannot combine rpy_deg with roll_deg/pitch_deg/yaw_deg")
            roll, pitch, yaw = (float(x) for x in _vector(entry["rpy_deg"], 3, f"{name}.rpy_deg"))
        else:
            roll = float(entry.get("roll_deg", 0))
            pitch = float(entry.get("pitch_deg", 0))
            yaw = float(entry.get("yaw_deg", 0))
            if not np.isfinite([roll, pitch, yaw]).all():
                raise ValueError(f"{name} roll_deg/pitch_deg/yaw_deg must be finite")
        # Extrinsic tabletop-frame XYZ: roll (X) -> pitch (Y) -> yaw (Z around tabletop normal).
        # Example: pitch_deg=90 lays an upright bottle flat along +X, then yaw_deg rotates it on the table.
        orient = tilt * Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True)

        def add(body_name, kind, center, size, mass, color, body_rot=None, **kwargs):
            rot = orient if body_rot is None else orient * body_rot
            body = ET.SubElement(world, "body", name=body_name,
                                 pos=_numbers(origin + tilt.apply([*xy, 0.])),
                                 quat=_numbers(rot.as_quat()[[3, 0, 1, 2]]))
            bodies[name] = body
            ET.SubElement(body, "freejoint", name=f"{body_name}_free")
            geom = ET.SubElement(body, "geom", name=f"{body_name}_geom", type=kind,
                                 mass=str(mass), condim="6", friction="1.0 0.005 0.001", **kwargs)
            if size is not None:
                geom.set("size", _numbers(size))
            if color is not None:
                geom.set("rgba", color)

        record = dict(body=name, xy_m=xy.tolist(), roll_deg=roll, pitch_deg=pitch, yaw_deg=yaw)
        if support is not None:
            record["support_body"] = support
        if "object" in entry:
            obj = entry["object"]
            if obj not in TARGET_OBJECTS or "type" in entry:
                raise ValueError(f"Invalid catalog object for {name}: {obj!r}")
            _add_catalog_object(assets, add, name, obj)
            record["object_type"] = obj
        else:
            kind = entry.get("type")
            if kind not in ("box", "cylinder"):
                raise ValueError(f"{name} requires a catalog object, box, or cylinder")
            size = _vector(entry.get("size_m"), 3 if kind == "box" else 2, f"{name}.size_m")
            mass = float(entry.get("mass_kg", .05))
            color = _vector(entry.get("rgba", [.22, .50, .72, 1.]), 4, f"{name}.rgba")
            if np.any(size <= 0) or not np.isfinite(mass) or mass <= 0 or np.any((color < 0) | (color > 1)):
                raise ValueError(f"Invalid dimensions, mass, or color for {name}")
            add(name, kind, None, size / 2, mass, _numbers(color))
            record.update(object_type=kind, size_m=size.tolist())
        records[name] = record

    for name in entries:
        add_entry(name)

    def compile_model():
        return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    # Compile once to measure the true support heights of meshes and rotated primitives.
    model = compile_model()
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    geometry = SimpleNamespace(model=model, data=data)
    tops = {}
    for name, record in records.items():
        lo, hi = _extent_on_axis(geometry, f"{name}_geom", up)
        support = record.get("support_body")
        bottom = origin @ up + .001 if support is None else tops[support] + .0002
        dz = bottom - lo
        body = bodies[name]
        body.set("pos", _numbers(np.fromstring(body.get("pos"), sep=" ") + up * dz))
        tops[name] = hi + dz

    env = NeroSimEnv(compile_model(), q_init=q_init, surface_seed=scene_seed, viewer=viewer)
    env.target_object = target["object"]
    env.obstacle_layout = [records[name] for name in entries if name != "target"]
    env.layout_y_world = tilt.apply([0., 1., 0.])
    env.layout_source = str(path)
    return env
