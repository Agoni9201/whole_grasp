"""Seeded layouts in tabletop coordinates. All objects are independent free bodies."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .env import ASSETS, BASE_SCENE, NeroSimEnv

FAMILIES = ("single_clear", "single_side_occluded", "corridor_occluded", "clutter_multi")
STANDARD_FAMILIES = ("S1_Light", "S2_Moderate_Blind", "S3_Heavy_Blocked", "S4_MultiLayer")

# Real-robot aligned object catalog (matching /home/yxdw/project/data/train1201 & test1201).
# Each entry defines tabletop center z, lateral half-width (y) for occluder clearance, mass, and geometry.
TARGET_OBJECTS = (
    "box",
    "red_cube",
    "banana",
    "apple",
    "bottle",
    "cup",
    "tomato",
    "cucumber",
    "carrot",
    "eggplant",
    "potato",
    "radish",
    "tissue",
)

_MESH_SPECS = {
    "banana": dict(
        mesh="fruit/Banana.STL",
        tex="fruit/mesh/yellow-banana.png",
        scale=0.00075,
        center=np.array([104.4849, 20.8058, 28.2558]),
        half_z=0.0215,
        half_y=0.017,
        mass=0.065,
        rgba="0.95 0.84 0.20 1",
    ),
    "apple": dict(
        mesh="fruit/Apple.STL",
        tex="fruit/mesh/red-apple.png",
        scale=0.00080,
        center=np.array([30.8843, 44.6328, 34.9250]),
        half_z=0.025,
        half_y=0.026,
        mass=0.070,
        rgba="0.82 0.16 0.12 1",
    ),
    "bottle": dict(
        mesh="fruit/bottle.obj",
        tex="fruit/mesh/bottle.png",
        scale=0.72,
        center=np.array([-0.0153, -0.0235, 0.0925]),
        half_z=0.070,
        half_y=0.025,
        mass=0.095,
        rgba="0.22 0.52 0.80 1",
    ),
    "cup": dict(
        mesh="fruit/cup.obj",
        tex="fruit/mesh/cup.png",
        scale=0.58,
        center=np.array([-0.0003, -0.0017, 0.0573]),
        half_z=0.034,
        half_y=0.029,
        mass=0.060,
        rgba="0.86 0.84 0.78 1",
    ),
    "tomato": dict(
        mesh="fruit/tomato.obj",
        tex="fruit/mesh/tomato.png",
        scale=0.078,
        center=np.array([0.0, 0.0, 0.0]),
        half_z=0.036,
        half_y=0.039,
        mass=0.075,
        rgba="1 1 1 1",
    ),
    "cucumber": dict(
        mesh="fruit/cucumber.obj",
        tex="fruit/mesh/cucumber.png",
        scale=0.155,
        center=np.array([0.0, 0.0, 0.0]),
        half_z=0.016,
        half_y=0.015,
        mass=0.085,
        rgba="1 1 1 1",
    ),
    "carrot": dict(
        mesh="fruit/carrot.obj",
        tex="fruit/mesh/carrot.png",
        scale=0.135,
        center=np.array([0.0, 0.0, 0.0]),
        half_z=0.020,
        half_y=0.020,
        mass=0.070,
        rgba="1 1 1 1",
        horiz=True,
    ),
    "eggplant": dict(
        mesh="fruit/eggplant.obj",
        tex="fruit/mesh/eggplant.png",
        scale=0.115,
        center=np.array([0.0, 0.0, 0.0]),
        half_z=0.028,
        half_y=0.028,
        mass=0.095,
        rgba="1 1 1 1",
        horiz=True,
    ),
    "potato": dict(
        mesh="fruit/potato.obj",
        tex="fruit/mesh/potato.png",
        scale=0.064,
        center=np.array([0.0, 0.0, 0.0]),
        half_z=0.026,
        half_y=0.031,
        mass=0.080,
        rgba="1 1 1 1",
        euler_deg=(90.0, 0.0, 0.0),
    ),
    "radish": dict(
        mesh="fruit/radish.obj",
        tex=None,
        scale=0.130,
        center=np.array([0.0, 0.0, 0.0]),
        half_z=0.024,
        half_y=0.024,
        mass=0.090,
        rgba="0.94 0.93 0.89 1",
        horiz=True,
    ),
}

_PRIMITIVE_SPECS = {
    "box": dict(kind="box", size=[0.019, 0.019, 0.024], half_z=0.025, half_y=0.019, mass=0.024, rgba="0.84 0.24 0.12 1"),
    "red_cube": dict(kind="box", size=[0.020, 0.020, 0.020], half_z=0.021, half_y=0.020, mass=0.028, rgba="0.88 0.14 0.12 1"),
    "tissue": dict(kind="box", size=[0.052, 0.030, 0.022], half_z=0.023, half_y=0.030, mass=0.055, rgba="0.95 0.95 0.97 1"),
}


def _numbers(values):
    return " ".join(f"{x:.14g}" for x in values)


def _extent_on_axis(env, name, axis):
    """Support interval of the collision geometry on a world-frame unit axis."""
    geom = env.model.geom(name)
    pose = env.data.geom(name)
    local = pose.xmat.reshape(3,3).T @ axis
    size = geom.size
    kind = geom.type.item()
    mid = pose.xpos @ axis
    if kind == mj.mjtGeom.mjGEOM_MESH:
        mesh = env.model.mesh(geom.dataid.item())
        vertices = env.model.mesh_vert[mesh.vertadr.item():mesh.vertadr.item()+mesh.vertnum.item()]
        projections = vertices @ local + mid
        return projections.min(), projections.max()
    if kind == mj.mjtGeom.mjGEOM_BOX:
        radius = np.abs(local) @ size
    elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
        radius = size[0]*np.linalg.norm(local[:2])+size[1]*abs(local[2])
    elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
        radius = size[0]+size[1]*abs(local[2])
    elif kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
        radius = np.linalg.norm(local*size)
    else:
        raise ValueError(f"Unsupported layout geometry {kind}")
    return mid-radius,mid+radius


def settled_obstacles(env):
    rows = []
    for layout in env.obstacle_layout:
        if "support_body" in layout:
            axis = env.data.geom("tabletop").xmat.reshape(3, 3)[:, 2]
            _, end = _extent_on_axis(env, layout["support_body"] + "_geom", axis)
            start, _ = _extent_on_axis(env, layout["body"] + "_geom", axis)
            rows.append(dict(layout, settled_support_gap_m=float(start-end),
                             settled_center_base_m=env.body_position_base(layout["body"]).tolist()))
            continue
        axis = env.layout_y_world * (-1 if layout["body"]=="left" else 1)
        _,end = _extent_on_axis(env,"target_geom",axis)
        start,_ = _extent_on_axis(env,layout["body"]+"_geom",axis)
        rows.append(dict(layout,settled_lateral_gap_m=float(start-end),
                         settled_center_base_m=env.body_position_base(layout["body"]).tolist()))
    return rows


def _scene_xml(table):
    root = ET.parse(BASE_SCENE).getroot()
    mjcf = ASSETS / "agilex_nero/mjcf"
    root.find("compiler").set("meshdir", str(mjcf))
    root.find("include").set("file", str(mjcf / "nero7.xml"))
    assets = root.find("asset")
    if assets is None:
        assets = ET.SubElement(root, "asset")
    world = root.find("worldbody")
    surface = world.find("body[@name='table']")
    if table == "horizontal":
        # Use the real pipeline's horizontal fallback (base z = -0.005 m).
        surface.set("pos", "0.94 0.6 0.74")
        surface.set("zaxis", "0 0 1")
    return root, assets, world, surface


def _add_catalog_object(assets, add, name, target_object):
    if target_object in _MESH_SPECS:
        spec = _MESH_SPECS[target_object]
        mesh_name = f"{name}_{target_object}_mesh"
        ET.SubElement(assets, "mesh", name=mesh_name, file=str(ASSETS / spec["mesh"]),
                      scale=_numbers([spec["scale"]] * 3))
        geom_kwargs = dict(mesh=mesh_name, pos=_numbers(-spec["scale"] * spec["center"]))
        tex_rel = spec.get("tex")
        tex_path = (ASSETS / tex_rel) if tex_rel else None
        if tex_path is not None and tex_path.exists():
            tex_name = f"{name}_{target_object}_tex"
            mat_name = f"{name}_{target_object}_mat"
            ET.SubElement(assets, "texture", name=tex_name, type="2d", file=str(tex_path))
            ET.SubElement(assets, "material", name=mat_name, texture=tex_name, rgba=spec["rgba"])
            geom_kwargs["material"] = mat_name
            rgba = None
        else:
            rgba = spec["rgba"]
        if "euler_deg" in spec:
            body_rot = Rotation.from_euler("xyz", spec["euler_deg"], degrees=True)
        elif spec.get("horiz"):
            body_rot = Rotation.from_euler("y", np.pi / 2.0)
        else:
            body_rot = None
        add(name, "mesh", [0, 0, spec["half_z"]], None, spec["mass"], rgba, body_rot=body_rot, **geom_kwargs)
    else:
        spec = _PRIMITIVE_SPECS[target_object]
        # Lay elongated vegetables (cucumber/carrot/eggplant/radish) horizontally along local X.
        body_rot = Rotation.from_euler("y", np.pi / 2.0) if spec.get("horiz") else None
        add(name, spec["kind"], [0, 0, spec["half_z"]], spec["size"], spec["mass"], spec["rgba"], body_rot=body_rot)

    return spec


class SimSceneManager:
    def build(self, family="single_clear", scene_seed=0, *, table="tilted", q_init=None, viewer=False, target_object=None, obstacle_layout=None):
        if family not in (*FAMILIES, *STANDARD_FAMILIES) or table not in ("horizontal", "tilted"):
            raise ValueError("Unknown scene family or tabletop")
        if target_object is None:
            target_object = "red_cube" if family in STANDARD_FAMILIES else "box"
        if target_object not in TARGET_OBJECTS:
            raise ValueError(f"Unknown target_object {target_object!r}; expected one of {TARGET_OBJECTS}")
        if family in ("S3_Heavy_Blocked", "S4_MultiLayer") and target_object not in ("red_cube", "box", "tissue"):
            raise ValueError(f"{family} requires a flat box target to support the stack")
        rng = np.random.default_rng(scene_seed)
        root, assets, world, surface = _scene_xml(table)
        origin = np.fromstring(surface.get("pos"), sep=" ")
        normal = np.fromstring(surface.get("zaxis"), sep=" ")
        # MJCF zaxis is the shortest rotation from +Z to the specified normal.
        tilt = Rotation.align_vectors(normal[None, :], [[0., 0., 1.]])[0]
        orient = tilt * Rotation.from_euler("z", rng.uniform(-.06, .06))
        xy = np.array([.40, -.055]) + rng.uniform(-.012, .012, 2)
        anchor = origin + tilt.apply([*xy, 0.])

        def add(name, kind, center, size, mass, color, body_rot=None, **kwargs):
            rot = orient if body_rot is None else (orient * body_rot)
            body = ET.SubElement(world, "body", name=name, pos=_numbers(anchor + orient.apply(center)),
                                 quat=_numbers(rot.as_quat()[[3, 0, 1, 2]]))
            ET.SubElement(body, "freejoint", name=f"{name}_free")
            geom = ET.SubElement(body, "geom", name=f"{name}_geom", type=kind,
                                 mass=str(mass), condim="6", friction="1.0 0.005 0.001", **kwargs)
            if color is not None:
                geom.set("rgba", color)
            if size:
                geom.set("size", _numbers(size))
            return body

        spec = _add_catalog_object(assets, add, "target", target_object)
        target_half_y = spec["half_y"]

        # Optional caliper measurements in the same layout-local axes as the seeded fixture.
        overrides = {}
        source = "seeded_sim_fixture"
        if obstacle_layout is not None:
            record = json.loads(Path(obstacle_layout).read_text())
            entries = record["obstacles"]
            overrides = {r["body"]: r for r in entries}
            required = {"single_side_occluded":{"side_bottle"},"corridor_occluded":{"left","right"}}
            if (family not in required or record["family"]!=family or set(overrides)!=required[family]
                    or len(entries)!=len(overrides) or not str(record["source"]).strip()):
                raise ValueError("Measured obstacle layout must identify the family, source and every obstacle")
            source = record["source"]
        layout = []
        if family == "single_side_occluded":
            # Upright tabletop bottle. A flat cylindrical collision base avoids the
            # scanned plastic bottom balancing on a single mesh vertex.
            height = rng.uniform(.218, .226)
            gap = rng.uniform(.0175, .0205)
            radius = .021
            # Place the bottle beside an end on long produce, leaving a central jaw corridor.
            if target_object in _MESH_SPECS:
                half_length = .078 if target_object=="banana" else target_half_y
            else:
                half_length = sum(spec["size"]) if spec.get("horiz") else spec["size"][0]
            x_offset = -.010 - .85*max(0.,half_length-.025)
            if overrides:
                bottle = overrides["side_bottle"]
                height, radius, gap, x_offset = (bottle["height_m"],bottle["diameter_m"]/2,
                                                 bottle["nominal_side_gap_m"],bottle["longitudinal_offset_m"])
                if not np.isfinite([height,radius,gap,x_offset]).all() or min(height,radius)<=0 or gap<0:
                    raise ValueError("Invalid measured bottle geometry")
            body = add("side_bottle", "cylinder", [x_offset, target_half_y+gap+radius, height/2+.001],
                       [radius, height/2], .22, "0 0 0 0", solref=".008 1",priority="1")
            # Flat inset sole below the circular rim gives the solver a stable support polygon.
            ET.SubElement(body,"geom",name="bottle_sole",type="box",size=_numbers([radius*.70,radius*.70,.001]),
                          pos=_numbers([0,0,-height/2+.0005]),mass="0",rgba="0 0 0 0",
                          condim="6",friction="1 .005 .001")
            bounds = np.array([[-.063938,-.056809,-.003153],[.033260,.009812,.188148]])
            scale = np.array([2*radius,2*radius,height]) / np.diff(bounds, axis=0)[0]
            ET.SubElement(assets, "mesh", name="side_bottle_mesh", file=str(ASSETS/"fruit/bottle.obj"),
                          scale=_numbers(scale))
            ET.SubElement(assets, "texture", name="side_bottle_label", type="2d", file=str(ASSETS/"fruit/mesh/bottle.png"))
            ET.SubElement(assets, "material", name="side_bottle_mat", texture="side_bottle_label")
            ET.SubElement(body, "geom", type="mesh", mesh="side_bottle_mesh", material="side_bottle_mat",
                          pos=_numbers(-scale*bounds.mean(0)), mass="0", contype="0", conaffinity="0",
                          group="2")
            layout.append(dict(body="side_bottle", object_type="bottle", height_m=height,
                               diameter_m=2*radius, longitudinal_offset_m=x_offset, nominal_side_gap_m=gap))
        elif family == "corridor_occluded":
            # Two upright pocket-tissue cartons block the transverse jaw orientation.
            for side, sign in (("left",-1),("right",1)):
                gap = rng.uniform(.019,.024)
                size = np.array([.104,.036,.115])
                x_offset = 0.
                if overrides:
                    carton = overrides[side]
                    size = np.asarray(carton["size_m"],dtype=float)
                    gap, x_offset = carton["nominal_side_gap_m"], carton.get("longitudinal_offset_m",0.)
                    if size.shape!=(3,) or not np.all(np.isfinite(size)) or min(size)<=0 or not np.isfinite([gap,x_offset]).all() or gap<0:
                        raise ValueError("Invalid measured carton geometry")
                add(side,"box",[x_offset,sign*(target_half_y+gap+size[1]/2),size[2]/2+.001],
                    list(size/2),.085,".91 .85 .68 1")
                layout.append(dict(body=side,object_type="tissue_carton",size_m=size.tolist(),
                                   nominal_side_gap_m=gap,longitudinal_offset_m=x_offset))
        elif family == "clutter_multi":
            count = int(rng.integers(3, 6))
            add("block", "box", [.075, 0, .018], [.035, .032, .017], .08, ".25 .47 .58 1")
            # Millimetre STL; place the center of its measured AABB at the free-body origin.
            ET.SubElement(assets, "mesh", name="clutter_apple_mesh", file=str(ASSETS / "fruit/Apple.STL"),
                          scale=".00065 .00065 .00065")
            add("apple", "mesh", [.075, 0, .056], None, .035, ".65 .14 .08 1",
                mesh="clutter_apple_mesh", pos=_numbers(-.00065*np.array([30.884334, 44.632799, 34.924998])))
            if count >= 4:
                add("cylinder", "cylinder", [.035, .062, .026], [.022, .025], .06, ".38 .57 .26 1")
            if count == 5:
                add("cube", "box", [-.050, .035, .021], [.019, .020, .020], .04, ".75 .57 .22 1")
        elif family == "S2_Moderate_Blind":
            # On the camera side of the target. A gap remains along the other approach axes.
            height, radius, gap, x_offset = .160, .021, .018, -.023
            add("side_post", "box", [x_offset, target_half_y + gap + radius, height/2 + .001],
                [radius, radius, height/2], .085, ".28 .54 .79 1")
            layout.append(dict(body="side_post", object_type="post", size_m=[2*radius, 2*radius, height],
                               longitudinal_offset_m=x_offset, nominal_side_gap_m=gap))
        elif family in ("S3_Heavy_Blocked", "S4_MultiLayer"):
            target_top = spec["half_z"] + spec["size"][2]
            if family == "S3_Heavy_Blocked":
                layers = [("obs_block", "target", [.004, .003], [.052, .048, .044], .037, ".24 .49 .71 1")]
            else:
                layers = [("obs_mid", "target", [.003, 0.], [.054, .052, .040], .036, ".24 .49 .71 1"),
                          ("obs_top", "obs_mid", [-.003, .002], [.036, .036, .036], .026, ".88 .64 .23 1")]
            z = target_top
            for name, support, offset, size, mass, color in layers:
                center = [*offset, z + size[2]/2 + .0002]
                add(name, "box", center, list(np.asarray(size)/2), mass, color)
                layout.append(dict(body=name, object_type="block", support_body=support,
                                   size_m=size, center_layout_m=center))
                z += size[2] + .0002
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        env = NeroSimEnv(model, q_init=q_init, surface_seed=scene_seed, viewer=viewer)
        env.target_object = target_object
        env.obstacle_layout = layout
        env.layout_y_world = orient.apply([0.,1.,0.])
        env.layout_source = source
        return env
