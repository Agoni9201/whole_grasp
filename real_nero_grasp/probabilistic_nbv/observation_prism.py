"""Collision checks for the fixed observation workspace."""

from xml.etree import ElementTree as ET

import coal
import numpy as np
from scipy.spatial import ConvexHull

from .. import collision
from ..arm_collision_geometry import arm_capsules, read_stl_triangles
from ..graspgenx_integration import _joint_transform, canonical_to_tcp, gripper_asset
from ..gripper_geometry import OPEN_FINGER_CAD_PADDING_M
from ..paths import PROJECT_ROOT
from ..table_plane import TablePlane
from ..transforms import _make_T_from_pose
from ..types import PlanNotExecutable
from .self_collision import _box_capsule_gaps


def open_gripper_parts(args):
    asset, opening = gripper_asset(args)
    source = PROJECT_ROOT / "third_party/GraspGenX/assets/x_grippers" / asset
    robot = ET.parse(source / "gripper.urdf").getroot()
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    frames = {"world": np.eye(4)}

    def frame(link):
        if link not in frames:
            joint = joints[link]
            local = _joint_transform(joint.find("origin"))
            if joint.get("type") == "prismatic":
                sign = 1 if joint.get("name").endswith("1") else -1
                shift = np.fromstring(joint.find("axis").get("xyz"), sep=" ") * sign * opening / 2
                local[:3, 3] += local[:3, :3] @ shift
            frames[link] = frame(joint.find("parent").get("link")) @ local
        return frames[link]

    flange_from_canonical = _make_T_from_pose(args.tcp_offset) @ np.linalg.inv(canonical_to_tcp(args))
    for link in robot.findall("link"):
        for part in link.findall("collision"):
            mesh = part.find("geometry/mesh")
            vertices = read_stl_triangles(source / mesh.get("filename")).reshape(-1, 3)
            pose = flange_from_canonical @ frame(link.get("name")) @ _joint_transform(part.find("origin"))
            vertices = vertices @ pose[:3, :3].T + pose[:3, 3]
            vertices = np.unique(vertices, axis=0)
            hull = ConvexHull(vertices)
            packed = coal.StdVec_Vec3s()
            for point in vertices[hull.vertices]:
                packed.append(point)
            name = link.get("name")
            padding = OPEN_FINGER_CAD_PADDING_M if name.startswith("gripper_link") else 0.
            yield name, coal.ConvexBase.convexHull(packed, True, "Qt"), vertices[hull.vertices], padding


class ObservationPrism:
    """Static box checked along each observation route in addition to the live scene."""

    min_clearance_m = 0.005

    def __init__(self, pool, args):
        self.args = args
        self.chain = collision._load_urdf_joint_chain(args)
        plane = TablePlane.from_plane(pool.table_plane)
        size = pool.protected_size_xyz_m
        axes = plane.T_base_from_table()[:3, :3]
        center = pool.center_base_m + np.asarray(plane.normal) * size[2] / 2
        self.box = collision._CollisionBox(center, axes, size / 2, "observation_workspace")
        self.shape = coal.Box(*size)
        self.pose = coal.Transform3s(axes, center)
        self.request = coal.DistanceRequest()
        self.request.enable_signed_distance = True
        self.request.gjk_tolerance = 1e-7
        self.request.epa_tolerance = 1e-7
        camera = collision._camera_collision_geometry(
            np.eye(4), args, 0.055, handeye_transform_hook=lambda *_: pool.T_flange_cam)
        if not camera or any(not isinstance(box, collision._CollisionBox) for box in camera):
            raise ValueError("the observation pool requires the calibrated wrist camera boxes")
        self.rigid = [(box.name, coal.Box(*(2 * box.half_extents)), box.axes, box.center, 0.)
                      for box in camera]
        self.rigid.extend((name, shape, np.eye(3), np.zeros(3), padding)
                          for name, shape, _, padding in open_gripper_parts(args))

    def clearance(self, q):
        _, flange, frames = collision._urdf_chain_frames(q, self.args)
        a, b, radii, names = zip(*arm_capsules(self.args, self.chain, frames))
        gaps = _box_capsule_gaps(self.box, np.asarray(a), np.asarray(b), np.asarray(radii))
        rotation, position = flange[:3, :3], flange[:3, 3]
        pairs = list(zip(gaps, names))
        for name, shape, axes, offset, padding in self.rigid:
            transform = coal.Transform3s(rotation @ axes, position + rotation @ offset)
            gap = coal.distance(self.shape, self.pose, shape, transform, self.request, coal.DistanceResult())
            pairs.append((gap - padding, name))
        if not all(np.isfinite(gap) for gap, _ in pairs):
            raise ValueError("non-finite observation workspace clearance")
        return min(pairs)

    def require_clear(self, waypoints, *, use_async):
        """Check both endpoints and the same joint interpolation used for dispatch."""
        for edge, (start, end) in enumerate(zip(waypoints, waypoints[1:])):
            delta = end - start
            intervals = max(1, int(np.ceil(np.rad2deg(np.max(np.abs(delta))) / 0.25)))
            for step in range(int(edge != 0), intervals + 1):
                alpha = step / intervals
                q = (collision.nero_async_joint_sample(start, end, alpha)
                     if use_async else start + alpha * delta)
                gap, part = self.clearance(q)
                if gap < self.min_clearance_m:
                    raise PlanNotExecutable(
                        f"observation workspace edge {edge} at {alpha:.3f}: {part} "
                        f"clearance {gap * 1000:.2f} mm < {self.min_clearance_m * 1000:.2f} mm")
