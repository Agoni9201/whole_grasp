"""Nero gripper feedback and signed distances to fixed-body and finger CAD."""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import binary_fill_holes

from .grasp_geometry import _axis_vector
from .paths import PROJECT_ROOT
from .transforms import _make_T_from_pose
from .visualization import get_o3d


OPEN_FINGER_CAD_PADDING_M = .001
_SOLID_VOXEL_M = .0004


class _SolidCAD:
    def __init__(self, o3d, mesh, T_tcp_mesh, padding=0.):
        self.T_tcp_mesh = T_tcp_mesh
        self.padding = float(padding)
        self.lower = mesh.get_min_bound()
        self.upper = mesh.get_max_bound()
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=1)
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        self.tensor = o3d.core.Tensor

        # The exported STL has seams and non-manifold edges. Use the original
        # triangles for metric distance and flood-fill a sub-mm surface grid
        # for the sign. Treat surface voxels as interior conservatively; this
        # affects only the sub-mm boundary, not exterior surface distances.
        step = _SOLID_VOXEL_M
        grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
            mesh, step, self.lower - 2 * step, self.upper + 2 * step
        )
        self.origin = np.asarray(grid.origin, dtype=float)
        indices = np.asarray([voxel.grid_index for voxel in grid.get_voxels()])
        surface = np.zeros(tuple(indices.max(axis=0) + 3), dtype=bool)
        surface[tuple(indices.T)] = True
        self.solid = binary_fill_holes(surface)
        if not np.any(self.solid & ~surface):
            raise ValueError("Nero CAD does not enclose a volume at 0.4 mm resolution")

    def nearest(self, points, T_base_tcp):
        """Return the point index and signed surface clearance minus padding."""
        T_base_mesh = T_base_tcp @ self.T_tcp_mesh
        local = (points - T_base_mesh[:3, 3]) @ T_base_mesh[:3, :3]
        # AABB distances bound triangle distances. An exact distance for the
        # closest AABB point bounds the remaining search without thinning points.
        offsets = np.maximum(np.maximum(self.lower - local, local - self.upper), 0.)
        lower_sq = np.einsum("ij,ij->i", offsets, offsets)
        seed = int(np.argmin(lower_sq))
        upper = float(self._surface_distances(local[seed:seed + 1])[0])
        indices = np.flatnonzero(lower_sq <= (upper + 1e-6) ** 2)
        distances = self._signed_clearances(local[indices])
        closest = int(np.argmin(distances))
        return int(indices[closest]), float(distances[closest])

    def neighborhood_clearance(self, points, T_base_tcp, sample_count):
        """Average signed CAD clearances around the point with least clearance."""
        closest, minimum = self.nearest(points, T_base_tcp)
        neighbors = min(sample_count, len(points)) - 1
        if neighbors <= 0:
            return closest, minimum, [minimum]
        offsets = points - points[closest]
        distance_sq = np.einsum("ij,ij->i", offsets, offsets)
        distance_sq[closest] = np.inf
        nearby = np.argpartition(distance_sq, neighbors - 1)[:neighbors]
        T_base_mesh = T_base_tcp @ self.T_tcp_mesh
        local = (points[nearby] - T_base_mesh[:3, 3]) @ T_base_mesh[:3, :3]
        clearances = [minimum, *self._signed_clearances(local).tolist()]
        return closest, float(np.mean(clearances)), clearances

    def _signed_clearances(self, local):
        distances = self._surface_distances(local)
        cells = np.floor((local - self.origin) / _SOLID_VOXEL_M).astype(int)
        in_grid = np.all((cells >= 0) & (cells < self.solid.shape), axis=1)
        distances[in_grid] *= np.where(self.solid[tuple(cells[in_grid].T)], -1., 1.)
        return distances.astype(float) - self.padding

    def violating_indices(self, points, T_base_tcp, required):
        """Exact failing samples for display, with an AABB broad phase."""
        T_base_mesh = T_base_tcp @ self.T_tcp_mesh
        local = (points - T_base_mesh[:3, 3]) @ T_base_mesh[:3, :3]
        offsets = np.maximum(np.maximum(self.lower - local, local - self.upper), 0.)
        indices = np.flatnonzero(np.einsum("ij,ij->i", offsets, offsets)
                                 <= max(float(required) + self.padding, 0.) ** 2)
        if not len(indices):
            return indices
        return indices[self._signed_clearances(local[indices]) < required]

    def _surface_distances(self, local):
        return self.scene.compute_distance(
            self.tensor(np.asarray(local, dtype=np.float32)), nthreads=1
        ).numpy()


class _FingerCAD(_SolidCAD):
    def __init__(self, o3d, mesh, T_tcp_mesh):
        super().__init__(o3d, mesh, T_tcp_mesh, OPEN_FINGER_CAD_PADDING_M)


class _BodyCAD:
    """Fixed mounting flange and palm, excluding both contact fingers."""

    padding = 0.

    def __init__(self, parts):
        self.parts = parts
        self._tcp_query = None

    def nearest(self, points, T_base_tcp):
        return min((part.nearest(points, T_base_tcp) for part in self.parts),
                   key=lambda result: result[1])

    def nearest_tcp(self, points):
        # A rigidly attached payload and the palm keep the same relative pose
        # throughout a joint sweep. Reuse only an identical cloud; closing or
        # re-anchoring the payload changes its TCP coordinates and invalidates it.
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        cached = self._tcp_query
        if cached is not None and np.array_equal(points, cached[0]):
            return cached[1]
        result = self.nearest(points, np.eye(4))
        self._tcp_query = (points.copy(), result)
        return result

    def violating_indices_tcp(self, points, required):
        return np.unique(np.concatenate([
            part.violating_indices(points, np.eye(4), required) for part in self.parts]))


def gripper_body_cad(args):
    return _load_gripper_body_cad(tuple(args.tcp_offset))


@lru_cache(maxsize=4)
def _load_gripper_body_cad(tcp_offset):
    from .graspgenx_integration import _joint_transform

    root = ET.parse(PROJECT_ROOT / "models/nero_with_gripper.urdf").getroot()
    joints = {joint.attrib["name"]: joint for joint in root.findall("joint")}
    T_tcp_mount = (np.linalg.inv(_make_T_from_pose(tcp_offset))
                   @ _joint_transform(joints["gripper_flange_joint"].find("origin")))
    T_tcp_base = T_tcp_mount @ _joint_transform(joints["gripper_base_joint"].find("origin"))
    o3d = get_o3d()
    parts = []
    for name, T_tcp_link in (("gripper_flange", T_tcp_mount), ("gripper_base", T_tcp_base)):
        collision = root.find(f"./link[@name='{name}']/collision")
        geometry = collision.find("./geometry/mesh")
        # SolidWorks' exported URDF paths predate the repository's models/meshes
        # layout. Use the same source STL files as the GenX gripper asset builder.
        path = PROJECT_ROOT / "models/meshes" / Path(geometry.attrib["filename"]).name
        mesh = o3d.io.read_triangle_mesh(str(path))
        if len(mesh.triangles) == 0:
            raise ValueError(f"Missing Nero body CAD triangles in {path}")
        scale = np.fromstring(geometry.attrib.get("scale", "1 1 1"), sep=" ")
        if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError(f"Invalid Nero body CAD scale in {path}")
        mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices) * scale)
        parts.append(_SolidCAD(o3d, mesh, T_tcp_link @ _joint_transform(collision.find("origin"))))
    return _BodyCAD(tuple(parts))


def open_finger_cad(args):
    from .graspgenx_integration import gripper_asset

    asset, opening = gripper_asset(args)
    return _load_open_finger_cad(
        asset, opening, tuple(args.tcp_offset), args.tool_approach_axis, args.tcp_gripper_width_axis
    )


@lru_cache(maxsize=4)
def _load_open_finger_cad(asset, opening, tcp_offset, approach_axis, width_axis):
    from .graspgenx_integration import _joint_transform, canonical_to_tcp

    asset_dir = PROJECT_ROOT / "third_party/GraspGenX/assets/x_grippers" / asset
    root = ET.parse(asset_dir / "gripper.urdf").getroot()
    joints = {joint.attrib["name"]: joint for joint in root.findall("joint")}
    args = SimpleNamespace(
        gripper_open_width=opening, tcp_offset=tcp_offset,
        tool_approach_axis=approach_axis, tcp_gripper_width_axis=width_axis,
    )
    T_tcp_base = (
        np.linalg.inv(canonical_to_tcp(args))
        @ _joint_transform(joints["world_to_gripper_flange"].find("origin"))
        @ _joint_transform(joints["gripper_base_joint"].find("origin"))
    )
    o3d = get_o3d()
    fingers = {}
    width = _axis_vector(width_axis)
    for number, displacement in ((1, opening / 2), (2, -opening / 2)):
        joint = joints[f"gripper_joint{number}"]
        slide = np.eye(4)
        slide[:3, 3] = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ") * displacement
        child = joint.find("child").attrib["link"]
        collision = root.find(f"./link[@name='{child}']/collision")
        mesh_path = asset_dir / collision.find("./geometry/mesh").attrib["filename"]
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        if len(mesh.triangles) == 0:
            raise ValueError(f"Missing Nero finger CAD triangles in {mesh_path}")
        T_tcp_mesh = T_tcp_base @ _joint_transform(joint.find("origin")) @ slide @ _joint_transform(collision.find("origin"))
        finger_side = int(np.sign(width @ (T_tcp_mesh[:3, :3] @ mesh.get_center() + T_tcp_mesh[:3, 3])))
        fingers[f"gripper_finger_{finger_side:+d}"] = _FingerCAD(o3d, mesh, T_tcp_mesh)
    if set(fingers) != {"gripper_finger_-1", "gripper_finger_+1"}:
        raise ValueError("Nero open finger CAD does not match the configured jaw axis")
    return fingers


def urdf_gripper_enabled(args=None):
    return bool(getattr(args, "urdf_gripper_collision", False)) if args is not None else False


def read_sdk_gripper_opening(arm, args=None):
    try:
        status = arm.get_gripper_status()
    except Exception:
        return None
    for key in ("value", "width", "opening"):
        if isinstance(status, dict) and key in status:
            try:
                return float(status[key])
            except (TypeError, ValueError):
                continue
        value = getattr(status, key, None)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return None


def initialize_gripper_geometry(args=None):
    return None
