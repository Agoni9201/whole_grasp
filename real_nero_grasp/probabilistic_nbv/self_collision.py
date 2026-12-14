"""Sample Nero observation paths against the repository's robot geometry."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .. import collision
from ..arm_collision_geometry import arm_capsules, resolve_mesh


@dataclass(frozen=True, slots=True)
class SelfCollisionResult:
    passed: bool
    clearance_m: float
    pair: tuple[str, str]
    sample_count: int = 1
    segment_index: int | None = None
    segment_fraction: float | None = None

    @property
    def reason(self):
        location = "" if self.segment_index is None else (
            f" at edge {self.segment_index}, fraction {self.segment_fraction:.3f}"
        )
        return f"self-collision clearance {self.clearance_m * 1000:.2f} mm ({' / '.join(self.pair)}){location}"


def _capsule_gaps(a, b, radii, first, second):
    """Exact centerline distance, including point and parallel segments."""
    p, q = a[first], a[second]
    u, v = b[first] - p, b[second] - q
    w = p - q
    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    uu, vv, uv = dot(u, u), dot(v, v), dot(u, v)
    uw, vw = dot(u, w), dot(v, w)

    def clamp_ratio(projection, length2):
        return np.clip(np.divide(projection, length2, out=np.zeros_like(length2), where=length2 > 0), 0, 1)

    offsets = np.stack((
        w - clamp_ratio(vw, vv)[:, None] * v,
        w + u - clamp_ratio(vw + uv, vv)[:, None] * v,
        w + clamp_ratio(-uw, uu)[:, None] * u,
        w - v + clamp_ratio(uv - uw, uu)[:, None] * u,
    ))
    best = np.min(np.sum(offsets**2, axis=-1), axis=0)
    cross = np.cross(u, v)
    denominator = dot(cross, cross)
    s = dot(np.cross(v, w), cross)
    t = dot(np.cross(u, w), cross)
    interior = (denominator > 0) & (s >= 0) & (s <= denominator) & (t >= 0) & (t <= denominator)
    if interior.any():
        best[interior] = np.minimum(best[interior], dot(w, cross)[interior]**2 / denominator[interior])
    return np.sqrt(best) - radii[first] - radii[second]


def _box_capsule_gaps(box, a, b, radii):
    """Exact distance to the box solid, minus capsule radius."""
    origin = (a - box.center) @ box.axes
    delta = (b - a) @ box.axes
    half = box.half_extents
    # Crossings of box face planes partition each segment into intervals
    # with a fixed set of active coordinates in the squared-distance function.
    with np.errstate(divide="ignore", invalid="ignore"):
        crossings = (np.stack((-half - origin, half - origin), axis=1)
                     / delta[:, None, :]).reshape(-1, 6)
    crossings = np.where(np.isfinite(crossings), np.clip(crossings, 0, 1), 0)
    knots = np.sort(np.column_stack((np.zeros(len(a)), crossings, np.ones(len(a)))), axis=1)
    lo, hi = knots[:, :-1], knots[:, 1:]
    midpoint = origin[:, None, :] + ((lo + hi) * 0.5)[..., None] * delta[:, None, :]
    active = np.abs(midpoint) > half
    offset = np.where(active, origin[:, None, :] - np.copysign(half, midpoint), 0)
    slope = np.where(active, delta[:, None, :], 0)
    denominator = np.sum(slope**2, axis=-1)
    t = np.divide(-np.sum(offset * slope, axis=-1), denominator,
                  out=lo.copy(), where=denominator > 0)
    samples = origin[:, None, :] + np.clip(t, lo, hi)[..., None] * delta[:, None, :]
    outside = np.maximum(np.abs(samples) - half, 0)
    return np.sqrt(np.min(np.sum(outside**2, axis=-1), axis=1)) - radii


@lru_cache(maxsize=8)
def _collision_meshes(path, urdf_mtime, link_names):
    """Load the same scaled, link-local collision STLs used by the capsule fitter."""
    import coal

    loader = coal.MeshLoader()
    result = {}
    for link in ET.parse(path).getroot().findall("link"):
        name = link.get("name")
        if name not in link_names:
            continue
        meshes = []
        for element in link.findall("collision"):
            mesh = element.find("geometry/mesh")
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            local_pose = collision._urdf_origin_transform(element.find("origin"))
            geometry = loader.load(str(resolve_mesh(path, mesh.get("filename"))), scale)
            meshes.append((geometry, local_pose))
        result[name] = tuple(meshes)
    if set(result) != set(link_names) or not all(result.values()):
        raise ValueError("missing URDF collision meshes for the self-collision chain")
    return result


class _SelfCollisionModel:
    def __init__(self, args):
        if getattr(args, "arm_collision_model", None) != "urdf_capsules":
            raise ValueError("self-collision checks require the per-link URDF capsules")
        self.args = args
        self.chain = collision._load_urdf_joint_chain(args)
        base = str(args.ik_base_link)
        self.base_capsules = arm_capsules(args, ({"child": base},), {base: np.eye(4)})
        self.link_index = {name: i for i, name in enumerate((base, *(j["child"] for j in self.chain)))}
        self.camera = collision.handeye_transform(args.calib_json, args.handeye_convention)
        self.pair_names = None
        try:
            import coal
        except ImportError:
            # The original padded envelopes still give a conservative lower bound.
            self.coal = None
        else:
            self.coal = coal
            urdf = Path(args.ik_urdf).resolve()
            self.meshes = _collision_meshes(str(urdf), urdf.stat().st_mtime_ns, tuple(self.link_index))
            self.request = coal.DistanceRequest()
            self.request.enable_signed_distance = True

    def _camera_geometry(self, flange, args, radius):
        return collision._camera_collision_geometry(
            flange, args, radius, handeye_transform_hook=lambda *a: self.camera)

    def _set_pairs(self, names):
        self.links = [name.removeprefix("urdf_").rsplit("_part", 1)[0] if name.startswith("urdf_") else None
                      for name in names]
        links = [self.link_index.get(name) for name in self.links]
        pairs = []
        for i, upstream in enumerate(links):
            if upstream is None:
                continue
            for j in range(i + 1, len(names)):
                downstream = links[j]
                if (downstream is not None and downstream - upstream >= 2) or (
                    downstream is None and upstream <= 4
                ):
                    pairs.append((i, j))
        self.first, self.second = np.asarray(pairs, dtype=int).T
        self.arm_pairs = {
            (self.links[i], self.links[j]) for i, j in pairs if links[j] is not None
        }
        self.attachment_pairs = np.asarray([links[j] is None for _, j in pairs])
        self.upstream = np.flatnonzero([index is not None and index <= 4 for index in links])
        self.pair_names = names

    def _mesh_gap(self, pair, frames, placed):
        coal = self.coal
        for link in pair:
            if link not in placed:
                models = []
                for geometry, local in self.meshes[link]:
                    pose = frames[link] @ local
                    rigid = coal.Transform3s(pose[:3, :3].copy(), pose[:3, 3].copy())
                    models.append((geometry, rigid))
                placed[link] = models
        return min(coal.distance(a, ta, b, tb, self.request, coal.DistanceResult())
                   for a, ta in placed[pair[0]] for b, tb in placed[pair[1]])

    def clearance(self, q):
        centers, flange, frames = collision._urdf_chain_frames(q, self.args)
        shapes = self.base_capsules + collision._motion_robot_capsules(
            q, self.args, open_gripper=True, urdf_chain_geometry_hook=lambda *_: (centers, flange),
            camera_collision_capsules_hook=self._camera_geometry)
        boxes = [shape for shape in shapes if isinstance(shape, collision._CollisionBox)]
        capsules = [shape for shape in shapes if not isinstance(shape, collision._CollisionBox)]
        a, b, radii, names = map(tuple, zip(*capsules))
        a, b, radii = np.asarray(a), np.asarray(b), np.asarray(radii)
        required = {"camera_body", "camera_mount", "gripper_body", "gripper_finger_-1", "gripper_finger_+1"}
        if not required.issubset({*names, *(box.name for box in boxes)}):
            raise ValueError("incomplete wrist collision geometry")
        if not np.isfinite(a).all() or not np.isfinite(b).all() or not (np.isfinite(radii) & (radii > 0)).all():
            raise ValueError("invalid self-collision geometry")
        if names != self.pair_names:
            self._set_pairs(names)
        first, second = self.first, self.second
        gaps = _capsule_gaps(a, b, radii, first, second)
        nearest = int(np.argmin(gaps if self.coal is None else np.where(self.attachment_pairs, gaps, np.inf)))
        gap, pair = float(gaps[nearest]), (names[first[nearest]], names[second[nearest]])
        for box in boxes:
            if not (np.isfinite(box.center).all() and np.isfinite(box.axes).all() and
                    (np.isfinite(box.half_extents) & (box.half_extents > 0)).all()):
                raise ValueError(f"invalid self-collision box: {box.name}")
            idx = self.upstream
            box_gaps = _box_capsule_gaps(box, a[idx], b[idx], radii[idx])
            nearest = int(np.argmin(box_gaps))
            if box_gaps[nearest] < gap:
                gap, pair = float(box_gaps[nearest]), (names[idx[nearest]], box.name)
        if self.coal is not None:
            # Padded link envelopes can overlap around joint housings even when
            # their CAD surfaces are separated. Refine any pair whose envelope
            # lower bound can still improve the smallest measured gap.
            remaining = self.arm_pairs.copy()
            placed = {}
            for index in np.argsort(gaps, kind="stable"):
                if gaps[index] >= gap:
                    break
                arm_pair = self.links[first[index]], self.links[second[index]]
                if arm_pair in remaining:
                    remaining.remove(arm_pair)
                    mesh_gap = self._mesh_gap(arm_pair, frames, placed)
                    if not np.isfinite(mesh_gap):
                        raise ValueError(f"invalid URDF mesh clearance for {arm_pair}")
                    if mesh_gap < gap:
                        gap, pair = float(mesh_gap), arm_pair
        if not np.isfinite(gap):
            raise ValueError("non-finite self-collision clearance")
        return gap, pair


def _margin(value):
    if not np.isfinite(value) or value < 0:
        raise ValueError("self-collision clearance must be finite and nonnegative")
    return value


def check_endpoint_self_collision(q_rad, args, *, min_clearance_m=0.005):
    """Check non-adjacent links and the wrist assembly versus base through link4."""
    q = np.asarray(q_rad, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("expected seven finite joint angles")
    margin = _margin(min_clearance_m)
    gap, pair = _SelfCollisionModel(args).clearance(q)
    return SelfCollisionResult(gap >= margin, gap, pair)


def check_trajectory_self_collision(waypoints_rad, args, *, sample_step_rad=0.03,
                                    min_clearance_m=0.005, executor_mode="move_j"):
    """Check the modeled joint path, including every waypoint and both endpoints."""
    points = np.asarray(waypoints_rad, dtype=float)
    if points.ndim != 2 or points.shape[1] != 7 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("expected at least two waypoints of seven finite joint angles")
    if executor_mode not in {"mit", "move_j"}:
        raise ValueError("self-collision path mode must be 'mit' or 'move_j'")
    if not np.isfinite(sample_step_rad) or sample_step_rad <= 0:
        raise ValueError("self-collision sample step must be finite and positive")
    margin = _margin(min_clearance_m)
    model = _SelfCollisionModel(args)
    best, count = None, 0
    for i, (start, end) in enumerate(zip(points, points[1:])):
        delta = end - start
        intervals = max(1, int(np.ceil(np.max(np.abs(delta)) / sample_step_rad)))
        for step in range(int(i != 0), intervals + 1):
            alpha = step / intervals
            q = (collision.nero_async_joint_sample(start, end, alpha)
                 if executor_mode == "move_j" else start + alpha * delta)
            gap, pair = model.clearance(q)
            count += 1
            if gap < margin:
                return SelfCollisionResult(False, gap, pair, count, i, alpha)
            if best is None or gap < best.clearance_m:
                best = SelfCollisionResult(True, gap, pair, count, i, alpha)
    return SelfCollisionResult(True, best.clearance_m, best.pair, count, best.segment_index, best.segment_fraction)
