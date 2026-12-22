"""Compute voxel arrival visibility with a shared DDA and a compact ROI output."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_edt

from .target_region import _pinhole_with_size
from .raycast import batch_raycast_first_hit, BatchedDDA, _prepare_rays, compute_ray_bounds, transform_rays_to_base
from .voxel_map import SemanticLabel


@dataclass(frozen=True, slots=True)
class VisibilityConfig:
    model: str = "R1_soft"
    unknown_transmittance: float = 0.92
    apply_unknown_decay_only_in_roi: bool = True
    transmission_cutoff: float = 1e-4
    non_target_dilation_voxels: int = 1
    max_ray_distance: float = 1.2
    valid_depth_range: tuple[float, float] = (0.10, 1.50)
    roi_preclip: bool = True
    non_target_support_columns: bool = True

    target_underneath_transmittance: float = 0.55
    target_underneath_gain_weight: float = 1.4
    obstacle_shadow_weight: float = 0.40
    target_visibility_power: float = 2.0
    initial_novelty_saturation_deg: float = 25.0
    side_novelty_saturation_deg: float = 45.0
    grazing_decay_start_deg: float = 55.0
    grazing_decay_end_deg: float = 75.0
    grazing_min_weight: float = 1.0

    def __post_init__(self):
        if not 0 <= self.target_underneath_transmittance <= 1 or not 0 < self.obstacle_shadow_weight <= 1:
            raise ValueError("invalid target transmission or obstacle shadow weight")
        if not 0 < self.grazing_min_weight <= 1:
            raise ValueError("grazing_min_weight must be in (0, 1]")
        if not (0 <= self.grazing_decay_start_deg < self.grazing_decay_end_deg <= 90):
            raise ValueError("grazing decay angles must satisfy 0 <= start < end <= 90")
        for angle in (self.initial_novelty_saturation_deg, self.side_novelty_saturation_deg):
            if not 0 < angle <= 90:
                raise ValueError("novelty saturation must be in (0, 90]")
        for value in (self.target_visibility_power, self.target_underneath_gain_weight):
            if not np.isfinite(value) or value < 0:
                raise ValueError("visibility power and target gain weight must be finite and nonnegative")
        names = {"r1": "R1", "r1_soft": "R1_soft", "r2": "R2"}
        if not isinstance(self.model, str) or self.model.lower() not in names:
            raise ValueError("visibility model must be R1, R1_soft or R2")
        object.__setattr__(self, "model", names[self.model.lower()])
        if not 0 <= self.unknown_transmittance <= 1:
            raise ValueError("unknown_transmittance must be in [0, 1]")
        if not 0 <= self.transmission_cutoff <= 1:
            raise ValueError("transmission_cutoff must be in [0, 1]")


@dataclass(frozen=True, slots=True, eq=False)
class RayVisibilityStatistics:
    """Residual mass and optional sum of R2 first-hit probabilities at traced termination."""

    transmission_end: np.ndarray
    hit_probability_sum: np.ndarray | None
    steps: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class VisibilityResult:
    eval_bbox_ijk: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    visibility_local: np.ndarray
    rays_total: int
    rays_in_roi: int
    rays_traced: int
    elapsed_s: float
    device: str
    ray_statistics: RayVisibilityStatistics | None = None


def _support_columns(voxel_map, occupied, non_target, *, excluded_label=SemanticLabel.TARGET):
    """Extrude measured surfaces toward the table along its normal."""
    below_table = voxel_map.table_below_mask()
    seeds = np.argwhere(non_target & ~below_table)
    support = np.zeros(voxel_map.shape, dtype=bool)
    if not len(seeds):
        return support

    normal = np.asarray(voxel_map.table_plane.normal)
    # From voxel centers every column crosses grid faces at the same offsets.
    # Rasterize that shared sequence once, including oblique face crossings.
    max_distance = voxel_map.table_plane.signed_height(voxel_map.grid_to_world(seeds)).max()
    resolution = voxel_map.resolution
    distances, steps = [], []
    for axis in np.flatnonzero(normal):
        faces = (np.arange(voxel_map.shape[axis]) + 0.5) * resolution / abs(normal[axis])
        distances.extend(faces)
        steps.extend([axis] * len(faces))
    order = np.argsort(distances)
    crossings = np.asarray(distances)[order]
    crossed_axes = np.asarray(steps)[order]
    increments = np.zeros((len(order), 3), dtype=int)
    increments[np.arange(len(order)), crossed_axes] = -np.sign(normal[crossed_axes]).astype(int)
    ends = np.r_[np.diff(crossings) > 1e-10, True]
    offsets = np.cumsum(increments, axis=0)[ends & (crossings <= max_distance)]
    for offset in offsets:
        cells = seeds + offset
        cells = cells[voxel_map.in_bounds(cells)]
        support[tuple(cells.T)] = True
    # Inference fills gaps in depth, with measured free space and target
    # evidence taking precedence over the tabletop support assumption.
    return support & ~(below_table | occupied | voxel_map.free_mask()
                       | (voxel_map.semantic_label == excluded_label))


def target_underneath_mask(voxel_map, target_surface_mask):
    """Project only measured target surfaces into still-unknown cells."""
    occupied = voxel_map.occupied_mask()
    return _support_columns(voxel_map, occupied, target_surface_mask,
                            excluded_label=SemanticLabel.NON_TARGET) & ~target_surface_mask


def _project(points, pose, pinhole):
    fx, fy, cx, cy, width, height = pinhole
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    uv = camera[:, :2] / np.where(z > 0, z, 1)[:, None] * [fx, fy] + [cx, cy]
    x, y = np.floor(uv + .5).astype(np.int64).T
    inside = (z > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return z, x, y, inside


def _shadow_mask(voxel, non_target, eligible, lower, history, pinhole):
    """Z-buffer measured obstacle centers only. Never feed shadows into blockers."""
    shadow = np.zeros_like(eligible)
    if not len(history) or not non_target.any() or not eligible.any():
        return shadow
    obstacles = voxel.grid_to_world(np.argwhere(non_target))
    cells = np.argwhere(eligible)
    points = voxel.grid_to_world(cells + lower)
    fx, fy, cx, cy, w, h = pinhole
    width, height = 160, 90
    sx, sy = width / w, height / h
    pinhole = (fx*sx, fy*sy, (cx+.5)*sx-.5, (cy+.5)*sy-.5, width, height)
    for pose in history:
        depth = np.full((height, width), np.inf)
        z, x, y, valid = _project(obstacles, pose, pinhole)
        np.minimum.at(depth, (y[valid], x[valid]), z[valid])
        z, x, y, valid = _project(points, pose, pinhole)
        behind = z[valid] > depth[y[valid], x[valid]] + voxel.resolution
        shadow[tuple(cells[valid][behind].T)] = True
    return shadow


def grazing_reliability(tilt_deg, *, start_deg=55.0, end_deg=75.0, min_weight=0.65):
    """Smooth depth-reliability discount for grazing views without removing them."""
    if min_weight >= 1.0 or tilt_deg <= start_deg:
        return 1.0
    frac = float(np.clip((tilt_deg - start_deg) / max(end_deg - start_deg, 1e-6), 0.0, 1.0))
    return float(1.0 - (1.0 - min_weight) * frac)


def view_novelty(origin, center, history, config):
    direction = origin - center
    length = np.linalg.norm(direction)
    if not length:
        return 1.0
    novelty = 1.0
    for k, pose in enumerate(history):
        previous = pose[:3, 3] - center
        norm = np.linalg.norm(previous)
        if norm:
            angle = config.initial_novelty_saturation_deg if k == 0 else config.side_novelty_saturation_deg
            sine = np.linalg.norm(np.cross(direction / length, previous / norm))
            novelty = min(novelty, sine / np.sin(np.deg2rad(angle)))
    return float(novelty)


class ViewFactors:
    """Per-round target samples, historical shadow mask and external visibility."""

    def __init__(self, context, target_region, points, intrinsics, history):
        self.context = context
        self.history = tuple(history) if history is not None else ()
        self.pinhole = _pinhole_with_size(intrinsics)
        voxel = context.voxel_map
        if points is None or not np.size(points):
            points = voxel.grid_to_world(np.argwhere(target_region.target_surface_mask))
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        self.center = points.mean(axis=0) if len(points) else None
        self.samples = points[np.linspace(0, len(points)-1, min(200, len(points)), dtype=int)]
        self.shadow = _shadow_mask(voxel, context.non_target, context.unknown_roi & ~context.underneath,
                                   np.asarray(context.bbox)[:, 0], self.history, self.pinhole)
        self.external = (context.torch.as_tensor(context.external, device=context.target_device)
                         if context.external.any() else None)

    def adjust_geometry(self, values):
        values[self.context.underneath] *= self.context.config.target_underneath_gain_weight
        values[self.shadow] *= self.context.config.obstacle_shadow_weight

    def evaluate(self, pose):
        if not len(self.samples):
            return 1., 1.
        ctx = self.context
        origin = pose[:3, 3]
        novelty = view_novelty(origin, self.center, self.history, ctx.config)
        if ctx.config.grazing_min_weight < 1.0:
            normal = np.asarray(ctx.voxel_map.table_plane.normal, dtype=float)
            view_tilt_deg = float(np.rad2deg(np.arccos(np.clip(-float(normal @ pose[:3, 2]), -1.0, 1.0))))
            novelty *= grazing_reliability(
                view_tilt_deg,
                start_deg=ctx.config.grazing_decay_start_deg,
                end_deg=ctx.config.grazing_decay_end_deg,
                min_weight=ctx.config.grazing_min_weight,
            )
        z, _, _, valid = _project(self.samples, pose, self.pinhole)
        lo, hi = ctx.config.valid_depth_range
        valid &= (z >= lo) & (z <= hi)
        vectors = self.samples[valid] - origin
        count = len(vectors)
        if count and self.external is not None:
            hits = batch_raycast_first_hit(
                origin, vectors, ctx.voxel_map, self.external, t_start=0.,
                t_end=np.linalg.norm(vectors, axis=1) - .008, device=ctx.target_device)
            count -= int(hits.hit_mask.sum())
        return count / len(self.samples), novelty


def _hard_blocking_mask(occupied, non_target, support, radius):
    if not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("non_target_dilation_voxels must be a nonnegative integer")
    blocking = occupied | support
    if radius and non_target.any():
        blocking |= distance_transform_edt(~non_target) <= radius
    return blocking


def build_occlusion_mask(voxel_map, *, non_target_dilation_voxels=1, non_target_support_columns=True):
    """Return temporary blockers without modifying measured occupancy."""
    occupied = voxel_map.occupied_mask()
    non_target = occupied & (voxel_map.semantic_label == SemanticLabel.NON_TARGET)
    support = _support_columns(voxel_map, occupied, non_target) if non_target_support_columns else False
    return _hard_blocking_mask(occupied, non_target, support, non_target_dilation_voxels)


def _roi_ray_interval(origins, dirs, bounds_min, bounds_max):
    """Intersect unit rays with the half-open world AABB of the evaluation ROI."""
    moving = dirs != 0
    parallel_inside = np.all(moving | ((origins >= bounds_min) & (origins < bounds_max)), axis=1)
    a = np.full(dirs.shape, -np.inf)
    b = np.full(dirs.shape, np.inf)
    np.divide(np.where(dirs >= 0, bounds_min, bounds_max) - origins, dirs, out=a, where=moving)
    np.divide(np.where(dirs >= 0, bounds_max, bounds_min) - origins, dirs, out=b, where=moving)
    return a.max(axis=1), b.min(axis=1), parallel_inside


class _VisibilityContext:
    """Read-only, pose-independent medium and ROI lookup shared across viewpoints."""

    def __init__(self, voxel_map, target_region, config, device, blocking_mask):
        import torch

        self.torch = torch
        hybrid = device == "hybrid"
        if hybrid or device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        # Keep the small target ray batch and its blocking mask on the host.
        self.target_device = torch.device("cpu") if hybrid else self.device
        self.devices = dict(dda=str(self.device), target_visibility=str(self.target_device))
        self.voxel_map = voxel_map
        self.config = config
        self.bbox = target_region.eval_bbox_ijk
        lower, upper = np.asarray(self.bbox).T
        if (not np.issubdtype(lower.dtype, np.integer) or np.any(lower < 0)
                or np.any(upper > voxel_map.shape) or np.any(lower >= upper)):
            raise ValueError("eval_bbox_ijk must be a nonempty integer box inside the voxel map")
        self.local_shape = tuple(int(x) for x in (upper - lower))
        self.local_size = int(np.prod(self.local_shape))
        self.bounds_min = np.asarray(voxel_map.bounds_min) + lower * voxel_map.resolution
        self.bounds_max = np.asarray(voxel_map.bounds_min) + upper * voxel_map.resolution
        self.bounds_max = np.where(upper == voxel_map.shape, voxel_map.bounds_max, self.bounds_max)

        roi = np.asarray(target_region.eval_roi_mask, dtype=bool)
        if roi.shape != voxel_map.shape:
            raise ValueError("eval_roi_mask must match the voxel map shape")
        slices = tuple(slice(lo, hi) for lo, hi in self.bbox)
        occupied = voxel_map.occupied_mask()
        non_target = occupied & (voxel_map.semantic_label == SemanticLabel.NON_TARGET)
        use_support = config.non_target_support_columns and (blocking_mask is None or config.model == "R2")
        support = _support_columns(voxel_map, occupied, non_target) if use_support else None
        roi_local = roi[slices]
        if support is not None:
            # An inferred solid is opaque and has no observation gain, even
            # when it is the first cell hit. Leave the shared ROI itself intact.
            roi_local = roi_local & ~support[slices]
        self.non_target = non_target
        self.external = non_target if support is None else non_target | support
        self.unknown_roi = roi_local & ~(occupied[slices] | voxel_map.free_mask()[slices]
                                         | voxel_map.table_below_mask()[slices])
        surface = getattr(target_region, "target_surface_mask", None)
        self.underneath = (np.zeros_like(roi_local) if surface is None else
                           target_underneath_mask(voxel_map, surface)[slices] & self.unknown_roi)
        # A single extra sink slot absorbs writes outside the evaluation mask.
        # The lookup is built once for all views, and the output has ROI size.
        lookup = np.full(voxel_map.shape, self.local_size, dtype=np.int64)
        local_indices = np.arange(self.local_size, dtype=np.int64).reshape(self.local_shape)
        lookup[slices] = np.where(roi_local, local_indices, self.local_size)
        self.lookup = self.tensor(lookup.ravel())

        if config.model == "R2":
            medium = voxel_map.probabilities()
            if support is not None:
                medium[support] = 1.0
        else:
            if blocking_mask is None:
                blocking = _hard_blocking_mask(occupied, non_target, support if support is not None else False,
                                               config.non_target_dilation_voxels)
            else:
                blocking = np.asarray(blocking_mask, dtype=bool)
                if blocking.shape != voxel_map.shape:
                    raise ValueError("blocking_mask must match the voxel map shape")
            medium = (~blocking).astype(np.float32)
            if config.model == "R1_soft":
                unknown = ~(blocking | voxel_map.free_mask())
                if config.apply_unknown_decay_only_in_roi:
                    roi_medium = medium[slices]
                    roi_medium[unknown[slices] & roi_local] = config.unknown_transmittance
                else:
                    medium[unknown] = config.unknown_transmittance
                medium[slices][self.underneath & unknown[slices]] = config.target_underneath_transmittance
        self.medium = self.tensor(medium.ravel())

    def tensor(self, array):
        return self.torch.as_tensor(array, device=self.device)

    def compute(self, origin_base, dirs_base, cos_z, return_ray_statistics):
        start_time = perf_counter()
        torch = self.torch
        config = self.config
        bounds = compute_ray_bounds(origin_base, dirs_base, self.voxel_map, cos_z=cos_z,
                                    max_ray_distance=config.max_ray_distance, valid_depth_range=config.valid_depth_range)
        origins, unit = _prepare_rays(origin_base, dirs_base)
        enter, leave, crosses = _roi_ray_interval(origins, unit, self.bounds_min, self.bounds_max)
        end_in_roi = np.minimum(bounds.t_traverse_end, leave)
        intersects_roi = (bounds.valid_mask & crosses
                          & (end_in_roi > np.maximum(bounds.t_traverse_start, enter)))
        selected = np.flatnonzero(intersects_roi if config.roi_preclip else bounds.valid_mask)
        ends = end_in_roi if config.roi_preclip else bounds.t_traverse_end
        dda = BatchedDDA(origins[selected], np.asarray(dirs_base)[selected], self.voxel_map,
                         t_start=bounds.t_traverse_start[selected], t_end=ends[selected], device=self.device)
        near_scoring = self.tensor(bounds.t_score_min[selected])
        local = torch.zeros(self.local_size + 1, device=self.device, dtype=torch.float32)
        probabilistic = config.model == "R2"
        dtype = torch.float64 if probabilistic else torch.float32
        transmission = torch.ones(len(selected), device=self.device, dtype=dtype)
        q_sum = None
        steps = None
        if return_ray_statistics:
            steps = torch.zeros(len(selected), device=self.device, dtype=torch.int32)
            if probabilistic:
                q_sum = torch.zeros_like(transmission)
        depth = 0
        while (frontier := dda.current()) is not None:
            ray_ids = frontier.ray_indices
            cells = frontier.flat_indices
            arrivals = transmission.index_select(0, ray_ids)
            # Traversal already ends at the far depth limit. A positive-length
            # part of the cell's ray segment must lie in the scoring interval.
            score = frontier.t_exit > near_scoring.index_select(0, ray_ids)
            local.scatter_reduce_(0, self.lookup.index_select(0, cells),
                                  torch.where(score, arrivals.to(local.dtype), 0.0), reduce="amax")

            medium = self.medium.index_select(0, cells).to(dtype)
            if probabilistic:
                after = arrivals * (1 - medium)
                if q_sum is not None:
                    q_sum.index_add_(0, ray_ids, arrivals * medium)
                stop = after < config.transmission_cutoff if config.transmission_cutoff else medium == 1
            else:
                after = arrivals * medium
                stop = after == 0
            transmission.index_copy_(0, ray_ids, after)
            if steps is not None:
                depth += 1
                steps.index_fill_(0, ray_ids, depth)
            # DDA compacts its frontier once per step. No per-ray device reads.
            dda.advance(stop=stop)

        stats = None
        if return_ray_statistics:
            stats = RayVisibilityStatistics(
                _expand_rays(len(unit), selected, transmission, 1),
                None if q_sum is None else _expand_rays(len(unit), selected, q_sum, 0),
                _expand_rays(len(unit), selected, steps, 0),
            )
        visibility = local[:-1].cpu().numpy().reshape(self.local_shape)
        return VisibilityResult(self.bbox, visibility, len(unit), int(np.count_nonzero(intersects_roi)),
                                len(selected), perf_counter() - start_time, str(self.device), stats)


def _expand_rays(count, selected, tensor, fill):
    values = tensor.cpu().numpy()
    result = np.full(count, fill, dtype=values.dtype)
    result[selected] = values
    return result


def compute_view_visibility(voxel_map, target_region, origin_base, dirs_base, *, cos_z,
                            config=VisibilityConfig(), device="auto", blocking_mask=None,
                            return_ray_statistics=False) -> VisibilityResult:
    """Aggregate max arrival probability per scored ROI voxel for a bundle of rays.

    R2 uses measured occupancy probabilities and opaque inferred support.
    An explicit blocking mask replaces inferred blockers in R1 and R1_soft.
    """
    context = _VisibilityContext(voxel_map, target_region, config, device, blocking_mask)
    return context.compute(origin_base, dirs_base, cos_z, return_ray_statistics)


def compute_views_visibility(voxel_map, target_region, camera_poses, rays_cam, *,
                             config=VisibilityConfig(), device="auto", blocking_mask=None,
                             return_ray_statistics=False) -> tuple[VisibilityResult, ...]:
    """Reuse the ROI lookup and medium for all poses and return results in input order."""
    context = _VisibilityContext(voxel_map, target_region, config, device, blocking_mask)
    return tuple(
        context.compute(*transform_rays_to_base(pose, rays_cam), rays_cam.cos_z, return_ray_statistics)
        for pose in camera_poses
    )
