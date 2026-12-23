"""Measured depth and local gripper tests for active perception."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

from sim_pipeline.common import ASSET_TCP
from sim_pipeline.revo_approach import pregrasp
from sim_pipeline.planner import cad_mesh_path, swept_table_clearance
from genx_adapter.four_state_sdf import SDF_VOXEL_M, VoxelState, _build_four_state_arrays
from genx_adapter.geometry_sampling import gripper_vertices
from real_nero_grasp import perception_evidence as evidence


_RAY_TOL = .005
_PAD_HALF_WIDTH = .008
_VOXEL = .004
_MIN_PENETRATION_M = .002
_MIN_PENETRATING_SAMPLES = 3
_SHADOW_QUORUM = 4


def _workspace_shadow(points, center, rotation):
    local = (points - center) @ rotation
    return points[(np.abs(local) < [.06, .042, .063]).all(axis=1)]


def _shadow_missing(unknown, resolved_free, contact):
    """Require local ray evidence before relaxing the foreground-rim gate."""
    if len(unknown) < _SHADOW_QUORUM:
        return False
    if len(resolved_free) < _SHADOW_QUORUM:
        return True
    # Do not let improvements away from the pads certify a hidden pad region.
    return bool(np.any(cKDTree(contact).query(unknown)[0] <= 2 * _RAY_TOL))


def _project(points, view):
    camera = (points-view.T_base_camera[:3, 3]) @ view.T_base_camera[:3, :3]
    z = camera[:, 2]
    rows = np.flatnonzero(z > .05)
    intr = view.intrinsics
    u = np.rint(intr["fx"]*camera[rows, 0]/z[rows]+intr["cx"]).astype(int)
    v = np.rint(intr["fy"]*camera[rows, 1]/z[rows]+intr["cy"]).astype(int)
    h, w = view.depth.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return rows[inside], v[inside], u[inside], z[rows[inside]]


def deproject_pixels(view, v, u, depth):
    intr = view.intrinsics
    return evidence.transform(np.column_stack(((u-intr["cx"])*depth/intr["fx"],
                                               (v-intr["cy"])*depth/intr["fy"], depth)), view.T_base_camera)


def evidence_views(views):
    """Deproject each exposure separately so each ray keeps its camera origin."""
    per_view = []
    for view in views:
        depth = view.depth
        valid = np.isfinite(depth) & (depth > .05) & (depth < 3.)
        env_rows, env_cols = np.nonzero(valid & ~view.whole_object_mask)
        obj_rows, obj_cols = np.nonzero(valid & view.target_mask)
        env = deproject_pixels(view, env_rows, env_cols, depth[env_rows, env_cols])
        obj = deproject_pixels(view, obj_rows, obj_cols, depth[obj_rows, obj_cols])
        per_view.append((env, obj, view.T_base_camera))
    return per_view


def _shadow_witnesses(views):
    """Depth immediately behind a segmented foreground/target boundary."""
    patches = []
    for view in views:
        mask = view.target_mask & np.isfinite(view.depth) & (view.depth > .05) & (view.depth < 3.)
        if not mask.any():
            continue
        # Use a metric rim width across frame resolutions.
        width = max(2, int(np.ceil(.006*view.intrinsics["fx"]/np.median(view.depth[mask]))))
        halo = binary_dilation(mask, iterations=width) & ~mask & view.valid
        v, u = np.nonzero(halo & (view.non_target_instance_ids >= 0))
        if not len(v):
            continue
        nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
        depth = view.depth[nearest[0, v, u], nearest[1, v, u]]
        front = depth-view.depth[v, u] > .015
        patches.append(deproject_pixels(view, v[front], u[front], depth[front]))
    points = np.vstack(patches) if patches else np.empty((0, 3))
    points = points[evidence.representatives(points, _VOXEL)]
    return points[evidence.classify_space(points, views, _RAY_TOL) == evidence.SPACE_UNKNOWN]


def _blocker_cloud(views, center):
    parts, labels = [], []
    for view in views:
        v, u = np.nonzero(view.non_target_instance_ids >= 0)
        points = deproject_pixels(view, v, u, view.depth[v, u])
        near = np.max(np.abs(points-center), axis=1) < .24
        parts.append(points[near])
        labels.append(view.non_target_instance_ids[v[near], u[near]])
    points = np.vstack(parts)
    ids = np.concatenate(labels)
    i = evidence.representatives(points, .0025)
    return points[i], ids[i]


def _contact_bands(local):
    """Sample opposing rim support across the accessible finger-pad width."""
    slab = local[(local[:, 0] >= -.038) & (local[:, 0] <= .008)
                 & (np.abs(local[:, 1]) <= _PAD_HALF_WIDTH) & (np.abs(local[:, 2]) <= .056)]
    if len(slab) < 6:
        edges = [-.018, .018]
    else:
        edges = np.quantile(slab[:, 2], [.04, .96])
    bands = []
    for edge in edges:
        # Use the measured contact-plane profile across pad width, and launch
        # explicit unmeasured queries where a pad-width sector has no samples.
        rim = slab[np.abs(slab[:, 2]-edge) <= .005]
        x_back = float(np.quantile(rim[:, 0], .20)) if len(rim) else -.015
        y_bins = np.linspace(-_PAD_HALF_WIDTH, _PAD_HALF_WIDTH, 5)
        for low, high in zip(y_bins, y_bins[1:]):
            stripe = rim[(rim[:, 1] >= low) & (rim[:, 1] <= high)]
            x = float(np.quantile(stripe[:, 0], .20)) if len(stripe) else x_back
            bands.append([x, (low+high)/2, edge])
    return np.asarray(bands)


def _fuse_contact_evidence(raw_states, support_views, conflict_views):
    """Fuse multi-view contact evidence so a single grazing-edge conflict cannot veto supported contacts."""
    has_support = np.isin(raw_states, (evidence.SUPPORTED, evidence.INCONSISTENT))
    support_count = np.maximum(np.asarray(support_views, dtype=np.int32), has_support.astype(np.int32))
    conflict_count = np.asarray(conflict_views, dtype=np.int32)
    states = np.full(raw_states.shape, evidence.UNKNOWN, dtype=np.uint8)
    states[(support_count > 0) & (support_count >= conflict_count)] = evidence.SUPPORTED
    states[conflict_count > support_count] = evidence.CONFLICT
    return states


@dataclass
class Probe:
    candidate: object
    outcome: str
    blockers: Counter
    sample_count: int
    supported_fraction: tuple[float, float]
    sweep_unknown_fraction: float
    verify_points: np.ndarray
    verify_normals: np.ndarray
    ray_counts: tuple[int, int, int]  # Occupied, Free, Unknown
    table_clearance_m: float
    penetrating_sample_count: int

    def report(self):
        return dict(candidate_id=self.candidate.candidate_id, outcome=self.outcome,
                    supported_fraction=list(self.supported_fraction), sweep_unknown_fraction=self.sweep_unknown_fraction,
                    ray_counts=dict(zip(("Occupied", "Free", "Unknown"), self.ray_counts)),
                    blocker_penetration_m=dict(self.blockers), sample_count=self.sample_count,
                    penetrating_sample_count=self.penetrating_sample_count,
                    table_clearance_m=self.table_clearance_m)


class GraspProbe:
    def __init__(self, observation, table_plane, config, *, ignore_blocker_ids: set[int] | None = None):
        self.points, _, self.views = observation
        self.plane, self.config = table_plane, config
        self.ignore_blocker_ids = frozenset(ignore_blocker_ids or ())
        self.shadow = _shadow_witnesses(self.views)
        self.resolved_shadow = np.empty((0, 3))
        if len(self.views) > 1 and len(self.shadow):
            first = _shadow_witnesses(self.views[:1])
            states = evidence.classify_space(first, self.views, _RAY_TOL)
            self.resolved_shadow = first[states == evidence.SPACE_FREE]
        if len(self.points):
            self.cad = gripper_vertices(cad_mesh_path())
            self.blocker_points, self.blocker_ids = _blocker_cloud(self.views, np.median(self.points, axis=0))
            self.blocker_tree = cKDTree(self.blocker_points)
            views = evidence_views(self.views)
            anchor = next(i for i, (_, obj, _) in enumerate(views) if len(obj))
            views.insert(0, views.pop(anchor))
            (distances, self.states, self.origin, self.base_to_voxel,
             self.last_voxel, _) = _build_four_state_arrays(views, table_plane)
            self.distances = distances.astype(np.float32, copy=False)
            layers = np.arange(len(self.states))[:, None, None]
            self.surface_layer = np.where(self.states == VoxelState.OBSERVED_OCCUPIED, layers, -1).max(axis=0)

    def blocking_ratio(self, rows):
        """Attribute obstruction over table-feasible candidates when available."""
        attributable = [row for row in rows if row.table_clearance_m >= self.config.table_margin] or rows
        depths = Counter()
        for row in attributable:
            depths.update(row.blockers)
        total = sum(depths.values())
        return {str(instance): depth / total for instance, depth in
                sorted(depths.items(), key=lambda item: (-item[1], item[0]))}

    def _ray_blocker_ids(self, points):
        # Attribute each occupied voxel to the closest supported depth return.
        ids = np.full(len(points), -1, dtype=int)
        distance = np.full(len(points), np.inf)
        for view in self.views:
            rows, v, u, z = _project(points, view)
            error = np.abs(z-view.depth[v, u])
            instance = view.non_target_instance_ids[v, u]
            use = view.valid[v, u] & (instance >= 0) & (error <= _RAY_TOL) & (error < distance[rows])
            ids[rows[use]] = instance[use]
            distance[rows[use]] = error[use]
        return ids

    def _penetration(self, sweep):
        voxel = (sweep-self.origin) @ self.base_to_voxel
        inside = ((voxel >= 0) & (voxel <= self.last_voxel)).all(axis=1)
        voxel = voxel[inside]
        depths = -map_coordinates(self.distances, voxel.T[::-1], order=1, mode="nearest")
        hits = depths > _MIN_PENETRATION_M
        voxels = np.rint(voxel[hits]).astype(np.intp)
        x, y, z = voxels.T
        states = self.states[z, y, x]
        # Only known, occupied voxels may contribute interpolated penetration.
        solid = (states == VoxelState.OBSERVED_OCCUPIED) | (states == VoxelState.INFERRED_OCCUPIED)
        sources = voxels[solid]
        inferred = states[solid] == VoxelState.INFERRED_OCCUPIED
        x, y = sources[inferred, :2].T
        sources[inferred, 2] = self.surface_layer[y, x]
        count = len(sources)
        # One depth return may fill a tall column and hit several CAD samples.
        blocked = count >= _MIN_PENETRATING_SAMPLES and len(np.unique(sources, axis=0)) >= 2
        blockers = Counter()
        if blocked:
            points = self.origin + sources @ np.linalg.inv(self.base_to_voxel)
            ids = self._ray_blocker_ids(points)
            missing = np.flatnonzero(ids < 0)
            distance, nearest = self.blocker_tree.query(points[missing], distance_upper_bound=SDF_VOXEL_M)
            found = np.isfinite(distance)
            ids[missing[found]] = self.blocker_ids[nearest[found]]
            for instance, depth in zip(ids, depths[hits][solid]):
                if instance >= 0 and instance not in self.ignore_blocker_ids:
                    blockers[int(instance)] += float(depth)
        return blocked, count, blockers

    def evaluate(self, candidate):
        tcp = np.asarray(candidate.pose_base_tcp)
        rotation, center = tcp[:3, :3], tcp[:3, 3]
        jaw = rotation[:, 2]
        asset = tcp @ np.linalg.inv(ASSET_TCP)
        normal, d = self.plane[:3], self.plane[3]
        _, approach, distance = pregrasp(tcp, self.config.approach_mode)
        clearance = swept_table_clearance(asset, tcp, self.plane, self.config.approach_mode)

        local_target = (self.points-center) @ rotation
        contact_local = _contact_bands(local_target)
        cad = evidence.transform(self.cad, asset)
        sweep = np.vstack([cad - h*approach for h in (0., .5*distance, distance)])
        sweep = sweep[sweep @ normal+d > .003]
        blocked, hit_count, blockers = self._penetration(sweep)

        # Depth visibility still supplies witnesses for NBV.
        occupied, free, unknown = (evidence.SPACE_OCCUPIED, evidence.SPACE_FREE, evidence.SPACE_UNKNOWN)
        sweep_states = evidence.classify_space(sweep, self.views, tolerance=_RAY_TOL)
        ray_counts = tuple(int(np.count_nonzero(sweep_states == s)) for s in (occupied, free, unknown))

        contact = evidence.transform(contact_local, tcp)
        raw_states, support_views, conflict_views = evidence.classify_prediction(
            contact, self.points, self.views, tolerance=_RAY_TOL)
        states = _fuse_contact_evidence(raw_states, support_views, conflict_views)
        contacts_supported = np.asarray(states == evidence.SUPPORTED).reshape(2, -1).mean(axis=1)
        sweep_unknown = float(np.mean(sweep_states == unknown)) if len(sweep) else 1.
        # Foreground rays bordering the object censor inferred opposing pads
        # until a later view observes the same region as free space or surface.
        shadow = _workspace_shadow(self.shadow, center, rotation)
        resolved = _workspace_shadow(self.resolved_shadow, center, rotation)
        shadow_missing = _shadow_missing(shadow, resolved, contact)

        normals_contact = np.repeat(np.stack((-jaw, jaw)), len(contact)//2, axis=0)
        normals_sweep = np.sign((sweep-center) @ jaw)[:, None]*jaw-approach
        if self.config.approach_mode == "vertical":
            # The vertical feed direction need not be orthogonal to the wrist axis.
            norm = np.linalg.norm(normals_sweep, axis=1, keepdims=True)
            normals_sweep = np.where(norm > 1e-8, normals_sweep / np.maximum(norm,1e-8), -approach)
        else:
            normals_sweep /= np.sqrt(2)
        normals_shadow = np.tile(-approach, (len(shadow), 1))
        request = np.vstack((contact[states == evidence.UNKNOWN], sweep[sweep_states == unknown], shadow))
        normals = np.vstack((normals_contact[states == evidence.UNKNOWN],
                             normals_sweep[sweep_states == unknown], normals_shadow))
        if blocked:
            outcome = "occupied_blocked"
        elif clearance < self.config.table_margin:
            outcome = "table_clearance"
        elif np.any(states == evidence.CONFLICT):
            outcome = "contact_conflict"
        elif (shadow_missing or np.any(contacts_supported < self.config.supported_fraction_threshold)
                or sweep_unknown > 1-self.config.supported_fraction_threshold):
            outcome = "unknown"
        else:
            outcome = "supported"
        return Probe(candidate, outcome, blockers, len(sweep), tuple(contacts_supported),
                     sweep_unknown, request, normals, ray_counts, clearance, hit_count)
