"""Measured depth and local gripper tests for active perception."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree

from sim_pipeline.common import ASSET_TCP, PRE
from sim_pipeline.planner import swept_table_clearance
from real_nero_grasp import perception_evidence as evidence


_RAY_TOL = .005
_PAD_HALF_WIDTH = .008
_HALF_OPENING = .050
_VOXEL = .004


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
        v, u = np.nonzero(view.valid & (view.non_target_instance_ids >= 0))
        points = deproject_pixels(view, v, u, view.depth[v, u])
        near = np.max(np.abs(points-center), axis=1) < .24
        parts.append(points[near])
        labels.append(view.non_target_instance_ids[v[near], u[near]])
    points = np.vstack(parts)
    ids = np.concatenate(labels)
    i = evidence.representatives(points, .0025)
    return points[i], ids[i]


def _sample_cuboid(x, y, z):
    return np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)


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
    return np.asarray(edges), np.asarray(bands)


def _jaw_sweep(edges):
    pads = []
    for sign, edge in zip((-1, 1), edges):
        # The closing shank sweeps laterally over the object. The open tips
        # also sweep along the pregrasp-to-grasp approach.
        pads.append(_sample_cuboid(np.arange(-.083, .008, .005), [-.006, 0., .006],
                                   np.linspace(edge+sign*.006, sign*.054, 9)))
        pads.append(_sample_cuboid(np.arange(-PRE-.075, .008, .006), [-.006, 0., .006],
                                   [sign*.046, sign*.051, sign*.056]))
    return np.vstack(pads)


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
    opening_blockers: list[int]
    closing_blockers: list[int]

    def report(self):
        return dict(candidate_id=self.candidate.candidate_id, outcome=self.outcome,
                    supported_fraction=list(self.supported_fraction), sweep_unknown_fraction=self.sweep_unknown_fraction,
                    ray_counts=dict(zip(("Occupied", "Free", "Unknown"), self.ray_counts)),
                    blocker_samples=dict(self.blockers), sample_count=self.sample_count,
                    opening_blocking_instance_ids=self.opening_blockers,
                    closing_blocking_instance_ids=self.closing_blockers,
                    table_clearance_m=self.table_clearance_m)


class GraspProbe:
    def __init__(self, observation, table_plane, config, *, ignore_blocker_ids: set[int] | None = None):
        self.points, self.environment, self.views = observation
        self.plane, self.config = table_plane, config
        self.ignore_blocker_ids = frozenset(ignore_blocker_ids or ())
        self.shadow = _shadow_witnesses(self.views)
        if len(self.points):
            self.blocker_points, self.blocker_ids = _blocker_cloud(self.views, np.median(self.points, axis=0))
        else:
            self.blocker_points, self.blocker_ids = np.empty((0, 3)), np.empty(0, dtype=int)

    def blocking_ratio(self, rows):
        """Attribute obstruction over table-feasible candidates when available."""
        attributable = [row for row in rows if row.table_clearance_m >= self.config.table_margin] or rows
        counts = Counter()
        for row in attributable:
            counts.update(row.blockers)
        total = sum(row.sample_count for row in attributable)
        return {str(instance): count / total for instance, count in
                sorted(counts.items(), key=lambda item: (-item[1], item[0]))}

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

    def evaluate(self, candidate):
        tcp = np.asarray(candidate.pose_base_tcp)
        rotation, center = tcp[:3, :3], tcp[:3, 3]
        approach, jaw = rotation[:, 0], rotation[:, 2]
        asset = tcp @ np.linalg.inv(ASSET_TCP)
        normal, d = self.plane[:3], self.plane[3]
        clearance = swept_table_clearance(asset, tcp, self.plane)

        local_blockers = (self.blocker_points-center) @ rotation
        x, y, z = local_blockers.T
        open_contact = ((x >= -PRE-.075) & (x <= .008) & (np.abs(y) <= .010)
                        & (np.abs(np.abs(z)-_HALF_OPENING) <= .008))
        local_target = (self.points-center) @ rotation
        edges, contact_local = _contact_bands(local_target)
        corridor_local = _jaw_sweep(edges)
        # Check the measured cloud against the shank during continuous jaw closing.
        close_contact = ((x >= -.083) & (x <= .008) & (np.abs(y) <= .008)
                         & (((z < edges[0]-.004) & (z >= -.058))
                            | ((z > edges[1]+.004) & (z <= .058))))
        cloud_ids = self.blocker_ids[open_contact | close_contact]

        sweep = evidence.transform(corridor_local, tcp)
        above = sweep @ normal+d > .003
        sweep, corridor_local = sweep[above], corridor_local[above]
        occupied, free, unknown = (evidence.SPACE_OCCUPIED, evidence.SPACE_FREE, evidence.SPACE_UNKNOWN)
        sweep_states = evidence.classify_space(sweep, self.views, tolerance=_RAY_TOL)
        ray_counts = tuple(int(np.count_nonzero(sweep_states == s)) for s in (occupied, free, unknown))
        ray_ids = self._ray_blocker_ids(sweep)
        # Continuous L0/L1 cloud intersections supplement ray samples. Counts
        # use unique occupied sample voxels so a return in two views counts once.
        if len(cloud_ids) and len(sweep):
            positions = self.blocker_points[open_contact | close_contact]
            dist, idx = cKDTree(sweep).query(positions)
            for k in np.argsort(dist, kind="stable"):
                sample = idx[k]
                if dist[k] <= .009 and ray_ids[sample] < 0:
                    ray_ids[sample] = cloud_ids[k]
        blockers = Counter(map(int, ray_ids[ray_ids >= 0]))
        # Preserve positive point-cloud hits even at the boundary of the sampled grid.
        for instance in np.unique(cloud_ids):
            blockers.setdefault(int(instance), 1)

        contact = evidence.transform(contact_local, tcp)
        states, _, _ = evidence.classify_prediction(contact, self.points, self.views, tolerance=_RAY_TOL)
        contacts_supported = np.asarray(states == evidence.SUPPORTED).reshape(2, -1).mean(axis=1)
        sweep_unknown = float(np.mean(sweep_states == unknown)) if len(sweep) else 1.
        # Foreground rays bordering the object censor inferred opposing pads
        # until a later view observes the same region as free space or surface.
        shadow_local = (self.shadow-center) @ rotation
        in_workspace = ((np.abs(shadow_local[:, 0]) < .06) & (np.abs(shadow_local[:, 1]) < .042)
                        & (np.abs(shadow_local[:, 2]) < .063))
        shadow = self.shadow[in_workspace]
        shadow_missing = len(self.views) < 2 and len(shadow) >= 4

        normals_contact = np.repeat(np.stack((-jaw, jaw)), len(contact)//2, axis=0)
        normals_sweep = np.sign(corridor_local[:, 2, None])*jaw-approach
        normals_shadow = np.tile(-approach, (len(shadow), 1))
        request = np.vstack((contact[states == evidence.UNKNOWN], sweep[sweep_states == unknown], shadow))
        normals = np.vstack((normals_contact[states == evidence.UNKNOWN],
                             normals_sweep[sweep_states == unknown]/np.sqrt(2), normals_shadow))
        if blockers:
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
        # Keep collision outcomes based on all measured obstacles. Only active
        # obstacles are eligible for attribution and subsequent clearing.
        active_blockers = Counter({i: count for i, count in blockers.items() if i not in self.ignore_blocker_ids})
        return Probe(candidate, outcome, active_blockers, max(len(sweep), len(blockers)), tuple(contacts_supported),
                     sweep_unknown, request, normals, ray_counts, clearance,
                     sorted(set(self.blocker_ids[open_contact].tolist()) - self.ignore_blocker_ids),
                     sorted(set(self.blocker_ids[close_contact].tolist()) - self.ignore_blocker_ids))
