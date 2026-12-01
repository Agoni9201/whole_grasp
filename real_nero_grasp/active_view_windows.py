"""Local geometric observation gains for parallel-jaw grasp windows."""

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

from .perception_evidence import DepthEvidence, classify_prediction


_CELL = 0.005
_DEPTH_TOLERANCE = 0.008
_UNKNOWN_WEIGHT = 0.50


def _window_bands(target, table_z):
    center = np.median(target[:, :2], axis=0)
    xy = target[:, :2] - center
    values, axes = np.linalg.eigh(np.cov(xy, rowvar=False))
    major = axes[:, -1]
    lateral = np.array([-major[1], major[0]])

    def band(normal, tangent, width_pos, lower, upper, top):
        length = max(upper - lower, _CELL)
        nx = max(2, int(np.ceil(length / _CELL)))
        along = lower + (np.arange(nx) + 0.5) * length / nx
        side = center + width_pos * normal + along[:, None] * tangent
        floor = table_z + 0.003
        ceiling = max(floor + 0.002, top - 0.003)
        nz = max(1, int(np.ceil((ceiling - floor) / _CELL)))
        heights = floor + (np.arange(nz) + 0.5) * (ceiling - floor) / nz
        return np.column_stack((np.repeat(side, nz, axis=0), np.tile(heights, nx))), normal

    if values[-1] < 1.4**2 * max(values[0], 1e-12):
        for axis in (major, lateral):
            pair = []
            for normal in (axis, -axis):
                tangent = np.array([-normal[1], normal[0]])
                outward = xy @ normal
                half = outward >= np.median(outward)
                lower, upper = np.quantile(xy[half] @ tangent, (0.2, 0.8))
                pair.append(band(normal, tangent, np.quantile(outward, 0.90),
                                 lower, upper, np.quantile(target[half, 2], 0.65)))
            yield pair
        return

    along = xy @ major
    across = xy @ lateral
    start, end = np.quantile(along, (0.05, 0.95))
    edges = np.linspace(start, end, max(1, int(np.ceil((end - start) / 0.030))) + 1)
    for lower, upper in zip(edges[:-1], edges[1:]):
        section = (along >= lower) & (along <= upper)
        if np.count_nonzero(section) < 20 or upper - lower < 0.011:
            continue
        left, right = np.quantile(across[section], (0.08, 0.92))
        top = np.quantile(target[section, 2], 0.65)
        yield [band(-lateral, major, -left, lower, upper, top),
               band(lateral, major, right, lower, upper, top)]


class LocalWindowGain:
    def __init__(self, target, normals, scene, obstacles, captures, args):
        self.args = args
        self.target = target
        self.scene = scene
        self.windows = []
        if not captures or len(target) < 20:
            return
        self.intr = captures[0][1]["intrinsics"]
        self.mask = captures[0][1]["self_mask"]
        observed = [
            DepthEvidence(str(index), pose, frame["depth"], frame["target_mask"], frame["intrinsics"])
            for index, (pose, frame) in enumerate(captures)
        ]
        table_z = float(args.table_z)
        near_objects = obstacles[obstacles[:, 2] > table_z + 0.004]
        obstacle_tree = cKDTree(near_objects) if len(near_objects) else None
        target_tree = cKDTree(target)
        opening = min(float(args.gripper_open_width), float(args.gripper_hardware_max_width))
        opening -= 2 * float(args.grasp_physical_aperture_margin)
        for pair in _window_bands(target, table_z):
            (left, normal), (right, _) = pair
            width = abs((right[:, :2].mean(axis=0) - left[:, :2].mean(axis=0)) @ normal)
            if width > opening:
                continue
            bands, clearance = [], []
            for points, normal in pair:
                distance, nearest = target_tree.query(points)
                supported = (distance <= _CELL) & (np.abs(normals[nearest, :2] @ normal) >= 0.55)
                _, _, conflicts = classify_prediction(
                    points, np.empty((0, 3)), observed, tolerance=_DEPTH_TOLERANCE
                )
                bands.append((points, normal, float(np.mean(supported)), ~(supported | (conflicts > 0))))
                if obstacle_tree is not None:
                    distance, _ = obstacle_tree.query(points + np.r_[0.012 * normal, 0.0])
                    clearance.append(float(np.mean(np.clip(distance / 0.015, 0, 1))))
            self.windows.append((bands, float(np.mean(clearance)) if clearance else 1.0))

    def _project(self, points, camera):
        local = (points - camera[:3, 3]) @ camera[:3, :3]
        depth = local[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.floor((self.intr["fx"] * local[:, 0] / depth + self.intr["cx"]) / 2)
            v = np.floor((self.intr["fy"] * local[:, 1] / depth + self.intr["cy"]) / 2)
        height, width = self.mask.shape
        valid = (depth > 0) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
        pixels = np.full(len(points), -1, dtype=int)
        pixels[valid] = v[valid].astype(int) * width + u[valid].astype(int)
        return pixels, depth

    def score(self, camera, center):
        """Return first-side gain, paired gain, and projected shared surface."""
        if not self.windows:
            return 0.0, 0.0, 0.0
        scene = self.scene[np.linalg.norm(self.scene[:, :2] - center[:2], axis=1) < 0.23]
        pixels, depth = self._project(scene, camera)
        zbuffer = np.full(self.mask.shape, np.inf, dtype=np.float32)
        usable = pixels >= 0
        np.minimum.at(zbuffer.ravel(), pixels[usable], depth[usable])
        front = minimum_filter(zbuffer, size=3, mode="constant", cval=np.inf).ravel()
        mask = self.mask.ravel()
        first_gain = paired_gain = 0.0
        for bands, clearance in self.windows:
            before, after, gains = [], [], []
            for points, normal, supported, unknown in bands:
                gain = 0.0
                if (camera[:2, 3] - points[:, :2].mean(axis=0)) @ normal > 0:
                    pix, z = self._project(points, camera)
                    keep = unknown & (pix >= 0) & (z > self.args.min_depth) & (z < self.args.max_depth)
                    use, depth = pix[keep], z[keep]
                    use = np.unique(use[~mask[use] & (front[use] >= depth - _DEPTH_TOLERANCE)])
                    gain = float(np.sum(np.where(np.isfinite(front[use]), 1.0, _UNKNOWN_WEIGHT)) / len(points))
                before.append(supported)
                after.append(min(1.0, supported + gain))
                gains.append(gain)
            first_gain = max(first_gain, clearance * max(gains))
            paired_gain += clearance * (0.25 * (sum(after) - sum(before))
                                        + 0.50 * (min(after) - min(before)))
        pix, depth = self._project(self.target, camera)
        valid = pix >= 0
        use = pix[valid]
        common = np.count_nonzero(~mask[use] & (front[use] >= depth[valid] - _DEPTH_TOLERANCE))
        return first_gain, paired_gain, float(common / len(self.target))
