"""Local object shape and obstacle features in base_link, ordered by region."""
import numpy as np


OBS_FEATURES_SPEC = {
    "frame": "base_link",
    "regions": "8 left-closed 45-degree azimuth sectors starting at -pi, then upper 45-degree cone",
    "environment_fields_per_region": ["presence", "log_density", "radial_clearance"],
    "object_fields_per_region": ["log_density", "radial_extent"],
    "near_radius_m": 0.15,
    "min_table_height_m": 0.015,
    "object_radius_quantile": 0.95,
    "min_clearance_scale_m": 0.02,
    "environment_count_scale": 200,
    "object_count_scale": 300,
    "extent_quantile": 0.90,
    "extent_scale_m": 0.10,
}


def region_indices(dp, radii):
    """Assign one integer label per displacement, including signed azimuth endpoints."""
    x, y, z = dp.T
    theta = np.arctan2(y, x)
    edges = np.arange(-3, 5) * (np.pi / 4)
    sectors = np.searchsorted(edges, theta, side="right") % 8
    # The epsilon in the ratio would otherwise exclude the exact 45-degree boundary.
    top = (z > 0) & ((z / (radii + 1e-8) >= np.sqrt(2.) / 2) | (z == np.hypot(x, y)))
    return np.where(top, 8, sectors)


def compute_z_obs(object_points, environment_points, center, table_normal, table_offset) -> np.ndarray:
    spec = OBS_FEATURES_SPEC
    center = np.asarray(center, dtype=np.float64)
    obj = object_points - center
    obj_r = np.linalg.norm(obj, axis=1)
    obj_regions = region_indices(obj, obj_r)
    radius = np.quantile(obj_r, spec["object_radius_quantile"])
    clearance_scale = max(spec["near_radius_m"] - radius, spec["min_clearance_scale_m"])

    env = environment_points - center
    env_r = np.linalg.norm(env, axis=1)
    near = ((environment_points @ table_normal - table_offset > spec["min_table_height_m"])
            & (env_r <= spec["near_radius_m"]))
    env_r = env_r[near]
    env_regions = region_indices(env[near], env_r)

    env_features = np.zeros((9, 3))
    env_features[:, 2] = 1
    obj_features = np.zeros((9, 2))
    for k in range(9):
        distances = env_r[env_regions == k]
        if distances.size:
            env_features[k] = (1, min(1, np.log1p(distances.size) / np.log1p(spec["environment_count_scale"])),
                               np.clip((distances.min() - radius) / clearance_scale, 0, 1))
        distances = obj_r[obj_regions == k]
        if distances.size:
            obj_features[k] = (min(1, np.log1p(distances.size) / np.log1p(spec["object_count_scale"])),
                               min(1, np.quantile(distances, spec["extent_quantile"]) / spec["extent_scale_m"]))
    return np.concatenate((env_features.ravel(), obj_features.ravel())).astype(np.float32)
