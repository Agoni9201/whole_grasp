"""Deterministic point-cloud and gripper CAD surface sampling."""
from functools import lru_cache

import numpy as np


def farthest_point_sample(points, count):
    """Choose spatially separated input points with deterministic tie breaking."""
    points = np.asarray(points)
    if count < 1:
        raise ValueError("Sample count must be positive")
    if len(points) <= count:
        return points
    indices = np.empty(count, dtype=np.intp)
    offsets = points - points.mean(axis=0)
    chosen = np.einsum("ij,ij->i", offsets, offsets).argmax()
    nearest_sq = np.full(len(points), np.inf, dtype=offsets.dtype)
    for i in range(count):
        indices[i] = chosen
        offsets = points - points[chosen]
        squared = np.einsum("ij,ij->i", offsets, offsets)
        np.minimum(nearest_sq, squared, out=nearest_sq)
        nearest_sq[chosen] = -1
        chosen = nearest_sq.argmax()
    return points[indices]


@lru_cache
def gripper_vertices(mesh_path, count=256):
    """Sample the collision surface, including interiors of large jaw faces."""
    # SDF readers in the controller do not load meshes. CAD sampling runs in the GenX worker.
    import trimesh

    mesh = trimesh.load_mesh(mesh_path, process=False)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.area <= 0:
        return farthest_point_sample(mesh.vertices, count)
    # Area sampling spreads candidates over flat faces with sparse triangulation.
    surface, _ = trimesh.sample.sample_surface(mesh, max(8192, 16 * count), seed=0)
    return farthest_point_sample(surface.astype(np.float32), count)
