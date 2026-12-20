"""One-sided table correction for the final five clean estimates."""
from functools import lru_cache
import numpy as np
import torch

@lru_cache(maxsize=2)
def _vertices(mesh_path):
    import trimesh
    from scipy.spatial import ConvexHull
    points = np.asarray(trimesh.load_mesh(mesh_path, process=False).vertices)
    return points[ConvexHull(points).vertices]


def project_table(genx, vertices, world, plane, offset, margin, noisy, eps, timestep):
    """Apply the reference clean-pose translation to the approach sweep, in metres."""
    from genx_adapter.energy_guidance import clean_estimate
    with torch.no_grad():
        clean, alpha = clean_estimate(genx, noisy, eps, timestep)
        g = genx.generator
        poses = world @ genx.rt_to_matrix(clean, g.grasp_repr, g.kappa)
        n = poses[:, :3, :3].transpose(1, 2) @ plane[:3]
        clearance = ((n @ vertices.T).amin(1) + poses[:, :3, 3] @ plane[:3] + plane[3]
                     - offset * n[:, 2].relu())
        deficit = margin - clearance
        shift = torch.where(deficit > 0, deficit + .0002, 0.)
        translation = (clean[:, :3] + shift[:, None] * (world[:3, :3].T @ plane[:3]) * g.kappa).clamp(-1, 1)
        a = alpha[:, :3]
        corrected = (noisy[:, :3] - a.sqrt() * translation) / (1 - a).sqrt()
        result = torch.cat((torch.where((deficit > 0)[:, None], corrected, eps[:, :3]), eps[:, 3:]), dim=1)
        if not torch.isfinite(result).all():
            raise ValueError("Invalid table correction")
        return result, int((deficit > 0).sum())
