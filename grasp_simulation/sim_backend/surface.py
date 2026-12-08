"""Area-uniform sampling of the rendered surfaces of scene bodies."""
import mujoco as mj
import numpy as np

G = mj.mjtGeom


def mesh_triangles(m, gid):
    mesh = m.mesh(int(m.geom_dataid[gid]))
    first, count = mesh.faceadr.item(), mesh.facenum.item()
    return m.mesh_vert[mesh.vertadr.item() + m.mesh_face[first:first + count]].astype(float)


def sample_body(env, name, count):
    if not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("n_points must be a positive integer")
    m, d = env.model, env.data
    bid = m.body(name).id
    ids = np.flatnonzero((m.geom_bodyid == bid) & (m.geom_rgba[:, 3] > 0))
    if not ids.size:
        raise ValueError(f"{name} has no visible surface")
    rng = np.random.default_rng([env.surface_seed, bid])
    weights, triangles = {}, {}
    for gid in ids:
        kind, (x, y, z) = m.geom_type[gid], m.geom_size[gid]
        if kind == G.mjGEOM_MESH:
            tri = triangles[gid] = mesh_triangles(m, gid)
            w = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1) / 2
        elif kind == G.mjGEOM_BOX:
            w = 8 * np.array([y*z, x*z, x*y])
        elif kind == G.mjGEOM_CYLINDER:
            w = np.pi * np.array([4*x*y, 2*x*x])
        elif kind == G.mjGEOM_CAPSULE:
            w = np.pi * np.array([4*x*y, 4*x*x])
        elif kind == G.mjGEOM_SPHERE:
            w = np.array([4*np.pi*x*x])
        elif kind == G.mjGEOM_ELLIPSOID:
            p_exp = 1.6075
            w = np.array([4*np.pi*(((x*y)**p_exp + (x*z)**p_exp + (y*z)**p_exp) / 3.0)**(1.0 / p_exp)])
        else:
            raise ValueError(f"Unsupported surface geom type {kind}")
        weights[gid] = w
    area = np.array([w.sum() for w in weights.values()])
    selected = rng.choice(ids, count, p=area / area.sum())
    points = np.empty((count, 3))
    for gid in np.unique(selected):
        mask = selected == gid
        n = int(mask.sum())
        kind, size = m.geom_type[gid], m.geom_size[gid]
        w = weights[gid]
        part = rng.choice(len(w), n, p=w / w.sum())
        sign = rng.choice([-1., 1.], n)
        if kind == G.mjGEOM_MESH:
            tri = triangles[gid][part]
            u = np.sqrt(rng.random((n, 1)))
            v = rng.random((n, 1))
            p = (1-u)*tri[:, 0] + u*((1-v)*tri[:, 1] + v*tri[:, 2])
        elif kind == G.mjGEOM_BOX:
            p = rng.uniform(-size, size, (n, 3))
            p[np.arange(n), part] = sign * size[part]
        elif kind == G.mjGEOM_CYLINDER:
            angle = rng.uniform(0, 2*np.pi, n)
            r = size[0] * np.where(part == 0, 1., np.sqrt(rng.random(n)))
            z = size[1] * np.where(part == 0, rng.uniform(-1, 1, n), sign)
            p = np.column_stack([r*np.cos(angle), r*np.sin(angle), z])
        elif kind == G.mjGEOM_CAPSULE:
            angle = rng.uniform(0, 2*np.pi, n)
            is_cyl = part == 0
            u = rng.normal(size=(n, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            hemi_z = np.abs(u[:, 2]) * sign
            p = np.where(
                is_cyl[:, None],
                np.column_stack([size[0]*np.cos(angle), size[0]*np.sin(angle), size[1]*rng.uniform(-1, 1, n)]),
                np.column_stack([size[0]*u[:, 0], size[0]*u[:, 1], size[0]*hemi_z + size[1]*sign]),
            )
        elif kind == G.mjGEOM_ELLIPSOID:
            u = rng.normal(size=(n, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            p = u * size[None, :]
        else:
            p = rng.normal(size=(n, 3))
            p *= size[0] / np.linalg.norm(p, axis=1, keepdims=True)
        points[mask] = p @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
    return points @ env.T_base_world[:3, :3].T + env.T_base_world[:3, 3]
