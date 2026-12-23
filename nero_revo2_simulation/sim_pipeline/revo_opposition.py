"""Visible surface evidence in the fixed Revo 2 right-hand power sweep."""
from itertools import product

import mujoco as mj
import numpy as np

from sim_backend.env import transform

# Project each collision mesh onto 13 opposing pairs of supporting planes.
_AXES = np.array([v for v in product((-1,0,1),repeat=3) if v > (0,0,0)],float)
_AXES /= np.linalg.norm(_AXES,axis=1,keepdims=True)
_CELL = .0025
_STEPS = 13


class PowerSweep:
    """Kinematic envelope in the GenX asset frame, independent of the object."""
    def __init__(self, arm):
        if arm.preset != "power":
            raise ValueError("Power sweep requires the Revo 2 power preset")
        env = arm.env
        m = env.model
        d = mj.MjData(m)
        d.qpos[:] = env.data.qpos
        meshes = []
        for gid, bid in enumerate(m.geom_bodyid):
            part = env.hand_parts.get(int(bid))
            if not part or not (m.geom_contype[gid] or m.geom_conaffinity[gid]):
                continue
            if m.geom_type[gid] != mj.mjtGeom.mjGEOM_MESH:
                raise ValueError("Expected Revo 2 collision meshes")
            mesh = m.mesh(m.geom_dataid[gid])
            start = mesh.vertadr.item()
            v = m.mesh_vert[start:start+mesh.vertnum.item()].astype(float)
            proj = v @ _AXES.T
            meshes.append((gid,part,proj.min(0),proj.max(0)))
        if {x[1] for x in meshes} != {"thumb","hand","index","middle","ring","pinky"}:
            raise ValueError("Incomplete Revo 2 hand geometry")
        self.steps = []
        self.pads = [[], []]
        for q6 in np.linspace(env.open_q, arm.closure_target(), _STEPS):
            d.qpos[env.hand_indices] = q6
            env.sync_mimic(d)
            mj.mj_forward(m,d)
            link = d.body("nero_link7")
            asset_world = np.linalg.inv(transform(link.xpos,link.xmat) @ env.T_link7_genx)
            boxes = []
            for gid, part, lo, hi in meshes:
                g = d.geom(gid)
                pose = asset_world @ transform(g.xpos,g.xmat)
                if 3 <= len(self.steps) <= 11 and m.body(m.geom_bodyid[gid]).name.endswith("_touch_link"):
                    self.pads[int(part != "thumb")].append(pose[:3,3].copy())
                mid = (lo+hi)*.5
                axes = pose[:3,:3] @ _AXES.T
                boxes.append((part,axes,mid + pose[:3,3] @ axes,(hi-lo)*.5))
            self.steps.append(boxes)

    def evaluate(self, pose, points):
        pose = np.asarray(pose,float)
        pts = (np.asarray(points,float) - pose[:3,3]) @ pose[:3,:3]
        if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
            raise ValueError("Invalid target surface")
        # Count distinct observed cells, not repeated points from multiple cameras.
        pts = np.unique(np.rint(pts/_CELL).astype(np.int32),axis=0) * _CELL
        hit = np.zeros((2,len(pts)),bool)
        first = [None,None]
        for i,boxes in enumerate(self.steps):
            for part,axes,mid,radius in boxes:
                side = int(part != "thumb")
                # Test the padded supporting planes only for previously unseen cells.
                idx = np.flatnonzero(~hit[side])
                if not len(idx):
                    continue
                residual = np.abs(pts[idx] @ axes - mid) - radius
                inside = idx[np.max(residual,axis=1) <= _CELL]
                hit[side,inside] = True
            if i == 0:
                opened = int(hit.any(0).sum())
            for side in range(2):
                if first[side] is None and hit[side].sum()>=3:
                    first[side] = i
        # When digits converge, an isolated patch could be counted on both sides.
        thumb,opposite = (hit & ~hit[::-1]).sum(1).tolist()
        return dict(thumb=thumb,opposite=opposite,shared=int(hit.all(0).sum()),
                    open_cells=opened,first_step=first,bilateral=min(thumb,opposite)>=3)


def opposition_score(evidence):
    """Prefer broad support on the weaker side and similar contact onset."""
    if not evidence["bilateral"]:
        return 0.
    a,b = evidence["first_step"]
    return min(evidence["thumb"],evidence["opposite"]) / (
        1 + abs(a-b) + evidence["open_cells"])


def rank_opposition(rows, sweep, points, *, gate_only=False):
    """Filter for two distinct visible patches. Preserve GenX poses and scores."""
    eligible = []
    for row in rows:
        evidence = sweep.evaluate(row["pose_base_asset"],points)
        row["revo_opposition"] = evidence
        if evidence["bilateral"]:
            eligible.append(row)
    if gate_only:
        return eligible
    return sorted(eligible,key=lambda r: (-opposition_score(r["revo_opposition"]),-r["genx_score"]))
