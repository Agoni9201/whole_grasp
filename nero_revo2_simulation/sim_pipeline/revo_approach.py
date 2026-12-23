"""Revo 2 approach geometry in base_link. The wrist pose itself stays fixed."""
import numpy as np
from .common import PRE

APPROACHES = ("legacy", "axis_linear", "vertical")


def approach_distance(mode):
    if mode not in APPROACHES:
        raise ValueError(f"Unknown approach mode {mode}")
    return PRE if mode == "legacy" else .10


def pregrasp(tcp, mode):
    distance = approach_distance(mode)
    direction = np.array([0.,0.,-1.]) if mode == "vertical" else tcp[:3,0]
    pre = tcp.copy()
    pre[:3,3] -= distance * direction
    return pre, direction, distance


def swept_box_mask(local, bounds, retreat):
    """Voxels hit by a box translated along a segment in the wrist frame."""
    lower, upper = bounds
    enter, leave = 0., 1.
    inside = True
    for x, lo, hi, delta in zip(local, lower, upper, retreat):
        if abs(delta) < 1e-12:
            inside = inside & (x >= lo) & (x <= hi)
        else:
            a, b = (x-hi)/delta, (x-lo)/delta
            enter = np.maximum(enter, np.minimum(a,b))
            leave = np.minimum(leave, np.maximum(a,b))
    return inside & (enter <= leave)


def map_vertical_region(voxel_map, candidate, geometry, padding, above_table, grids):
    """Keep the existing Revo NBV proxies while sweeping along base Z."""
    from real_nero_grasp.probabilistic_nbv.grasp_region_mapping import (
        _candidate_crop, _contact_and_closing_boxes, _inside_box,
    )
    tcp = candidate.T_base_tcp
    pre, _, _ = pregrasp(tcp, "vertical")
    if geometry.asset != "revo2_right" or not np.allclose(pre, candidate.T_base_pregrasp_tcp, atol=1e-6, rtol=0):
        raise ValueError("Expected a Revo 2 vertical approach")
    rotation, origin = tcp[:3,:3], tcp[:3,3]
    retreat = (pre[:3,3]-origin) @ rotation
    fixed = _contact_and_closing_boxes(geometry, padding)
    parts = np.array([geometry.left_finger_bounds_m, geometry.right_finger_bounds_m, *geometry.body_bounds_m])
    all_boxes = np.concatenate((fixed, parts, parts + retreat))
    bounds = (all_boxes[:,0].min(0), all_boxes[:,1].max(0))
    first, end = _candidate_crop(voxel_map, bounds, rotation, origin)
    if np.any(first >= end):
        return False
    crop = tuple(slice(i,j) for i,j in zip(first,end))
    axes = [lo + (np.arange(i,j)+.5)*voxel_map.resolution - center
            for lo,i,j,center in zip(voxel_map.bounds_min,first,end,origin)]
    x,y,z = np.ix_(*axes)
    local = tuple(x*a+y*b+z*c for a,b,c in rotation.T)
    valid = above_table[crop]
    contacts = [_inside_box(local,box) & valid for box in fixed]
    approach = np.zeros_like(valid)
    for box in parts:
        approach |= swept_box_mask(local,box,retreat)
    masks = [*contacts, approach & valid]
    relevant = np.logical_or.reduce(masks)
    if not relevant.any():
        return False
    potential, roi, *regions = grids
    np.maximum(potential[crop], np.float32(candidate.score), out=potential[crop], where=relevant)
    roi[crop] |= relevant
    for region,mask in zip(regions,masks):
        region[crop] |= mask
    return True
