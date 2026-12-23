"""Score original Revo 2 grasps against successful hand-relative demonstrations."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def contact_features(asset, center, plane, normal_scale_m):
    """Observed center and table normal in the GenX hand frame."""
    pose = np.asarray(asset)
    rot = pose[:3, :3]
    return np.r_[(center-pose[:3, 3]) @ rot, normal_scale_m * plane[:3] @ rot]


def read_profile(profile):
    raw = Path(profile).read_bytes()
    ref = json.loads(raw)
    mean = np.asarray(ref["mean"], dtype=float)
    scale = float(ref["normal_scale_m"])
    if (ref["hand"] != "revo2_right" or ref["preset"] != "power"
            or mean.shape != (6,) or not np.isfinite(mean).all()
            or not np.isfinite(scale) or scale <= 0 or not ref["training_scenes"]):
        raise ValueError("Invalid Revo 2 contact profile")
    return mean, scale, sha256(raw).hexdigest()


def power_support(profile, center, preset):
    """Bind the calibrated local anchor to the measured scene, in meters."""
    if preset != "power":
        raise ValueError("Revo support requires the power preset")
    mean, _, digest = read_profile(profile)
    return dict(hand="revo2_right", preset=preset, mode="power_center",
                profile_sha256=digest, anchor_asset_m=mean[:3].tolist(),
                center_base_m=np.asarray(center).tolist())


def order_routes(rows, center, plane, profile):
    if profile is None:
        return sorted(rows, key=lambda row: -row["genx_score"])
    mean, scale, _ = read_profile(profile)
    for row in rows:
        value = contact_features(row["pose_base_asset"], center, plane, scale)
        row["revo_contact_distance_m"] = float(np.linalg.norm(value-mean))
    return sorted(rows,key=lambda row: row["revo_contact_distance_m"])
