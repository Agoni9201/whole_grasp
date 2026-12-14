"""Directory captures for Stage 1 supervised residual training and offline evaluation."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from .data import FEATURES, scene_geometry
from .obs_features import OBS_FEATURES_SPEC, compute_z_obs
from .scripts.audit_compact import centered_points, error_norms, load_chain, read_pose


class Target(NamedTuple):
    pose_good_centered: torch.Tensor
    weight: float
    candidate_id: str
    variant_id: str
    method: str


class CorrectionPair(NamedTuple):
    pose_raw_centered: torch.Tensor
    pose_good_centered: torch.Tensor
    weight: float
    trans_mm: float
    rot_deg: float
    method: str


@dataclass
class Scene:
    scene_id: str
    object_id: str
    points: torch.Tensor
    geometry: torch.Tensor
    meta: dict
    a_targets: list[Target]
    b_pairs: list[CorrectionPair]

    @property
    def poses(self):
        """Clean training matrices consumed by FrozenGenX.prepare_scene."""
        return torch.stack([target.pose_good_centered for target in self.a_targets])


def load_scene(path, whole_grasp):
    meta = json.loads(path.read_text())
    folder = path.parent
    transform = read_pose(meta["T_base_genx_centered_camera"])
    inverse = np.linalg.inv(transform)
    config = meta["configuration"]
    urdf = meta["configuration_files"]["ik_urdf"]["path"].split("/whole-grasp/", 1)[1]
    chain = load_chain(whole_grasp / urdf, config["ik_base_link"], config["ik_tip_link"])
    limits = np.array([[j[3], j[4]] for j in chain])
    obj = np.load(folder / "object_points.npy")
    env = np.load(folder / "environment_points.npy")
    normal, height = np.array([0., 0., 1.]), meta["table_height_m"]
    geometry = scene_geometry(env, transform, normal, height, meta["required_table_clearance_m"],
                              np.asarray(meta["q_generation_start"]["value_rad"]), limits)
    obs = compute_z_obs(obj, env, transform[:3, 3], normal, height)

    raw = {r["candidate_id"]: r["pose_base_asset"] for r in json.loads((folder / "raw_grasps.json").read_text())}
    passing = [r for r in json.loads((folder / "refined_grasps.json").read_text())
               if r["validation_status"] == "pass" or r["physical_grasp_success"] is True]
    families = Counter(r["candidate_id"] for r in passing)
    targets, pairs = [], []
    for row in passing:
        cid, method = row["candidate_id"], row["method"]
        weight = (1.5 if row["physical_grasp_success"] is True else 1.) / families[cid]
        good = read_pose(row["pose_base_asset"])
        centered = torch.tensor(inverse @ good, dtype=torch.float32)
        targets.append(Target(centered, weight, cid, row["variant_id"], method))
        if cid in raw:
            original = read_pose(raw[cid])
            meters, radians = error_norms(original, good)
            trans_mm, rot_deg = meters * 1000, float(np.degrees(radians))
            if trans_mm > 0.5 or rot_deg > 0.5:
                pairs.append(CorrectionPair(torch.tensor(inverse @ original, dtype=torch.float32),
                                            centered, weight, trans_mm, rot_deg, method))
    return Scene(meta["scene_id"], meta["object_id"], torch.from_numpy(centered_points(obj, transform))[None],
                 torch.cat((geometry, torch.from_numpy(obs))), meta, targets, pairs)


def load_1201_splits(train_root, test_root, whole_grasp, *, expected_splits=None):
    whole_grasp = Path(whole_grasp)
    by_object = defaultdict(list)
    skipped = []
    for path in sorted(Path(train_root).rglob("scene_meta.json")):
        scene = load_scene(path, whole_grasp)
        if scene.a_targets:
            by_object[scene.object_id].append(scene)
        else:
            skipped.append(scene.scene_id)
            logging.getLogger(__name__).warning("Skipping %s with zero passing targets", scene.scene_id)

    train, val = [], []
    for scenes in by_object.values():
        scenes.sort(key=lambda scene: scene.scene_id)
        if len(scenes) >= 4:
            index = next((i for i in reversed(range(len(scenes))) if len(scenes[i].a_targets) >= 2), -1)
            val.append(scenes.pop(index))
        train.extend(scenes)
    test = ([] if test_root is None else
            [load_scene(path, whole_grasp) for path in sorted(Path(test_root).rglob("scene_meta.json"))])
    features = {**FEATURES, "version": "stage1-1201", "scene_dim": 596,
                "scene_fields": [*FEATURES["scene_fields"], ["z_obs", 45]], "z_obs": OBS_FEATURES_SPEC}
    audit = {"skipped_empty_train_scenes": skipped}
    seen = set()
    for name, scenes in (("train", train), ("val", val), ("test", test)):
        if expected_splits is not None:
            ids = [s.scene_id for s in scenes]
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError(f"Duplicate scene IDs in or across splits at {name}")
            seen.update(ids)
            if name in expected_splits and sorted(ids) != sorted(expected_splits[name]):
                raise ValueError(f"{name} scene IDs differ from checkpoint. Check the dataset roots.")
        audit[name] = {"scenes": len(scenes), "a_targets": sum(len(s.a_targets) for s in scenes),
                       "b_pairs": sum(len(s.b_pairs) for s in scenes),
                       "a_methods": dict(Counter(t.method for s in scenes for t in s.a_targets)),
                       "b_methods": dict(Counter(p.method for s in scenes for p in s.b_pairs))}
    return train, val, test, features, audit
