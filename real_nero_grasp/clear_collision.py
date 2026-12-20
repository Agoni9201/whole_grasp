"""Match rejected grasp checks to instances in a fresh RGB-D observation."""

from collections import defaultdict
from dataclasses import dataclass, field
import json
import re
from pathlib import Path

import numpy as np


def grasp_candidate_key(label, current=None):
    """Collapse fast/full, IK branches, offsets and async checks of one proposal."""
    match = re.match(r"(?:.*?_)?candidate[0-9]+(?=_|$)", str(label))
    if match:
        return match.group()
    return str(current if current is not None else label)


@dataclass
class GraspCollisionEvidence:
    contacts: list = field(default_factory=list)
    table_reference_report: str | None = None

    _grasp_ik: set = field(default_factory=set, init=False, repr=False)
    _pending: dict = field(default_factory=dict, init=False, repr=False)

    def observe_path(self, metrics, label, phase, *, stationary, current_candidate=None):
        """Called after table guards and path IK. Forward search can reach pre before grasp IK."""
        if phase not in ("free_open", "target_approach") or "_empty_" in label:
            return
        key = grasp_candidate_key(label, current_candidate)
        if current_candidate is None and key == label and not re.search(r"candidate[0-9]+$", label):
            return
        at_grasp = phase == "target_approach" and "pregrasp" not in label
        if at_grasp:
            self._grasp_ik.add(key)
            self.contacts.extend(self._pending.pop(key, ()))
        elif "pregrasp" not in label:
            # E.g. post-release return, unrelated to entry into the grasp.
            return
        self.record(metrics, label, phase, endpoint=stationary and at_grasp,
                    candidate_key=key, require_grasp_ik=True)

    def record(self, metrics, label, phase, *, endpoint, candidate_key=None, require_grasp_ik=False):
        if (phase not in ("free_open", "target_approach")
                or metrics.get("source", "environment") != "environment"
                or not np.isfinite(metrics["margin"]) or metrics["margin"] >= 0):
            return
        key = grasp_candidate_key(label) if candidate_key is None else str(candidate_key)
        point = np.asarray(metrics.get("nearest_point_base"), dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            return
        contacts = self.contacts
        if require_grasp_ik and key not in self._grasp_ik:
            contacts = self._pending.setdefault(key, [])
        contacts.append(dict(
            point_base=point.tolist(), candidate_key=key, label=str(label), phase=phase,
            endpoint=endpoint, primitive=metrics["primitive"],
            margin_m=float(metrics["margin"]), sample=metrics["sample_index"],
        ))


def _camera_to_planning_base(evidence, camera_pose):
    pose = np.asarray(camera_pose, dtype=float).reshape(4, 4)
    if evidence.table_reference_report is None:
        return pose, None
    report = json.loads(Path(evidence.table_reference_report).read_text())
    candidates = []
    for view in report["views"]:
        metadata = json.loads((Path(view["source"]) / "metadata.json").read_text())
        source_pose = np.asarray(metadata["T_base_camera"], dtype=float)
        distance = np.linalg.norm(pose[:3, 3] - source_pose[:3, 3])
        relative_rotation = source_pose[:3, :3].T @ pose[:3, :3]
        angle = np.arccos(np.clip((np.trace(relative_rotation) - 1.0) / 2.0, -1., 1.))
        if distance <= .020 and angle <= np.deg2rad(5.):
            candidates.append((distance / .020 + angle / np.deg2rad(5.), view))
    if not candidates:
        raise ValueError("recapture pose has no nearby registered RGB-D view")
    view = min(candidates, key=lambda item: item[0])[1]
    return np.asarray(view["T_registration"], dtype=float) @ pose, view["view"]


def rank_collision_blockers(evidence, rows, xyz_img, target_mask, intr, camera_pose):
    """Rank uniquely supported instances using the XYZ inside their masks."""
    report = dict(
        contacts=evidence.contacts, registration_view=None, associations=[], blockers=[],
        selected_detection_idx=None, status="no_environment_collision",
    )
    if not evidence.contacts:
        return [], report
    try:
        camera_to_base, report["registration_view"] = _camera_to_planning_base(evidence, camera_pose)
        base_to_camera = np.linalg.inv(camera_to_base)
    except (OSError, KeyError, ValueError, np.linalg.LinAlgError) as exc:
        report.update(status="registration_unavailable", detail=str(exc))
        return [], report

    # A repeated check of the same occupied location adds no independent evidence.
    points = np.asarray([contact["point_base"] for contact in evidence.contacts])
    _, group = np.unique(np.round(points / .001).astype(int), axis=0, return_inverse=True)
    contact_groups = defaultdict(list)
    for index, group_index in enumerate(group):
        contact_groups[group_index].append(index)
    measured = np.asarray(xyz_img)
    original_target = np.asarray(target_mask, dtype=bool)
    rows = [row for row in rows if not row["inst"].get("is_box_only", False)]
    masks = [np.asarray(row["mask"], dtype=bool) & ~original_target for row in rows]
    height, width = original_target.shape
    fx, fy, cx, cy = intr.fx, intr.fy, intr.cx, intr.cy
    supports = [[] for _ in rows]
    for indices in contact_groups.values():
        point = points[indices[0]] @ base_to_camera[:3, :3].T + base_to_camera[:3, 3]
        if point[2] <= 0.:
            continue
        u, v = np.rint(point[:2] / point[2] * [fx, fy] + [cx, cy]).astype(int)
        if not (0 <= u < width and 0 <= v < height):
            continue
        window = np.s_[max(v-2, 0):v+3, max(u-2, 0):u+3]
        pixels = measured[window]
        agrees = ((pixels[..., 2] > 0.)
                  & (np.linalg.norm(pixels - point, axis=-1) <= .012))
        matching = [idx for idx, mask in enumerate(masks) if np.any(agrees & mask[window])]
        association = dict(point_base=points[indices[0]].tolist(), pixel=[int(u), int(v)],
                           contact_indices=indices,
                           detection_indices=[int(rows[idx]["idx"]) for idx in matching])
        report["associations"].append(association)
        if len(matching) == 1 and not np.any(agrees & original_target[window]):
            supports[matching[0]].append(indices)
            association["assigned_detection_idx"] = int(rows[matching[0]]["idx"])

    # Match each occupied location once, but retain every distinct grasp it blocked.
    by_candidate = defaultdict(set)
    keys_by_row = [set() for _ in rows]
    for idx, clusters in enumerate(supports):
        for indices in clusters:
            for offset in indices:
                contact = evidence.contacts[offset]
                key = contact.get("candidate_key") or grasp_candidate_key(contact["label"])
                keys_by_row[idx].add(key)
                by_candidate[key].add(idx)
    confirmed = []
    for row, clusters, keys in zip(rows, supports, keys_by_row):
        if clusters:
            contacts = [evidence.contacts[idx] for indices in clusters for idx in indices]
            endpoint_count = sum(any(evidence.contacts[idx]["endpoint"] for idx in indices)
                                 for indices in clusters)
            confirmed.append(dict(row, blocked_candidate_count=len(keys),
                                  direct_unlock_candidate_count=sum(len(by_candidate[k]) == 1 for k in keys),
                                  collision_point_count=len(clusters),
                                  collision_grasp_endpoint_count=endpoint_count,
                                  collision_min_margin_m=min(contact["margin_m"] for contact in contacts)))
    confirmed.sort(key=lambda row: (-row["blocked_candidate_count"],
                                    -row["direct_unlock_candidate_count"],
                                    -row["collision_grasp_endpoint_count"],
                                    -row["collision_point_count"], row["collision_min_margin_m"],
                                    row["idx"]))
    report["blockers"] = [{key: row[key] for key in (
        "idx", "label", "blocked_candidate_count", "direct_unlock_candidate_count",
        "collision_point_count", "collision_grasp_endpoint_count",
        "collision_min_margin_m",
    )} for row in confirmed]
    report["status"] = "confirmed" if confirmed else "no_current_depth_mask_support"
    if confirmed:
        report["selected_detection_idx"] = int(confirmed[0]["idx"])
    return confirmed, report
