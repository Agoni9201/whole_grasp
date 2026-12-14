"""Measured contact, sweep and conflict evidence used by sim and real NBV."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import perception_evidence as evidence


def topdown_tcp(points, plane, yaw):
    # Depth of the tabletop directly below the observed top center.
    lo, hi = np.quantile(points, [.01, .99], axis=0)
    center = (lo + hi) / 2
    table_z = -(plane[:2] @ center[:2] + plane[3]) / plane[2]
    center[2] = (hi[2] + table_z) / 2
    jaw = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    T = np.eye(4)
    T[:3, :3] = np.column_stack(([0., 0., -1.], np.cross(jaw, [0., 0., -1.]), jaw))
    T[:3, 3] = center
    return T


def probes(pts, plane):
    """Two perpendicular jaw-axis hypotheses based on the measured cloud."""
    result = []
    for yaw in (0., np.pi / 2):
        tcp = topdown_tcp(pts, plane, yaw)
        local = (pts - tcp[:3, 3]) @ tcp[:3, :3]
        low, high = np.quantile(local[:, 2], [.02, .98])
        contacts, contact_normals, sweep, sweep_normals = [], [], [], []
        for sign, edge in ((-1, low), (1, high)):
            for x in np.arange(-.020, .018, .004):
                for y in (-.008, -.004, 0, .004, .008):
                    for bias in (-.005, 0, .005):
                        contacts.append([x, y, edge + bias])
                        contact_normals.append(sign * tcp[:3, 2])
            for x in np.linspace(-.095, .006, 18):
                for y in (-.008, 0, .008):
                    for z in np.linspace(edge, sign * .055, 8):
                        sweep.append([x, y, z])
                        sweep_normals.append((sign * tcp[:3, 2] - tcp[:3, 0]) / np.sqrt(2))
        result.append((evidence.transform(contacts, tcp), np.array(contact_normals),
                       evidence.transform(sweep, tcp), np.array(sweep_normals)))
    return result


@dataclass(frozen=True, slots=True)
class ViewEvidence:
    contact_unknown_gain: float
    sweep_unknown_gain: float
    conflict_gain: float
    predicted_visibility: float
    angular_separation_rad: float
    angular_gain: float
    motion_cost_s: float
    utility: float


class EvidenceViewScorer:
    """Cache measurements shared by all candidate poses in one observation round."""

    def __init__(self, target, obstacles, history, hypotheses):
        self.target = evidence.xyz(target)
        if len(self.target) < 8 or not history or not hypotheses:
            raise ValueError("view scoring needs measured target points, depth and grasp probes")
        self.center = np.median(self.target, axis=0)
        self.start_direction = history[0].T_base_camera[:3, 3] - self.center
        norm = np.linalg.norm(self.start_direction)
        if norm <= 1e-9:
            raise ValueError("reference camera coincides with the observed target")
        self.start_direction /= norm
        obstacles = evidence.xyz(obstacles)
        self.occluders = np.asarray(obstacles[evidence.representatives(obstacles, .008)], dtype=np.float32)
        self.tree = cKDTree(self.occluders)
        self.surface_samples = self.target[::max(1, len(self.target) // 100)]
        self.ray_fractions = np.linspace(0., .986, 128)[:, None, None]
        self.hypotheses = []
        for points, normals, corridor, sweep_normals in hypotheses:
            state, _, _ = evidence.classify_prediction(points, target, history, .004)
            space = evidence.classify_space(corridor, history, .004)
            self.hypotheses.append((
                (points, normals, state == evidence.UNKNOWN),
                (corridor, sweep_normals, space == evidence.SPACE_UNKNOWN),
                (points, normals, np.isin(state, [evidence.CONFLICT, evidence.INCONSISTENT])),
            ))

    def score(self, T_base_camera, current_joints, goal_joints):
        position = T_base_camera[:3, 3]
        direction = position - self.center
        angular = np.arccos(np.clip(direction @ self.start_direction /
                                    max(np.linalg.norm(direction), 1e-9), -1., 1.))
        novelty = min(np.sin(angular), np.sin(np.deg2rad(25.)))
        cost = .8 + 2. * np.max(np.abs(goal_joints - current_joints)) / .65

        def gain(points, normals, mask):
            if not mask.any():
                return 0.
            return mask.mean() * evidence.visible_validation_gain(
                T_base_camera, points[mask], normals[mask], np.ones(mask.sum()), self.occluders)

        ct, sw, conf = np.mean([[gain(*part) for part in hypothesis]
                                 for hypothesis in self.hypotheses], axis=0)
        rays = position + self.ray_fractions * (self.surface_samples - position)
        visibility = np.mean(self.tree.query(rays)[0].min(axis=0) > .007)
        return ViewEvidence(float(ct), float(sw), float(conf), float(visibility), float(angular),
                            float(novelty), float(cost), float(visibility * novelty * (ct + sw + conf) / cost))


@dataclass(frozen=True, slots=True)
class EvidenceCandidateScore:
    candidate_id: int
    tilt_deg: float
    azimuth_deg: float
    radius_m: float
    total_gain: float
    evidence: ViewEvidence


def rank_evidence_views(candidates, target, scene, history, table_plane, current_joints):
    """Run the simulator formula on measured frames and the supplied real poses."""
    target = evidence.xyz(target)
    scene = evidence.xyz(scene)
    target = np.asarray(target[evidence.representatives(target, .0025)], dtype=np.float32)
    obstacles = scene[cKDTree(target).query(scene)[0] > .005]
    obstacles = np.asarray(obstacles[evidence.representatives(obstacles, .004)], dtype=np.float32)
    scorer = EvidenceViewScorer(target, obstacles, history, probes(target, table_plane))
    rows = []
    for candidate in candidates:
        gain = scorer.score(candidate.T_base_cam, current_joints, candidate.joints_rad)
        rows.append(EvidenceCandidateScore(candidate.candidate_id, candidate.tilt_deg, candidate.azimuth_deg,
                                           candidate.radius_m, gain.utility, gain))
    return tuple(sorted(rows, key=lambda row: (-row.total_gain, row.candidate_id)))
