"""Measured-cloud grasp proposals with a common asset/TCP pose convention."""

from abc import ABC, abstractmethod
from numbers import Integral

import numpy as np
from scipy.spatial.transform import Rotation

from sim_pipeline import genx_bridge
from sim_pipeline.common import ASSET_TCP
from .contracts import GraspCandidate
from real_nero_grasp.perception_evidence import xyz

_TCP_ASSET = np.linalg.inv(ASSET_TCP)


class BaseGraspGenerator(ABC):
    @abstractmethod
    def generate(self, target_points_base, env_points_base, table_plane_base, T_base_camera,
                 q_cur, **kwargs) -> list[GraspCandidate]:
        """Return ranked proposals using measured base-frame geometry."""


def _candidate(name, index, tcp, score, views, meta, asset=None):
    return GraspCandidate(f"{name}:{index}", tcp @ _TCP_ASSET if asset is None else asset,
                          tcp, score, name, views, meta)


class HeuristicAntipodalGenerator(BaseGraspGenerator):
    """Estimate opposing jaw bands and rank top-down/tilted grasps."""

    supports_evidence_views = False

    def generate(self, target_points_base, env_points_base, table_plane_base, T_base_camera,
                 q_cur, *, source_view_count=1, max_candidates=32):
        if isinstance(max_candidates, bool) or not isinstance(max_candidates, Integral) or max_candidates <= 0:
            raise ValueError("max_candidates must be a positive integer")
        points = xyz(target_points_base)
        environment = xyz(env_points_base)
        if len(points) < 8:
            return []
        # Bound proposal cost at native camera resolution.
        points = points[::(len(points) + 4095)//4096]
        plane = np.asarray(table_plane_base, dtype=float)
        if plane.shape != (4,) or not np.isfinite(plane).all() or plane[2] <= 0:
            raise ValueError("Expected an upward-facing tabletop plane")
        plane = plane / np.linalg.norm(plane[:3])
        up = plane[:3]
        axis_x = np.array([1., 0., 0.]) - up[0]*up
        axis_x /= np.linalg.norm(axis_x)
        axis_y = np.cross(up, axis_x)
        basis = np.column_stack((axis_x, axis_y, up))
        local = points @ basis
        bottom, top = np.quantile(local[:, 2] + plane[3], [.02, .98])
        if top <= .004:
            return []
        # Look just below the measured top when only a top surface is visible,
        # and limit penetration to the upper jaw-accessible band on tall objects.
        height = max(.006, top - np.clip(.5*(top-bottom), .016, .026))
        _, principal = np.linalg.eigh(np.cov(local[:, :2].T))
        minor = principal[:, 0]
        yaw = np.arctan2(minor[1], minor[0])
        center_xy = np.mean(local[:, :2], axis=0)
        center = basis @ np.r_[center_xy, height - plane[3]]
        nearby = environment[(np.abs(environment[:, 0]-center[0]) < .20)
                             & (np.abs(environment[:, 1]-center[1]) < .20)]
        nearby = nearby[nearby @ up + plane[3] > .006]
        nearby = nearby[::max(1, (len(nearby) + 2047)//2048)]
        candidates = []
        for offset in (0, 90, -20, 20, 70, 110, 45, 135):
            angle = yaw + np.deg2rad(offset)
            jaw_xy = np.array([np.cos(angle), np.sin(angle)])
            cross_xy = np.array([-jaw_xy[1], jaw_xy[0]])
            jaw_points = local[:, :2] @ jaw_xy
            cross_points = local[:, :2] @ cross_xy
            cross_center = np.median(cross_points)
            band = np.abs(cross_points-cross_center) < .009
            if np.count_nonzero(band) < 6:
                continue
            lo, hi = np.quantile(jaw_points[band], [.02, .98])
            span = hi-lo
            if not .005 <= span <= .094:
                continue
            left = np.count_nonzero(band & (jaw_points < lo+.005))
            right = np.count_nonzero(band & (jaw_points > hi-.005))
            balance = min(left, right) / max(left, right, 1)
            support = min(left, right, 8)/8.
            position = basis @ np.r_[jaw_xy*((hi+lo)/2) + cross_xy*cross_center, height-plane[3]]
            for flip in (1., -1.):
                jaw = flip*(basis[:, :2] @ jaw_xy)
                for tilt in (0, -12, 12):
                    approach = Rotation.from_rotvec(jaw*np.deg2rad(tilt)).apply(-up)
                    orientation = np.column_stack((approach, np.cross(jaw, approach), jaw))
                    obstacle_local = (nearby-position) @ orientation
                    finger = ((np.abs(np.abs(obstacle_local[:, 2])-.048) < .009)
                              & (np.abs(obstacle_local[:, 1]) < .012)
                              & (obstacle_local[:, 0] > -.15) & (obstacle_local[:, 0] < .009))
                    collisions = int(np.count_nonzero(finger))
                    # Reward balanced, well-sampled opposing bands and shorter spans.
                    score = .40*support + .20*balance + .20*(1-span/.10) + .16
                    score -= .045*bool(tilt) + min(.45, .06*collisions)
                    # Resolve symmetric scores towards the stock wrist posture.
                    score += .005*(1-jaw[1])
                    tcp = np.eye(4)
                    tcp[:3, :3], tcp[:3, 3] = orientation, position
                    candidates.append(_candidate("heuristic", len(candidates), tcp, score, source_view_count,
                                                 dict(jaw_span_m=span, tilt_deg=tilt, left_support_points=left,
                                                      right_support_points=right, swept_obstacle_points=collisions)))
        return sorted(candidates, key=lambda candidate: -candidate.score)[:max_candidates]


class GraspGenXGenerator(BaseGraspGenerator):
    """Use the existing isolated CUDA sampler and its per-pass top-k selection."""

    supports_evidence_views = True
    variant = "E0"

    def __init__(self, **sampler_options):
        self.sampler_options = dict(sampler_options)
        self.sampling_log = []

    def generate(self, target_points_base, env_points_base, table_plane_base, T_base_camera,
                 q_cur, *, source_view_count=1, evidence_views=None, **sampler_options):
        options = self.sampler_options | sampler_options
        if evidence_views is not None:
            options["evidence_views"] = evidence_views
        rows, info = genx_bridge.generate(target_points_base, env_points_base, q_cur,
                                          table_plane_base, T_base_camera, generator=self.variant, **options)
        if options.get("stable_sampling"):
            self.sampling_log.append({k: info[k] for k in (
                "sampling_policy", "seed", "device", "torch_version", "checkpoint_sha256",
                "model_centered_points_sha256", "initial_noise_sha256", "poses_sha256", "scores_sha256",
            )})
        candidates = []
        for row in rows:
            if not row["retained_by_sampler_topk"]:
                continue
            asset = np.asarray(row["pose_base_asset"])
            meta = {key: value for key, value in row.items() if key != "pose_base_asset"}
            meta.update({key: info[key] for key in ("device", "checkpoint", "guidance_scale",
                                                     "residual_s_min", "residual_timesteps") if key in info})
            candidates.append(_candidate(self.variant, row["generator_index"], asset @ ASSET_TCP,
                                         row["genx_score"], source_view_count, meta, asset))
        return sorted(candidates, key=lambda candidate: -candidate.score)


class GraspGenXAdapterGenerator(GraspGenXGenerator):
    """Residual sampler with a checkpoint path and optional clean-estimate guidance."""

    def __init__(self, generator="E2", *, checkpoint=None, guidance_scale=None, **sampler_options):
        if generator not in ("E2", "E3"):
            raise ValueError("Expected an E2 or E3 adapter")
        super().__init__(checkpoint=checkpoint, guidance_scale=guidance_scale, **sampler_options)
        self.variant = generator
