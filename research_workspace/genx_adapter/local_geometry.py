"""Pose-conditioned Nero 100 mm anchor features for the B1 adapter."""
from dataclasses import dataclass

import numpy as np
import torch

from .energy_guidance import MultiViewEvidenceField, build_four_state_sdf, clean_estimate, uniform_sample


def nearest_target_distance(points, center, target_offsets):
    """Compute distances in a shared local frame to avoid cancellation in base coordinates."""
    offsets = points - center
    squared_norms = offsets.square().sum(-1, keepdim=True) + target_offsets.square().sum(-1)
    squared = torch.addmm(squared_norms, offsets, target_offsets.T, alpha=-2.)
    return squared.amin(dim=-1).clamp_min_(0.).sqrt_()


def gripper_anchors(asset_tcp, pregrasp_offset_m):
    """Return the left jaw, right jaw, and palm/contact anchors in asset meters."""
    # Nero coll_mesh.obj has inner jaw faces at |x|=50 mm and a 70.3–141.3 mm
    # jaw length interval along +Z. Sample both inner pads and outer shanks.
    finger = asset_tcp.new_tensor([
        [.050, -.018, .095], [.050, .018, .095],
        [.050, -.018, .132], [.050, .018, .132],
        [.072, -.014, .082], [.072, .014, .082],
        [.072, -.014, .123], [.072, .014, .123],
    ])
    approach = asset_tcp.new_tensor([[0, 0, .5], [0, 0, 1.]]) * pregrasp_offset_m
    corridor = (finger[2:4] - approach[:, None]).flatten(0, 1)
    right = torch.cat((finger, corridor))
    left = right * asset_tcp.new_tensor([-1, 1, 1])
    # The mesh's crossbar sits at z=51.5–70.5 mm. The contact band spans
    # the open space between the jaw pads at the calibrated TCP depth.
    palm = asset_tcp.new_tensor([
        [-.060, -.018, .060], [-.060, .018, .060],
        [.060, -.018, .060], [.060, .018, .060],
    ])
    band = asset_tcp[:3, 3] + asset_tcp.new_tensor([
        [-.023, -.014, 0], [-.023, .014, 0], [.023, -.014, 0], [.023, .014, 0],
    ])
    return torch.cat((left, right, palm, band))


def capture_geometry(meta, folder):
    """Load the base-frame clouds and plane recorded with a 1201 scene."""
    height = meta["table_height_m"]
    return (np.load(folder / "environment_points.npy"), np.load(folder / "object_points.npy"),
            np.asarray(meta.get("table_plane_base", [0., 0., 1., -height])))


@dataclass(frozen=True)
class LocalGeometry:
    field: MultiViewEvidenceField
    T_base_centered: torch.Tensor
    T_asset_tcp: torch.Tensor
    table_plane: torch.Tensor
    obj_points: torch.Tensor
    anchors_asset: torch.Tensor
    anchors_tcp: torch.Tensor
    target_center: torch.Tensor
    target_offsets: torch.Tensor

    @classmethod
    @torch.no_grad()
    def from_scene(cls, env, obj, camera, world, plane, asset_tcp, pregrasp_offset_m, device,
                   *, field=None):
        if field is None:
            field = build_four_state_sdf(env, obj, camera, table_plane=plane, device=device)

        def tensor(values):
            return torch.as_tensor(values, dtype=torch.float32, device=device)

        tcp = tensor(asset_tcp)
        anchors = gripper_anchors(tcp, pregrasp_offset_m)
        plane = tensor(plane)
        target = tensor(uniform_sample(obj, 256))
        center = target.mean(dim=0)
        return cls(field, tensor(world), tcp, plane / plane[:3].norm(), tensor(obj), anchors,
                   (anchors - tcp[:3, 3]) @ tcp[:3, :3], center, target - center)

    @torch.no_grad()
    def query_poses(self, poses_base, *, normalized=False):
        """Sample B1 features from base-frame asset poses, without autograd."""
        rotation = poses_base[..., :3, :3]
        anchors_base = self.anchors_asset @ rotation.transpose(-1, -2) + poses_base[..., None, :3, 3]
        values = self.field.query_evidence_field(anchors_base)
        rotation_tcp = rotation @ self.T_asset_tcp[:3, :3]
        grad_tcp = values["grad_sdf"] @ rotation_tcp
        clearance = anchors_base @ self.table_plane[:3] + self.table_plane[3]

        flat = anchors_base.reshape(-1, 3)
        anchors_tcp = self.anchors_tcp
        sdf = values["sdf_solid"]
        if normalized:
            distance = (nearest_target_distance(flat, self.target_center, self.target_offsets) / .05).clamp_(0., 4.)
            anchors_tcp = anchors_tcp / .10
            sdf = (sdf / .05).clamp_(-3., 3.)
            clearance = (clearance / .10).clamp_(-2., 3.)
        else:
            distance = torch.full_like(flat[:, 0], torch.inf)
            for points in self.obj_points.split(2048):
                nearest = torch.cdist(flat, points, compute_mode="donot_use_mm_for_euclid_dist").amin(-1)
                distance = torch.minimum(distance, nearest)
        scalars = (values["p_unknown"], values["p_inferred"], clearance, distance.reshape_as(clearance))
        return torch.cat((anchors_tcp.expand_as(grad_tcp), sdf[..., None],
                          grad_tcp, torch.stack(scalars, dim=-1)), dim=-1)

    @torch.no_grad()
    def query_estimate(self, genx, x0, *, normalized=False):
        generator = genx.generator
        return self.query_poses(self.T_base_centered
                                @ genx.rt_to_matrix(x0, generator.grasp_repr, generator.kappa), normalized=normalized)

    @torch.no_grad()
    def query_step(self, genx, noisy, eps_base, timestep, *, normalized=False):
        x0, _ = clean_estimate(genx, noisy, eps_base, timestep)
        return self.query_estimate(genx, x0, normalized=normalized)
