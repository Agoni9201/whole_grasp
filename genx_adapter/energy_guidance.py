"""Differentiable contact, pregrasp and object geometry in base_link."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch.nn import functional as F

from .four_state_sdf import SDF_MIN_M, SDF_VOXEL_M, VoxelState, _build_four_state_arrays
from .geometry_sampling import farthest_point_sample, gripper_vertices
from .tensor_utils import clip_norm


@dataclass(frozen=True)
class GuidanceSettings:
    w_obs: float
    clip_pos: float
    clip_rot: float
    s_min: int
    s_max: int
    eta_pos: float = 3.0
    eta_rot: float = 4.5
    pivot_mode: str = "tcp"
    obstacle_mode: str = "sdf"
    obs_margin_m: float = .008
    w_table: float = 1.
    table_margin_m: float | None = None
    support_mode: str = "jaws"

    def __post_init__(self):
        if self.support_mode not in ("jaws", "belly"):
            raise ValueError(f"Unknown support mode: {self.support_mode}")


# Obstacle weight is relative to the unit-weight online jaw-support term.
ONLINE_GUIDANCE = GuidanceSettings(
    w_obs=12.0, clip_pos=0.15, clip_rot=0.15, s_min=5, s_max=16,
    obs_margin_m=0.008, w_table=12.0, table_margin_m=0.015, support_mode="jaws",
)


@dataclass(frozen=True)
class GuidanceStep:
    eta_pos: float
    eta_rot: float
    clip_pos: float
    clip_rot: float
    pivot_mode: str = "asset"

    def __post_init__(self):
        for value in (self.eta_pos, self.eta_rot, self.clip_pos, self.clip_rot):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Guidance gains and norm caps must be finite and nonnegative")
        if self.pivot_mode not in ("asset", "tcp"):
            raise ValueError(f"Unknown guidance pivot: {self.pivot_mode}")

    @property
    def active(self):
        return (self.eta_pos > 0 and self.clip_pos > 0) or (self.eta_rot > 0 and self.clip_rot > 0)


OBSTACLE_MODES = ("unsigned_points", "sdf")


def scene_folders(root):
    return {json.loads(p.read_text())["scene_id"]: p.parent
            for p in Path(root).rglob("scene_meta.json")}


def uniform_sample(points, limit):
    if len(points) <= limit:
        return points
    return points[np.linspace(0, len(points) - 1, limit, dtype=int)]


@dataclass(frozen=True)
class LocalObstacleSDF:
    distances_m: torch.Tensor  # [Z, Y, X], including distances in unknown voxels
    states: torch.Tensor       # [Z, Y, X]
    origin_base: torch.Tensor
    base_to_voxel: torch.Tensor
    last_voxel_xyz: torch.Tensor

    def query(self, vertices):
        """Return distances and a known, in-grid mask for [grasp, vertex, xyz] points."""
        voxel = (vertices - self.origin_base.to(vertices)) @ self.base_to_voxel.to(vertices)
        last = self.last_voxel_xyz.to(vertices)
        grid = 2 * voxel / last - 1
        sdf = F.grid_sample(self.distances_m.to(vertices)[None, None], grid[None, :, None],
                            mode="bilinear", padding_mode="border", align_corners=True)[0, 0, :, 0]
        with torch.no_grad():
            inside = ((voxel >= 0) & (voxel <= last)).all(dim=-1)
            # Classify by the nearest voxel without interpolating categorical states.
            x, y, z = torch.where(inside[..., None], voxel, 0.).round().long().unbind(-1)
            known = self.states[z, y, x] != VoxelState.UNKNOWN
        return sdf, inside & known

    def penetration(self, vertices, margin_m):
        sdf, mask = self.query(vertices)
        return mean_squared_penetration(margin_m - sdf, mask)


@dataclass(frozen=True)
class MultiViewEvidenceField(LocalObstacleSDF):
    volume: torch.Tensor  # [6, Z, Y, X]: distance, base-frame gradient xyz, unknown, inferred

    @torch.no_grad()
    def query_evidence_field(self, points_base):
        """Sample [..., 3] base-frame points in float32 on the field device.

        The base-frame gradient is in meters per meter, with centered
        differences inside the grid and one-sided differences at its faces.
        The mask channels interpolate between voxels. Out-of-grid samples use
        border padding and have in_bounds=False.
        """
        points = points_base.to(self.origin_base)
        voxel = (points - self.origin_base) @ self.base_to_voxel
        last = self.last_voxel_xyz
        grid = (2 * voxel / last - 1).reshape(1, 1, 1, -1, 3)
        sampled = F.grid_sample(self.volume[None], grid, mode="bilinear",
                                padding_mode="border", align_corners=True)
        values = sampled[0, :, 0, 0].T.reshape(*points.shape[:-1], 6)
        return dict(sdf_solid=values[..., 0], grad_sdf=values[..., 1:4],
                    p_unknown=values[..., 4], p_inferred=values[..., 5],
                    in_bounds=((voxel >= 0) & (voxel <= last)).all(dim=-1))


@torch.inference_mode(False)
def build_obstacle_sdf(env_points, obj_points, T_base_camera, table_plane, device):
    """Build the teacher's differentiable single-view SDF."""
    distances, states, origin, base_to_voxel, last, _ = _build_four_state_arrays(
        ((env_points, obj_points, T_base_camera),), table_plane)
    return LocalObstacleSDF(torch.as_tensor(distances, dtype=torch.float32, device=device),
                            torch.as_tensor(states, device=device),
                            torch.as_tensor(origin, dtype=torch.float32, device=device),
                            torch.as_tensor(base_to_voxel, dtype=torch.float32, device=device),
                            torch.as_tensor(last, dtype=torch.float32, device=device))


@torch.inference_mode(False)
def build_four_state_sdf(env_points=None, obj_points=None, T_base_camera=None, *,
                         table_plane, device="cpu", views=None):
    """Build a fresh evidence field from one view or ordered (env, obj, pose) views.

    Point clouds are [N, 3] in base coordinates and poses are T_base_camera.
    The first view must include a target cloud to center the grid. Later views
    may use empty [0, 3] target clouds. Each call starts with zero log-odds.
    """
    single_view = (env_points, obj_points, T_base_camera)
    if views is None:
        if any(part is None for part in single_view):
            raise ValueError("Expected environment points, object points, and camera pose")
        views = (single_view,)
    else:
        views = tuple(views)
        if not views or any(part is not None for part in single_view):
            raise ValueError("Supply a nonempty sequence of views or one view's arguments")

    distances, states, origin, base_to_voxel, last, basis = _build_four_state_arrays(
        views, table_plane)
    volume = np.empty((6, *distances.shape), dtype=np.float32)
    volume[0] = distances
    gradient_xyz = np.gradient(volume[0], SDF_VOXEL_M, axis=(2, 1, 0))
    np.einsum("ij,jzyx->izyx", basis.astype(np.float32), gradient_xyz, out=volume[1:4])
    volume[4] = states == VoxelState.UNKNOWN
    volume[5] = states == VoxelState.INFERRED_OCCUPIED
    tensor_volume = torch.as_tensor(volume, device=device)
    return MultiViewEvidenceField(tensor_volume[0], torch.as_tensor(states, device=device),
                                  torch.as_tensor(origin, dtype=torch.float32, device=device),
                                  torch.as_tensor(base_to_voxel, dtype=torch.float32, device=device),
                                  torch.as_tensor(last, dtype=torch.float32, device=device),
                                  tensor_volume)


@dataclass
class SceneEnergyContext:
    gripper_verts: torch.Tensor
    env_points: torch.Tensor
    obj_points: torch.Tensor
    obj_radius_m: float
    T_base_centered: torch.Tensor
    table_height_m: float
    pregrasp_offset_m: float
    obstacle_sdf: LocalObstacleSDF | None = None
    tcp_local: torch.Tensor | None = None

    @classmethod
    @torch.inference_mode(False)
    def from_scene(cls, meta, folder, whole_grasp, device, *, obstacle_mode="unsigned_points"):
        if obstacle_mode not in OBSTACLE_MODES:
            raise ValueError(f"Unknown obstacle mode: {obstacle_mode}")
        transform = np.asarray(meta["T_base_genx_centered_camera"])
        center = transform[:3, 3]
        height = meta["table_height_m"]
        obj = np.load(folder / "object_points.npy")
        radius = float(np.quantile(np.linalg.norm(obj - center, axis=1), 0.95))
        env = np.load(folder / "environment_points.npy")
        near = (env[:, 2] - height > 0.015) & (np.linalg.norm(env - center, axis=1) <= 0.25)
        mesh = Path(whole_grasp) / "third_party/GraspGenX/assets/x_grippers" / meta["gripper_model"]

        def tensor(values):
            return torch.as_tensor(values, dtype=torch.float32, device=device)

        sdf = None
        if obstacle_mode == "sdf":
            plane = meta.get("table_plane_base", [0., 0., 1., -height])
            sdf = build_obstacle_sdf(env, obj, meta["T_base_camera"], plane, device)
        tcp = meta.get("T_genx_asset_tcp")
        return cls(tensor(gripper_vertices(mesh / "coll_mesh.obj")), tensor(uniform_sample(env[near], 512)),
                   tensor(uniform_sample(obj, 256)), radius, tensor(transform), height,
                   meta["pregrasp_offset_m"], sdf, tensor(tcp)[:3, 3] if tcp is not None else None)


def mean_squared_penetration(margin_residual, mask=None):
    """Average squared positive margin violations over eligible sweep points per grasp."""
    penetration = margin_residual.relu()
    if mask is not None:
        penetration = torch.where(mask, penetration, 0.)
    count = (penetration > 0).sum(dim=-1).clamp_min(1)
    return penetration.square().sum(dim=-1) / count


@dataclass(frozen=True)
class TargetBelly:
    field: LocalObstacleSDF
    distances_m: torch.Tensor  # [Z, Y, X]

    @classmethod
    def from_surface(cls, obj, field):
        states = field.states.cpu().numpy()
        voxel = (obj - field.origin_base.cpu().numpy()) @ field.base_to_voxel.cpu().numpy()
        last = field.last_voxel_xyz.cpu().numpy()
        inside = ((voxel >= 0) & (voxel <= last)).all(axis=1)
        x, y, z = np.rint(voxel[inside]).astype(np.intp).T
        belly = np.zeros(states.shape, dtype=bool)
        belly[z, y, x] = True

        # Grid z increases along the tabletop normal. Each non-unknown cell
        # stops the fill from above, including a cell shared with a surface hit.
        first_above_table = math.floor(-SDF_MIN_M[2] / SDF_VOXEL_M) + 1
        belly[:first_above_table] = False
        filled = np.zeros(states.shape[1:], dtype=bool)
        for layer in range(len(belly) - 1, first_above_table - 1, -1):
            belly[layer] = (belly[layer] | filled) & (states[layer] == VoxelState.UNKNOWN)
            filled = belly[layer]

        if not belly.any():
            raise ValueError("Target belly requires an unblocked surface voxel above the table")
        distances = distance_transform_edt(~belly) * SDF_VOXEL_M
        return cls(field, torch.as_tensor(distances, dtype=torch.float32, device=field.states.device))

    def distance(self, tcp):
        voxel = (tcp - self.field.origin_base.to(tcp)) @ self.field.base_to_voxel.to(tcp)
        last = self.field.last_voxel_xyz.to(tcp)
        bounded = voxel.clamp_min(0).minimum(last)
        grid = (2 * voxel / last - 1)[None, None, None]
        distances = self.distances_m.to(tcp)
        sampled = F.grid_sample(distances[None, None], grid, mode="bilinear",
                                padding_mode="border", align_corners=True)[0, 0, 0, 0]
        # Keep boundary voxels as part of the dead zone even when the exterior
        # interpolant mixes a zero voxel center with a positive neighbor.
        x, y, z = bounded.round().long().unbind(-1)
        outside = torch.where(distances[z, y, x] == 0, 0., sampled)
        return outside + torch.linalg.vector_norm(voxel - bounded, dim=-1) * SDF_VOXEL_M


@dataclass(frozen=True)
class OnlineGraspEnergy:
    """The deployed Teacher v2 energy, with scene constants prepared once."""

    world: torch.Tensor
    verts: torch.Tensor
    target: torch.Tensor | None
    jaws: torch.Tensor | None
    normal: torch.Tensor
    plane_offset: float
    tcp_local: torch.Tensor
    pregrasp_offset_m: float
    required_clearance_m: float
    settings: GuidanceSettings = ONLINE_GUIDANCE
    belly: TargetBelly | None = None

    @classmethod
    def from_scene(cls, mesh_path, obj, world, plane, asset_tcp, pregrasp_offset_m,
                   required_clearance_m, device, *, settings=ONLINE_GUIDANCE, obstacle_field=None):
        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)

        tcp_local = tensor(asset_tcp)[:3, 3]
        belly = None
        if settings.support_mode == "belly":
            if obstacle_field is None:
                raise ValueError("Belly support needs the scene's four-state obstacle field")
            belly = TargetBelly.from_surface(obj, obstacle_field)
            target = jaws = None
        else:
            span = np.clip(np.quantile(np.linalg.norm(obj - world[:3, 3], axis=1), .65), .008, .045)
            jaws = tcp_local + tensor([[-span, 0, 0], [span, 0, 0]])
            target = tensor(uniform_sample(obj, 384))
        return cls(tensor(world), tensor(gripper_vertices(mesh_path)), target, jaws, tensor(plane[:3]),
                   plane[3], tcp_local, pregrasp_offset_m, required_clearance_m, settings, belly)

    def __call__(self, pose, obstacle_penetration, *, return_terms=False):
        poses = self.world @ pose
        rotation, translation = poses[:, :3, :3], poses[:, None, :3, 3]
        cad = self.verts @ rotation.transpose(1, 2) + translation
        sweep = torch.cat([cad - h * rotation[:, None, :, 2]
                           for h in (0., .5 * self.pregrasp_offset_m, self.pregrasp_offset_m)], dim=1)
        settings = self.settings
        clearance = self.required_clearance_m if settings.table_margin_m is None else settings.table_margin_m
        table = mean_squared_penetration(clearance - sweep @ self.normal - self.plane_offset)
        obstacle = obstacle_penetration(sweep, settings.obs_margin_m)
        if settings.support_mode == "belly":
            tcp = rotation @ self.tcp_local + translation[:, 0]
            support = self.belly.distance(tcp).square()
        else:
            fingers = self.jaws @ rotation.transpose(1, 2) + translation
            support = torch.cdist(fingers, self.target,
                                  compute_mode="donot_use_mm_for_euclid_dist").amin(2).square().mean(1)
        if return_terms:
            return settings.w_table * table, settings.w_obs * obstacle, support
        return settings.w_table * table + settings.w_obs * obstacle + support


def grasp_energy(x0_hat, ctx, rt_to_matrix, grasp_repr, kappa, cfg):
    pose = ctx.T_base_centered @ rt_to_matrix(x0_hat, grasp_repr, kappa)
    return _grasp_pose_energy(pose, ctx, cfg)


def _grasp_pose_energy(pose, ctx, cfg):
    origin = pose[:, None, :3, 3]
    contact = ctx.gripper_verts @ pose[:, :3, :3].transpose(1, 2) + origin
    pre = contact - ctx.pregrasp_offset_m * pose[:, None, :3, 2]
    vertices = torch.cat((contact, pre), dim=1)

    clearance = vertices[..., 2] - ctx.table_height_m
    table = mean_squared_penetration(cfg.table_margin_m - clearance)
    obs = torch.zeros_like(table)
    if ctx.obstacle_sdf is not None:
        obs = ctx.obstacle_sdf.penetration(vertices, cfg.obs_margin_m)
    elif len(ctx.env_points):
        distances = torch.cdist(vertices, ctx.env_points, compute_mode="donot_use_mm_for_euclid_dist")
        obs = mean_squared_penetration(cfg.obs_margin_m - distances.min(-1).values)
    distances = torch.cdist(origin, ctx.obj_points, compute_mode="donot_use_mm_for_euclid_dist")
    surface = distances.min(-1).values.squeeze(-1)
    anchor = (surface - (ctx.obj_radius_m + cfg.anchor_slack_m)).relu().square()
    total = cfg.w_table * table + cfg.w_obs * obs + cfg.w_anchor * anchor
    return total, {"table": table, "obs": obs, "anchor": anchor}


def scheduler_alphas(genx, timesteps, like):
    alphas = [sched.alphas_cumprod.to(like)[timesteps] for sched in (genx.pos, genx.rot)]
    return torch.stack(alphas, dim=-1).repeat_interleave(3, dim=-1)


def _clip_sample(x0, genx):
    parts = []
    for part, sched in zip(x0.split(3, dim=-1), (genx.pos, genx.rot)):
        if sched.config.clip_sample:
            # The audited diffusers 0.11 scheduler hard-codes the unit range.
            limit = getattr(sched.config, "clip_sample_range", 1.)
            part = part.clamp(-limit, limit)
        parts.append(part)
    return torch.cat(parts, dim=-1)


def predicted_x0(x_s, eps, alpha_bar, genx):
    return _clip_sample((x_s - (1 - alpha_bar).sqrt() * eps) / alpha_bar.sqrt(), genx)


def clean_estimate(genx, noisy, eps, timestep):
    alpha = scheduler_alphas(genx, timestep.to(noisy.device).expand(len(noisy)), noisy)
    return predicted_x0(noisy, eps, alpha, genx), alpha


def _tcp_step_matrix(pose, step, tcp_local, decode):
    # Use centered-camera axes for both tangent blocks. The increment uses the
    # same kappa and pi normalization as the diffusion code.
    increment = decode(step)
    rotation = pose[:, :3, :3]
    rotated = increment[:, :3, :3] @ rotation
    position = pose[:, :3, 3] + increment[:, :3, 3] + (rotation - rotated) @ tcp_local
    return torch.cat((torch.cat((rotated, position[..., None]), dim=-1), pose[:, 3:]), dim=1)


def _encode_tcp_step(pose, step, x0, tcp_local, genx, decode):
    g = genx.generator
    proposed = _tcp_step_matrix(pose, step, tcp_local, decode)
    code = genx.matrix_to_rt(proposed, g.grasp_repr, g.kappa)
    # Keep the closest admissible SO(3) branch, since the scheduler works on
    # the pose vector and a principal log can jump by 2*pi near a half-turn.
    rot = code[:, 3:]
    axis = rot / rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    choices = torch.stack((rot, rot - 2 * axis, rot + 2 * axis), dim=1)
    costs = (choices - x0[:, None, 3:]).square().sum(dim=-1)
    if genx.rot.config.clip_sample:
        limit = getattr(genx.rot.config, "clip_sample_range", 1.)
        costs = costs.masked_fill((choices.abs() > limit).any(dim=-1), torch.inf)
    nearest = choices.gather(1, costs.argmin(dim=1)[:, None, None].expand(-1, 1, 3)).squeeze(1)
    rotation = torch.where((step[:, 3:] == 0).all(dim=1, keepdim=True), x0[:, 3:], nearest)
    translation = torch.where((step == 0).all(dim=1, keepdim=True), x0[:, :3], code[:, :3])
    return torch.cat((translation, rotation), dim=-1)


@torch.no_grad()
def guidance_descent(x0, energy_from_pose, genx, step, tcp_local=None):
    """Differentiate a per-grasp energy and apply a clipped clean-estimate step."""
    g = genx.generator

    def decode(code):
        return genx.rt_to_matrix(code, g.grasp_repr, g.kappa)

    if step.pivot_mode == "tcp":
        if tcp_local is None or g.grasp_repr != "r3_so3":
            raise ValueError("TCP guidance needs a local TCP offset and r3_so3 poses")
        tcp_local = torch.as_tensor(tcp_local, dtype=x0.dtype, device=x0.device)
        if tcp_local.shape != (3,):
            raise ValueError("Expected the three-component asset-to-TCP offset")
        pose = decode(x0)

    with torch.enable_grad():
        if step.pivot_mode == "tcp":
            v = torch.zeros_like(x0, requires_grad=True)
            evaluated = _tcp_step_matrix(pose, v, tcp_local, decode)
        else:
            v = x0.detach().clone().requires_grad_(True)
            evaluated = decode(v)
        grad, = torch.autograd.grad(energy_from_pose(evaluated, v).sum(), v)
    clipped = torch.cat([
        clip_norm(block, cap) if cap else torch.zeros_like(block)
        for block, cap in zip(grad.split(3, -1), (step.clip_pos, step.clip_rot))
    ], dim=-1)
    if step.eta_pos == step.eta_rot:
        update = step.eta_pos * clipped
    else:
        update = torch.cat((step.eta_pos * clipped[:, :3], step.eta_rot * clipped[:, 3:]), dim=-1)
    if step.pivot_mode == "asset":
        return _clip_sample(x0 - update, genx), grad, clipped

    motion = -update
    improved = _encode_tcp_step(pose, motion, x0, tcp_local, genx, decode)
    # Shorten an out-of-bounds proposal as a coupled motion to preserve its pivot.
    for _ in range(4):
        outside = (improved != _clip_sample(improved, genx)).any(dim=-1, keepdim=True)
        if not outside.any():
            break
        motion = torch.where(outside, .5 * motion, motion)
        improved = _encode_tcp_step(pose, motion, x0, tcp_local, genx, decode)
    outside = (improved != _clip_sample(improved, genx)).any(dim=-1, keepdim=True)
    return torch.where(outside, x0, improved), grad, clipped


@torch.inference_mode(False)
@torch.no_grad()
def guided_noise_step(x_s, eps_pred, timesteps, ctx, genx, cfg, *, tcp_local=None):
    step = GuidanceStep(cfg.eta_pos, cfg.eta_rot, getattr(cfg, "clip_pos", cfg.rho_pos),
                        getattr(cfg, "clip_rot", cfg.rho_rot), getattr(cfg, "pivot_mode", "asset"))
    if not step.active:
        return eps_pred
    timesteps = timesteps.to(x_s.device).expand(len(x_s))
    active = (timesteps >= cfg.guide_s_min) & (timesteps <= cfg.guide_s_max)
    if not active.any():
        return eps_pred

    x = x_s[active]
    alpha = scheduler_alphas(genx, timesteps[active], x)
    x0 = predicted_x0(x, eps_pred[active], alpha, genx)
    def energy(pose, _):
        return _grasp_pose_energy(ctx.T_base_centered @ pose, ctx, cfg)[0]

    improved, _, _ = guidance_descent(x0, energy, genx, step,
                                      ctx.tcp_local if tcp_local is None else tcp_local)
    result = eps_pred.clone()
    result[active] = (x - alpha.sqrt() * improved) / (1 - alpha).sqrt()
    return result
