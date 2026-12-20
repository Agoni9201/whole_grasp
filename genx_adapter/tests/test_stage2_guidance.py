from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "whole-grasp/third_party/GraspGenX")]

from graspgenx.utils.transformations import matrix_to_rt, rt_to_matrix
from genx_adapter.energy_guidance import (
    GuidanceStep, SceneEnergyContext, grasp_energy, guidance_descent, guided_noise_step,
)


@pytest.fixture
def cfg():
    return SimpleNamespace(**yaml.safe_load((ROOT / "genx_adapter/configs/stage2_1201.yaml").read_text()))


@pytest.fixture
def genx():
    def scheduler(start, end):
        return SimpleNamespace(alphas_cumprod=torch.linspace(start, end, 20),
                               config=SimpleNamespace(clip_sample=True, clip_sample_range=1.))
    return SimpleNamespace(pos=scheduler(.99, .7), rot=scheduler(.95, .2), rt_to_matrix=rt_to_matrix,
                           matrix_to_rt=matrix_to_rt,
                           generator=SimpleNamespace(grasp_repr="r3_so3", kappa=3.27))


def context():
    return SceneEnergyContext(gripper_verts=torch.zeros(1, 3), env_points=torch.empty(0, 3),
                              obj_points=torch.zeros(1, 3), obj_radius_m=.05, T_base_centered=torch.eye(4),
                              table_height_m=0., pregrasp_offset_m=.05, tcp_local=torch.tensor([.0015, 0., .133]))


def energy(pose, ctx, cfg):
    return grasp_energy(pose, ctx, rt_to_matrix, "r3_so3", 3.27, cfg)


def test_finite_difference_energy_gradient(cfg):
    # GenX allocates its homogeneous matrix in the default dtype.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        x = torch.tensor([[.06, -.03, .02, .07, -.05, .11]], requires_grad=True)
        ctx = context()
        ctx.T_base_centered = rt_to_matrix(torch.tensor([[-.21, .14, .08, .11, .12, -.24]]), "r3_so3")
        ctx.gripper_verts = torch.tensor([[.04, .01, -.03], [-.02, .03, .01]])
        pose = ctx.T_base_centered @ rt_to_matrix(x.detach(), "r3_so3", 3.27)
        ctx.env_points = ctx.gripper_verts[:1] @ pose[0, :3, :3].T + pose[0, :3, 3] + .004
        ctx.table_height_m = .09
        total, terms = energy(x, ctx, cfg)
        assert all(v.item() > 0 for v in terms.values())
        torch.testing.assert_close(total, cfg.w_table * terms["table"] + cfg.w_obs * terms["obs"]
                                   + cfg.w_anchor * terms["anchor"])
        # gradcheck central-differences every translation/rotation component for each output.
        def outputs(code):
            total, parts = energy(code, ctx, cfg)
            return total, parts["table"], parts["obs"], parts["anchor"]
        assert torch.autograd.gradcheck(outputs, (x,), eps=1e-6, atol=1e-8, rtol=1e-5)
    finally:
        torch.set_default_dtype(previous)


def alpha_bar(genx, t):
    return torch.stack((genx.pos.alphas_cumprod[t], genx.rot.alphas_cumprod[t]), dim=-1).repeat_interleave(3, -1)


@pytest.mark.parametrize("term", ["table", "obs", "anchor"])
def test_physical_descent_under_inference_mode(term, cfg, genx):
    # Check local descent with a step small enough to avoid overshooting the anchor.
    cfg.eta_pos, cfg.eta_rot = 1.0, 1.5
    ctx = context()
    x0 = torch.tensor([[0., 0., -.04, 0., 0., 0.]])
    if term == "obs":
        x0[0, 2] = .3
        ctx.env_points = x0[:, :3] / 3.27 + torch.tensor([[.006, 0., 0.]])
        ctx.obj_radius_m = .2
    elif term == "anchor":
        x0[0, :3] = torch.tensor([.45, 0., .3])
    t = torch.tensor([7])
    alpha = alpha_bar(genx, t)
    eps = torch.tensor([[.31, -.17, .1, .25, .01, -.4]])
    x_s = alpha.sqrt() * x0 + (1 - alpha).sqrt() * eps
    with torch.inference_mode():
        guided = guided_noise_step(x_s, eps, t, ctx, genx, cfg)
    improved = (x_s - (1 - alpha).sqrt() * guided) / alpha.sqrt()
    assert energy(improved, ctx, cfg)[1][term] < energy(x0, ctx, cfg)[1][term]
    before, after = x0[:, :3] / 3.27, improved[:, :3] / 3.27
    if term == "table":
        assert after[0, 2] > before[0, 2]
    elif term == "obs":
        assert (after - ctx.env_points).norm() > (before - ctx.env_points).norm()
    else:
        assert (after - ctx.obj_points).norm() < (before - ctx.obj_points).norm()


def test_zero_step_and_outside_window_return_original_prediction(cfg, genx):
    x, eps = torch.randn(2, 6), torch.randn(2, 6)
    ctx = context()
    assert guided_noise_step(x, eps, torch.tensor([cfg.guide_s_min - 1, cfg.guide_s_max + 1]),
                             ctx, genx, cfg) is eps
    cfg.eta_pos = cfg.eta_rot = 0.
    assert guided_noise_step(x, eps, torch.tensor([cfg.guide_s_min, cfg.guide_s_max]), ctx, genx, cfg) is eps


def test_mixed_window_and_native_subspace_clipping(cfg, genx):
    t = torch.tensor([cfg.guide_s_min - 1, cfg.guide_s_min, cfg.guide_s_max, cfg.guide_s_max + 1])
    genx.pos.config.clip_sample_range = .4
    genx.rot.config.clip_sample = False
    # With zero energy only native x0 clipping contributes to the active noise update.
    cfg.w_table = cfg.w_obs = cfg.w_anchor = 0.
    x0 = torch.tensor([[.7, -.8, .1, 1.4, -.2, .3]]).repeat(4, 1)
    eps = torch.arange(24).view(4, 6) / 20
    a = alpha_bar(genx, t)
    x = a.sqrt() * x0 + (1 - a).sqrt() * eps
    result = guided_noise_step(x, eps, t, context(), genx, cfg)
    assert torch.equal(result[[0, 3]], eps[[0, 3]])
    expected = x0[1:3].clone()
    expected[:, :3].clamp_(-.4, .4)
    recovered = (x - (1 - a).sqrt() * result) / a.sqrt()
    torch.testing.assert_close(recovered[1:3], expected)


def test_step_scales_and_clips_translation_and_rotation_independently(cfg, genx):
    ctx = context()
    ctx.gripper_verts = torch.tensor([[.06, -.03, -.02]])
    ctx.table_height_m = .09
    cfg.rho_pos, cfg.rho_rot = .2, .1
    cfg.eta_pos, cfg.eta_rot = .03, .07
    cfg.pivot_mode = "asset"
    pose = torch.tensor([[.01, -.02, 0., .04, -.05, .02]], requires_grad=True)
    pos, rot = torch.autograd.grad(energy(pose, ctx, cfg)[0].sum(), pose)[0].split(3, -1)
    assert pos.norm() > cfg.rho_pos and rot.norm() > cfg.rho_rot
    expected = pose.detach() - torch.cat((cfg.eta_pos * cfg.rho_pos * pos / pos.norm(),
                                          cfg.eta_rot * cfg.rho_rot * rot / rot.norm()), dim=-1)
    t = torch.tensor([8])
    a = alpha_bar(genx, t)
    x = a.sqrt() * pose.detach()
    eps = guided_noise_step(x, torch.zeros_like(x), t, ctx, genx, cfg)
    torch.testing.assert_close((x - (1 - a).sqrt() * eps) / a.sqrt(), expected)


def test_tcp_rotation_preserves_pivot_and_crosses_pi_continuously(genx):
    code = torch.tensor([[.16, .03, -.04, .72, .72, 0.]])
    tcp = torch.tensor([.0015, 0., .133])
    jaw = tcp + torch.tensor([.04, 0., .02])
    before = rt_to_matrix(code, "r3_so3", 3.27)

    def energy(pose, _):
        return (pose[:, :3, :3] @ jaw + pose[:, :3, 3])[:, 2]

    moved, grad, clipped = guidance_descent(code, energy, genx, GuidanceStep(0., .25, .15, .10, "tcp"), tcp)
    after = rt_to_matrix(moved, "r3_so3", 3.27)
    torch.testing.assert_close(after[:, :3, :3] @ tcp + after[:, :3, 3],
                               before[:, :3, :3] @ tcp + before[:, :3, 3], atol=1e-7, rtol=0)
    assert (moved[:, 3:] - code[:, 3:]).norm() < .04
    assert (after[:, :3, :3] - before[:, :3, :3]).norm() > .01
    assert energy(after, None) < energy(before, None)
    torch.testing.assert_close(clipped[:, 3:].norm(dim=-1), grad.new_tensor([.10]))
