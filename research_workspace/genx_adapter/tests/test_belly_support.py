from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from genx_adapter import energy_guidance
from genx_adapter.energy_guidance import (
    ONLINE_GUIDANCE, SDF_VOXEL_M, OnlineGraspEnergy, TargetBelly, VoxelState,
    build_four_state_sdf, build_obstacle_sdf, mean_squared_penetration,
)


TABLE = (0., 0., 1., 0.)


def roof(half_width, height=.08):
    x, y = np.meshgrid(np.arange(-8, 9) * SDF_VOXEL_M,
                       np.arange(-half_width, half_width + 1) * SDF_VOXEL_M)
    return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, height)))


def view(camera, *, obj=(), env=()):
    transform = np.eye(4)
    transform[:3, 3] = camera
    return np.asarray(env).reshape(-1, 3), np.asarray(obj).reshape(-1, 3), transform


def pose_batch(translations):
    pose = torch.eye(4).repeat(len(translations), 1, 1)
    pose[:, :3, 3] = translations
    return pose


@pytest.mark.parametrize("half_width, tilt", [(5, 0.), (1, .3)], ids=["wide", "thin-tilted"])
def test_belly_dead_zone_and_outside_gradient(half_width, tilt, monkeypatch):
    rotation = Rotation.from_euler("y", tilt).as_matrix()
    obj = roof(half_width) @ rotation.T
    plane = np.r_[rotation[:, 2], 0.]
    field = build_obstacle_sdf(*view(rotation @ [0., 0., .3], obj=obj), plane, "cpu")
    world, asset_tcp = np.eye(4), np.eye(4)
    world[:3, 3] = [.03, -.02, .01]
    asset_tcp[:3, 3] = [.012, 0., -.003]
    monkeypatch.setattr(energy_guidance, "gripper_vertices", lambda _: np.zeros((1, 3)))
    settings = replace(ONLINE_GUIDANCE, support_mode="belly", w_table=0., w_obs=0.)
    energy = OnlineGraspEnergy.from_scene("gripper", obj, world, plane, asset_tcp, 0., .002, "cpu",
                                          settings=settings, obstacle_field=field)

    edge = half_width * SDF_VOXEL_M
    tcp = np.array([[0., y, .04] for y in (0., edge + .002, edge + .007, .235)]) @ rotation.T
    translations = torch.tensor(tcp - world[:3, 3] - asset_tcp[:3, 3], dtype=torch.float32, requires_grad=True)

    def evaluate(points):
        return energy(pose_batch(points), lambda sweep, _: sweep.new_zeros(len(sweep)))

    result = evaluate(translations)
    grad, = torch.autograd.grad(result.sum(), translations)
    assert torch.equal(result[:2], torch.zeros(2))
    assert torch.equal(grad[:2], torch.zeros(2, 3))
    assert (result[2:] > 0).all()
    assert (grad[2:, 1] > 0).all()
    step = torch.tensor([0., .0001, 0.])
    central = (evaluate(translations + step) - evaluate(translations - step)) / (2 * step[1])
    torch.testing.assert_close(grad[2:, 1], central[2:], rtol=.003, atol=1e-5)
    assert (evaluate(translations - .05 * grad)[2:] < result[2:]).all()


def test_red_cube_stack_fill_stops_at_obstacle_and_confirmed_free():
    obj = roof(4)
    field = build_four_state_sdf(views=[
        view((0., 0., .3), obj=obj),
        view((-.15, -.01, .05), env=[(-.01, -.01, .05)]),
        view((-.15, .01, .045), obj=[(.15, .01, .045)]),
    ], table_plane=TABLE)
    belly = TargetBelly.from_surface(obj, field)
    points = torch.tensor([
        [-.01, -.01, .055], [-.01, -.01, .05], [-.01, -.01, .045],
        [0., .01, .05], [0., .01, .045], [0., .01, .04],
        [0., 0., .005], [0., 0., 0.],
    ])
    x, y, z = ((points - field.origin_base) @ field.base_to_voxel).round().long().T
    assert field.states[z, y, x].tolist() == [
        VoxelState.UNKNOWN, VoxelState.OBSERVED_OCCUPIED, VoxelState.INFERRED_OCCUPIED,
        VoxelState.UNKNOWN, VoxelState.RAY_CONFIRMED_FREE, VoxelState.UNKNOWN,
        VoxelState.UNKNOWN, VoxelState.UNKNOWN,
    ]
    assert (belly.distance(points) == 0).tolist() == [True, False, False, True, False, False, True, False]


@pytest.mark.parametrize("overrides, obs_depth, table_depth, table_weight", [
    ({}, .004, .014, 12.),
    ({"obs_margin_m": .003}, 0., .014, 12.),
    ({"w_table": 3.}, .004, .014, 3.),
    ({"table_margin_m": .004}, .004, .003, 12.),
    ({"table_margin_m": 0.}, .004, 0., 12.),
    ({"table_margin_m": None}, .004, .001, 12.),
])
def test_online_energy_parameters(overrides, obs_depth, table_depth, table_weight, monkeypatch):
    obj = roof(4)
    field = build_obstacle_sdf(*view((0., 0., .3), obj=obj), TABLE, "cpu")
    monkeypatch.setattr(energy_guidance, "gripper_vertices", lambda _: np.array([[0., 0., -.009]]))
    settings = replace(ONLINE_GUIDANCE, support_mode="belly", **overrides)
    energy = OnlineGraspEnergy.from_scene("gripper", obj, np.eye(4), TABLE, np.eye(4), 0., .002, "cpu",
                                          settings=settings, obstacle_field=field)
    xyz = torch.tensor([[.004, 0., .01]], requires_grad=True)
    value = energy(pose_batch(xyz), lambda sweep, margin: mean_squared_penetration(margin - sweep[..., 0]))
    grad, = torch.autograd.grad(value.sum(), xyz)
    assert value.item() == pytest.approx(12 * obs_depth**2 + table_weight * table_depth**2, abs=1e-9)
    torch.testing.assert_close(grad, torch.tensor([[-24 * obs_depth, 0., -2 * table_weight * table_depth]]))
