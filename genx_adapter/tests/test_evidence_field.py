from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from genx_adapter.energy_guidance import (
    SDF_VOXEL_M, VoxelState, build_four_state_sdf, build_obstacle_sdf,
)


TABLE = (0., 0., 1., 0.)
VOXEL = SDF_VOXEL_M


def view(camera, env=(), obj=((0., 0., .16),)):
    pose = np.eye(4)
    pose[:3, 3] = camera
    return np.asarray(env).reshape(-1, 3), np.asarray(obj).reshape(-1, 3), pose


def fused(*views, device="cpu"):
    return build_four_state_sdf(views=views, table_plane=TABLE, device=device)


def state_at(field, point):
    point = torch.as_tensor(point, dtype=field.origin_base.dtype)
    x, y, z = ((point - field.origin_base) @ field.base_to_voxel).round().long()
    return VoxelState(field.states[z, y, x].item())


def rotation_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def rotate_view(frame, rotation):
    env, obj, pose = frame
    return view(rotation @ pose[:3, 3], env @ rotation.T, obj @ rotation.T)


@pytest.mark.parametrize("tilt", [0., .3])
def test_single_view_matches_locked_exp_a_exactly(tilt):
    # Digests of the complete volumes from the pre-change Exp A builder.
    locked_states = "4869b4c964468d61d7be188da3295c261c2d05e880392c3f29a70bdca7fcd301"
    locked_sdf = "4ac9b40fa3465076a77840d2b9888d27280d9b926fdb3e4f2f891632fdea03bf"
    env = np.array([[0., .035, .055], [-.035, -.045, .005], [.05, -.06, .08],
                    [.05, -.06, .09], [.11, .14, .055], [.34, -.26, .03]], dtype=np.float32)
    obj = np.array([[0., 0., .11], [.006, -.008, .10], [-.006, .008, .12]], dtype=np.float32)
    rotation = rotation_y(tilt)
    frame = rotate_view(view((.13, -.12, .36), env, obj), rotation)
    table = np.r_[rotation[:, 2], 0.]
    teacher = build_obstacle_sdf(*frame, table, "cpu")
    assert sha256(teacher.states.numpy().tobytes()).hexdigest() == locked_states
    assert sha256(teacher.distances_m.numpy().astype("<f4", copy=False).tobytes()).hexdigest() == locked_sdf

    single = build_four_state_sdf(*frame, table_plane=table)
    one_view = build_four_state_sdf(views=[frame], table_plane=table)
    for field in (single, one_view):
        assert set(field.states.unique().tolist()) == set(VoxelState)
        assert torch.equal(field.states, teacher.states)
        assert (field.volume[0] - teacher.distances_m).abs().max().item() == 0.
        assert torch.equal(field.volume[4], (teacher.states == VoxelState.UNKNOWN).float())
        assert torch.equal(field.volume[5], (teacher.states == VoxelState.INFERRED_OCCUPIED).float())


def test_noisy_hit_clears_after_three_free_views_and_rebuild_resets_evidence():
    camera = (-.15, 0., .06)
    hit, behind = (0., 0., .06), (.15, 0., .06)
    # The noisy frame also has a ray passing through the hit. Its hit must win.
    noisy = view(camera, [hit, behind])
    # Duplicate endpoints within a frame still contribute one free observation.
    clear = view(camera, obj=[behind] * 30)
    assert state_at(fused(noisy), hit) == VoxelState.OBSERVED_OCCUPIED
    assert state_at(fused(noisy, clear), hit) == VoxelState.OBSERVED_OCCUPIED
    assert state_at(fused(noisy, clear, clear), hit) == VoxelState.UNKNOWN
    assert state_at(fused(noisy, clear, clear, clear), hit) == VoxelState.RAY_CONFIRMED_FREE
    assert state_at(fused(noisy), hit) == VoxelState.OBSERVED_OCCUPIED


def test_persistent_obstacle_survives_grazing_ray_and_free_excludes_inferred():
    hit, below = (0., 0., .06), (0., 0., .04)
    overhead = view((0., 0., .3), [hit])
    oblique = view((.12, -.12, .26), [hit], obj=[])
    grazing = view((-.15, -.01, .06), obj=[(.15, .01, .06)])
    below_ray = view((-.15, 0., .04), obj=[(.15, 0., .04)])
    assert state_at(fused(overhead, oblique, grazing), hit) == VoxelState.OBSERVED_OCCUPIED
    assert state_at(fused(overhead), below) == VoxelState.INFERRED_OCCUPIED
    field = fused(overhead, below_ray)
    assert state_at(field, hit) == VoxelState.OBSERVED_OCCUPIED
    assert state_at(field, below) == VoxelState.RAY_CONFIRMED_FREE


def test_log_odds_clamp_after_each_view():
    hit = (0., 0., .06)
    seen = view((-.15, 0., .06), [hit])
    clear = view((-.15, 0., .06), obj=[(.15, 0., .06)])
    assert state_at(fused(*([seen] * 5 + [clear] * 5)), hit) == VoxelState.UNKNOWN
    assert state_at(fused(*([seen] * 5 + [clear] * 6)), hit) == VoxelState.RAY_CONFIRMED_FREE
    # -4.0 + 3 * 1.5 lands exactly on the inclusive occupied threshold.
    assert state_at(fused(*([seen] + [clear] * 8 + [seen] * 3)), hit) == VoxelState.OBSERVED_OCCUPIED


def test_next_best_view_reveals_shadowed_obstacle_and_reduces_unknown():
    front, hidden, shadow = (-.05, 0., .06), (.045, 0., .06), (.08, 0., .06)
    first = view((-.15, 0., .06), [front])
    next_view = view((.15, 0., .06), [hidden], obj=[])
    initial, combined = fused(first), fused(first, next_view)
    assert torch.equal(initial.origin_base, combined.origin_base)
    assert state_at(initial, hidden) == state_at(initial, shadow) == VoxelState.UNKNOWN
    assert state_at(combined, hidden) == VoxelState.OBSERVED_OCCUPIED
    assert state_at(combined, shadow) == VoxelState.RAY_CONFIRMED_FREE
    assert combined.volume[4].mean() < initial.volume[4].mean()


@pytest.mark.parametrize("tilt", [0., .4])
def test_forward_gradient_matches_finite_difference_and_base_frame_outward_direction(tilt):
    x, y = np.meshgrid(np.arange(-4, 5) * VOXEL, np.arange(-4, 5) * VOXEL)
    roof = np.stack((x.ravel(), y.ravel(), np.full(x.size, .075)), axis=1)
    rotation = rotation_y(tilt)
    frame = rotate_view(view((0., 0., .3), roof), rotation)
    field = build_four_state_sdf(*frame, table_plane=np.r_[rotation[:, 2], 0.])
    points = torch.tensor(np.array([[.015, 0., .04], [.035, 0., .04]]) @ rotation.T,
                          dtype=torch.float32, requires_grad=True)
    sample = field.query_evidence_field(points)
    assert sample["in_bounds"].all()
    assert not sample["sdf_solid"].requires_grad and not sample["grad_sdf"].requires_grad
    assert sample["sdf_solid"][0] < 0 < sample["sdf_solid"][1]
    assert sample["p_inferred"][0] == pytest.approx(1., abs=1e-5)
    assert sample["p_unknown"][1] == pytest.approx(1., abs=1e-5)
    step = VOXEL * torch.eye(3)
    plus = field.query_evidence_field(points[:, None] + step)["sdf_solid"]
    minus = field.query_evidence_field(points[:, None] - step)["sdf_solid"]
    torch.testing.assert_close(sample["grad_sdf"], (plus - minus) / (2 * VOXEL), atol=1e-5, rtol=0)
    torch.testing.assert_close(sample["grad_sdf"], points.new_tensor(rotation[:, 0]).expand_as(points),
                               atol=1e-5, rtol=0)


def test_query_interpolates_mask_channels_and_reports_out_of_bounds():
    hit, inferred = (0., 0., .06), (0., 0., .055)
    field = fused(view((0., 0., .3), [hit]))
    midpoint = (np.array(hit) + inferred) / 2
    points = torch.from_numpy(np.array([[midpoint, [1., 0., .06]]]))
    sample = field.query_evidence_field(points)
    assert sample["in_bounds"].tolist() == [[True, False]]
    assert sample["p_inferred"][0, 0] == pytest.approx(.5, abs=1e-5)
    assert sample["grad_sdf"].shape == (1, 2, 3)
    assert sample["sdf_solid"].dtype == torch.float32


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_evidence_build_and_batched_query_latency(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    # Sample dense tabletop returns and additional obstacle surfaces in each view.
    x, y = np.meshgrid(np.linspace(-.24, .24, 241), np.linspace(-.24, .24, 241))
    table = np.stack((x.ravel(), y.ravel(), np.zeros(x.size)), axis=1)
    roof = table[(abs(table[:, 0]) < .04) & (abs(table[:, 1]) < .05)] + [.07, .05, .09]
    env = np.concatenate((table, roof))
    views = [view((offset, -.20, .36), env) for offset in (0., -.08, .08)]
    generator = torch.Generator().manual_seed(12)
    points = (torch.rand((32, 64, 3), generator=generator) * .2 - .1).to(device)

    def median_ms(operation, repeats):
        operation()
        sync()
        times = []
        for _ in range(repeats):
            start = perf_counter()
            operation()
            sync()
            times.append((perf_counter() - start) * 1000)
        return median(times)

    build_ms = [median_ms(lambda: fused(*views[:n], device=device), 5) for n in (1, 2, 3)]
    field = fused(*views, device=device)
    query_ms = median_ms(lambda: field.query_evidence_field(points), 100)
    print(f"{device} build (1–3 views) {build_ms} ms, query {query_ms:.3f} ms")
    assert max(build_ms) < 100
    assert query_ms < 2
