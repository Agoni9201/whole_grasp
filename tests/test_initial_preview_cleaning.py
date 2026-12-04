"""Tests for tabletop cropping and compact noise filtering in initial cloud preview."""
from types import SimpleNamespace

import numpy as np

from real_nero_grasp.runtime import prepare_reconstructed_preview_clouds


class _FakeCloud:
    def __init__(self, points):
        self.points = np.asarray(points, dtype=float).reshape(-1, 3)

    def select_by_index(self, indices):
        return _FakeCloud(self.points[np.asarray(indices, dtype=int)])


def _synthetic_scene():
    rng = np.random.default_rng(42)
    gx, gy = np.meshgrid(np.linspace(-0.5, -0.1, 45), np.linspace(-0.3, 0.1, 45))
    table = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -0.008)])
    tx, ty = np.meshgrid(np.linspace(-0.34, -0.26, 15), np.linspace(-0.12, -0.08, 15))
    target_pts = np.column_stack([tx.ravel(), ty.ravel(), np.full(tx.size, 0.010)])
    below_junk = np.column_stack([
        rng.uniform(-0.8, -0.55, 300),
        rng.uniform(-0.5, -0.2, 300),
        rng.uniform(-0.25, -0.10, 300),
    ])
    under_table = np.column_stack([
        rng.uniform(-0.4, -0.2, 100),
        rng.uniform(-0.2, 0.0, 100),
        rng.uniform(-0.08, -0.05, 100),
    ])
    air_noise = np.column_stack([
        rng.uniform(-0.32, -0.30, 15),
        rng.uniform(-0.05, -0.03, 15),
        rng.uniform(0.20, 0.22, 15),
    ])
    scene_pts = np.vstack([table, target_pts, below_junk, under_table, air_noise])
    return _FakeCloud(target_pts), _FakeCloud(scene_pts)


def test_prepare_reconstructed_preview_clouds_crops_table_and_air_noise_without_side_effects(tmp_path):
    target_cloud, scene_cloud = _synthetic_scene()
    raw_scene_count = len(scene_cloud.points)
    raw_target_count = len(target_cloud.points)
    args = SimpleNamespace(
        table_workspace_crop=True,
        table_workspace_margin=0.020,
        table_z=-0.008,
        motion_compact_noise_filter=True,
        motion_environment_map_z_above_table=0.60,
        trajectory_executor="move_j",
        save_dir=str(tmp_path),
    )

    cleaned_target, cleaned_scene = prepare_reconstructed_preview_clouds(
        target_cloud, scene_cloud, np.eye(4), args
    )

    pts = cleaned_scene.points
    assert len(cleaned_target.points) == raw_target_count
    assert (pts[:, 2] < -0.028).sum() == 0
    assert (pts[:, 2] > 0.10).sum() == 0
    assert len(pts) < raw_scene_count
    assert len(scene_cloud.points) == raw_scene_count
    assert getattr(args, "table_workspace_state", None) is None
    assert list(tmp_path.iterdir()) == []


def test_prepare_reconstructed_preview_clouds_returns_raw_when_pose_missing():
    target_cloud, scene_cloud = _synthetic_scene()
    args = SimpleNamespace(
        table_workspace_crop=True,
        motion_compact_noise_filter=True,
    )
    out_target, out_scene = prepare_reconstructed_preview_clouds(
        target_cloud, scene_cloud, None, args
    )
    assert out_target is target_cloud
    assert out_scene is scene_cloud
