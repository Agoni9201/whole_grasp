from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from genx_adapter import train_stage1
from genx_adapter.dataset_1201 import load_scene, training_views


def test_training_mask_and_alternate_view():
    folder = ROOT / "data/train1207/bell pepper_20261205_113539"
    if not folder.is_dir():
        pytest.skip("Requires the archived 1207 captured scene")
    path = next(folder.rglob("scene_meta.json"))
    cfg = SimpleNamespace(train_root=folder, whole_grasp=ROOT / "whole-grasp", seed=42,
                          mask_failed_training=True, use_recorded_table_plane=True)
    original = load_scene(path, cfg.whole_grasp, use_recorded_table_plane=True)
    masked, = training_views([original], cfg)
    assert [a.weight for a in original.a_targets] == [.5, 1., 1., .5]
    assert [a.weight for a in masked.a_targets] == [.5, 1., 1., 0.]
    assert original.b_pairs[0].weight == .5 and masked.b_pairs[0].weight == 0.
    assert torch.equal(original.points, masked.points)
    assert torch.equal(original.geometry, masked.geometry)
    alt, = training_views([masked], cfg, object_drop=.10)
    repeat, = training_views([masked], cfg, object_drop=.10)
    assert torch.equal(alt.points, repeat.points) and torch.equal(alt.geometry, repeat.geometry)
    n = original.points.shape[1]
    ids = np.sort(np.random.default_rng(42).choice(n, round(.9 * n), replace=False))
    torch.testing.assert_close(alt.points, original.points[:, ids])
    assert torch.equal(alt.geometry[:39], original.geometry[:39])
    # Local clearance uses the radius of the visible object, so it can also change.
    assert not torch.equal(alt.geometry[66:], original.geometry[66:])
    assert torch.isfinite(alt.geometry).all()
    assert torch.equal(original.poses, alt.poses)
    assert torch.equal(original.b_pairs[0].pose_raw_centered, alt.b_pairs[0].pose_raw_centered)
    assert alt.b_pairs[0].weight == 0.
    with pytest.raises(ValueError, match="explicit generator"):
        load_scene(path, cfg.whole_grasp, object_drop=.1)
    with pytest.raises(ValueError, match="fraction"):
        training_views([original], cfg, object_drop=1.)


@pytest.mark.parametrize("weights,expected,gradient", [([0., 0.], 0., [0., 0.]), ([0., .5], 2., [0., 1.])])
def test_weighted_loss_mask(monkeypatch, weights, expected, gradient):
    losses = torch.tensor([9., 2.], requires_grad=True)
    monkeypatch.setattr(train_stage1, "sample_metrics", lambda *args: {"loss": losses})
    result = train_stage1.weighted_loss(None, (None, torch.tensor(weights)), None)
    result.backward()
    assert result.item() == expected and losses.grad.tolist() == gradient
