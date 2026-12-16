from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from genx_adapter.dataset_1201 import load_1201_splits
from genx_adapter.obs_features import compute_z_obs, region_indices
from genx_adapter.train_stage1 import clip_norm, correction_target


def test_stage1_rejects_used_output_before_writing(tmp_path):
    from genx_adapter.train_stage1 import run

    previous = tmp_path / "metrics.jsonl"
    previous.write_text("previous run")
    with pytest.raises(FileExistsError):
        run(None, tmp_path, "cpu", True)
    assert previous.read_text() == "previous run"
    assert not (tmp_path / "split_manifest.json").exists()


def test_stage_inference_uses_saved_dataset_and_checks_scene_ids(monkeypatch, tmp_path):
    from genx_adapter import infer

    meta = {"features": {"version": "stage1-1201"}, "splits": {"train": ["expected"]},
            "training": {"train_root": "/old/train1207", "test_root": "/old/test1207"}}
    monkeypatch.setattr(infer, "load_adapter", lambda _: (None, meta))
    monkeypatch.setattr(sys, "argv", ["infer", "--weights", "unused", "--data", str(tmp_path),
                                     "--output", "unused", "--device", "cpu"])
    # An invalid file in the old directory must never be opened for a 1207 model.
    (tmp_path / "train1201").mkdir()
    (tmp_path / "train1201/scene_meta.json").touch()
    with pytest.raises(ValueError, match="train scene IDs differ"):
        infer.main()


def test_exclusive_regions_and_boundaries():
    points = np.random.default_rng(42).normal(size=(2000, 3))
    regions = region_indices(points, np.linalg.norm(points, axis=1))
    masks = regions[:, None] == np.arange(9)
    assert masks.sum() == len(points)
    assert (masks.sum(axis=1) == 1).all()
    assert masks.any(axis=0).all()
    np.testing.assert_array_equal(masks[:, 8], points[:, 2] >= np.hypot(*points[:, :2].T))

    boundary = np.array([[-1., 0., 0.], [-1., -0., 0.], [-1., -1., 0.], [0., -1., 0.],
                         [1., 0., 0.], [1., 1., 0.], [1., 0., 1.], [1., 0., 0.999], [0., 0., 0.]])
    np.testing.assert_array_equal(region_indices(boundary, np.linalg.norm(boundary, axis=1)),
                                  [0, 0, 1, 2, 4, 5, 8, 4, 4])


def test_local_features_and_empty_environment():
    center = np.array([0., 0., 0.02])
    obj = center + np.array([[0.05, 0, 0], [0, 0, 0.05]])
    env = center + np.array([[0.10, 0, 0], [0.12, 0, 0], [0, 0, 0.16], [0, 0, -0.01]])
    z = compute_z_obs(obj, env, center, [0, 0, 1], 0.)
    assert z.shape == (45,) and z.dtype == np.float32
    assert ((z >= 0) & (z <= 1)).all()
    sectors = z[:27].reshape(9, 3)
    np.testing.assert_allclose(sectors[4], [1., np.log1p(2) / np.log1p(200), 0.5])
    assert sectors[:, 0].sum() == 1
    objects = z[27:].reshape(9, 2)
    np.testing.assert_allclose(objects[[4, 8]], [[np.log(2) / np.log1p(300), 0.5]] * 2)
    empty = compute_z_obs(obj, env[:0], center, [0, 0, 1], 0.)
    np.testing.assert_array_equal(empty[:27], np.tile([0, 0, 1], 9))
    np.testing.assert_array_equal(empty[27:], z[27:])


def test_1201_preservation_split_and_weights():
    train_root = ROOT / "data/train1201"
    train, val, test, features, audit = load_1201_splits(train_root, ROOT / "data/test1201", ROOT / "whole-grasp")
    assert [len(train), len(val), len(test)] == [32, 7, 12]
    all_scenes = train + val + test
    assert len({s.scene_id for s in all_scenes}) == len(all_scenes)
    assert features["scene_dim"] == 596 and all(s.geometry.shape == (84,) for s in all_scenes)
    assert len(audit["skipped_empty_train_scenes"]) == 1
    assert sum(len(s.a_targets) for s in train + val) == 113
    pairs = [p for s in train + val for p in s.b_pairs]
    assert len(pairs) == 46
    assert any(p.trans_mm > 60 or p.rot_deg > 35 for p in pairs)

    source = {}
    for path in train_root.rglob("refined_grasps.json"):
        for r in json.loads(path.read_text()):
            if r["validation_status"] == "pass" or r["physical_grasp_success"] is True:
                source[r["variant_id"]] = r
    targets = [t for s in train + val for t in s.a_targets]
    assert {t.variant_id for t in targets} == source.keys()
    assert sum(t.method == "manual_taught_full_route" for t in targets) == 18
    for s in train + val:
        families = Counter(t.candidate_id for t in s.a_targets)
        for t in s.a_targets:
            gamma = 1.5 if source[t.variant_id]["physical_grasp_success"] else 1.
            assert t.weight == gamma / families[t.candidate_id]
    for s in val:
        group = [scene for scene in train + val if scene.object_id == s.object_id]
        eligible = [scene for scene in group if len(scene.a_targets) >= 2]
        assert len(group) >= 4 and s.scene_id == max(scene.scene_id for scene in eligible or group)


def test_correction_target_and_norm_clip():
    rng = torch.Generator().manual_seed(9)
    bad, eps, eps_base = torch.randn(3, 8, 6, dtype=torch.float64, generator=rng)
    alpha_pos = torch.linspace(.2, .95, 8, dtype=bad.dtype)
    alpha_rot = alpha_pos.flip(0)
    alpha = torch.stack((alpha_pos, alpha_rot), dim=1).repeat_interleave(3, dim=1)
    noisy = alpha.sqrt() * bad + (1 - alpha).sqrt() * eps
    target = correction_target(noisy, bad, eps_base, alpha_pos, alpha_rot, c_max=100)
    torch.testing.assert_close(target, eps - eps_base, atol=1e-13, rtol=0)
    good = bad + 10.
    unclipped = eps - eps_base + (alpha / (1 - alpha)).sqrt() * (bad - good)
    actual = correction_target(noisy, good, eps_base, alpha_pos, alpha_rot, c_max=5.)
    expected = torch.cat([5 * torch.nn.functional.normalize(part) for part in unclipped.split(3, -1)], dim=-1)
    torch.testing.assert_close(actual, expected)
    vectors = torch.tensor([[0., 0.], [1., 2.], [6., 8.]])
    torch.testing.assert_close(clip_norm(vectors, 5.), torch.tensor([[0., 0.], [1., 2.], [3., 4.]]))


def test_recorded_plane_condition_and_clearance():
    from genx_adapter.dataset_1201 import table_condition
    from genx_adapter.evaluate_m2 import table_clearance

    meta = {"configuration": {"table_plane": [.6, 0., .8, -.01]}, "table_height_m": -.005}
    assert table_condition(meta)[1] == -.005
    n, h = table_condition(meta, use_recorded_table_plane=True)
    np.testing.assert_allclose(n, [.6, 0., .8])
    assert h == .01
    pose = np.eye(4)
    pose[:3, 3] = [.1, 0., .2]
    vertices = np.array([[-.1, 0., .0], [.0, .0, .0]])
    assert table_clearance(pose, vertices, np.r_[n, -h], .05) == pytest.approx(.11)
    assert table_clearance(pose, vertices, -.005, .05) == pytest.approx(.155)
    meta["configuration"]["table_plane"] = None
    n, h = table_condition(meta, use_recorded_table_plane=True)
    np.testing.assert_array_equal(n, [0., 0., 1.])
    assert h == -.005
    for invalid in ([0, 0, 1], [0, 0, -1, 0], [0, 0, 2, 0], [0, 0, 1, np.nan]):
        meta["configuration"]["table_plane"] = invalid
        with pytest.raises(ValueError, match="unit table plane"):
            table_condition(meta, use_recorded_table_plane=True)


def test_recorded_plane_changes_only_table_and_environment_conditions():
    from genx_adapter.dataset_1201 import load_scene
    from genx_adapter.data import scene_geometry
    from genx_adapter.scripts.audit_compact import load_chain

    found = set()
    for path in sorted((ROOT / "data/train1207").rglob("scene_meta.json")):
        m = json.loads(path.read_text())
        cfg = m["configuration"]
        tilted = cfg.get("table_plane") is not None
        if tilted in found:
            continue
        before = load_scene(path, ROOT / "whole-grasp")
        after = load_scene(path, ROOT / "whole-grasp", use_recorded_table_plane=True)
        if not before.a_targets:
            continue
        found.add(tilted)
        assert torch.equal(before.points, after.points) and torch.equal(before.poses, after.poses)
        assert torch.equal(before.geometry[22:39], after.geometry[22:39])
        if not tilted:
            assert torch.equal(before.geometry, after.geometry)
        else:
            n = np.asarray(cfg["table_plane"][:3])
            h = -cfg["table_plane"][3]
            T = np.asarray(m["T_base_genx_centered_camera"])
            folder = path.parent
            obj, env = [np.load(folder / (k + "_points.npy")) for k in ("object", "environment")]
            urdf = ROOT / "whole-grasp" / cfg["ik_urdf"].split("/whole-grasp/")[-1]
            limits = np.array([j[3:] for j in load_chain(urdf, cfg["ik_base_link"], cfg["ik_tip_link"])])
            geom = scene_geometry(env, T, n, h, m["required_table_clearance_m"],
                                  np.array(m["q_generation_start"]["value_rad"]), limits)
            obs = compute_z_obs(obj, env, T[:3, 3], n, h)
            assert torch.equal(after.geometry, torch.cat((geom, torch.from_numpy(obs))))
            assert not torch.equal(after.geometry, before.geometry)
        if len(found) == 2:
            break
    assert found == {True, False}
