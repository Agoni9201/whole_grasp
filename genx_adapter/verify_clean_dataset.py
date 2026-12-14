"""Load clean splits through the M1 data and GenX forward-noise interfaces, without optimization."""
import argparse
import json
from pathlib import Path

import torch

from .clean_collections import write_json
from .data import load_scenes
from .frozen_genx import FrozenGenX
from .model import ConditionalResMLP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--whole-grasp', type=Path, default=Path('whole-grasp'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    manifest = json.loads(args.manifest.read_text())
    audit = args.manifest.parent / manifest['audit']
    rows = [json.loads(line) for line in audit.read_text().splitlines()]
    split_sets = {}
    loaded = []
    features = None
    report = []
    for split in ('train', 'validation', 'test'):
        scenes, current = load_scenes(args.manifest, audit, args.whole_grasp, split=split)
        if features is not None and current != features:
            raise ValueError('feature metadata differs across splits')
        features = current
        split_sets[split] = {s.scene_id for s in scenes}
        loaded.extend(scenes)
        report.append({'split': split, 'scenes': len(scenes), 'targets': sum(len(s.variant_ids) for s in scenes)})
    for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
        if split_sets[a] & split_sets[b]:
            raise ValueError('scene leakage')
        keys_a = {(r['scene_id'], r['candidate_id']) for r in rows if r['split'] == a}
        keys_b = {(r['scene_id'], r['candidate_id']) for r in rows if r['split'] == b}
        if keys_a & keys_b:
            raise ValueError('candidate group leakage')
    all_scenes, _ = load_scenes(args.manifest, audit, args.whole_grasp, split='all')
    if sum(len(s.variant_ids) for s in all_scenes) != len(rows):
        raise ValueError('target count changed during loading')
    # Confirm that the original M1 caller still sees the same 48 targets and transforms.
    legacy, old_features = load_scenes(Path('data'), Path('genx_adapter/docs/M05_MANUAL_RECORDS.jsonl'), args.whole_grasp)
    if old_features != features:
        raise ValueError('legacy feature representation changed')
    for old in legacy:
        new = next(s for s in all_scenes if s.scene_id == old.scene_id)
        torch.testing.assert_close(old.poses, new.poses, atol=0, rtol=0)
        torch.testing.assert_close(old.points, new.points, atol=0, rtol=0)
        torch.testing.assert_close(old.geometry, new.geometry, atol=0, rtol=0)
    device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
    upstream = FrozenGenX(args.whole_grasp / 'third_party/GraspGenX', [s.meta for s in loaded], device)
    before = upstream.frozen_state()
    adapter = ConditionalResMLP().to(device).eval()
    by_variant = {r['variant_id']: r for r in rows}
    details = []
    for scene in loaded:
        # This performs a no-grad native rollout to get the actual frozen object/gripper embedding.
        prepared, parity = upstream.prepare_scene(scene, adapter, 42, count=8)
        clean, obs, conditions = prepared
        expected = torch.tensor([by_variant[v]['x0_star'] for v in scene.variant_ids], device=device)
        torch.testing.assert_close(clean, expected, atol=1e-7, rtol=0)
        t = torch.arange(len(clean), device=device) % upstream.pos.config.num_train_timesteps
        eps = torch.randn_like(clean)
        batch = upstream.training_batch(clean, obs.expand(len(clean), -1), conditions.expand(len(clean), -1), t, eps)
        xt, base, _, condition, target = batch
        if (xt.shape != clean.shape or condition.shape != (len(clean), 551)
                or any(t.requires_grad for t in batch) or not all(torch.isfinite(t).all() for t in batch)):
            raise ValueError('training input is incompatible or has unexpected gradients')
        torch.testing.assert_close(base + target, eps, atol=1e-6, rtol=0)
        details.append({'scene_id': scene.scene_id, 'clean_shape': list(clean.shape),
                        'point_shape': list(scene.points.shape), 'condition_shape': list(condition.shape),
                        'zero_output_parity': parity})
        print(scene.scene_id, 'M1 add_noise/noise-target interface passed', flush=True)
    after = upstream.frozen_state()
    if before != after or any(p.grad is not None for p in adapter.parameters()):
        raise ValueError('state or gradients changed during read-only forward checks')
    write_json(args.manifest.parent / 'loading_verification.json', {
        'device': args.device, 'splits': report, 'target_count': len(rows),
        'scene_and_candidate_groups_disjoint': True, 'legacy_48_inputs_exactly_equal': True,
        'genx_state_before': before, 'genx_state_after': after, 'optimizer_steps': 0,
        'normalization_and_features': features, 'scenes': details,
    })


if __name__ == '__main__':
    main()
