"""Regression and data-integrity tests for the actual supplied capture conversion."""
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
import unittest

import numpy as np
import torch

from genx_adapter.clean_collections import choose_split, original_failure
from genx_adapter.data import load_scenes, scene_inputs
from genx_adapter.scripts.audit_compact import read_capture, read_pose


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'genx_adapter/outputs/clean_20261124'


def rows(name):
    return [json.loads(line) for line in (OUTPUT / name).read_text().splitlines()]


class CleanCollectionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = OUTPUT / 'manifest.json'
        cls.index = OUTPUT / 'A_clean_targets.jsonl'
        cls.clean = rows('A_clean_targets.jsonl')
        cls.quarantine = rows('D_quarantine.jsonl')

    def test_legacy_entry_points_and_48_targets_are_exact(self):
        legacy, features = load_scenes(ROOT / 'data', ROOT / 'genx_adapter/docs/M05_MANUAL_RECORDS.jsonl', ROOT / 'whole-grasp')
        all_scenes, current = load_scenes(self.manifest, self.index, ROOT / 'whole-grasp', split='all')
        self.assertEqual(features, current)
        self.assertEqual(sum(len(s.variant_ids) for s in legacy), 48)
        for scene in legacy:
            match = next(s for s in all_scenes if s.scene_id == scene.scene_id)
            for key in ('poses', 'points', 'geometry'):
                self.assertTrue(torch.equal(getattr(scene, key), getattr(match, key)))

    def test_all_clean_targets_have_admission_evidence(self):
        for row in self.clean:
            self.assertTrue(row['human_confirmed'])
            self.assertEqual(row['quarantine_reasons'], [])
            self.assertEqual(row['checks']['fk']['status'], 'pass')
            self.assertEqual(row['checks']['table']['status'], 'pass')
            self.assertEqual(row['ik_recheck']['status'], 'pass')
            self.assertEqual(row['ik_recheck']['seed_rad'], row['q_generation_start']['value_rad'])
            self.assertEqual(len(row['x0_star']), 6)
            self.assertEqual(row['full_path_feasible'], 'unknown')

    def test_splits_group_complete_scenes_and_candidate_families(self):
        validation_scene = '2026-11-24_15-25-33_746901_p914895/scene_0001'
        test_scene = '2026-11-24_16-10-02_318048_p932774/scene_0001'
        expected = {validation_scene: 'validation', test_scene: 'test'}
        self.assertEqual(Counter(r['split'] for r in self.clean),
                         {'train': 63, 'validation': 5, 'test': 1})
        self.assertEqual(Counter((r['object_class'], r['split']) for r in self.clean),
                         {('banana', 'train'): 25, ('radish', 'train'): 26,
                          ('radish', 'validation'): 5, ('cucumber', 'train'): 3,
                          ('tomato', 'train'): 9, ('tomato', 'test'): 1})
        manifest = json.loads(self.manifest.read_text())
        self.assertEqual(manifest['policy']['held_out_scenes'], expected)
        # Fail if any candidate, corrected version or quarantine record crosses its scene split.
        for name in ('A_clean_targets.jsonl', 'B_failure_correction_pairs.jsonl',
                     'C_failed_candidates.jsonl', 'D_quarantine.jsonl',
                     'all_variants.jsonl', 'all_original_candidates.jsonl'):
            for row in rows(name):
                if 'scene_id' in row:
                    self.assertEqual(row['split'], expected.get(row['scene_id'], 'train'))
        for scene in manifest['scenes']:
            self.assertEqual(scene['split'], expected.get(scene['scene_id'], 'train'))
            self.assertEqual(choose_split(scene), scene['split'])
        families = {}
        for row in self.clean:
            families.setdefault((row['scene_id'], row['candidate_id']), set()).add(row['split'])
        self.assertTrue(all(len(splits) == 1 for splits in families.values()))
        scene_splits = {}
        for row in self.clean:
            scene_splits.setdefault(row['scene_id'], set()).add(row['split'])
        self.assertTrue(all(len(splits) == 1 for splits in scene_splits.values()))
        self.assertTrue(all(r['object_class'] == 'tomato' and not r['legacy_M1_record']
                            for r in self.clean if r['split'] == 'test'))
        default, _ = load_scenes(self.manifest, self.index, ROOT / 'whole-grasp')
        self.assertEqual({v for s in default for v in s.variant_ids},
                         {r['variant_id'] for r in self.clean if r['split'] == 'train'})

    def test_drafts_and_unsolved_IK_remain_unknown(self):
        drafts = [r for r in self.quarantine if r.get('source_record', {}).get('method') == 'offline_operator_edit']
        self.assertEqual(len(drafts), 7)
        self.assertTrue(all(r['checks']['fk']['status'] == 'unknown' for r in drafts))
        manual = [r for r in self.quarantine if r.get('source_record', {}).get('method') == 'manual_visual']
        self.assertEqual(len(manual), 1)
        self.assertEqual(manual[0]['ik_feasible'], 'unknown')
        self.assertEqual(manual[0]['ik_recheck']['status'], 'not_reproduced')

    def test_bad_point_hash_is_rejected(self):
        files = read_capture(ROOT / 'data/banana/scene_0001.zip')
        points = np.load(BytesIO(files['object_points.npy']), allow_pickle=False)
        points[0, 0] += .01
        memory = BytesIO()
        np.save(memory, points, allow_pickle=False)
        files['object_points.npy'] = memory.getvalue()
        with self.assertRaisesRegex(ValueError, 'mismatched object_points'):
            scene_inputs(files, ROOT / 'whole-grasp')

    def test_invalid_rotation_is_rejected(self):
        matrix = np.eye(4)
        matrix[0, 0] = 2
        with self.assertRaises(ValueError):
            read_pose(matrix)

    def test_failure_pairs_require_a_failed_original_pose(self):
        good = {r['variant_id']: r for r in self.clean}
        for pair in rows('B_failure_correction_pairs.jsonl'):
            self.assertIn(pair['variant_id'], good)
            self.assertTrue(pair['original_failure_evidence'])
        # A failure at a different fallback pose must not relabel the raw pose.
        raw = {'pose_base_asset': np.eye(4).tolist()}
        other = np.eye(4)
        other[0, 3] = .01
        bad_variant = {'pose_base_asset': other.tolist(), 'validation_status': 'fail', 'variant_id': 'other'}
        self.assertEqual(original_failure(raw, [bad_variant], {'status': 'pass'}), [])


if __name__ == '__main__':
    unittest.main()
