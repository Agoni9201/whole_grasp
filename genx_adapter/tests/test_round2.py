"""Round-2 data, accounting and selection checks. No training or native sampling."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from genx_adapter.model import ConditionalResMLP, load_adapter
from genx_adapter.round2 import aggregate, experiment_grid, inspect_dataset, pool_metrics, select
from genx_adapter.train import MetricGroups, TrainConfig, fit, parse_args, random_batch, stopping_state, validation_bank


ROOT = Path(__file__).resolve().parents[2]


class NoiseStub:
    pos = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=20))

    def training_batch(self, clean, observation, conditions, t, noise):
        return clean, observation, t, conditions, noise


class Round2Tests(unittest.TestCase):
    def test_actual_manifest_has_whole_scene_63_5_1(self):
        result = inspect_dataset(ROOT / 'genx_adapter/outputs/clean_20261124/manifest.json')
        self.assertEqual({s: v['targets'] for s, v in result['splits'].items()},
                         {'train': 63, 'validation': 5, 'test': 1})
        self.assertTrue(result['scene_and_candidate_groups_disjoint'])

    def test_configs_resolve_without_loading_or_training_genx(self):
        for method, lr, initialized in [('e2', 3e-4, False), ('e3', 1e-4, True)]:
            with patch('sys.argv', ['train', '--config', str(ROOT / f'genx_adapter/configs/round2_{method}.yaml'), '--print-config']):
                args, cfg = parse_args()
            self.assertEqual(cfg.lr, lr)
            self.assertEqual(cfg.epochs, 300)
            self.assertEqual(cfg.early_stopping_patience, 0)
            self.assertEqual(cfg.lr_scheduler, 'plateau')
            self.assertEqual(bool(args.init_weights), initialized)
            self.assertEqual(args.stage, 'experiment')
        self.assertEqual(sum(p.numel() for p in ConditionalResMLP().parameters()), 694662)

    def test_mixed_scene_features_follow_selected_pose_indices(self):
        clean = torch.arange(18).reshape(3, 6).float()
        obs = torch.tensor([[10.], [20.], [30.]])
        conditions = obs + 1
        indices = torch.tensor([2, 0])
        rng = torch.Generator().manual_seed(9)
        result = random_batch(NoiseStub(), (clean, obs, conditions), indices, rng)
        torch.testing.assert_close(result[0], clean[indices])
        torch.testing.assert_close(result[1], obs[indices])
        torch.testing.assert_close(result[3], conditions[indices])
        # A later call resamples both timestep and noise, without any optimizer.
        later = random_batch(NoiseStub(), (clean, obs, conditions), indices, rng)
        self.assertFalse(torch.equal(result[4], later[4]))

    def test_validation_bank_is_fixed_and_covers_every_timestep(self):
        prepared = (torch.zeros(5, 6), torch.zeros(1, 1024), torch.zeros(1, 551))
        first = validation_bank(NoiseStub(), prepared, 342)
        second = validation_bank(NoiseStub(), prepared, 342)
        for a, b in zip(first, second, strict=True):
            for x, y in zip(a, b, strict=True):
                self.assertTrue(torch.equal(x, y))
        self.assertEqual(sum(len(b[0]) for b in first), 100)
        self.assertEqual(torch.cat([b[2] for b in first]).tolist(), list(range(20)) * 5)

    def test_diagnostics_are_sample_weighted_and_preserve_candidate_groups(self):
        groups = MetricGroups()
        groups.add({'loss': torch.tensor([1., 3., 8.])}, torch.tensor([0, 0, 1]),
                   [('a', 'g1'), ('a', 'g1'), ('b', 'g2')])
        result = groups.result()
        self.assertEqual(result['overall']['all'], {'n': 3, 'loss': 4.})
        self.assertEqual(result['by_candidate']['a|g1']['loss'], 2.)
        self.assertEqual(result['by_timestep']['1']['n'], 1)

    def test_early_stop_tracks_strict_validation_improvement(self):
        best, bad, _ = stopping_state(None, 0, 1.0)
        best, bad, improved = stopping_state(best, bad, .5)
        self.assertTrue(improved)
        for value in [.6] * 30:
            best, bad, improved = stopping_state(best, bad, value)
        self.assertEqual((best, bad, improved), (.5, 30, False))
        with self.assertRaises(RuntimeError):
            stopping_state(best, bad, float('nan'))

    def test_epoch_bookkeeping_exports_best_and_curves_without_optimizer_steps(self):
        class HeadStub(NoiseStub):
            device = torch.device('cpu')
            identity = {'fixture': True}
            model = torch.nn.Linear(1, 1).requires_grad_(False)

            def training_batch(self, clean, observation, conditions, t, noise):
                return clean, torch.zeros_like(clean), t, conditions, noise

        genx = HeadStub()
        prepared = (torch.zeros(3, 6), torch.zeros(1, 1024), torch.zeros(1, 551))
        bank = validation_bank(genx, prepared, 342)
        capture = SimpleNamespace(scene_id='fixture', candidate_ids=['a', 'b', 'b'])
        config = TrainConfig(epochs=8, early_stopping_patience=3, lr_scheduler='plateau', lr_patience=0)
        metadata = {'genx': genx.identity, 'features': {}}

        def no_update(adapter, optimizer, batch, cfg, **kwargs):
            # Intentionally no backward or optimizer.step; exercise only orchestration and export.
            n = len(batch[0])
            diagnostics = {k: torch.ones(n) for k in
                           ('loss', 'position_mse', 'rotation_mse', 'residual_l2', 'base_noise_l2')}
            return [2., 1., 1.], 1., diagnostics

        with TemporaryDirectory(dir=ROOT / 'genx_adapter/outputs') as tmp:
            output = Path(tmp)
            with patch('genx_adapter.train.update', side_effect=no_update), \
                 patch.object(torch.optim.AdamW, 'step') as step, redirect_stdout(StringIO()):
                _, result = fit(genx, [prepared], bank, config, output, 'validation', metadata,
                                MagicMock(), train_captures=[capture], validation_captures=[capture])
                step.assert_not_called()
            self.assertTrue(result['early_stopped'])
            self.assertEqual(result['epochs_completed'], 3)
            self.assertEqual(result['best_validation']['epoch'], 0)
            best, _ = load_adapter(output / 'adapter.pt')
            self.assertEqual(int(torch.count_nonzero(best.output_proj.weight)), 0)
            state = torch.load(output / 'training_state_last.pt', weights_only=True)
            self.assertLess(state['optimizer']['param_groups'][0]['lr'], config.lr)
            from genx_adapter.scripts.plot_m1 import plot_curves
            plot_curves(output)
            for name in ('validation_best.pt', 'validation_last.pt', 'load_probe.pt',
                         'loss_curves.png', 'training_diagnostics.png', 'timestep_errors.png'):
                self.assertTrue((output / name).is_file(), name)

    def test_ik_not_reproduced_is_unknown_not_negative(self):
        pose = np.eye(4).tolist()
        rows = [{'pose_base_asset': pose, 'score': .9 - i * .1, 'table_contact': i == 2,
                 'table_pass': i != 2, 'ik': {'status': 'pass' if i == 0 else 'not_reproduced'}}
                for i in range(3)]
        result = pool_metrics(rows)
        self.assertEqual(result['joint_pass_count'], 1)
        self.assertEqual(result['joint_unknown_count'], 1)
        self.assertEqual(result['joint_known_negative_count'], 1)
        self.assertEqual(result['full_path'], 'unknown')

    def test_selection_and_test_grids_have_fixed_budgets(self):
        self.assertEqual(len(experiment_grid('selection')), 16)
        with self.assertRaises(ValueError):
            experiment_grid('test')
        locked = {'per_method': {m: {'strength': 0.0 if m == 'GenX' else .25} for m in ('GenX', 'E1', 'E2', 'E3')}}
        self.assertEqual(len(experiment_grid('test', locked)), 4)

    def test_selection_uses_validation_not_better_training_or_test_values(self):
        pose = np.eye(4).tolist()
        checked = [{'pose_base_asset': pose, 'score': .9, 'table_contact': False,
                    'table_pass': True, 'ik': {'status': 'pass'}}] * 5
        base = pool_metrics(checked)
        runs = []
        for split in ('train', 'validation'):
            for method in ('GenX', 'E1', 'E2', 'E3'):
                row = {'split': split, 'method': method, 'strength': .5, 'scene_id': split,
                       'generation_seconds': 1., **{k: dict(base) for k in ('all128', 'top40', 'global_top40')}}
                row['all128']['joint_pass_rate'] = float(method == ('E2' if split == 'train' else 'E3'))
                runs.append(row)
        self.assertEqual(len(aggregate(runs)), 8)
        with TemporaryDirectory(dir=ROOT / 'genx_adapter/outputs') as tmp:
            directory = Path(tmp)
            path = directory / 'metrics.json'
            payload = {'complete': True, 'configuration': {'phase': 'selection', 'weights_sha256': {},
                        'dataset': {'manifest_sha256': 'example'}}, 'runs': runs}
            path.write_text(json.dumps(payload))
            args = SimpleNamespace(metrics=path, output=directory / 'selection.json')
            with redirect_stdout(StringIO()):
                select(args)
            self.assertEqual(json.loads(args.output.read_text())['selected']['method'], 'E3')
            payload['runs'][0]['split'] = 'test'
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                select(args)


if __name__ == '__main__':
    unittest.main()
