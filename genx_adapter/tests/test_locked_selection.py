"""Selection-file identity checks only. No training, sampling or test-scene evaluation."""
from copy import deepcopy
import unittest

from genx_adapter.round2 import validate_test_selection


class LockedSelectionTests(unittest.TestCase):
    def setUp(self):
        self.digests = {'E1': 'm1', 'E2': 'e2-best', 'E3': 'e3-best'}
        self.selection = {
            'weights_sha256': dict(self.digests), 'manifest_sha256': 'reviewed-manifest',
            'per_method': {method: {'strength': 0 if method == 'GenX' else .75}
                           for method in ('GenX', 'E1', 'E2', 'E3')},
        }

    def test_complete_selection_passes_without_modifying_chosen_lambdas(self):
        before = deepcopy(self.selection)
        validate_test_selection(self.selection, self.digests, 'reviewed-manifest')
        self.assertEqual(self.selection, before)

    def test_missing_e1_is_reported_instead_of_false_e2_e3_mismatch(self):
        del self.selection['weights_sha256']['E1']
        del self.selection['per_method']['E1']
        with self.assertRaises(ValueError) as raised:
            validate_test_selection(self.selection, self.digests, 'reviewed-manifest')
        self.assertIn("missing checkpoint hashes: ['E1']", str(raised.exception))
        self.assertIn('missing locked lambda: E1', str(raised.exception))
        self.assertNotIn('hash mismatch', str(raised.exception))

    def test_real_hash_mismatch_is_still_rejected(self):
        self.selection['weights_sha256']['E2'] = 'different-checkpoint'
        with self.assertRaisesRegex(ValueError, 'checkpoint hash mismatch'):
            validate_test_selection(self.selection, self.digests, 'reviewed-manifest')
        self.selection['weights_sha256'] = dict(self.digests)
        with self.assertRaisesRegex(ValueError, 'manifest_sha256'):
            validate_test_selection(self.selection, self.digests, 'different-manifest')

    def test_incomplete_or_nonfinite_lambda_is_rejected(self):
        for strength in (None, float('nan'), 1.1, True):
            with self.subTest(strength=strength):
                self.selection['per_method']['E3']['strength'] = strength
                with self.assertRaisesRegex(ValueError, 'invalid locked lambda'):
                    validate_test_selection(self.selection, self.digests, 'reviewed-manifest')


if __name__ == '__main__':
    unittest.main()
