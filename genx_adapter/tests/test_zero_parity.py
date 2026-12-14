"""Strict no-op and bounded native-jitter checks; no training or GPU required."""
import unittest

import torch

from genx_adapter.frozen_genx import zero_output_comparison, zero_residual_prediction


def outputs(value):
    return torch.full((1, 16, 4, 4), value), torch.full((1, 16, 1), .5)


class ZeroParityTests(unittest.TestCase):
    def test_noise_prediction_must_be_exactly_unchanged(self):
        prediction = torch.tensor([[.1, -.2, 1., 0., .5, 2.]])
        fused = zero_residual_prediction(prediction, torch.zeros_like(prediction))
        self.assertTrue(torch.equal(prediction, fused))
        with self.assertRaisesRegex(RuntimeError, 'nonzero residual'):
            zero_residual_prediction(prediction, torch.full_like(prediction, 1e-8))
        with self.assertRaisesRegex(RuntimeError, 'non-finite'):
            zero_residual_prediction(prediction, torch.full_like(prediction, float('nan')))

    def test_original_tolerance_still_applies_without_calibration(self):
        result = zero_output_comparison(outputs(0.), outputs(9e-6))
        self.assertEqual(result['atol'], 1e-5)
        self.assertFalse(result['calibrated_cuda_repeat_check'])
        with self.assertRaises(AssertionError):
            zero_output_comparison(outputs(0.), outputs(1.0251998901367188e-5))

    def test_measured_native_variation_can_explain_borderline_error(self):
        result = zero_output_comparison(outputs(0.), outputs(1.0251998901367188e-5),
                                        [outputs(6e-6), outputs(2e-6)])
        self.assertTrue(result['calibrated_cuda_repeat_check'])
        self.assertEqual(result['native_repeat_count'], 2)
        self.assertGreater(result['pose_effective_atol'], result['pose_max_abs'])

    def test_identical_native_repeats_cannot_excuse_adapter_mismatch(self):
        with self.assertRaises(AssertionError):
            zero_output_comparison(outputs(0.), outputs(1.0251998901367188e-5),
                                   [outputs(0.), outputs(0.)])

    def test_large_mismatch_or_native_instability_always_fails(self):
        with self.assertRaises(AssertionError):
            zero_output_comparison(outputs(0.), outputs(6e-5), [outputs(4e-5), outputs(3e-5)])
        with self.assertRaises(AssertionError):
            zero_output_comparison(outputs(0.), outputs(1.1e-5), [outputs(1e-3), outputs(2e-5)])
        invalid = outputs(0.)
        invalid[0][0, 0, 0, 0] = float('nan')
        with self.assertRaises((AssertionError, RuntimeError)):
            zero_output_comparison(outputs(0.), invalid)


if __name__ == '__main__':
    unittest.main()
