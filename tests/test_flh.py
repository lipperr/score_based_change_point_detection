"""Check FLH against independent, explicitly restarted ridge experts."""

import unittest

import numpy as np

from algorithms.ew import PolyBasis
from algorithms.flh import FLH


def reference_flh(samples, alpha, lambda_, eta, gamma):
    """Small direct calculation without EW caches or prefix-sum indexing."""
    history = []
    weights = np.ones(1)
    predictions, baseline_predictions, statistics = [], [], []
    baseline_loss = mixture_loss = 0.0
    for t, x in enumerate(np.asarray(samples).reshape(-1)):
        grad = np.array([1, 2*x, 3*x*x, 4*x**3])
        b = -np.array([0, 2, 6*x, 12*x*x])
        expert_predictions = []
        for start in range(t + 1):
            matrix = (lambda_ / eta) * np.eye(4)
            vector = np.zeros(4)
            for old_grad, old_b in history[start:]:
                matrix = matrix + np.outer(old_grad, old_grad) + gamma * np.eye(4)
                vector = vector + old_b
            expert_predictions.append(np.linalg.solve(matrix, vector))
        expert_predictions = np.asarray(expert_predictions)
        losses = (0.5 * (expert_predictions @ grad)**2 - expert_predictions @ b
                  + 0.5 * gamma * np.sum(expert_predictions**2, axis=1))
        prediction = weights @ expert_predictions
        loss = 0.5 * (prediction @ grad)**2 - prediction @ b + 0.5 * gamma * (prediction @ prediction)
        baseline_loss += losses[0]
        mixture_loss += loss
        statistics.append(baseline_loss - mixture_loss)
        predictions.append(prediction)
        baseline_predictions.append(expert_predictions[0])
        # This reference uses direct exponentials on bounded test inputs.
        posterior = weights * np.exp(-alpha * losses)
        weights = np.append(posterior / posterior.sum() * (t + 1) / (t + 2), 1 / (t + 2))
        history.append((grad, b))
    return np.asarray(statistics), np.asarray(predictions), np.asarray(baseline_predictions)


class FLHTests(unittest.TestCase):
    def algorithm(self, **parameters):
        return FLH(alpha=parameters.pop('alpha', 0.2),
                   ew_params=dict(basis=PolyBasis(4), **parameters))

    def test_expert_predictions_losses_and_weights_match_direct_reference(self):
        x = np.random.default_rng(37).normal(0, 0.6, 22)
        options = dict(alpha=0.2, lambda_=0.7, eta=0.3, gamma=0.1)
        expected, predictions, baseline = reference_flh(x, **options)
        alg = self.algorithm(**options)
        actual, stop = alg.compute_test_stat(x)
        self.assertEqual(stop, -1)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(np.asarray(alg.FLH_predictions)[:, :, 0], predictions, atol=1e-12)
        np.testing.assert_allclose(np.asarray(alg.EW_predictions)[:, :, 0], baseline, atol=1e-12)
        self.assertAlmostEqual(alg.weights.sum(), 1.0)
        # At observation 2, the newly born expert predicts zero. The old
        # off-by-one implementation incorrectly duplicated the global expert.
        np.testing.assert_allclose(predictions[1], 0.5 * baseline[1])
        again, _ = alg.compute_test_stat(x)
        np.testing.assert_allclose(again, expected, atol=1e-11)

    def test_large_negative_losses_do_not_overflow_weight_update(self):
        alg = self.algorithm(alpha=0.6, lambda_=0.1, eta=0.7, gamma=0.0001)
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            values, _ = alg.compute_test_stat(np.zeros(100))
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertTrue(np.all(np.isfinite(alg.weights)))
        self.assertAlmostEqual(alg.weights.sum(), 1.0)

    def test_stopping_time_is_first_strict_crossing(self):
        x = np.array([0.5, 2.0, -0.4, 0.8, 0.1])
        alg = self.algorithm(lambda_=1.0, eta=0.2, gamma=0.1)
        full, _ = alg.compute_test_stat(x)
        self.assertGreater(full.max(), 0)
        alg.threshold = full.max() / 2
        truncated, stop = alg.compute_test_stat(x)
        expected_stop = int(np.flatnonzero(full > alg.threshold)[0])
        self.assertEqual(stop, expected_stop)
        np.testing.assert_allclose(truncated, full[:stop + 1])

    def test_constant_eta_and_lambda_enter_only_through_their_ratio(self):
        x = np.random.default_rng(18).normal(size=20)
        first = self.algorithm(lambda_=5.0, eta=0.02, gamma=2.0)
        second = self.algorithm(lambda_=25.0, eta=0.1, gamma=2.0)
        values, _ = first.compute_test_stat(x)
        equivalent, _ = second.compute_test_stat(x)
        np.testing.assert_allclose(values, equivalent, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
