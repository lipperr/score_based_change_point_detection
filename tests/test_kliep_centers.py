import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics.pairwise import pairwise_distances

from algorithms.kliep import KLIEP


class KLIEPCentersTests(unittest.TestCase):
    def test_default_and_explicit_full_basis_are_identical(self):
        x = np.random.default_rng(25).normal(size=(24, 1))
        original = KLIEP(window_size=6, sigma=1.75)
        explicit = KLIEP(window_size=6, sigma=1.75, n_centers=6, center_seed=123)
        default_values, default_stop = original.compute_test_stat(x)
        full_values, full_stop = explicit.compute_test_stat(x)
        np.testing.assert_array_equal(default_values, full_values)
        self.assertEqual(default_stop, full_stop)

    def test_reduced_basis_keeps_all_observations_and_uses_actual_test_points(self):
        te = np.linspace(-1, 1, 12).reshape(-1, 1)
        re = np.linspace(-1.5, 1.5, 15).reshape(-1, 1)
        alg = KLIEP(window_size=12, sigma=1.75, n_centers=4)
        with patch('algorithms.kliep.pairwise_distances', wraps=pairwise_distances) as distances:
            value = alg._kliep(te, re, alg.sigma)
        self.assertTrue(np.isfinite(value))
        test_args, reference_args = [call.args for call in distances.call_args_list]
        np.testing.assert_array_equal(test_args[0], te)
        np.testing.assert_array_equal(reference_args[0], re)
        centers = test_args[1]
        self.assertEqual(centers.shape, (4, 1))
        self.assertEqual(len(np.unique(centers)), 4)
        self.assertTrue(np.all(np.isin(centers, te)))
        np.testing.assert_array_equal(reference_args[1], centers)

    def test_sampling_restarts_and_preserves_prefixes(self):
        x = np.random.default_rng(17).normal(size=(25, 1))
        alg = KLIEP(window_size=6, sigma=1.5, n_centers=3, center_seed=42)
        first, _ = alg.compute_test_stat(x)
        again, _ = alg.compute_test_stat(x)
        prefix, _ = alg.compute_test_stat(x[:20])
        np.testing.assert_array_equal(first, again)
        np.testing.assert_array_equal(first[:20], prefix)

    def test_invalid_counts_and_seed_are_rejected(self):
        for count in (0, -1, 7, 2.5, True):
            with self.assertRaises(ValueError):
                KLIEP(window_size=6, n_centers=count)
        for seed in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                KLIEP(center_seed=seed)
