"""Focused checks for the shape-change dataset; run with unittest discovery."""

import unittest

import numpy as np

from datasets.mixture import SymmetricGaussianMixture


class TestSymmetricGaussianMixture(unittest.TestCase):
    def test_default_shapes_and_repository_interface(self):
        dataset = SymmetricGaussianMixture()
        self.assertEqual(dataset.type, "independent")
        self.assertEqual(dataset.name, "mixture_shape")
        self.assertEqual(dataset.dim, 1)
        self.assertEqual(dataset.get_data_stat().shape, (10, 150, 1))
        self.assertEqual(dataset.data_val.shape, (10, 300, 1))
        self.assertEqual(dataset.data_test.shape, (10, 300, 1))
        self.assertIs(dataset.get_data_cp(), dataset.data_val)
        np.testing.assert_array_equal(dataset.get_cps(), np.full(10, 150))
        np.testing.assert_array_equal(
            dataset.get_cps_plot(), 150 + 300 * np.arange(10)
        )

    def test_custom_shapes_and_test_selection(self):
        dataset = SymmetricGaussianMixture(
            runs=3, calibration_runs=4, calibration_size=17,
            size=25, cps=9, part="test",
        )
        self.assertEqual(dataset.get_data_stat().shape, (4, 17, 1))
        self.assertEqual(dataset.get_data_cp().shape, (3, 25, 1))
        self.assertIs(dataset.get_data_cp(), dataset.data_test)
        np.testing.assert_array_equal(dataset.get_cps(), [9, 9, 9])
        np.testing.assert_array_equal(dataset.get_cps_plot(), [9, 34, 59])

    def test_seed_reproduces_all_banks_independently_of_selected_part(self):
        validation = SymmetricGaussianMixture(seed=42, part="val")
        test = SymmetricGaussianMixture(seed=42, part="test")
        for attribute in ("data_stat", "data_val", "data_test"):
            np.testing.assert_array_equal(
                getattr(validation, attribute), getattr(test, attribute)
            )
        changed = SymmetricGaussianMixture(seed=43)
        for attribute in ("data_stat", "data_val", "data_test"):
            self.assertFalse(np.array_equal(
                getattr(validation, attribute), getattr(changed, attribute)
            ))

    def test_banks_have_distinct_draws_and_do_not_share_memory(self):
        dataset = SymmetricGaussianMixture()
        banks = (dataset.data_stat, dataset.data_val, dataset.data_test)
        for index, left in enumerate(banks):
            for right in banks[index + 1:]:
                self.assertFalse(np.shares_memory(left, right))
                self.assertFalse(np.array_equal(left[:, :150], right[:, :150]))

    def test_calibration_size_does_not_advance_validation_or_test_streams(self):
        first = SymmetricGaussianMixture(calibration_runs=2, calibration_size=11)
        second = SymmetricGaussianMixture(calibration_runs=5, calibration_size=27)
        np.testing.assert_array_equal(first.data_val, second.data_val)
        np.testing.assert_array_equal(first.data_test, second.data_test)

    def test_generation_leaves_numpy_global_random_state_unchanged(self):
        before = np.random.get_state()
        SymmetricGaussianMixture()
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_empirical_moments_change_only_beyond_mean_and_variance(self):
        dataset = SymmetricGaussianMixture(
            runs=2000, size=200, cps=100,
            calibration_runs=1000, calibration_size=200,
        )
        for bank, fourth_moment in (
            (dataset.data_stat, 2.875),
            (dataset.data_val[:, :100], 2.875),
            (dataset.data_val[:, 100:], 1.6878),
            (dataset.data_test[:, :100], 2.875),
            (dataset.data_test[:, 100:], 1.6878),
        ):
            with self.subTest(fourth_moment=fourth_moment):
                self.assertAlmostEqual(float(bank.mean()), 0.0, delta=0.012)
                self.assertAlmostEqual(float(np.mean(bank ** 2)), 1.0, delta=0.025)
                self.assertAlmostEqual(
                    float(np.mean(bank ** 4)), fourth_moment, delta=0.08
                )

    def test_invalid_parameters_raise_clear_value_errors(self):
        cases = [
            ("a_pre", -0.1), ("a_post", 1.0), ("a_pre", np.nan),
            ("a_post", np.inf), ("a_pre", "0.5"), ("a_post", True),
            ("seed", -1), ("seed", 1.5), ("seed", True),
            ("runs", 0), ("runs", 1.5), ("runs", True),
            ("calibration_runs", 0), ("calibration_size", 0),
            ("size", 0), ("cps", 0), ("cps", 300), ("cps", 1.5),
            ("dim", 2), ("dim", True), ("part", "train"),
        ]
        for parameter, value in cases:
            with self.subTest(parameter=parameter, value=value):
                with self.assertRaisesRegex(ValueError, parameter):
                    SymmetricGaussianMixture(**{parameter: value})


if __name__ == "__main__":
    unittest.main()
