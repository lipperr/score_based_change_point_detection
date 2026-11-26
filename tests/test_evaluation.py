import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import numpy as np
import pandas as pd

from metrics import match_next_alarm, match_with_tolerance, summarize_crossings
from run_procedure import compute_statistic, detect_sequential, tune_threshold
from runner import calibrate, evaluate
from utils import LABELS, candidate_configs, find_threshold, load_thresholds

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")
EXPERIMENTS = [("gaussian_1dmean", "exp1"), ("gaussian_1dstd", "exp2"),
               ("gaussian_3dmean", "exp3"), ("gaussian_3dstd", "exp4"),
               ("mixture_shape", "mixture_shape"), ("wisdm", "wisdm"), ("occupancy", "occupancy"),
               ("censrec", "censrec_clean"), ("censrec", "censrec_snr20"), ("censrec", "censrec_snr15")]


def config(*overrides, name="run"):
    with initialize_config_dir(version_base=None, config_dir=CONFIGS):
        return compose(config_name=name, overrides=list(overrides))


def candidate(method, data="gaussian_1dmean", kwargs="exp1"):
    cfg = config(f"data={data}", f"algorithm={method}", f"kwargs={kwargs}")
    (parameters, algorithm), = candidate_configs(cfg.algorithm, cfg.kwargs)
    if method in ("kliep", "mstat"):
        algorithm["window_size"] = parameters["window_size"] = 6
    return parameters, algorithm


class MetricsTests(unittest.TestCase):
    def test_first_crossing_and_strict_inequality(self):
        summary, rows = summarize_crossings([[0, 2, 0, 0], [0, 0, 2, 0], [0, 1, 1, 1]], 1.0, [2, 2, 2])
        self.assertEqual((summary["FA"], summary["ND"], summary["detected"]), (1, 1, 1))
        self.assertEqual(rows[0]["alarm_time"], 2)
        self.assertEqual(summary["DD_mean"], 1.0)

    def test_nan_is_not_a_crossing_but_invalidates_calibration(self):
        summary, _ = summarize_crossings([[0, np.nan, 2]], 1.0, [1])
        self.assertEqual(summary["DD_mean"], 2)
        with patch("run_procedure.collect_statistics", return_value=[np.array([0, 1.0]), np.array([np.nan])]):
            with self.assertRaises(FloatingPointError):
                tune_threshold({}, [])

    def test_undefined_delay(self):
        summary, _ = summarize_crossings([[0, 1]], 1.0, [1])
        self.assertIsNone(summary["DD_mean"])

    def test_next_alarm_matching(self):
        summary = match_next_alarm([5, 14, 16, 20, 45], [10, 20, 30])
        # 5 is early; 14 detects 10; 16 and 20 are extra; 20 is missed; 45 detects 30.
        self.assertEqual((summary["FA"], summary["ND"], summary["detected"]), (3, 1, 2))
        self.assertEqual(summary["DD_mean"], (4 + 15) / 2)
        self.assertEqual(match_next_alarm([], [10])["ND"], 1)

    def test_tolerance_matching(self):
        summary = match_with_tolerance([5, 45, 120, 200], [50, 100, 190], min_diff=10)
        self.assertEqual((summary["FA"], summary["ND"], summary["detected"]), (1, 0, 3))
        self.assertAlmostEqual(summary["DD_mean"], 20 / 3)
        summary = match_with_tolerance([50, 60], [50], min_diff=10)
        self.assertEqual((summary["FA"], summary["ND"]), (1, 0))


class StatisticTests(unittest.TestCase):
    def test_all_methods_are_causal_and_use_one_time_convention(self):
        x = np.random.default_rng(1).normal(size=(40, 1))
        for method in LABELS:
            with self.subTest(method=method):
                _, algorithm = candidate(method)
                values, alarm = compute_statistic(algorithm, x)
                self.assertEqual(len(values), 40)
                self.assertIsNone(alarm)
                np.testing.assert_array_equal(compute_statistic(algorithm, x[:30])[0], values[:30])
                # The last observation already influences the last value.
                changed = x.copy()
                changed[-1] += 5
                other, _ = compute_statistic(algorithm, changed)
                np.testing.assert_array_equal(other[:-1], values[:-1])
                self.assertNotEqual(other[-1], values[-1])
                threshold = max(0.0, (values.max() + np.median(values)) / 2)
                if values.max() > threshold:
                    stopped, alarm = compute_statistic(algorithm, x, threshold)
                    self.assertEqual(alarm, np.flatnonzero(values > threshold)[0] + 1)
                    self.assertEqual(len(stopped), alarm)

    def test_restart_starts_right_after_the_alarm(self):
        x = np.random.default_rng(2).normal(size=(60, 1))
        x[25:] += 3
        x[45:] -= 6
        for method in LABELS:
            with self.subTest(method=method):
                _, algorithm = candidate(method)
                threshold = float(np.nanmax(compute_statistic(algorithm, x)[0])) / 2
                path, alarms = detect_sequential(algorithm, x, threshold)
                self.assertTrue(alarms)
                self.assertEqual(alarms, sorted(set(alarms)))
                self.assertEqual(len(path), 60)
                offset = 0
                for alarm in alarms:
                    _, local = compute_statistic(algorithm, x[offset:], threshold)
                    self.assertEqual(offset + local, alarm)
                    offset = alarm


class DatasetTests(unittest.TestCase):
    def test_gaussian_banks(self):
        val = instantiate(config("data=gaussian_3dstd").data)
        test = instantiate(config("data=gaussian_3dstd", "data.part=test").data)
        self.assertEqual(val.data_stat.shape, (10, 150, 3))
        self.assertEqual(test.get_data_cp().shape, (10, 300, 3))
        np.testing.assert_array_equal(val.data_stat, test.data_stat)
        np.testing.assert_array_equal(test.get_data_cp(), val.data_test)
        for a, b in ((val.data_stat, val.data_val), (val.data_stat, val.data_test),
                     (val.data_val, val.data_test)):
            self.assertFalse(np.intersect1d(a, b).size)
        sigma = np.array([0.1, 0.2, 0.3])
        ratio = val.data_val[:, 150:].std(axis=(0, 1)) / sigma
        np.testing.assert_allclose(ratio, 3, rtol=0.1)
        np.testing.assert_allclose(val.data_val[:, :150].std(axis=(0, 1)) / sigma, 1, rtol=0.1)
        mean = instantiate(config("data=gaussian_1dmean").data)
        self.assertAlmostEqual(mean.data_val[:, 150:].mean(), 0.4, delta=0.03)

    def test_real_calibration_data_are_normalized(self):
        with contextlib.redirect_stdout(io.StringIO()):
            wisdm = instantiate(config("data=wisdm").data)
            occupancy = instantiate(config("data=occupancy", "kwargs=occupancy").data)
        np.testing.assert_array_equal(wisdm.get_data_stat()[0], wisdm.get_data_cp()[:180])
        np.testing.assert_array_equal(occupancy.get_data_stat()[0], occupancy.get_data_cp()[:40])
        self.assertEqual((len(wisdm.change_points_val), len(wisdm.change_points_test)), (9, 7))


class RunnerTests(unittest.TestCase):
    def test_every_paper_configuration_is_a_single_valid_candidate(self):
        for data, kwargs in EXPERIMENTS:
            for method in LABELS:
                with self.subTest(kwargs=kwargs, method=method):
                    cfg = config(f"data={data}", f"algorithm={method}", f"kwargs={kwargs}")
                    (parameters, algorithm), = candidate_configs(cfg.algorithm, cfg.kwargs)
                    instantiate(algorithm)
                    if method == "falcon":
                        self.assertEqual(parameters["design"] == "multivariate", cfg.data.dim > 1)
                    if method in ("set", "flh"):
                        self.assertEqual(parameters["degree"], 4 if data == "mixture_shape" else 2)

    def test_grids(self):
        cfg = config("data=mixture_shape", "kwargs=mixture_degree2")
        self.assertEqual(len(list(candidate_configs(cfg.algorithm, cfg.kwargs))), 16)
        cfg = config("algorithm=mstat", "kwargs=table8")
        self.assertEqual(len(list(candidate_configs(cfg.algorithm, cfg.kwargs))), 42)
        with self.assertRaisesRegex(ValueError, "Unknown grid keys"):
            list(candidate_configs(cfg.algorithm, {"mstat": {"windo_list": [1]}}))
        with self.assertRaisesRegex(ValueError, "no section"):
            list(candidate_configs(cfg.algorithm, {"set": {}}))

    def test_threshold_csv_round_trip_and_strict_errors(self):
        data = config("data=gaussian_1dmean", "data.runs=2", "data.calibration_runs=2",
                      "data.calibration_size=30", "data.size=60", "data.cps=30").data
        dataset = instantiate(data)
        for method in LABELS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as folder, \
                    contextlib.redirect_stdout(io.StringIO()):
                candidates = [candidate(method)]
                rows = calibrate(candidates, dataset)
                path = Path(folder) / "ths.csv"
                pd.DataFrame(rows).to_csv(path, index=False)
                table = load_thresholds(path, method)
                parameters = candidates[0][0]
                self.assertEqual(find_threshold(table, parameters), rows[0]["threshold"])
                (row,), _ = evaluate(candidates, dataset, [rows[0]["threshold"]])
                self.assertEqual(row["detected"] + row["FA"] + row["ND"], 2)
                key = "alpha" if method in ("set", "flh") else "beta" if method == "falcon" else "sigma"
                with self.assertRaisesRegex(ValueError, "found 0"):
                    find_threshold(table, {**parameters, key: 123.0})
                table.drop(columns=key).to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, "no columns"):
                    load_thresholds(path, method)
        with self.assertRaises(FileNotFoundError):
            load_thresholds("does_not_exist.csv", "set")


if __name__ == "__main__":
    unittest.main()
