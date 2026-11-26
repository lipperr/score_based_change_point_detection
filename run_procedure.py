"""Calibration and evaluation shared by all methods and data sets."""

from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf

from metrics import match_next_alarm, match_with_tolerance, summarize_crossings
from utils import method_name


def compute_statistic(algorithm, sequence, threshold=np.inf):
    """Run a fresh detector; entry i is the statistic after i + 1 observations.

    The result ends at the first strict crossing of ``threshold``, if any.
    SET and FLH store the value after X[i] at index i. The other implementations
    store the value based on X[:i] at index i, so one unused trailing observation
    exposes their value for the whole sequence.

    Returns (values, alarm_time), where alarm_time is None without a crossing.
    """
    alg = instantiate(OmegaConf.create(algorithm))
    alg.threshold = threshold
    if method_name(algorithm) in ("set", "flh"):
        values, stop = alg.compute_test_stat(sequence)
    else:
        values, stop = alg.compute_test_stat(np.concatenate([sequence, sequence[-1:]], axis=0))
        values = values[1:]
    values = np.asarray(values, dtype=float).reshape(-1)
    if np.isnan(values).any():
        print(f"Warning: {np.isnan(values).sum()} undefined statistic values (treated as no crossing)")
    if stop == -1 and len(values) != len(sequence):
        raise FloatingPointError("The statistic is truncated")
    return values, (len(values) if stop != -1 else None)


def collect_statistics(algorithm, sequences):
    return [compute_statistic(algorithm, sequence)[0] for sequence in sequences]


def tune_threshold(algorithm, sequences):
    """Maximum statistic over all stationary sequences and all times; must be finite."""
    threshold = float(np.max(np.concatenate(collect_statistics(algorithm, sequences))))
    if not np.isfinite(threshold):
        raise FloatingPointError("The calibration statistic is not finite")
    return threshold


def detect_sequential(algorithm, data, threshold):
    """Restart after every alarm on the suffix that begins right after it.

    Returns the concatenated statistics and absolute alarm times.
    """
    if threshold < 0:
        raise ValueError("The threshold must be nonnegative")
    alarms, statistics, offset = [], [], 0
    while offset < len(data):
        values, alarm = compute_statistic(algorithm, data[offset:], threshold)
        statistics.append(values)
        if alarm is None:
            break
        offset += alarm
        alarms.append(offset)
    return np.concatenate(statistics), alarms


def run_changepoint(algorithm, dataset, threshold):
    """Returns (list of statistics, summary)."""
    data, cps = dataset.get_data_cp(), dataset.get_cps()
    if dataset.type == "independent":
        statistics = collect_statistics(algorithm, data)
        return statistics, summarize_crossings(statistics, threshold, cps)[0]
    statistics, alarms = detect_sequential(algorithm, data, threshold)
    min_diff = getattr(dataset, "min_diff", None)
    summary = (match_next_alarm(alarms, cps) if min_diff is None
               else match_with_tolerance(alarms, cps, min_diff))
    return [statistics], summary
