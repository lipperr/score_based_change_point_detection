"""Calibrate thresholds or evaluate one method on one data set.

runner.mode=stationary   writes the calibrated threshold of every configuration;
runner.mode=changepoint  evaluates on data.part=val or data.part=test.
"""

import hydra
from hydra.utils import instantiate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_procedure import run_changepoint, tune_threshold
from utils import (LABELS, candidate_configs, dataset_label, find_threshold, load_thresholds,
                   method_name, output_directory)

RESULT_COLUMNS = ["threshold", "detected", "FA", "ND", "DD_mean", "DD_std"]


def calibrate(candidates, dataset):
    rows = []
    for parameters, algorithm in candidates:
        try:
            threshold = tune_threshold(algorithm, dataset.get_data_stat())
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            print(f"Calibration failed for {parameters}: {error}")
            threshold = np.nan
        rows.append({**parameters, "threshold": threshold})
        print(rows[-1], flush=True)
    return rows


def evaluate(candidates, dataset, thresholds):
    """``thresholds`` holds one value per candidate, in the same order.

    Returns the result rows and the statistics of the successful rows by row number.
    """
    rows, paths = [], {}
    for (parameters, algorithm), threshold in zip(candidates, thresholds):
        row = {**parameters, **dict.fromkeys(RESULT_COLUMNS), "threshold": threshold}
        if np.isfinite(threshold):
            try:
                statistics, summary = run_changepoint(algorithm, dataset, threshold)
                row.update(summary)
                paths[len(rows) + 1] = np.concatenate(statistics)
            except (FloatingPointError, np.linalg.LinAlgError) as error:
                print(f"Evaluation failed for {parameters}: {error}")
        rows.append(row)
        print(row, flush=True)
    return rows, paths


def plot_statistics(paths, dataset, title, filename):
    fig, ax = plt.subplots(figsize=(10, 5))
    for number, path in paths.items():
        ax.plot(np.arange(1, len(path) + 1), path, label=f"row {number}")
    for cp in dataset.get_cps_plot():
        ax.axvline(cp + 0.5, color="black", ls=":")
    ax.set(title=title, xlabel="Time", ylabel="Test statistic")
    if 0 < len(paths) <= 12:
        ax.legend()
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


@hydra.main(version_base=None, config_path="configs", config_name="run")
def main(config):
    mode = config.runner.mode
    if mode not in ("stationary", "changepoint"):
        raise ValueError("runner.mode must be 'stationary' or 'changepoint'")
    if config.data.part not in ("val", "test"):
        raise ValueError("data.part must be 'val' or 'test'")
    method = method_name(config.algorithm)
    candidates = list(candidate_configs(config.algorithm, config.kwargs))
    dataset = instantiate(config.data)
    directory, label = output_directory(config), dataset_label(config)

    if mode == "stationary":
        rows = calibrate(candidates, dataset)
    else:
        label = f"{label}_{config.data.part}"
        path = config.runner.thresholds_csv_path
        if path:
            table = load_thresholds(path, method)
            thresholds = [find_threshold(table, parameters) for parameters, _ in candidates]
        else:
            thresholds = [row["threshold"] for row in calibrate(candidates, dataset)]
        rows, paths = evaluate(candidates, dataset, thresholds)
        plot_statistics(paths, dataset, f"{LABELS[method]}, {label}",
                        directory / f"{mode}_{method}_{label}.png")

    filename = directory / f"{mode}_{method}_{label}_ths.csv"
    pd.DataFrame(rows).to_csv(filename, index=False)
    print(f"Results saved to: {filename}")


if __name__ == "__main__":
    main()
