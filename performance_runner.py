"""Compare all methods on the first sequence of a synthetic data set (Fig. 1)."""

from pathlib import Path

import hydra
from hydra.utils import instantiate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from metrics import summarize_crossings
from run_procedure import compute_statistic, tune_threshold
from utils import (LABELS, candidate_configs, dataset_label, find_threshold, load_thresholds,
                   output_directory)

COLORS = {"set": "r", "flh": "b", "falcon": "g", "kliep": "m", "mstat": "c"}


@hydra.main(version_base=None, config_path="configs", config_name="run_for_plot")
def main(config):
    dataset = instantiate(config.data)
    if dataset.type != "independent":
        raise ValueError("This plot requires independent single-change sequences")
    data, cp = dataset.get_data_cp()[0], dataset.get_cps()[0]
    label, directory = dataset_label(config), output_directory(config)
    times = np.arange(1, len(data) + 1)

    fig, ax = plt.subplots(2, 1, figsize=(15, 7))
    ax[0].plot(times, data)
    ax[0].set_title("Time series", fontsize=24)
    ax[0].set_ylabel("Signal", fontsize=16)
    rows = []
    for name, algorithm_config in config.instances.items():
        (parameters, algorithm), *others = candidate_configs(algorithm_config, config.kwargs)
        if others:
            raise ValueError(f"{name}: select a single configuration for the plot")
        if config.runner.thresholds_dir:
            path = Path(config.runner.thresholds_dir) / f"stationary_{name}_{label}_ths.csv"
            threshold = find_threshold(load_thresholds(path, name), parameters)
        else:
            threshold = tune_threshold(algorithm, dataset.get_data_stat())
        values, _ = compute_statistic(algorithm, data)
        _, (run,) = summarize_crossings([values], threshold, [cp])
        run.pop("run")
        rows.append({"method": name, "threshold": threshold, **run})
        scale = np.nanmax(values) if np.nanmax(values) > 0 else 1.0
        ax[1].plot(times, values / scale, label=LABELS[name], color=COLORS[name])
        if run["alarm_time"] is not None:
            t = run["alarm_time"]
            ax[1].plot([t], [values[t - 1] / scale], "o", color=COLORS[name])
        print(rows[-1], flush=True)

    ax[1].set_title("Test statistic", fontsize=24)
    ax[1].set_ylabel("Statistic", fontsize=16)
    for axis in ax:
        axis.set_xlabel("Time", fontsize=16)
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.axvline(cp + 0.5, c="black", ls=":", label="True change point")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(directory / f"changepoint_all_{label}.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(directory / f"changepoint_all_{label}.csv", index=False)
    print(f"Results saved to: {directory}")


if __name__ == "__main__":
    main()
