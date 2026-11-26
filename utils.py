"""Method names, hyperparameter grids and threshold files."""

import itertools
from pathlib import Path

from hydra.core.hydra_config import HydraConfig
import numpy as np
from omegaconf import OmegaConf
import pandas as pd

METHODS = {"SET": "set", "FLH": "flh", "FALCON": "falcon", "KLIEP": "kliep", "Mstatistic": "mstat"}
LABELS = {"set": "SET", "flh": "FLH", "falcon": "FALCON", "kliep": "KLIEP", "mstat": "M-statistic"}

_EW_PARAMETERS = {"alpha": "alpha", "lambda": "ew_params.lambda_", "eta": "ew_params.eta",
                  "gamma": "ew_params.gamma", "degree": "ew_params.basis.degree"}
# Parameter name in grids and CSV files -> path in the algorithm config.
PARAMETER_PATHS = {
    "set": _EW_PARAMETERS,
    "flh": _EW_PARAMETERS,
    "falcon": {k: k for k in ("p", "beta", "design", "R", "t_min", "n_out_min", "delta_max")},
    "kliep": {k: k for k in ("window_size", "sigma", "n_centers", "center_seed")},
    "mstat": {k: k for k in ("window_size", "sigma")},
}


def method_name(algorithm):
    return METHODS[algorithm["_target_"].rsplit(".", 1)[-1]]


def candidate_configs(algorithm, kwargs):
    """Yield (all parameters, resolved algorithm config) for every grid point.

    ``kwargs[method]`` maps ``<parameter>_list`` to candidate values. Parameters
    without a list keep their value from the algorithm config.
    """
    base = OmegaConf.to_container(algorithm, resolve=True)
    name = method_name(base)
    paths = PARAMETER_PATHS[name]
    if kwargs is None or name not in kwargs:
        raise ValueError(f"The selected kwargs config has no section '{name}'")
    grid = {key: list(values) for key, values in kwargs[name].items()}
    unknown = set(grid) - {f"{p}_list" for p in paths}
    if unknown:
        raise ValueError(f"Unknown grid keys for {name}: {sorted(unknown)}")
    if any(not values for values in grid.values()):
        raise ValueError(f"Empty grid for {name}")
    axes = [grid.get(f"{p}_list", [OmegaConf.select(OmegaConf.create(base), path)])
            for p, path in paths.items()]
    for values in itertools.product(*axes):
        config = OmegaConf.create(base)
        for path, value in zip(paths.values(), values):
            OmegaConf.update(config, path, value)
        yield dict(zip(paths, values)), OmegaConf.to_container(config)


def load_thresholds(path, name):
    """Read a calibration CSV; every parameter and the threshold must be present."""
    table = pd.read_csv(path, float_precision="round_trip")
    missing = {*PARAMETER_PATHS[name], "threshold"} - set(table.columns)
    if missing:
        raise ValueError(f"{path} has no columns {sorted(missing)}; rerun calibration")
    return table


def find_threshold(table, parameters):
    """Threshold of the unique row with exactly these parameters."""
    mask = np.ones(len(table), dtype=bool)
    for key, value in parameters.items():
        column = table[key]
        if value is None:
            mask &= column.isna().to_numpy()
        elif isinstance(value, str):
            mask &= (column == value).to_numpy()
        else:
            mask &= np.isclose(pd.to_numeric(column), float(value), rtol=1e-12, atol=0)
    if mask.sum() != 1:
        raise ValueError(f"Expected one calibrated threshold for {parameters}, found {mask.sum()}")
    return float(table.loc[mask, "threshold"].iloc[0])


def dataset_label(config):
    """Data set name used in file names, e.g. wisdm, censrec_snr20."""
    if config.runner.get("dataset_name"):
        return config.runner.dataset_name
    label = HydraConfig.get().runtime.choices["data"]
    return f"{label}_{config.data.data_part}" if "data_part" in config.data else label


def output_directory(config):
    path = Path(config.runner.save_path)
    path.mkdir(parents=True, exist_ok=True)
    return path
