"""Gaussian sequences with a mean or variance change (Examples 1-4)."""

from collections.abc import Iterable

import matplotlib.pyplot as plt
import numpy as np


class Gaussian:
    """Independent calibration, validation and test banks.

    ``cps`` is the number of pre-change observations. ``part`` selects the bank
    returned by ``get_data_cp`` and does not change any random draws.
    """

    def __init__(self, mu=0.0, sigma=1.0, shift=2, shift_type="mean", seed=1, runs=10,
                 calibration_runs=10, calibration_size=150, cps=150, size=300, dim=1, part="val"):
        if part not in ("val", "test"):
            raise ValueError("part must be 'val' or 'test'")
        if shift_type not in ("mean", "std"):
            raise ValueError("shift_type must be 'mean' or 'std'")
        if not 0 < cps < size:
            raise ValueError("cps must be strictly between 0 and size")
        self.type = "independent"
        self.name = "gaussian"
        self.mu = mu
        self.sigma = sigma
        self.shift = shift
        self.shift_type = shift_type
        self.runs = runs
        self.cps = np.full(runs, cps, dtype=int)
        self.size = size
        self.dim = dim
        self.part = part

        streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
        self.data_stat = np.array([self.gen_data(streams[0], calibration_size)
                                   for _ in range(calibration_runs)])
        self.data_val = np.array([self.gen_data(streams[1], size, cps) for _ in range(runs)])
        self.data_test = np.array([self.gen_data(streams[2], size, cps) for _ in range(runs)])
        self.data_cp = self.data_val if part == "val" else self.data_test

    def gen_data(self, rng, size, tau=None):
        mu = self._as_array(self.mu, self.dim)
        std = self._as_array(self.sigma, self.dim)
        X = mu + std * rng.standard_normal((size, self.dim))
        if tau is not None:
            shift = self._as_array(self.shift, self.dim)
            if self.shift_type == "mean":
                X[tau:] += shift * std
            else:
                X[tau:] = mu + shift * (X[tau:] - mu)
        return X

    def _as_array(self, x, dim):
        if isinstance(x, Iterable):
            arr = np.array(x, dtype=float)
            assert arr.shape[0] == dim, f"Length of parameter must equal {dim}"
            return arr
        return np.full(dim, float(x))
    
    def get_data_stat(self):
        return self.data_stat

    def get_data_cp(self):
        return self.data_cp

    def get_cps(self):
        return self.cps
    
    def get_cps_plot(self):
        cps_for_plot = []
        ls = 0
        for i in range(self.runs):
            cps_for_plot.append(self.cps[i] + ls)
            ls += len(self.data_cp[i])
        return cps_for_plot
    
    def display_data(self, save_path_plot="results/gaussian.png"):
        fig, axes = plt.subplots(self.dim, 1, figsize=(14, 2.5 * self.dim), squeeze=False)
        for i, ax in enumerate(axes[:, 0]):
            ax.plot(self.data_cp[0, :, i])
            ax.axvline(self.cps[0], c='black', ls=':')
        fig.tight_layout()
        fig.savefig(save_path_plot)
        plt.close(fig)
