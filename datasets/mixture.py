"""Equal-mean, equal-variance Gaussian mixtures for a shape-change experiment."""

from numbers import Integral, Real

import numpy as np


class SymmetricGaussianMixture:
    """Generate X = a B + sqrt(1 - a**2) Z with independent B and Z.

    B is uniform on {-1, 1} and Z is standard normal, independently for
    each observation. Both regimes have population mean zero and variance
    one. ``cps`` is the number of pre-change observations, so the first
    post-change observation has array index ``cps``.

    Calibration, validation and test banks use separate spawned random
    streams. Selecting ``part`` changes only which bank ``get_data_cp``
    returns; it does not change any draws. No bank is normalized from its
    realized sample moments.
    """

    def __init__(
        self, a_pre=0.5, a_post=0.9, seed=20261016, runs=10,
        calibration_runs=10, calibration_size=150, size=300,
        cps=150, dim=1, part="val",
    ):
        for name, value in (("a_pre", a_pre), ("a_post", a_post)):
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not np.isfinite(value) or not 0 <= value < 1):
                raise ValueError(f"{name} must be a finite number in [0, 1)")

        for name, value in (
            ("runs", runs), ("calibration_runs", calibration_runs),
            ("calibration_size", calibration_size), ("size", size),
            ("cps", cps), ("dim", dim),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if dim != 1:
            raise ValueError("dim must be 1 for this univariate dataset")
        if cps >= size:
            raise ValueError("cps must be strictly between 0 and size")
        if not isinstance(part, str) or part not in ("val", "test"):
            raise ValueError("part must be 'val' or 'test'")

        self.type = "independent"
        self.name = "mixture_shape"
        self.dim = dim
        self.a_pre = a_pre
        self.a_post = a_post
        self.seed = seed
        self.runs = runs
        self.calibration_runs = calibration_runs
        self.calibration_size = calibration_size
        self.size = size
        self.part = part
        self.cps = np.full(runs, cps, dtype=int)

        calibration_seed, validation_seed, test_seed = np.random.SeedSequence(seed).spawn(3)
        self.data_stat = self._sample(
            np.random.default_rng(calibration_seed), a_pre,
            (calibration_runs, calibration_size, 1),
        )
        self.data_val = self._change_bank(np.random.default_rng(validation_seed), cps)
        self.data_test = self._change_bank(np.random.default_rng(test_seed), cps)
        self.data_cp = self.data_val if part == "val" else self.data_test

    @staticmethod
    def _sample(rng, a, shape):
        signs = 2 * rng.integers(0, 2, size=shape) - 1
        return a * signs + np.sqrt(1 - a * a) * rng.standard_normal(shape)

    def _change_bank(self, rng, cps):
        before = self._sample(rng, self.a_pre, (self.runs, cps, 1))
        after = self._sample(rng, self.a_post, (self.runs, self.size - cps, 1))
        return np.concatenate((before, after), axis=1)

    def get_data_stat(self):
        return self.data_stat

    def get_data_cp(self):
        return self.data_cp

    def get_cps(self):
        return self.cps

    def get_cps_plot(self):
        return (self.cps + self.size * np.arange(self.runs)).tolist()

    def display_data(self, save_path_plot="results/mixture_shape.png"):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(14, 3))
        ax.plot(self.data_cp[0])
        ax.axvline(self.cps[0], c='black', ls=':')
        fig.tight_layout()
        fig.savefig(save_path_plot)
        plt.close(fig)
