# Final test: Gaussian mixtures (Table 3)

All methods are evaluated on the same ten test sequences (`test_bank.npz`): seed 20261016, a changes from 0.5 to 0.9, length 300, change point at 150. Thresholds were calibrated on separate stationary sequences and were not changed on the test data.

| Method | Parameters | Detected | False alarms | Missed | Mean delay |
|---|---|---|---|---|---|
| SET | degree 4, alpha 1e-5, lambda 1, eta 0.275, gamma 1.5 | 10 | 0 | 0 | 31.2 |
| FLH | degree 4, alpha 0.2, lambda 15, eta 0.02, gamma 0.1 | 7 | 0 | 3 | 70.4 |
| FALCON | Hermite, p 5, beta 4, R 10, t_min 20, n_out_min 10, delta_max 150 | 10 | 0 | 0 | 58.8 |
| KLIEP | window 64, sigma 4.5, n_centers 48, center_seed 0, SCS eps 1e-2 | 3 | 4 | 3 | 65.3 |
| M-statistic | window 64, sigma 0.35 | 8 | 1 | 1 | 40.0 |

SET and FLH use `PolyBasis` with a constant learning rate and no cross terms. Delays are averaged over detected changes.

KLIEP: this configuration gave the best main validation result at SCS tolerance 1e-2 (8 detected, 0 false alarms, 2 missed). It is sensitive to solver accuracy: at tolerance 1e-6 the validation result changes to 7 detected, 1 false alarm, 2 missed. The test uses 1e-2.

To reproduce the table, see the [main README](../../README.md#reproducing-the-experiments) (`data=mixture_shape kwargs=mixture_shape`).

## Files

- `summary.csv`: all methods.
- `<method>/test.json`, `test_runs.csv`, `test.png`, `statistics.npz`: results per method.
- `<method>/validation_snapshot.json`: the validation search from which the configuration was selected.
- `comparison.csv`, `manifest.json`, `<method>/selection.json`, `evaluation_source.py`: records of the original run. They refer to scripts, class names (`algorithms.fs.FS` is the former name of SET) and search folders that are not part of this repository.
