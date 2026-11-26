# Score-based Expert Tracking (SET)

Code for the paper **"Score-based Change Point Detection via Tracking the Best of Infinitely Many Experts"** by Anna Markovich and Nikita Puchkin ([arXiv:2408.14073](https://arxiv.org/abs/2408.14073)).

SET is an online change point detector. Each observation defines a quadratic score-matching loss, which needs no density normalizing constants. The test statistic is the cumulative loss of an exponentially weighted average (EW) forecaster minus that of a fixed share (FS) forecaster over the continuous expert class R^d. An alarm is raised when the statistic first exceeds a threshold.

The repository contains SET, four competing detectors (FLH, FALCON, KLIEP, M-statistic), the data sets, the configurations of all experiments, and the plotting scripts.

## Installation

Python 3.11 or newer (tested with 3.13):

```bash
git clone https://github.com/lipperr/score_based_change_point_detection.git
cd score_based_change_point_detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests   # optional check, a few seconds
```

Run all commands from the repository root.

## Repository structure

```
algorithms/             SET, its EW forecaster and polynomial basis (ew.py), and the four competitors
datasets/               data generation, loading and preprocessing
data/                   raw real-world data
configs/
  run.yaml              main config (runner.py, display_data.py)
  run_for_plot.yaml     config of performance_runner.py
  algorithm/            default settings of each method
  data/                 data set settings
  kwargs/               hyperparameters: selected values per experiment, initial grids (table8)
runner.py               calibration and evaluation of one method on one data set
performance_runner.py   all methods on one sequence (Fig. 1)
plot_mixture.py         mixture densities (Fig. 2)
display_data.py         preprocessed data sets (Figs. 3-5)
run_procedure.py        calibration and detection, including restarts
metrics.py              false alarms, missed changes, detection delays
utils.py                hyperparameter grids, threshold files, file names
tests/                  unit tests
results/                saved results (see the status note above)
```

## Workflow

1. **Calibrate.** `stationary` mode runs the detector on data without changes and stores the maximum statistic as the threshold of each configuration:

   ```bash
   python runner.py data=gaussian_1dmean kwargs=exp1 algorithm=set
   # -> results/reproduced/stationary_set_gaussian_1dmean_ths.csv
   ```

2. **Validate.** `changepoint` mode with `data.part=val` evaluates the configurations with these thresholds:

   ```bash
   python runner.py data=gaussian_1dmean kwargs=exp1 algorithm=set \
     runner.mode=changepoint data.part=val \
     runner.thresholds_csv_path=results/reproduced/stationary_set_gaussian_1dmean_ths.csv
   ```

3. **Test.** The same command with `data.part=test`, for the selected configuration only.

If `runner.thresholds_csv_path` is given, it must contain exactly one row with the same parameters for every evaluated configuration; otherwise the run stops with an error. If it is omitted, thresholds are calibrated on the fly, with the same result.

`algorithm` is one of `set`, `flh`, `falcon`, `kliep`, `mstat`.

## Reproducing the experiments

This loop calibrates and tests all five methods, using the configurations selected in the paper:

```bash
DATA="data=gaussian_1dmean kwargs=exp1"   # choose a row of the table below
LABEL=gaussian_1dmean
for m in set flh falcon kliep mstat; do
  python runner.py $(echo $DATA) algorithm=$m
  python runner.py $(echo $DATA) algorithm=$m runner.mode=changepoint data.part=test \
    runner.thresholds_csv_path=results/reproduced/stationary_${m}_${LABEL}_ths.csv
done
```

| Paper | `DATA` | `LABEL` |
|---|---|---|
| Tables 1-2, Example 1 | `data=gaussian_1dmean kwargs=exp1` | `gaussian_1dmean` |
| Tables 1-2, Example 2 | `data=gaussian_1dstd kwargs=exp2` | `gaussian_1dstd` |
| Tables 1-2, Example 3 | `data=gaussian_3dmean kwargs=exp3` | `gaussian_3dmean` |
| Tables 1-2, Example 4 | `data=gaussian_3dstd kwargs=exp4` | `gaussian_3dstd` |
| Table 3, Gaussian mixture | `data=mixture_shape kwargs=mixture_shape` | `mixture_shape` |
| Table 4, WISDM | `data=wisdm kwargs=wisdm` | `wisdm` |
| Tables 5-6, clean | `data=censrec data.data_part=clean kwargs=censrec_clean` | `censrec_clean` |
| Tables 5-6, SNR 20 | `data=censrec data.data_part=snr20 kwargs=censrec_snr20` | `censrec_snr20` |
| Tables 5-6, SNR 15 | `data=censrec data.data_part=snr15 kwargs=censrec_snr15` | `censrec_snr15` |
| Table 7, Occupancy | `data=occupancy kwargs=occupancy` | `occupancy` |

Other items:

| Paper | Command |
|---|---|
| Fig. 1 | `python performance_runner.py` |
| Fig. 2 | `python plot_mixture.py --no-components --output results/reproduced/mixture_density.png` |
| Fig. 3 | `python display_data.py data=wisdm` |
| Fig. 4 | `python display_data.py data=censrec data.data_part=snr20` |
| Fig. 5 | `python display_data.py data=occupancy` |
| Section IV-C, degree-2 basis (16 SET configurations) | `python runner.py data=mixture_shape kwargs=mixture_degree2 runner.mode=changepoint data.part=val` |
| Table 8, initial grids | `kwargs=table8`, narrowed as below |

The full Table 8 grids are large. Narrow them on the command line, quoting the lists:

```bash
python runner.py data=wisdm algorithm=mstat kwargs=table8 \
  'kwargs.mstat.window_size_list=[30,50]' 'kwargs.mstat.sigma_list=[1,2,2.5]'
```

With `kwargs=table8`, add `algorithm.design=multivariate` for FALCON on multivariate data, and `algorithm.ew_params.basis.degree=4` for SET and FLH on mixtures.

## Output

Files are written to `runner.save_path` (default `results/reproduced/`).

| File | Content |
|---|---|
| `stationary_<method>_<label>_ths.csv` | parameters, `threshold` |
| `changepoint_<method>_<label>_<part>_ths.csv` | parameters, `threshold`, `detected`, `FA`, `ND`, `DD_mean`, `DD_std` |
| `changepoint_<method>_<label>_<part>.png` | test statistics; dotted lines mark the true changes |

`FA`: false alarms; `ND`: missed changes; `DD_mean`, `DD_std`: mean and population standard deviation of the delays of detected changes. An alarm time is the number of observations consumed, so an alarm at the first post-change observation has delay 1.

- **Independent sequences** (Gaussian, mixture, CENSREC-1-C): the first threshold crossing of each sequence counts.
- **WISDM**: after an alarm the detector restarts on the observations that follow it. A change is matched to the first alarm after it and not after the next change; other alarms are false.
- **Occupancy**: same restarts; alarms are matched sequentially with tolerance `min_diff=10` (zero delay within the tolerance).

## Methods and parameters

| Method | Class | Grid parameters (`<name>_list`) |
|---|---|---|
| SET | `algorithms.set.SET` | `alpha`: share parameter; `lambda`: prior precision; `eta`: learning rate; `gamma`: loss regularization; `degree`: polynomial degree of the basis |
| FLH | `algorithms.flh.FLH` | as SET, but `alpha` is the learning rate of the expert weights |
| FALCON | `algorithms.fast_contrastive_change_point.FALCON` | `p`: number of Hermite functions (with the constant); `beta`: online optimization parameter; `design`: `hermite` (univariate) or `multivariate` (linear, ignores `p`); `R`: parameter radius; `t_min`: warm-up; `n_out_min`: excluded boundary length; `delta_max`: range of candidate change points |
| KLIEP | `algorithms.kliep.KLIEP` | `window_size`: ws; `sigma`: kernel bandwidth b; `n_centers`: K (`null`: all window points); `center_seed` |
| M-statistic | `algorithms.m_statistic.Mstatistic` | `window_size`: ws; `sigma`: kernel bandwidth b |

Parameters without a list keep the value from `configs/algorithm/`. All combinations of the lists are run. SET and FLH cost O(d^3 T^2) time for an uninterrupted run of length T.

KLIEP uses the SCS solver with tolerance 1e-2, and some alarms are sensitive to solver accuracy and version. Occasionally its optimization fails on post-change windows; such undefined values count as no crossing, and a warning is printed. An undefined calibration value rejects the configuration.

## Data

| Data set | Source | Preprocessing (in `datasets/`) |
|---|---|---|
| Gaussian, mixtures | generated; independent calibration, validation and test banks | none |
| WISDM | [Smartphone and Smartwatch Activity and Biometrics Dataset](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) (Weiss et al., 2019) | averages over blocks of 20 observations; each axis is divided by its maximum over the four calibration segments |
| CENSREC-1-C | [Speech Resources Consortium, NII](http://research.nii.ac.jp/src/en/CENSREC-1-C.html) | standardization; averages over blocks of 10; ten segments with one change each (4 validation, 6 test) |
| Occupancy | [UCI Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection), annotations from [TCPD](https://github.com/alan-turing-institute/TCPD) (van den Burg and Williams) | every 16th observation; log(1 + abs(x[t+1] - x[t]) / abs(x[t+1] + 1)); first 10 rows set to zero; division by the calibration maxima (constant 10 for the third coordinate) |

Occupancy change points are annotations supported by at least two annotators after merging locations up to 2 apart, plus a manually added change at 325. `data/occupancy/get_occupancy.py` comes from TCPD (copyright The Alan Turing Institute) and regenerates `occupancy.json`; it additionally needs `pip install clevercsv`.

The CENSREC-1-C recordings are **not included** in this repository. They come from the Speech Resources Consortium (SRC) of the National Institute of Informatics (NII): <http://research.nii.ac.jp/src/en/CENSREC-1-C.html>. According to the provider, the corpus is licensed **for research and development purposes only**. Download the data from NII-SRC and place the recordings in `data/CENSREC/` under these names:

```
data/CENSREC/MAH_clean.wav
data/CENSREC/MAH_snr20.wav
data/CENSREC/MAH_snr15.wav
```

The data are subject to the terms of their providers.

## Citation

```bibtex
@misc{markovich2024score,
  title         = {Score-based Change Point Detection via Tracking the Best of Infinitely Many Experts},
  author        = {Markovich, Anna and Puchkin, Nikita},
  year          = {2024},
  eprint        = {2408.14073},
  archivePrefix = {arXiv}
}
```

## References

- **FLH**: E. Hazan and C. Seshadhri, "Adaptive algorithms for online decision problems", ECCC Technical Report 07-088, 2007.
- **FALCON**: N. Puchkin, A. Goldman, K. Yakovlev, V. Dzis, U. Vinogradova, "Noise-contrastive online change point detection", 2026. Earlier version: [arXiv:2206.10143](https://arxiv.org/abs/2206.10143).
- **KLIEP**: M. Sugiyama, T. Suzuki, S. Nakajima, H. Kashima, P. von Bünau, M. Kawanabe, "Direct importance estimation for covariate shift adaptation", Annals of the Institute of Statistical Mathematics 60(4), 2008.
- **M-statistic**: S. Li, Y. Xie, H. Dai, L. Song, "M-statistic for kernel change-point detection", NeurIPS 28, 2015.
