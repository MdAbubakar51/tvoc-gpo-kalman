# tvoc-gpo-kalman

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21590029.svg)](https://doi.org/10.5281/zenodo.21590029)

Python code for selecting the smoothing gain of a scalar random-walk Kalman filter for
low-cost indoor TVOC readings (Sensirion SGP30) by Gaussian Process Optimization (GPO).
The analysis script tunes the filter offline on a 15.6-day record from a published dataset,
compares it with baseline filters and reproduces the dataset-derived results of the associated
journal article; the deployment script runs the tuned filter, a candidate-excursion detector
and a live dashboard on a Raspberry Pi 5.

## Repository contents

| Path | Purpose |
|---|---|
| `analysis/tvoc_gpo_kalman_analysis.py` | Offline analysis: GPO tuning, baselines, validation, figures and tables |
| `deployment/tvoc_edge_deployment.py` | Real-time filter, candidate-excursion detection, CSV log and Dash dashboard (Raspberry Pi 5) |
| `deployment/kf_timing.py` | Times the arithmetic of one Kalman update (mean over 200,000 synthetic readings) |
| `deployment/requirements-edge.txt` | Python packages for the Raspberry Pi |
| `requirements.txt` | Pinned Python packages for the analysis |
| `reference_output/analysis_log.txt` | Console output of the reference run, for checking a reproduction |
| `data/README.md` | How to obtain the input data |
| `CITATION.cff`, `CHANGELOG.md`, `LICENSE` | Citation metadata, release notes, licence |

## Requirements

- Analysis: Python 3.13 (version of the reference run) and the pinned versions in
  `requirements.txt` (numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib).
- Deployment: Raspberry Pi OS (Bookworm), Python 3.11 or later, packages in
  `deployment/requirements-edge.txt`.

## Data

The input data are published separately under CC BY 4.0 on Mendeley Data:
<https://doi.org/10.17632/b5jvs7kykn.2>. Download `Research_Subsets/TVOC_Filtering_Subset.csv`
and place it in `data/` (details in [data/README.md](data/README.md)).

## Reproducing the analysis

```bash
pip install -r requirements.txt
python analysis/tvoc_gpo_kalman_analysis.py --data data/TVOC_Filtering_Subset.csv --out outputs/
```

`--data` and `--out` default to the values shown. A run takes about 2–10 min, depending on the
machine. Written to `outputs/`:

- figures `Fig02`–`Fig09` and `FigS1`–`FigS3` (PNG at 300 dpi and PDF);
- `Table1_daily_summary.csv`, `Table1_daily_summary_numeric.csv`,
  `Table3_fold_level_differences.csv`, `TableS1_numerical_safeguards.csv`,
  `TableS5_ratio_only_cv.csv`, `TableS8_objective_sensitivity.csv`;
- `results_summary.json` (key results in machine-readable form).

The other tables are printed to the console. The script is divided into sections S01–S41;
where applicable, section headers name the corresponding article section, table or figure.
Random elements use fixed seeds (`SEED = 42`; 0 for the fold bootstrap; 1 for the point jitter
in Fig. 4), so the console output matches `reference_output/analysis_log.txt` except for
wall-clock timings.

## Raspberry Pi deployment

Hardware: Raspberry Pi 5, Sensirion SGP30 breakout and Bosch BME688 breakout (temperature and
humidity, logged as covariates; the filter itself uses only the SGP30, so the script keeps running
if the BME688 is not found). Both sensors share the I²C bus: 3.3 V (pin 1), GND (pin 6),
SDA (GPIO 2, pin 3), SCL (GPIO 3, pin 5). Enable I²C with `sudo raspi-config`
(Interface Options → I2C).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r deployment/requirements-edge.txt
python deployment/tvoc_edge_deployment.py
```

Open `http://<pi-address>:8053`. The SGP30 is queried every second; every fifth reading (5 s)
is filtered and appended to `tvoc_realtime_log.csv`. The SGP30 baseline is saved to
`sgp30_baseline.json` every minute once it is valid (after 12 h on a fresh start, as Sensirion
recommends) and is restored at start-up if it is at most 7 days old. User settings (host, port, file names,
BME688 address, humidity compensation, excursion threshold, dashboard subtitle) are at the top
of the script. Humidity compensation is off by default because the data used to tune the filter
were recorded without it, and enabling it changes the SGP30 output.
`python deployment/kf_timing.py` prints the mean time per filter update in microseconds.

## Citation

If you use this software, please cite it using the metadata in [CITATION.cff](CITATION.cff)
(Zenodo concept DOI [10.5281/zenodo.21590029](https://doi.org/10.5281/zenodo.21590029), which
resolves to the latest version). Please also cite the dataset:
[10.17632/b5jvs7kykn.2](https://doi.org/10.17632/b5jvs7kykn.2).

## License

Code: MIT (see [LICENSE](LICENSE)). The dataset is not part of this repository and is licensed
separately under CC BY 4.0.
