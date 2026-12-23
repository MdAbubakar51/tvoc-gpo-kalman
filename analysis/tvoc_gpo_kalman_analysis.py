"""
Offline analysis: GPO tuning of a scalar Kalman filter for SGP30 TVOC readings.

The script reproduces the dataset-derived numbers, tables and figures of the
associated article and its Supplementary Material from one file of the
published dataset:

  Dataset : Mendeley Data, https://doi.org/10.17632/b5jvs7kykn.2
            file Research_Subsets/TVOC_Filtering_Subset.csv

Usage
  python analysis/tvoc_gpo_kalman_analysis.py --data data/TVOC_Filtering_Subset.csv --out outputs/

Outputs (written to --out)
  Fig02 ... Fig09, FigS1 ... FigS3   figures (PNG 300 dpi and PDF)
  Table1_daily_summary.csv           Table 1 (formatted) and Table1_daily_summary_numeric.csv
  Table3_fold_level_differences.csv  Table 3
  TableS1_numerical_safeguards.csv   Supplementary Table S1
  TableS5_ratio_only_cv.csv          Supplementary Table S5
  TableS8_objective_sensitivity.csv  Supplementary Table S8
  results_summary.json               key results in machine-readable form
  The console output is the analysis log (see reference_output/analysis_log.txt).

Structure
  The script is divided into numbered sections (S01-S41). Where applicable,
  the section header names the article section, table or figure in brackets.

Reproducibility
  Random elements use fixed seeds (SEED = 42; 0 for the fold bootstrap in S10;
  1 for the point jitter of Fig. 4). Re-running gives identical numbers except
  wall-clock timings (Sec. 5.1, Table 2), which depend on the machine.
"""

# ── S01. Setup ───────────────────────────────────────────────────────────────

import argparse
import json
import os
import time
import warnings
from itertools import product

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from scipy import stats
from scipy.stats import chi2
from scipy.signal import welch
from scipy.optimize import minimize_scalar
from scipy.integrate import trapezoid
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.stattools import pacf
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family'     : 'serif',
    'font.size'       : 13,
    'axes.spines.top' : False,
    'axes.spines.right': False,
    'axes.grid'       : True,
    'grid.alpha'      : 0.22,
    'figure.dpi'      : 150,
    'axes.linewidth'  : 1.5,
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'xtick.major.size': 6,
    'ytick.major.size': 6,
    'xtick.labelsize' : 12,
    'ytick.labelsize' : 12,
    'lines.linewidth' : 2.0,
    'legend.fontsize' : 11,
    'legend.framealpha': 0.9,
    'axes.titlesize'  : 13,
    'axes.labelsize'  : 13,
    'axes.titlepad'   : 8,
})

_parser = argparse.ArgumentParser(description='TVOC GPO-Kalman analysis')
_parser.add_argument('--data', default='data/TVOC_Filtering_Subset.csv',
                     help='path to TVOC_Filtering_Subset.csv')
_parser.add_argument('--out', default='outputs/', help='output folder')
_args, _ = _parser.parse_known_args()

DATA_PATH = _args.data
OUT_PATH  = os.path.join(_args.out, '')
os.makedirs(OUT_PATH, exist_ok=True)
SEED      = 42

COL = {
    'gpo'  : '#C0392B',
    'heur' : '#2980B9',
    'ar1'  : '#27AE60',
    'adap' : '#8E44AD',
    'ma'   : '#E67E22',
    'es'   : '#7F8C8D',
    'raw'  : '#CCCCCC',
}

# Key results, written to results_summary.json in S41
RESULTS = {}

print('Setup complete')
print(f'  Data    : {DATA_PATH}')
print(f'  Outputs : {OUT_PATH}')
print(f'  Seed    : {SEED}')


# ── S02. Data loading and preprocessing  [Sec. 3.2] ─────────────────────────
#
# SGP30 TVOC: 5-s logging, output range 0-60,000 ppb. Only readings at the
# 60,000 ppb firmware ceiling are treated as invalid and forward-filled;
# readings below the ceiling are kept.

df = pd.read_csv(DATA_PATH, low_memory=False)
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df = df.sort_values('Timestamp').reset_index(drop=True)

USE_COLS = ['Timestamp', 'TVOC (ppb)', 'eCO2 (ppm)', 'Temperature (C)', 'Humidity (%)']
df = df[USE_COLS].copy()

# Remove boot-sequence rows (Temperature missing = sensor not ready)
df = df.dropna(subset=['Temperature (C)']).reset_index(drop=True)

# Ceiling handling: only the 60,000 ppb firmware ceiling is forward-filled
SAT_THRESHOLD = 60_000   # SGP30 firmware ceiling (ppb)
df['TVOC_raw'] = df['TVOC (ppb)'].copy()

n_at_ceiling = (df['TVOC (ppb)'] >= SAT_THRESHOLD).sum()
df.loc[df['TVOC (ppb)'] >= SAT_THRESHOLD, 'TVOC (ppb)'] = np.nan
df['TVOC (ppb)'] = df['TVOC (ppb)'].ffill()

# Number of readings at or above alternative thresholds
print('Saturation threshold sensitivity analysis:')
tvoc_raw_all = df['TVOC_raw'].values
for thresh in [10_000, 30_000, 60_000]:
    n_affected = (tvoc_raw_all >= thresh).sum()
    print(f'  Threshold {thresh:>6,} ppb: {n_affected:>5,} rows affected '
          f'({n_affected/len(tvoc_raw_all)*100:.3f}%)')
print(f'  Using threshold = {SAT_THRESHOLD:,} ppb (true firmware ceiling)')
print(f'  {n_at_ceiling:,} values at exactly 60,000 ppb are forward-filled.')
print('  Values 10,001-59,999 ppb are retained as valid readings.')

tvoc  = df['TVOC (ppb)'].values.astype(float)
eco2  = df['eCO2 (ppm)'].values.astype(float)
temp  = df['Temperature (C)'].values.astype(float)
humid = df['Humidity (%)'].values.astype(float)
ts    = pd.to_datetime(df['Timestamp'].values)
n     = len(tvoc)
fs    = 1 / 5  # Hz — native 5-second sampling rate

df['date']  = df['Timestamp'].dt.date
df['hour']  = df['Timestamp'].dt.hour
df['day_n'] = (df['Timestamp'] - df['Timestamp'].min()).dt.days + 1

print(f'\nRows              : {n:,}')
print(f'Firmware ceiling  : {n_at_ceiling:,} rows forward-filled (TVOC = 60,000 ppb)')
print(f'Date range        : {df["Timestamp"].min().date()} to {df["Timestamp"].max().date()}')
print(f'Duration          : {n*5/86400:.2f} days elapsed ({n:,} samples x 5 s)')
print(f'TVOC  mean={tvoc.mean():.1f} ppb  std={tvoc.std():.1f}  '
      f'range=[{tvoc.min():.0f}, {tvoc.max():.0f}]')
print(f'eCO2  mean={eco2.mean():.1f} ppm  std={eco2.std():.1f}')
print(f'Temp  mean={temp.mean():.1f} C    std={temp.std():.2f}')
print(f'RH    mean={humid.mean():.1f} %   std={humid.std():.2f}')

# Training / held-out split: GPO tuning on Days 1-3, fixed-parameter evaluation
# on Days 4-16. Cross-validation (S09) evaluates the tuning procedure itself.

TRAIN_DAYS   = 3
train_mask   = df['day_n'] <= TRAIN_DAYS
holdout_mask = df['day_n'] >  TRAIN_DAYS

N_TRAIN   = train_mask.sum()
N_HOLDOUT = holdout_mask.sum()

tvoc_train    = tvoc[train_mask]
tvoc_holdout  = tvoc[holdout_mask]
eco2_holdout  = eco2[holdout_mask]
temp_holdout  = temp[holdout_mask]
humid_holdout = humid[holdout_mask]

print('\nTrain/holdout split:')
print(f'  Training   (Days 1-{TRAIN_DAYS}): {N_TRAIN:,} samples '
      f'({N_TRAIN/17280:.1f} days)')
print(f'  Held-out   (Days {TRAIN_DAYS+1}-16): {N_HOLDOUT:,} samples '
      f'({N_HOLDOUT/17280:.1f} days)')


# ── S03. Exploratory statistics  [Sec. 3.2, 4.1] ─────────────────────────────

daily_raw = df.groupby('day_n').agg(
    N         = ('TVOC (ppb)', 'count'),
    TVOC_mean = ('TVOC (ppb)', 'mean'),
    TVOC_std  = ('TVOC (ppb)', 'std'),
    TVOC_p95  = ('TVOC (ppb)', lambda x: np.percentile(x, 95)),
    eCO2_mean = ('eCO2 (ppm)', 'mean'),
    Temp_mean = ('Temperature (C)', 'mean'),
    RH_mean   = ('Humidity (%)', 'mean'),
).reset_index()

print('Daily TVOC Statistics:')
print(f"  {'Day':>4} {'N':>7} {'Mean':>8} {'Std':>8} {'P95':>8} "
      f"{'eCO2':>7} {'Temp':>6} {'RH':>6}")
print('  ' + '-' * 60)
for _, r in daily_raw.iterrows():
    print(f"  {int(r['day_n']):>4} {int(r['N']):>7,} {r['TVOC_mean']:>8.1f} "
          f"{r['TVOC_std']:>8.1f} {r['TVOC_p95']:>8.1f} "
          f"{r['eCO2_mean']:>7.1f} {r['Temp_mean']:>6.1f} {r['RH_mean']:>6.1f}")

# ACF at native 5-second rate
acf_lag1 = np.corrcoef(tvoc[:-1], tvoc[1:])[0, 1]
acf_lag12 = np.corrcoef(tvoc[:-12], tvoc[12:])[0, 1]
print('\nAutocorrelation (native 5s rate):')
print(f'  Lag-1 (5s)  ACF = {acf_lag1:.4f}  (near 1.0 — supports random-walk model)')
print(f'  Lag-12 (60s) ACF = {acf_lag12:.4f}')
print('EDA complete')


# ── S04. Filter implementations  [Sec. 4.2-4.4] ──────────────────────────────
#
# At steady state the scalar random-walk Kalman filter is exponential smoothing
# with alpha = K_ss.

def kalman_rw(z, Q, R, P0=None):
    """Random-walk Kalman filter: x_t = x_{t-1} + w_t, y_t = x_t + v_t.

    P0 is the initial state variance (default R). Returns the filtered estimates.
    """
    P0 = R if P0 is None else float(P0)
    x, P = float(z[0]), P0
    out  = []
    for y in z:
        P += Q
        K  = P / (P + R)
        x += K * (y - x)
        P  = (1 - K) * P
        out.append(x)
    return np.array(out)


def kalman_ar1(z, Q, R, phi=None, mu=None):
    """AR(1) state-space Kalman filter with intercept.

    State: x_t = mu*(1-phi) + phi*x_{t-1} + w_t. If phi is not given, phi and mu
    are fitted with AutoReg; if only mu is missing, mu = mean(z).
    """
    if phi is None:
        ar_model = AutoReg(z, lags=1, trend='c').fit()
        phi = float(ar_model.params[1])
        mu  = float(ar_model.params[0] / (1 - phi + 1e-9))
    elif mu is None:
        mu = float(np.mean(z))
    x, P = float(z[0]), 1.0
    out  = []
    for y in z:
        x_pred = mu * (1 - phi) + phi * x
        P_pred = phi**2 * P + Q
        K      = P_pred / (P_pred + R)
        x      = x_pred + K * (y - x_pred)
        P      = (1 - K) * P_pred
        out.append(x)
    return np.array(out)


def kalman_adaptive(z, Q_init, R_init, window=100):
    """Innovation-adaptive Kalman filter (Mehra, 1970): Q fixed, R re-estimated
    from the mean squared innovation over the last `window` samples."""
    x, P, Q, R = float(z[0]), 1.0, Q_init, R_init
    out, innov_buf = [], []
    for i, y in enumerate(z):
        P  += Q
        K   = P / (P + R)
        inn = y - x
        x  += K * inn
        P   = (1 - K) * P
        innov_buf.append(inn)
        if i >= window:
            S = np.mean(np.array(innov_buf[-window:])**2)
            R = max(S - P, 0.01)
        out.append(x)
    return np.array(out)


def moving_average(z, w=60):
    """Centered rolling mean — non-causal, offline baseline only."""
    return pd.Series(z).rolling(w, center=True, min_periods=1).mean().values


def exp_smooth(z, alpha=0.05):
    """Exponential smoothing (causal); equals the steady-state random-walk KF."""
    out = [float(z[0])]
    for y in z[1:]:
        out.append(alpha * y + (1 - alpha) * out[-1])
    return np.array(out)


def local_trend(z, w=360):
    """Centered rolling median (w=360: 30 min). Non-causal offline reference trend
    used by the objective."""
    return (pd.Series(z)
            .rolling(w, center=True, min_periods=w // 4)
            .median().ffill().bfill().values)


print('Filter functions defined.')
print('  Note: kalman_rw = exp_smooth at steady state (alpha=K_ss)')


# ── S05. GPO tuning on the training segment (Days 1-3)  [Sec. 4.5, Eqs. 8-10] ──
#
# Objective (Eq. 8): J = 0.5 * roughness ratio + 0.5 * fidelity ratio, evaluated
# on Days 1-3 Winsorized at GPO_CAP, at the deployed 5-s interval. GP surrogate
# with an RBF kernel (Eq. 9) and expected-improvement acquisition (Eq. 10).
# K_ss depends only on Q/R, so (Q*, R*) is one point on a ridge of pairs that
# give the same gain. The selected (Q*, R*) is applied to the uncapped signal.

GPO_CAP     = 10_000                    # Winsorization cap inside the objective (ppb)
SUBSAMPLE   = 1                         # 1 = tune at the deployed 5-s interval
DEPLOY_DT_S = 5                         # deployed sampling interval (s)
TUNING_DT_S = DEPLOY_DT_S * SUBSAMPLE   # sampling interval of the tuning objective (s)
LOG_BOUNDS  = [[-5.0, 2.0], [0.0, 4.0]] # log10 search bounds for [Q, R]


def steady_state_gain(Q, R, n_iter=20000):
    """Steady-state gain of the scalar random-walk KF by running the Riccati recursion."""
    P = float(R)
    K = 0.0
    for _ in range(n_iter):
        Pp = P + Q
        K = Pp / (Pp + R)
        P = (1 - K) * Pp
    return K, P          # (K_ss, posterior variance P_ss)


def filter_objective(z, Q, R, trend):
    """Balanced objective (Eq. 8) of the random-walk KF output. Lower = better."""
    f         = kalman_rw(z, Q, R)
    raw_rough = np.mean(np.diff(z)**2) + 1e-9
    raw_fidel = np.mean((z - trend)**2) + 1e-9
    roughness = np.mean(np.diff(f)**2) / raw_rough
    fidelity  = np.mean((f - trend)**2) / raw_fidel
    return 0.5 * roughness + 0.5 * fidelity


def gp_optimize(z, trend, n_init=15, n_iter=45, seed=SEED, verbose=True,
                gpo_cap=GPO_CAP, subsample=SUBSAMPLE, log_bounds=None):
    """GP Bayesian optimization of filter_objective over log10(Q), log10(R).

    Parameters
    ----------
    z          : training signal (ceiling readings forward-filled)
    trend      : rolling-median reference trend for z
    gpo_cap    : Winsorization cap applied to z inside the objective (ppb)
    subsample  : use every Nth sample in the objective (1 = deployed 5-s interval)
    log_bounds : log10 bounds [[Q_lo, Q_hi], [R_lo, R_hi]]; default LOG_BOUNDS

    Returns Q*, R*, evaluated points, objective values and the fitted GP.
    """
    rng        = np.random.RandomState(seed)
    log_bounds = np.array(LOG_BOUNDS if log_bounds is None else log_bounds, dtype=float)

    z_obj     = np.clip(z, 0, gpo_cap)[::subsample]
    trend_obj = trend[::subsample]

    # n_init random initial points, then n_iter expected-improvement steps
    X_obs = np.column_stack([
        rng.uniform(log_bounds[0, 0], log_bounds[0, 1], n_init),
        rng.uniform(log_bounds[1, 0], log_bounds[1, 1], n_init),
    ])

    y_obs = np.array([filter_objective(z_obj, 10**x[0], 10**x[1], trend_obj)
                      for x in X_obs])

    kernel = C(1.0, (1e-2, 1e2)) * RBF([1.0, 1.0], (1e-2, 1e2))
    gp     = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                      normalize_y=True, alpha=1e-6, random_state=seed)

    best_x = X_obs[np.argmin(y_obs)].copy()
    best_y = float(y_obs.min())

    for _ in range(n_iter):
        gp.fit(X_obs, y_obs)
        g1 = np.linspace(log_bounds[0, 0], log_bounds[0, 1], 60)
        g2 = np.linspace(log_bounds[1, 0], log_bounds[1, 1], 60)
        G1, G2    = np.meshgrid(g1, g2)
        X_cand    = np.c_[G1.ravel(), G2.ravel()]
        mu, sigma = gp.predict(X_cand, return_std=True)
        z_score   = (best_y - mu) / (sigma + 1e-9)
        ei        = ((best_y - mu) * stats.norm.cdf(z_score)
                     + sigma * stats.norm.pdf(z_score))
        next_x = X_cand[np.argmax(ei)]
        next_y = filter_objective(z_obj, 10**next_x[0], 10**next_x[1], trend_obj)
        X_obs  = np.vstack([X_obs, next_x])
        y_obs  = np.append(y_obs, next_y)
        if next_y < best_y:
            best_y = next_y
            best_x = next_x.copy()

    Q_opt = 10**best_x[0]
    R_opt = 10**best_x[1]
    if verbose:
        print(f'  Q* = {Q_opt:.5f}   R* = {R_opt:.4f}   '
              f'R*/Q* = {R_opt/Q_opt:.1f}   obj* = {best_y:.5f}')
    return Q_opt, R_opt, X_obs, y_obs, gp


print(f'Running GPO on training segment (Days 1-{TRAIN_DAYS})...')
print(f'  Robust objective: Winsorized at {GPO_CAP:,} ppb, native {DEPLOY_DT_S}-s cadence (subsample factor {SUBSAMPLE})')
print('  K* will be applied to the full uncapped (60k ceiling) signal\n')

trend_train = local_trend(tvoc_train, w=360)

Q_opt, R_opt, X_gpo, y_gpo, _ = gp_optimize(
    tvoc_train, trend_train, n_init=15, n_iter=45, seed=SEED,
    gpo_cap=GPO_CAP, subsample=SUBSAMPLE
)

# Steady-state gain: iterate the Riccati recursion from P0 = R*
_P_ss = R_opt
for _ in range(10000):
    _P_prior = _P_ss + Q_opt
    _K_ss    = _P_prior / (_P_prior + R_opt)
    _P_ss    = (1 - _K_ss) * _P_prior

print('\nGPO complete (training segment):')
print(f'  Q*     = {Q_opt:.5f}')
print(f'  R*     = {R_opt:.4f}')
print(f'  R*/Q*  = {R_opt/Q_opt:.1f}  ← optimal ratio')
print(f'  obj*   = {y_gpo.min():.5f}')
print(f'  K_ss   = {_K_ss:.4f}  (steady-state gain = optimal smoothing coefficient)')
print(f'  P0     = R* = {R_opt:.4f}  (initialization at measurement noise level)')
print('\nIDENTIFIABILITY:')
print(f'  Only Q*/R* = {R_opt/Q_opt:.1f} is identified, not Q and R separately.')
print(f'  Any (c*Q*, c*R*) gives identical K_ss = {_K_ss:.4f} for c > 0.')
print('\nROBUST OBJECTIVE DESIGN SUMMARY:')
print(f'  GPO objective: Winsorized at {GPO_CAP:,} ppb, native {DEPLOY_DT_S}-s cadence')
print('  Rationale    : Extreme spikes (up to 60k ppb) inflate the roughness term')
print('                 without Winsorization, biasing GPO toward near-zero gain.')
print('  K* application: Full 60k-ceiling signal (all downstream analysis)')


# ── S06. Apply all filters  [Sec. 4.3, 4.4] ──────────────────────────────────

print('Applying filters to full dataset...')

# AR(1) phi and mu fitted on the training segment
ar_model_fit = AutoReg(tvoc_train, lags=1, trend='c').fit()
phi_ar1      = float(ar_model_fit.params[1])
mu_ar1       = float(ar_model_fit.params[0] / (1 - phi_ar1 + 1e-9))
print(f'  AR(1) least-squares fit: phi={phi_ar1:.4f}, mu={mu_ar1:.1f} ppb')

# Full-record filters (figures and candidate-excursion detection)
kf_opt      = kalman_rw(tvoc, Q_opt, R_opt, P0=R_opt)
kf_manual   = kalman_rw(tvoc, Q=0.1, R=2.0, P0=2.0)
kf_ar1      = kalman_ar1(tvoc, Q_opt, R_opt, phi=phi_ar1, mu=mu_ar1)
kf_adaptive = kalman_adaptive(tvoc, Q_opt, R_opt, window=100)
TREND_FULL  = local_trend(tvoc, w=360)

df['TVOC_filtered'] = kf_opt

# Held-out filters (Days 4-16), used for the performance metrics
kf_opt_h    = kalman_rw(tvoc_holdout, Q_opt, R_opt, P0=R_opt)
kf_manual_h = kalman_rw(tvoc_holdout, Q=0.1, R=2.0, P0=2.0)
kf_ar1_h    = kalman_ar1(tvoc_holdout, Q_opt, R_opt, phi=phi_ar1, mu=mu_ar1)
kf_adap_h   = kalman_adaptive(tvoc_holdout, Q_opt, R_opt, window=100)
ma_h        = moving_average(tvoc_holdout, w=60)
es_h        = exp_smooth(tvoc_holdout, alpha=0.05)
TREND_H     = local_trend(tvoc_holdout, w=360)

methods_h = {
    'Moving Avg'        : ma_h,
    'Exp. Smooth'       : es_h,
    'Kalman (Heuristic)': kf_manual_h,
    'Kalman AR(1)'      : kf_ar1_h,
    'Adaptive Kalman'   : kf_adap_h,
    'Kalman GPO'        : kf_opt_h,
}

print('All filters applied.')
print('  Main performance metrics will be reported on held-out period only')


# ── S07. Held-out signal-quality metrics  [Sec. 5.4, Table 4] ────────────────
#
# SNR gain (dB) = 20 log10(sigma_raw / sigma_filt) and NR (%) = 100 (sigma_raw -
# sigma_filt) / sigma_raw, with sigma = std of first differences (self-referenced).
# Residual-covariate p-values use n_eff = n (1 - rho1) / (1 + |rho1|), rho1 being
# the lag-1 autocorrelation of the residuals.

def sig_metrics(raw, filt, trend, temp_arr, humid_arr):
    """SNR, NR, trend correlation and residual-covariate correlations."""
    rn         = np.std(np.diff(raw))  + 1e-9
    fn         = np.std(np.diff(filt)) + 1e-9
    snr        = 20 * np.log10(rn / fn)
    nr         = (rn - fn) / rn * 100
    r_trend, _ = stats.pearsonr(filt, trend)
    innov      = raw - filt

    # Effective sample size correction for autocorrelated innovations
    rho1  = pd.Series(innov).autocorr(lag=1)
    if np.isfinite(rho1):
        n_eff = max(30, int(len(innov) * (1 - rho1) / (1 + abs(rho1) + 1e-9)))
    else:
        n_eff = len(innov)

    r_temp, _ = stats.pearsonr(innov, temp_arr)
    r_hum,  _ = stats.pearsonr(innov, humid_arr)

    def _pval_eff(r, neff):
        """Effective-n t-test p-value for Pearson r."""
        t = r * np.sqrt(max(neff - 2, 1)) / np.sqrt(max(1 - r**2, 1e-9))
        return float(2 * stats.t.sf(abs(t), df=max(neff - 2, 1)))

    p_temp = _pval_eff(r_temp, n_eff)
    p_hum  = _pval_eff(r_hum,  n_eff)

    return snr, nr, r_trend, r_temp, p_temp, r_hum, p_hum, n_eff


model_metrics = {}
print(f"  Metrics reported on HELD-OUT period (Days {TRAIN_DAYS+1}-16) only")
print(f"  {'Method':<25} {'SNR':>7} {'NR%':>6} {'R_tr':>7} "
      f"{'r(T)':>8} {'p(T)':>8} {'r(RH)':>7} {'p(RH)':>8} "
      f"{'n_eff':>7}  Env?")
print('  ' + '-' * 98)

for name, sig in methods_h.items():
    snr, nr, rt, rT, pT, rH, pH, neff = sig_metrics(
        tvoc_holdout, sig, TREND_H, temp_holdout, humid_holdout)
    model_metrics[name] = dict(SNR=snr, NR=nr, R_trend=rt,
                               r_temp=rT, p_temp=pT, r_hum=rH, p_hum=pH)
    ok = 'OK' if (pT >= 0.05 and pH >= 0.05) else 'ARTIFACT'
    print(f"  {name:<25} {snr:>7.2f} {nr:>6.1f} {rt:>7.4f} "
          f"{rT:>+8.4f} {pT:>8.4f} {rH:>+7.4f} {pH:>8.4f} "
          f"{neff:>7,}  {ok}")

print('\n  Effective n used for p-values (autocorrelation-corrected)')
print('  OK = non-significant linear correlation with covariates (p >= 0.05)')
print('  ARTIFACT = significant residual environmental structure (p < 0.05)')
print('  NOTE: Non-significant r does not exclude slow bias absorption.')


# ── S08. Auxiliary eCO2 consistency  [Sec. 4.6] ──────────────────────────────

eco2_h_norm = (eco2_holdout - eco2_holdout.mean()) / eco2_holdout.std()

print(f"  {'Method':<25} {'r(eCO2)':>10}  {'p-value':>12}  Note")
print('  ' + '-' * 65)

cross_sensor = {}
for name, sig in methods_h.items():
    sig_norm = (sig - sig.mean()) / (sig.std() + 1e-9)
    r, p     = stats.pearsonr(sig_norm, eco2_h_norm)
    cross_sensor[name] = (r, p)
    print(f"  {name:<25} {r:>+10.4f}  {p:>12.2e}  (auxiliary check)")

print('\n  eCO2 is algorithmically derived from the same SGP30 sensor.')
print('  Not an independent reference. Used for auxiliary consistency only.')


# ── S09. Ten-fold time-series cross-validation  [Sec. 4.7, 5.2] ──────────────
#
# 5-s data throughout. GPO is re-run in each training fold (this evaluates the
# tuning procedure, not a fixed K*). Baselines are tuned in the same training
# fold: ES alpha in [0.01, 0.50], MA window in [30, 120], AR(1) phi by AutoReg.

tscv     = TimeSeriesSplit(n_splits=10)
CV_NAMES = ['MA', 'ES', 'KF_heur', 'KF_ar1', 'KF_adap', 'KF_gpo']
cv_obj   = {k: [] for k in CV_NAMES}
cv_eco2  = {k: [] for k in CV_NAMES}

ES_ALPHAS = np.linspace(0.01, 0.50, 20)
MA_WINDOWS = range(30, 121, 10)

fold_params = []
print('Running 10-fold CV at native 5s rate (GPO re-optimized, tuned at 5 s)...\n')

for fold, (tr_idx, val_idx) in enumerate(tscv.split(tvoc)):
    z_tr  = tvoc[tr_idx]
    z_val = tvoc[val_idx]
    e_val = eco2[val_idx]

    trend_tr  = local_trend(z_tr,  w=360)
    trend_val = local_trend(z_val, w=360)

    # GPO re-optimized in each fold with the same objective as in S05
    Q_f, R_f, _, _, _ = gp_optimize(z_tr, trend_tr,
                                     n_init=10, n_iter=25,
                                     seed=SEED,
                                     gpo_cap=GPO_CAP, subsample=SUBSAMPLE,
                                     verbose=False)

    # ES alpha and MA window tuned on the training fold with the same objective
    def _es_obj(alpha, z, trend):
        f  = exp_smooth(z, alpha)
        rr = np.mean(np.diff(z)**2) + 1e-9
        rf = np.mean((z - trend)**2) + 1e-9
        return 0.5 * np.mean(np.diff(f)**2)/rr + 0.5 * np.mean((f - trend)**2)/rf

    best_alpha = min(ES_ALPHAS, key=lambda a: _es_obj(a, z_tr, trend_tr))

    def _ma_obj(w, z, trend):
        f  = moving_average(z, w)
        rr = np.mean(np.diff(z)**2) + 1e-9
        rf = np.mean((z - trend)**2) + 1e-9
        return 0.5 * np.mean(np.diff(f)**2)/rr + 0.5 * np.mean((f - trend)**2)/rf

    best_w = min(MA_WINDOWS, key=lambda w: _ma_obj(w, z_tr, trend_tr))

    # AR(1) phi and mu fitted on the training fold
    try:
        ar_f   = AutoReg(z_tr, lags=1, trend='c').fit()
        phi_f  = float(ar_f.params[1])
        mu_f   = float(ar_f.params[0] / (1 - phi_f + 1e-9))
    except Exception:
        phi_f, mu_f = phi_ar1, mu_ar1

    # Kalman variants run through training + validation; scored on validation only
    z_all = np.concatenate([z_tr, z_val])
    sp    = len(z_tr)

    fold_filts = {
        'MA'     : moving_average(z_val, w=best_w),
        'ES'     : exp_smooth(z_val, alpha=best_alpha),
        'KF_heur': kalman_rw(z_all, Q=0.1, R=2.0, P0=2.0)[sp:],
        'KF_ar1' : kalman_ar1(z_all, Q_f, R_f,
                              phi=phi_f, mu=mu_f)[sp:],
        'KF_adap': kalman_adaptive(z_all, Q_f, R_f, window=100)[sp:],
        'KF_gpo' : kalman_rw(z_all, Q_f, R_f, P0=R_f)[sp:],
    }

    _Kf, _ = steady_state_gain(Q_f, R_f)
    fold_params.append(dict(fold=fold+1, Q=Q_f, R=R_f, K_ss=_Kf, ES_alpha=best_alpha, MA_w=best_w))
    e_norm = (e_val - e_val.mean()) / (e_val.std() + 1e-9)

    for k, f in fold_filts.items():
        rr        = np.mean(np.diff(z_val)**2) + 1e-9
        rf        = np.mean((z_val - trend_val)**2) + 1e-9
        roughness = np.mean(np.diff(f)**2) / rr
        fidelity  = np.mean((f - trend_val)**2) / rf
        cv_obj[k].append(0.5 * roughness + 0.5 * fidelity)

        fn_norm = (f - f.mean()) / (f.std() + 1e-9)
        r, _    = stats.pearsonr(fn_norm, e_norm)
        cv_eco2[k].append(r)

    print(f"  Fold {fold+1:2d}: Q*={Q_f:.4f} R*={R_f:.3f} "
          f"ES_a={best_alpha:.2f} MA_w={best_w} AR1_phi={phi_f:.3f} | "
          f"MA:{cv_obj['MA'][-1]:.4f} "
          f"ES:{cv_obj['ES'][-1]:.4f} "
          f"Heur:{cv_obj['KF_heur'][-1]:.4f} "
          f"AR1:{cv_obj['KF_ar1'][-1]:.4f} "
          f"Adap:{cv_obj['KF_adap'][-1]:.4f} "
          f"GPO:{cv_obj['KF_gpo'][-1]:.4f}")

print('\nCV complete.')


# ── S10. Block bootstrap, Wilcoxon tests, Holm correction  [Sec. 4.7, 5.2] ────
#
# Fold scores are serially correlated, so CIs use a block bootstrap (block of 3
# folds). The five GPO-vs-baseline Wilcoxon tests are Holm-corrected.

def block_bootstrap_ci(arr, n_boot=3000, block_size=3, seed=0):
    """Mean and block-bootstrap 95% CI of the mean."""
    rng  = np.random.RandomState(seed)
    n    = len(arr)
    boots = []
    for _ in range(n_boot):
        idx    = rng.randint(0, n - block_size + 1,
                             size=int(np.ceil(n / block_size)))
        sample = np.concatenate([arr[i:i+block_size] for i in idx])[:n]
        boots.append(np.mean(sample))
    return np.mean(arr), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


ci_obj  = {k: block_bootstrap_ci(np.array(cv_obj[k]))  for k in CV_NAMES}
ci_eco2 = {k: block_bootstrap_ci(np.array(cv_eco2[k])) for k in CV_NAMES}

print('Block Bootstrap 95% CI — Balanced Objective (lower = better):')
for k in CV_NAMES:
    m, lo, hi = ci_obj[k]
    note = ' ← non-causal' if k == 'MA' else ''
    print(f'  {k:<12}: {m:.4f}  [{lo:.4f}, {hi:.4f}]{note}')

# Wilcoxon tests
print('\nWilcoxon Signed-Rank Tests (GPO vs baselines):')
gpo_arr   = np.array(cv_obj['KF_gpo'])
baselines = ['MA', 'ES', 'KF_heur', 'KF_ar1', 'KF_adap']
raw_W     = []
raw_p     = []
for bname in baselines:
    b_arr = np.array(cv_obj[bname])
    W, p  = stats.wilcoxon(gpo_arr, b_arr)
    raw_W.append(W)
    raw_p.append(p)

# Holm multiplicity correction
reject_holm, p_holm, _, _ = multipletests(raw_p, method='holm')

wilcox = {}
print(f"  {'Comparison':<20} {'W':>5}  {'p_raw':>8}  {'p_Holm':>8}  Sig")
print('  ' + '-' * 55)
for bname, W, p_raw, p_adj, rej in zip(baselines, raw_W, raw_p, p_holm, reject_holm):
    sig = '*' if rej else 'ns'
    wilcox[bname] = (W, p_raw, p_adj, sig)
    print(f"  GPO vs {bname:<13}: {W:>5.0f}  {p_raw:>8.4f}  {p_adj:>8.4f}  {sig}")

print(f'\n  Holm correction applied for {len(baselines)} comparisons.')
print('  * = significant after correction  |  ns = not significant')


# ── S11. Ljung-Box innovation whiteness  [Sec. 5.3, Fig. 5] ──────────────────

def ljung_box(residuals, lags=40):
    """Ljung-Box Q statistic and p-value."""
    n_  = len(residuals)
    acf = [np.corrcoef(residuals[:-k], residuals[k:])[0, 1]
           for k in range(1, lags + 1)]
    Q   = n_ * (n_ + 2) * sum(r**2 / (n_ - k) for k, r in enumerate(acf, 1))
    p   = 1 - chi2.cdf(Q, df=lags)
    return Q, p


print('Ljung-Box whiteness test of the filter residuals (lags=40, 5-s data, full record):')
print(f"  {'Method':<20} {'Q-stat':>12}  {'p-value':>10}  Note")
print('  ' + '-' * 62)

lb_results = []
for name, filt in [('GPO Kalman',   kf_opt),
                   ('Heuristic KF', kf_manual),
                   ('AR(1) Kalman', kf_ar1),
                   ('Adaptive KF',  kf_adaptive)]:
    inn_full   = tvoc - filt
    Q_lb, p_lb = ljung_box(inn_full, lags=40)
    lb_results.append((name, Q_lb, p_lb))

# Variants within 5% of the lowest Q are labelled as tied
lb_sorted = sorted(lb_results, key=lambda x: x[1])
min_Q     = lb_sorted[0][1]
tied_names = {r[0] for r in lb_results if r[1] <= min_Q * 1.05}

for name, Q_lb, p_lb in lb_results:
    if name in tied_names:
        note = ('lowest Q' if len(tied_names) == 1
                else f'lowest Q (tied: {", ".join(sorted(tied_names))})')
    else:
        note = 'higher Q'
    print(f"  {name:<20} {Q_lb:>12,.0f}  {p_lb:>10.4f}  {note}")

print('\n  All variants fail LB (p≈0) — expected for scalar random-walk')
print('  applied to multi-source TVOC dynamics (model underspecification).')


# ── S12. Results summary  [Sec. 5.4, Table 4] ────────────────────────────────

SEP = '=' * 115
print(SEP)
print('FINAL RESULTS TABLE (held-out period, Days 4-16)')
print(SEP)
print(f"  {'Method':<25} {'SNR':>7} {'NR%':>6} {'R_tr':>7} "
      f"{'r(T)':>8} {'p(T)':>8} {'r(RH)':>7} {'p(RH)':>8} "
      f"{'CV_Obj':>8} {'95% CI (block)':>18}")
print('  ' + '-' * 111)

CK_MAP = {
    'Moving Avg'        : 'MA',
    'Exp. Smooth'       : 'ES',
    'Kalman (Heuristic)': 'KF_heur',
    'Kalman AR(1)'      : 'KF_ar1',
    'Adaptive Kalman'   : 'KF_adap',
    'Kalman GPO'        : 'KF_gpo',
}

for nm, ck in CK_MAP.items():
    m            = model_metrics[nm]
    cv_m, lo, hi = ci_obj[ck]
    note = ' (non-causal)' if nm == 'Moving Avg' else ''
    print(f"  {nm:<27} {m['SNR']:>7.2f} {m['NR']:>6.1f} {m['R_trend']:>7.4f} "
          f"{m['r_temp']:>+8.4f} {m['p_temp']:>8.4f} "
          f"{m['r_hum']:>+7.4f} {m['p_hum']:>8.4f} "
          f"{cv_m:>8.4f} [{lo:.4f},{hi:.4f}]{note}")

print(SEP)
print(f'Dataset     : {n:,} obs  |  {n*5/86400:.2f} days elapsed  |  5-second sampling')
print(f'GPO         : Q* = {Q_opt:.5f},  R* = {R_opt:.4f},  '
      f'Q*/R* ratio = {R_opt/Q_opt:.1f}  (only the ratio is identified)')
print(f'K_ss        : {_K_ss:.4f}  (optimal steady-state gain = optimal smoothing alpha)')
print(f'Ceiling     : {n_at_ceiling:,} rows forward-filled (TVOC = 60,000 ppb)')
print(f'Train/holdout: Days 1-{TRAIN_DAYS} ({N_TRAIN:,} obs) / '
      f'Days {TRAIN_DAYS+1}-16 ({N_HOLDOUT:,} obs)')
print('\nWilcoxon (Holm-corrected, balanced objective):')
for bname, (W, p_raw, p_adj, sig) in wilcox.items():
    print(f'  GPO vs {bname:<12}: W={W:.0f}  p_raw={p_raw:.4f}  '
          f'p_Holm={p_adj:.4f}  {sig}')

print('\nCross-validation means (dominated by fold 1; medians are printed in S25):')
print(f'  MA (non-causal): {ci_obj["MA"][0]:.4f}  '
      f'Heuristic (manual): {ci_obj["KF_heur"][0]:.4f}  '
      f'GPO (automated): {ci_obj["KF_gpo"][0]:.4f}')
print('  The moving average has the lowest CV objective; GPO provides automated gain selection.')


# ── S13. Fig. 2 - deployment overview  [Sec. 4] ──────────────────────────────
#
# Raw TVOC as a 1-min peak envelope, 0-2,000 ppb zoom, eCO2, covariates (with the
# automatically detected temperature step) and innovations; weekends shaded.

dates = ts
S     = 12                                   # 12 samples = 1 minute
m_    = (len(tvoc) // S) * S
d_    = dates[:m_:S]
raw_max = tvoc[:m_].reshape(-1, S).max(axis=1)       # peak-preserving envelope
g_    = kf_opt[:m_].reshape(-1, S).mean(axis=1)
e_    = eco2[:m_].reshape(-1, S).mean(axis=1)
tm_   = temp[:m_].reshape(-1, S).mean(axis=1)
h_    = humid[:m_].reshape(-1, S).mean(axis=1)
tr_   = TREND_FULL[:m_].reshape(-1, S).mean(axis=1)
inn_f = tvoc - kf_opt
inn_m = inn_f[:m_].reshape(-1, S).mean(axis=1)
sigma_inn = np.std(inn_f)

# automatic detection of the abrupt temperature step (largest 1-min median shift)
tm_med   = pd.Series(temp).rolling(12, center=True, min_periods=1).median().values
shift    = np.abs(tm_med[12:] - tm_med[:-12])
step_idx = int(np.argmax(shift)) + 6
step_ts  = pd.Timestamp(ts[step_idx])
print(f'Largest temperature step: {step_ts:%d %b %Y %H:%M}  '
      f'({tm_med[step_idx-720]:.1f} -> {tm_med[step_idx+720]:.1f} degC)')

# three largest raw excursions (for annotation)
top_pk = []
for i in np.argsort(tvoc)[::-1]:
    if all(abs(i - j) > 3600 for j in top_pk):
        top_pk.append(int(i))
    if len(top_pk) == 3:
        break

fig, axes = plt.subplots(5, 1, figsize=(15, 17), sharex=True,
                         gridspec_kw={'height_ratios': [2.0, 1.6, 1.0, 1.3, 1.2]})

def _weekend_shade(ax):
    dd = pd.date_range(pd.Timestamp(ts.min()).normalize(),
                       pd.Timestamp(ts.max()).normalize(), freq='D')
    for day in dd:
        if day.dayofweek >= 5:
            ax.axvspan(day, day + pd.Timedelta(days=1), color='#F5CBA7',
                       alpha=0.25, lw=0)

for ax in axes:
    _weekend_shade(ax)

axes[0].plot(d_, raw_max, color='#555555', lw=0.8, alpha=0.55,
             label='Raw TVOC (1-min peak envelope)', zorder=5)
axes[0].plot(d_, g_,  color=COL['gpo'], lw=1.6, label='GPO Kalman (proposed)', zorder=4)
axes[0].plot(d_, tr_, color='navy', lw=1.4, ls='--', alpha=0.7,
             label='30-min rolling median (offline reference)', zorder=2)
for i in top_pk:
    axes[0].annotate(f'{pd.Timestamp(ts[i]):%d %b %H:%M}\n{tvoc[i]:,.0f} ppb',
                     xy=(ts[i], tvoc[i]), xytext=(8, -26), textcoords='offset points',
                     fontsize=9, color='#7B241C', clip_on=True)
axes[0].set_ylim(0, 1.22 * float(np.nanmax(raw_max)))   # head-room for labels
axes[0].set_ylabel('TVOC (ppb)')
axes[0].set_title('(a) Raw SGP30 TVOC, GPO Kalman estimate and 30-min rolling median '
                  '(full range; shaded = Saturday/Sunday)', fontweight='bold', fontsize=13, pad=22)
axes[0].legend(fontsize=10, ncol=3, loc='upper left')
for k in range(1, int(df['day_n'].max()) + 1):
    t_start = pd.Timestamp(ts.min()) + pd.Timedelta(days=k - 1)
    axes[0].text(t_start, 1.01, f'D{k}', transform=axes[0].get_xaxis_transform(),
                 fontsize=8, ha='left', va='bottom', color='#555555')

axes[1].plot(d_, raw_max, color='#555555', lw=0.8, alpha=0.6, label='Raw TVOC', zorder=5)
axes[1].plot(d_, g_,  color=COL['gpo'], lw=1.6, label='GPO Kalman', zorder=4)
axes[1].plot(d_, tr_, color='navy', lw=1.2, ls='--', alpha=0.7, label='30-min median')
axes[1].set_ylim(0, 2000)
axes[1].set_ylabel('TVOC (ppb)')
axes[1].set_title('(b) Zoom 0-2,000 ppb: raw TVOC is visible here', fontweight='bold',
                  fontsize=13)
axes[1].legend(fontsize=10, ncol=3, loc='upper left')

axes[2].plot(d_, e_, color='#16A085', lw=1.2, alpha=0.9,
             label='eCO$_2$ (ppm) - auxiliary same-sensor channel')
axes[2].set_ylabel('eCO$_2$ (ppm)')
axes[2].set_ylim(bottom=0)
axes[2].set_title('(c) eCO$_2$: auxiliary same-sensor channel (not an independent reference)',
                  fontweight='bold', fontsize=13)
axes[2].legend(fontsize=10, loc='upper left')

axes[3].plot(d_, tm_, color='#E74C3C', lw=0.9, label='Temperature (degC)')
axes[3].set_ylim(22, 32)
axes[3].set_ylabel('Temperature (degC)', color='#E74C3C')
ax3r = axes[3].twinx()
ax3r.plot(d_, h_, color='#3498DB', lw=0.9, alpha=0.9, label='Relative humidity (%)')
ax3r.set_ylim(20, 60)
ax3r.set_yticks([20, 30, 40, 50, 60])
ax3r.set_ylabel('Relative humidity (%)', color='#3498DB')
axes[3].axvline(step_ts, color='k', ls=':', lw=1.2)
axes[3].text(step_ts, 31.2, f'  step: {step_ts:%d %b %H:%M}', fontsize=9, va='top')
axes[3].set_title('(d) Environmental covariates (abrupt temperature step marked)',
                  fontweight='bold', fontsize=13)
axes[3].legend(loc='upper right', fontsize=9)
ax3r.legend(loc='lower right', fontsize=9)

axes[4].plot(d_, inn_m, color='#8E44AD', lw=0.6, alpha=0.8,
             label='Innovation (1-min mean)')
axes[4].axhline(0, color='k', lw=0.8)
axes[4].axhline(2 * sigma_inn, color='red', lw=1.0, ls='--', alpha=0.7, label='+/-2 sigma')
axes[4].axhline(-2 * sigma_inn, color='red', lw=1.0, ls='--', alpha=0.7)
axes[4].set_ylabel('Innovation (ppb)')
axes[4].set_xlabel('Date (DD Mon 2026)')
axes[4].set_title('(e) GPO Kalman innovations with +/-2 sigma bounds',
                  fontweight='bold', fontsize=13)
axes[4].legend(fontsize=10, loc='upper left')

for ax in axes:
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)
plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.savefig(OUT_PATH + 'Fig02_deployment_overview.png', bbox_inches='tight', dpi=300)
plt.savefig(OUT_PATH + 'Fig02_deployment_overview.pdf', bbox_inches='tight')
plt.close('all')
print('Fig. 2 saved')


# ── S14. Fig. 3 - GPO search and identifiability ridge  [Sec. 5.1] ───────────

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

lQ = X_gpo[:, 0]
lR = X_gpo[:, 1]
bi = np.argmin(y_gpo)

sc = axes[0].scatter(lQ, lR, c=y_gpo, cmap='plasma_r', s=50,
                     edgecolors='k', lw=0.4, zorder=3)
axes[0].scatter(lQ[bi], lR[bi], c='lime', s=250, marker='*',
                edgecolors='k', lw=1, zorder=5,
                label=f'Optimum: Q*={Q_opt:.3f}, R*={R_opt:.2f}')

# ridge of constant R/Q through the optimum (identifiability illustration)
log_q_range = np.linspace(-5, 2, 100)
log_r_ridge = log_q_range + np.log10(R_opt / Q_opt)
axes[0].plot(log_q_range, log_r_ridge, 'k--', lw=1.5, alpha=0.8,
             label=f'R/Q = {R_opt/Q_opt:.0f} ridge (all give K*={_K_ss:.4f})')

plt.colorbar(sc, ax=axes[0], label='Objective (lower = better)')
axes[0].set_xlabel('log₁₀(Q)')
axes[0].set_ylabel('log₁₀(R)')
axes[0].set_title('(a) GPO Evaluated Points\n'
                  '(dashed = gain-equivalent ridge)',
                  fontweight='bold')
axes[0].legend(fontsize=9)

conv = np.minimum.accumulate(y_gpo)
axes[1].plot(np.arange(1, len(conv) + 1), conv, color=COL['gpo'], lw=2.5, label='Best objective so far')
axes[1].scatter(bi + 1, conv[bi], c='lime', s=150, edgecolors='k', lw=1,
                zorder=5, label=f'Best at evaluation {bi + 1}')
axes[1].axvline(15.5, ls=':', color='navy', lw=1.5, alpha=0.7,
                label='End of 15 random initial points')
axes[1].set_xlabel('Function evaluation (1-60)')
axes[1].set_ylabel('Best Objective Value')
axes[1].set_title('(b) Convergence Curve', fontweight='bold')
axes[1].legend(fontsize=11)
plt.tight_layout()
plt.savefig(OUT_PATH + 'Fig03_gpo_search.png', bbox_inches='tight', dpi=300)
plt.savefig(OUT_PATH + 'Fig03_gpo_search.pdf', bbox_inches='tight')
plt.close('all')
print('Fig. 3 saved')


# ── S15. Fig. 5 - innovation autocorrelation  [Sec. 5.3] ─────────────────────

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

filter_pairs = [
    ('GPO Kalman (proposed)', kf_opt,      COL['gpo']),
    ('Kalman Heuristic',      kf_manual,   COL['heur']),
    ('Kalman AR(1)-SS',       kf_ar1,      COL['ar1']),
    ('Adaptive Kalman',       kf_adaptive, COL['adap']),
]

for ax, (nm, f, col) in zip(axes.ravel(), filter_pairs):
    inn_full = tvoc - f
    lags     = range(1, 51)
    acf_v    = [np.corrcoef(inn_full[:-k], inn_full[k:])[0, 1] for k in lags]
    conf     = 1.96 / np.sqrt(len(inn_full))
    ax.bar(list(lags), acf_v, color=col, alpha=0.75, width=0.8,
           edgecolor='k', lw=0.3)
    ax.axhline(conf,  ls='--', color='k', lw=1.2, label='95% CI')
    ax.axhline(-conf, ls='--', color='k', lw=1.2)
    ax.axhline(0, color='k', lw=0.5)
    frac_out   = np.mean(np.abs(acf_v) > conf) * 100
    Q_lb, p_lb = ljung_box(inn_full, lags=40)
    ax.set_title(f'{nm}\nLB Q={Q_lb:,.0f},  p={p_lb:.3f}  |  '
                 f'{frac_out:.0f}% lags outside CI',
                 fontweight='bold', fontsize=12)
    ax.set_xlabel('Lag (× 5s)')
    ax.set_ylabel('ACF')
    ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig(OUT_PATH + 'Fig05_innovation_acf.png', bbox_inches='tight', dpi=300)
plt.savefig(OUT_PATH + 'Fig05_innovation_acf.pdf', bbox_inches='tight')
plt.close('all')
print('Fig. 5 saved')


# ── S16. Fig. 6 - signal-quality metrics  [Sec. 5.4] ─────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(15, 6))

names_plot  = list(model_metrics.keys())
short_names = ['MA*', 'ES', 'KF-Heur', 'KF-AR1', 'KF-Adp', 'KF-GPO']
bar_c       = [COL['ma'], COL['es'], COL['heur'],
               COL['ar1'], COL['adap'], COL['gpo']]
x = np.arange(len(names_plot))

for ax, (metric, ylabel, title) in zip(axes, [
    ('SNR',     'SNR Gain (dB)',                'SNR Gain (self-referenced)'),
    ('NR',      'Noise Reduction (%)',           'Noise Reduction (self-referenced)'),
    ('R_trend', 'Correlation with 30-min Trend', 'Trend Fidelity'),
]):
    vals = [model_metrics[nm][metric] for nm in names_plot]
    bars = ax.bar(x, vals, color=bar_c, edgecolor='k', lw=0.8)

    # Gold border marks the GPO filter, not the best value
    bars[5].set_edgecolor('gold')
    bars[5].set_linewidth(3)

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight='bold')

axes[0].text(0.02, -0.22, '* Non-causal  |  Gold = proposed GPO method',
             transform=axes[0].transAxes, fontsize=7.5, color='gray')
plt.tight_layout()
plt.savefig(OUT_PATH + 'Fig06_signal_quality_metrics.png', bbox_inches='tight', dpi=300)
plt.savefig(OUT_PATH + 'Fig06_signal_quality_metrics.pdf', bbox_inches='tight')
plt.close('all')
print('Fig. 6 saved')


# ── S17. Fig. 7 - longitudinal analysis  [Sec. 5.5] ──────────────────────────

daily_stats = df.groupby('day_n').agg(
    tvoc_mean  = ('TVOC (ppb)',    'mean'),
    tvoc_std   = ('TVOC (ppb)',    'std'),
    filt_mean  = ('TVOC_filtered', 'mean'),
    temp_mean  = ('Temperature (C)', 'mean'),
    humid_mean = ('Humidity (%)',  'mean'),
).reset_index()

hourly = df.groupby('hour').agg(
    tvoc_mean = ('TVOC (ppb)',    'mean'),
    tvoc_std  = ('TVOC (ppb)',    'std'),
    filt_mean = ('TVOC_filtered', 'mean'),
).reset_index()

# Welch PSD of the full record (fs = 0.2 Hz)
f_r, psd_r = welch(tvoc,   fs=fs, nperseg=1024)
f_f, psd_f = welch(kf_opt, fs=fs, nperseg=1024)
hf_red = (1 - psd_f[f_f > 0.05].mean() / psd_r[f_r > 0.05].mean()) * 100

fig = plt.figure(figsize=(15, 10))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.32)
ax1 = fig.add_subplot(gs[0, :])
ax2 = fig.add_subplot(gs[1, 0])
ax3 = fig.add_subplot(gs[1, 1])

ax1.fill_between(daily_stats['day_n'],
                 daily_stats['tvoc_mean'] - daily_stats['tvoc_std'],
                 daily_stats['tvoc_mean'] + daily_stats['tvoc_std'],
                 alpha=0.18, color=COL['raw'], label='Raw: mean ± 1 SD')
ax1.plot(daily_stats['day_n'], daily_stats['tvoc_mean'], 'o--',
         color=COL['raw'], lw=1.5, ms=5, label='Raw daily mean')
ax1.plot(daily_stats['day_n'], daily_stats['filt_mean'], 's-',
         color=COL['gpo'], lw=2.2, ms=6, label='GPO Kalman estimate mean')
ax1.axvline(TRAIN_DAYS + 0.5, color='navy', lw=1.5, ls=':',
            label=f'Train / holdout split (Day {TRAIN_DAYS})')
ax1.set_xlabel('Deployment Day')
ax1.set_ylabel('TVOC (ppb)')
ax1.set_title('(a) Daily Mean TVOC: Raw vs GPO Kalman Estimate',
              fontweight='bold', fontsize=13)
ax1.legend(fontsize=11)
ax1.set_xticks(range(1, int(daily_stats['day_n'].max()) + 1))

h = hourly['hour']
ax2.fill_between(h,
                 hourly['tvoc_mean'] - hourly['tvoc_std'] / 2,
                 hourly['tvoc_mean'] + hourly['tvoc_std'] / 2,
                 alpha=0.15, color=COL['raw'])
ax2.plot(h, hourly['tvoc_mean'], color=COL['raw'], lw=1, alpha=0.7,
         label='Raw hourly mean')
ax2.plot(h, hourly['filt_mean'], color=COL['gpo'], lw=2.2,
         label='GPO Kalman mean')
ax2.axvspan(8, 18, alpha=0.07, color='#2ECC71',
            label='Clock hours 08:00-17:59 (occupancy not measured)')
ax2.set_xlabel('Hour of Day')
ax2.set_ylabel('TVOC (ppb)')
ax2.set_title('(b) Diurnal TVOC Profile (15.6-day aggregate)',
              fontweight='bold', fontsize=13)
ax2.legend(fontsize=11)
ax2.set_xticks(range(0, 24, 3))

psd_r_dB = 10 * np.log10(psd_r + 1e-9)
psd_f_dB = 10 * np.log10(psd_f + 1e-9)
ax3.semilogx(f_r[1:], psd_r_dB[1:], color=COL['raw'], lw=1.5, alpha=0.8,
             label='Raw TVOC')
ax3.semilogx(f_f[1:], psd_f_dB[1:], color=COL['gpo'], lw=2.2,
             label='GPO Kalman filtered')
ax3.axvline(0.05, color='navy', ls='--', lw=1.2, alpha=0.7, label='0.05 Hz')
ax3.text(0.065, psd_f_dB[f_f > 0.05].mean() + 5,
         f'Power > 0.05 Hz\nreduced {hf_red:.1f}%',
         fontsize=8.5, color=COL['gpo'], fontweight='bold')
ax3.set_xlabel('Frequency (Hz)')
ax3.set_ylabel('PSD (dB)')
ax3.set_title(f'(c) Power Spectral Density\n'
              f'(GPO Kalman: power above 0.05 Hz reduced by {hf_red:.1f}%)',
              fontweight='bold', fontsize=13)
ax3.legend(fontsize=11)

plt.savefig(OUT_PATH + 'Fig07_longitudinal_analysis.png', bbox_inches='tight', dpi=300)
plt.savefig(OUT_PATH + 'Fig07_longitudinal_analysis.pdf', bbox_inches='tight')
plt.close('all')
print('Fig. 7 saved')


# ── S18. Candidate innovation excursions, centered window  [Sec. 4.8, 5.6] ────
#
# Detection rule: |innovation| > k * rolling sigma (10-h window). Flags are
# candidate excursions; without an activity log or reference instrument they
# cannot be confirmed as emission events. The centered window is used for the
# retrospective analysis; the trailing (causal) window is compared in S21.

K_THRESHOLD  = 3.0
SIGMA_WINDOW = 7200   # 10 hours at 5-second sampling
SPIKE_MAX    = 30     # s
EPISODE_MAX  = 300    # s

innovations = tvoc - kf_opt
inn_series  = pd.Series(innovations)

roll_sigma_offline = (inn_series
                      .rolling(SIGMA_WINDOW, center=True,
                               min_periods=SIGMA_WINDOW // 4)
                      .std().ffill().bfill().values)

# Before 1,800 innovations exist, the trailing sigma is back-filled from sample 1,800;
# this adds 21 flagged samples (2 events) to the trailing counts. The edge script
# does not flag before 1,800 samples (9,553 flags and 1,733 events on this record).
roll_sigma_causal = (inn_series
                     .rolling(SIGMA_WINDOW,
                              min_periods=SIGMA_WINDOW // 4)
                     .std().ffill().bfill().values)

roll_sigma     = roll_sigma_offline
z_score        = np.abs(innovations) / (roll_sigma + 1e-9)
excursion_flag = (z_score > K_THRESHOLD)
n_flagged      = excursion_flag.sum()

expected_gaussian = 0.0027   # two-sided 3-sigma = 0.27%
observed_rate     = n_flagged / n
print(f'Candidate-excursion detection (k={K_THRESHOLD}, 10-hour centered window):')
print(f'  Rolling sigma (offline/centered): {np.nanmedian(roll_sigma_offline):.2f} ppb')
print(f'  Rolling sigma (causal/trailing):  {np.nanmedian(roll_sigma_causal):.2f} ppb')
print(f'  Flagged samples : {n_flagged:,} / {n:,} ({observed_rate*100:.2f}%)')
print(f'  Expected (Gaussian 3σ): {expected_gaussian*100:.2f}%')
print(f'  Ratio: {observed_rate/expected_gaussian:.1f}× — heavy-tailed residuals')
print(f'  Interpretation: k={K_THRESHOLD} is a heuristic criterion, '
      f'not a calibrated probability bound.')

# Merge consecutive flagged samples into candidate excursion events
flags_int = excursion_flag.astype(int)
events = []
i = 0
while i < n:
    if flags_int[i]:
        j = i
        while j < n and flags_int[j]:
            j += 1
        events.append({
            'start_idx'      : i,
            'end_idx'        : j,
            'start_ts'       : ts[i],
            'duration_s'     : (j - i) * 5,
            'peak_innovation': np.max(np.abs(innovations[i:j])),
            'peak_raw_tvoc'  : np.max(tvoc[i:j]),
            'mean_zscore'    : np.mean(z_score[i:j]),
            'hour'           : pd.Timestamp(ts[i]).hour,
        })
        i = j
    else:
        i += 1

events_df = pd.DataFrame(events)
events_df['day_n'] = ((events_df['start_ts'] - ts.min())
                      / np.timedelta64(1, 'D')).astype(int) + 1

n_spikes   = (events_df['duration_s'] <= SPIKE_MAX).sum()
n_episodes = ((events_df['duration_s'] > SPIKE_MAX) &
              (events_df['duration_s'] <= EPISODE_MAX)).sum()
n_sustained = (events_df['duration_s'] > EPISODE_MAX).sum()
n_occupied  = (events_df['hour'].between(8, 17)).sum()
occ_pct     = n_occupied / len(events_df) * 100

print('\nCandidate excursion clustering:')
print(f'  Total candidate excursions        : {len(events_df):,}')
print(f'  Transient spikes   (<=30s)        : {n_spikes:,}  '
      f'({n_spikes/len(events_df)*100:.1f}%)')
print(f'  Sustained episodes (30-300s)      : {n_episodes:,}  '
      f'({n_episodes/len(events_df)*100:.1f}%)')
print(f'  Long events        (>300s)        : {n_sustained:,}')
print(f'  During clock hours 08:00-17:59     : {n_occupied:,}  ({occ_pct:.1f}%)')
print(f'  Mean excursions per day           : {len(events_df)/df["day_n"].max():.0f}')
print('\n  NOTE: Without activity logs or reference instrument,')
print('  these cannot be confirmed as genuine TVOC emission events.')
print(f'  The {occ_pct:.1f}% association with clock hours 08:00-17:59 is consistent with')
print('  daytime emissions but does not establish causation.')

print('\nTop 5 candidate excursions by peak innovation:')
top5 = events_df.nlargest(5, 'peak_innovation')
print(f"  {'Day':>5} {'Dur(s)':>8} {'Peak Inn.':>11} {'Peak Raw':>10}")
for _, r in top5.iterrows():
    print(f"  Day {int(r['day_n']):2d}  {r['duration_s']:>8.0f}  "
          f"{r['peak_innovation']:>11.1f}  {r['peak_raw_tvoc']:>10.1f}")


# ── S19. Fig. 9 - excursion detection  [Sec. 5.6] ────────────────────────────

fig = plt.figure(figsize=(16, 15.5))
gs  = gridspec.GridSpec(4, 2, figure=fig,
                        height_ratios=[2.2, 1.4, 1.4, 1.3],
                        hspace=0.42, wspace=0.32)
ax1 = fig.add_subplot(gs[0, :])
ax2 = fig.add_subplot(gs[1, :])
ax3 = fig.add_subplot(gs[2, 0])
ax4 = fig.add_subplot(gs[2, 1])
ax5 = fig.add_subplot(gs[3, 0])
ax6 = fig.add_subplot(gs[3, 1])

S_  = 12
d_  = dates[::S_];  tv_  = tvoc[::S_];  kf_ = kf_opt[::S_]
z_  = z_score[::S_]; fl_ = excursion_flag[::S_]

ax1.fill_between(d_, tv_, alpha=0.12, color=COL['raw'])
ax1.plot(d_, tv_, color=COL['raw'], lw=0.4, alpha=0.5, label='Raw TVOC')
ax1.plot(d_, kf_, color=COL['gpo'], lw=2.5,
         label='GPO Kalman estimate', zorder=3)
flag_d  = d_[fl_]
flag_tv = tv_[fl_]
if len(flag_d) > 0:
    ax1.scatter(flag_d, flag_tv, c='#F39C12', s=8, zorder=5,
                alpha=0.6,
                label=f'Excursion flag (k={K_THRESHOLD})', marker='|')

top5 = events_df.nlargest(5, 'peak_innovation').sort_values('peak_raw_tvoc', ascending=False)
# Labels at fixed heights to avoid overlap: events within 1.5 days of the
# earliest one are labelled on the left, later events on the right.
_t0 = pd.Timestamp(top5['start_ts'].min())
_kl = _kr = 0
_ytop = float(top5['peak_raw_tvoc'].max())
for _, ev in top5.iterrows():
    _ts   = pd.Timestamp(ev['start_ts'])
    _yval = float(ev['peak_raw_tvoc'])
    _left = (_ts - _t0) <= pd.Timedelta(days=1.5)
    _k    = _kl if _left else _kr
    _tx   = _ts + pd.Timedelta(hours=-8 if _left else 8)
    _ty   = _ytop * (0.90 - 0.17 * _k)
    ax1.annotate(f'{_ts:%d %b %H:%M}: {_yval:,.0f} ppb',
                 xy=(_ts, _yval), xytext=(_tx, _ty), textcoords='data',
                 ha='right' if _left else 'left', va='center',
                 fontsize=8, color='#C0392B', fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=0.9))
    if _left: _kl += 1
    else:     _kr += 1
ax1.set_ylabel('TVOC (ppb)')
ax1.set_title(f'(a) TVOC with Candidate Innovation Excursion Flags '
              f'[{len(events_df):,} candidate excursions, k={K_THRESHOLD}]',
              fontweight='bold', fontsize=13)
ax1.legend(fontsize=8.5, ncol=3, loc='upper right', framealpha=0.9)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
ax1.xaxis.set_major_locator(mdates.DayLocator(interval=2))
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=11)

ax2.plot(d_, z_, color='#8E44AD', lw=0.6, alpha=0.7,
         label='Standardized |innovation|')
ax2.axhline(K_THRESHOLD, color='#E74C3C', lw=1.8, ls='--',
            label=f'Threshold k={K_THRESHOLD}')
ax2.fill_between(d_, 0, z_, where=(z_ > K_THRESHOLD),
                 color='#E74C3C', alpha=0.3, label='Excursion region')
ax2.set_ylabel(r'|Innovation| / $\sigma_{\mathrm{emp}}$')
ax2.set_ylim(bottom=0)
ax2.set_title('(b) Standardized Innovation (above dashed line = candidate excursion)',
              fontweight='bold', fontsize=13)
ax2.legend(fontsize=8.5, ncol=3)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
ax2.xaxis.set_major_locator(mdates.DayLocator(interval=2))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=11)

dur = events_df['duration_s'].values
ax3.hist(dur[dur <= 120], bins=24, color='#2980B9',
         edgecolor='k', lw=0.4, alpha=0.8)
ax3.axvline(SPIKE_MAX,   color='#E74C3C', lw=1.5, ls='--',
            label=f'Spike limit ({SPIKE_MAX}s)')
ax3.axvline(EPISODE_MAX, color='#E67E22', lw=1.5, ls='-.',
            label=f'Episode limit ({EPISODE_MAX}s)')
ax3.set_xlabel('Duration (s)')
ax3.set_ylabel('Count')
ax3.set_title(f'(c) Duration Distribution (clipped at 120s)\n'
              f'Spikes: {n_spikes}  Episodes: {n_episodes}  '
              f'Long: {n_sustained}',
              fontweight='bold', fontsize=12)
ax3.legend(fontsize=11)

h_ev     = events_df.groupby('hour').size().reindex(range(24), fill_value=0)
bar_cols = ['#2ECC71' if (8 <= h < 18) else '#95A5A6' for h in range(24)]
ax4.bar(range(24), h_ev.values, color=bar_cols, edgecolor='k', lw=0.4, alpha=0.85)
ax4.axvspan(8, 18, alpha=0.07, color='#2ECC71')
ax4.set_xlabel('Hour of Day')
ax4.set_ylabel('Excursions')
ax4.set_title(f'(d) Hourly Pattern — {occ_pct:.0f}% in clock hours 08:00-17:59',
              fontweight='bold', fontsize=12)
ax4.set_xticks(range(0, 24, 3))
ax4.legend(handles=[
    mpatches.Patch(color='#2ECC71', alpha=0.7, label='08:00-17:59'),
    mpatches.Patch(color='#95A5A6', alpha=0.7, label='Other hours'),
], fontsize=11)

d_ev = events_df.groupby('day_n').size()
ax5.bar(d_ev.index, d_ev.values, color='#16A085',
        edgecolor='k', lw=0.4, alpha=0.85, width=0.7)
ax5.axhline(d_ev.mean(), color='#C0392B', lw=1.5, ls='--',
            label=f'Mean = {d_ev.mean():.0f} excursions/day')
ax5.set_xlabel('Day-group (24 h blocks, D1-D16)')
ax5.set_ylabel('Excursions')
ax5.set_title('(e) Daily Candidate Excursion Count', fontweight='bold', fontsize=12)
ax5.set_xticks(range(1, int(d_ev.index.max()) + 1))
ax5.legend(fontsize=11)

big_ev = events_df.nlargest(1, 'peak_innovation').iloc[0]
zoom_s = pd.Timestamp(big_ev['start_ts']) - pd.Timedelta('30min')
zoom_e = pd.Timestamp(big_ev['start_ts']) + pd.Timedelta('60min')
mask_z = (dates >= zoom_s) & (dates <= zoom_e)
ts_z   = dates[mask_z]
tv_z   = tvoc[mask_z]
kf_z   = kf_opt[mask_z]
fl_z   = excursion_flag[mask_z]
inn_z  = innovations[mask_z]

ax6_r = ax6.twinx()
ax6.plot(ts_z, tv_z, color=COL['raw'], lw=0.8, alpha=0.7, label='Raw TVOC')
ax6.plot(ts_z, kf_z, color=COL['gpo'], lw=2, label='GPO Kalman')
ax6.scatter(ts_z[fl_z], tv_z[fl_z], c='#F39C12', s=30, zorder=5,
            label='Excursion flags', marker='v', alpha=0.8)
ax6_r.plot(ts_z, np.abs(inn_z), color='#8E44AD', lw=1, alpha=0.6,
           label='|Innovation| (right)')
ax6_r.set_ylabel('|Innovation| (ppb)', color='#8E44AD', fontsize=9)
ax6.set_ylabel('TVOC (ppb)', fontsize=9)
ax6.set_xlabel('Time')
ax6.set_title(
    f'(f) Event with the Largest Innovation — D{int(big_ev["day_n"])}\n'
    f'Peak raw: {big_ev["peak_raw_tvoc"]:,.0f} ppb  '
    f'Peak innovation: {big_ev["peak_innovation"]:,.0f} ppb',
    fontweight='bold', fontsize=12)
ax6.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
l1, lb1 = ax6.get_legend_handles_labels()
l2, lb2 = ax6_r.get_legend_handles_labels()
ax6.legend(l1 + l2, lb1 + lb2, fontsize=7.5, loc='upper left')
plt.setp(ax6.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=11)

plt.subplots_adjust(top=0.97, hspace=0.70, wspace=0.32)
plt.savefig(OUT_PATH + 'Fig09_excursion_detection.png', bbox_inches='tight', dpi=300)
plt.savefig(OUT_PATH + 'Fig09_excursion_detection.pdf', bbox_inches='tight')
plt.close('all')
print('Fig. 9 saved')


# ── S20. One-dimensional search vs GPO on the same objective  [Sec. 5.1, Table 2, Fig. S1] ────
#
# At steady state the Kalman filter is exponential smoothing, so the same objective
# can be minimized over alpha alone (same data, Winsorization, interval and trend).

print('=' * 70)
print('S20. 1-D alpha search vs GPO, identical objective')
print('=' * 70)

z_obj_tr  = np.clip(tvoc_train, 0, GPO_CAP)[::SUBSAMPLE]
trend_obj = trend_train[::SUBSAMPLE]


def bal_obj(f, z, trend):
    """Balanced objective (Eq. 8) of an already filtered series f."""
    rr = np.mean(np.diff(z) ** 2) + 1e-9
    rf = np.mean((z - trend) ** 2) + 1e-9
    return 0.5 * np.mean(np.diff(f) ** 2) / rr + 0.5 * np.mean((f - trend) ** 2) / rf


def _alpha_obj(alpha, z, trend):
    return bal_obj(exp_smooth(z, alpha), z, trend)


def time_const_s(K, dt):
    """Exponential time constant (s) of a first-order smoother with gain K at interval dt."""
    return -dt / np.log(1.0 - K)


GRID_ALPHAS = np.geomspace(1e-3, 0.99, 200)      # log-spaced: resolves small alpha
t0 = time.perf_counter()
grid_scores = np.array([_alpha_obj(a, z_obj_tr, trend_obj) for a in GRID_ALPHAS])
t_grid = time.perf_counter() - t0
best_grid_idx = int(np.argmin(grid_scores))
alpha_star = float(GRID_ALPHAS[best_grid_idx])
obj_star_1d = float(grid_scores[best_grid_idx])

# Bounded scalar refinement around the best grid point (evaluations are counted)
_n_ref = [0]
def _f_log(la):
    _n_ref[0] += 1
    return _alpha_obj(10 ** la, z_obj_tr, trend_obj)
lo = np.log10(GRID_ALPHAS[max(best_grid_idx - 1, 0)])
hi = np.log10(GRID_ALPHAS[min(best_grid_idx + 1, len(GRID_ALPHAS) - 1)])
t0 = time.perf_counter()
_res = minimize_scalar(_f_log, bounds=(lo, hi), method='bounded', options={'xatol': 1e-4})
t_refine = time.perf_counter() - t0
alpha_ref = float(10 ** _res.x)
obj_ref = float(_res.fun)

obj_gpo_train = float(min(y_gpo))
gain_mismatch_pct = abs(alpha_ref - _K_ss) / _K_ss * 100

print(f'\nObjective: balanced, Winsorised at {GPO_CAP:,} ppb, {TUNING_DT_S} s cadence, Days 1-{TRAIN_DAYS}')
print(f'  Grid   : {len(GRID_ALPHAS)} log-spaced alphas in [0.001, 0.99]   ({t_grid:.1f} s)')
print(f'  alpha* (grid)    = {alpha_star:.4f}   objective = {obj_star_1d:.5f}')
print(f'  alpha* (refined) = {alpha_ref:.4f}   objective = {obj_ref:.5f}   '
      f'({_n_ref[0]} extra evaluations, {t_refine:.1f} s)')
print(f'  GPO  K_ss        = {_K_ss:.4f}   objective = {obj_gpo_train:.5f}   '
      f'({len(y_gpo)} evaluations)')
print(f'  |alpha*-K_ss|/K_ss = {gain_mismatch_pct:.1f}%')
print(f'  Time constant: alpha* -> {time_const_s(alpha_ref, DEPLOY_DT_S):.1f} s ,  '
      f'K_ss -> {time_const_s(_K_ss, DEPLOY_DT_S):.1f} s  (at {DEPLOY_DT_S} s sampling)')

sigma_post = (_K_ss * R_opt) ** 0.5
print('\nINTERPRETATION:')
print('  1. On the same objective and data, the 1-D search and GPO select (almost) the')
print('     same gain, as expected from the ES <-> steady-state-KF equivalence.')
print('  2. The 1-D search is therefore sufficient to obtain the smoothing gain. What it')
print('     does not provide is a separate (Q, R): only the ratio is identified by this')
print('     objective, so R* and sigma_post = sqrt(K_ss R*) depend on the covariance scale')
print(f'     chosen (here {sigma_post:.2f} ppb); see S24.')
print('  3. Test performance and tuning cost are compared in S23.')
RESULTS['alpha_star_grid'] = alpha_star
RESULTS['alpha_star_refined'] = alpha_ref
RESULTS['obj_alpha_train'] = obj_ref
RESULTS['obj_gpo_train'] = obj_gpo_train
RESULTS['K_ss_gpo'] = float(_K_ss)
RESULTS['t_grid_s'] = t_grid
RESULTS['n_grid'] = len(GRID_ALPHAS)

SUPP_RC = {'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
           'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.8, 'lines.linewidth': 1.2,
           'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'xtick.major.size': 3,
           'ytick.major.size': 3, 'mathtext.fontset': 'dejavuserif'}   # drawn at printed size
_rc_main = dict(plt.rcParams); plt.rcParams.update(SUPP_RC)
fig_1d, ax_1d = plt.subplots(figsize=(6.5, 2.8))
ax_1d.semilogx(GRID_ALPHAS, grid_scores, color='#2C3E50', label='1-D grid objective')
ax_1d.axvline(alpha_ref, color='tomato', ls='--', label=rf'$\alpha^{{*}}$ = {alpha_ref:.4f} (1-D search)')
ax_1d.axvline(_K_ss, color='black', ls=':', label=rf'$K_{{\mathrm{{ss}}}}$ = {_K_ss:.4f} (GPO)')
ax_1d.set_xlabel(r'Smoothing coefficient $\alpha$ (= $K_{\mathrm{ss}}$ at steady state)')
ax_1d.set_ylabel('Balanced objective (lower = better)')
ax_1d.legend()
plt.tight_layout()
plt.savefig(OUT_PATH + 'FigS1_1d_search_vs_gpo.png', bbox_inches='tight', dpi=300)
plt.savefig(OUT_PATH + 'FigS1_1d_search_vs_gpo.pdf', bbox_inches='tight')
plt.close('all')
plt.rcParams.update(_rc_main)
print('\nFig. S1 saved.')


# ── S21. Centered vs trailing detection window  [Sec. 4.8, 5.6, Table 5] ───────
#
# The same detection rule (S18) with a centered (uses future samples) and a
# trailing (causal) 10-hour rolling sigma.

print('\n' + '=' * 70)
print('S21. Trailing-window candidate-excursion detection')
print('=' * 70)

K_THRESH_T   = 3.0
WIN_SIZE_T   = 7_200    # 10 hours at 5-s sampling (same as SIGMA_WINDOW)
MIN_GAP_T    = 0        # consecutive flags only, as in S18

flags_cen_t  = np.abs(innovations) > K_THRESH_T * roll_sigma_offline
sigma_cen_t  = np.nanmedian(roll_sigma_offline)

flags_trail_t = np.abs(innovations) > K_THRESH_T * roll_sigma_causal
sigma_trail_t = np.nanmedian(roll_sigma_causal)

def flags_to_events(flag_array, max_gap=MIN_GAP_T):
    """Merge flagged samples into (start, end) index pairs of events."""
    events_out = []
    in_event   = False
    start      = 0
    gap_count  = 0
    for i, f in enumerate(flag_array):
        if f:
            if not in_event:
                start = i
                in_event = True
            gap_count = 0
        else:
            if in_event:
                gap_count += 1
                if gap_count > max_gap:
                    events_out.append((start, i - gap_count))
                    in_event  = False
                    gap_count = 0
    if in_event:
        events_out.append((start, len(flag_array) - 1))
    return events_out

events_cen_t   = flags_to_events(flags_cen_t)
events_trail_t = flags_to_events(flags_trail_t)

n_flagged_cen_t   = int(flags_cen_t.sum())
n_events_cen_t    = len(events_cen_t)
n_flagged_trail_t = int(flags_trail_t.sum())
n_events_trail_t  = len(events_trail_t)

def event_overlap(events_a, events_b):
    """Count how many events in events_a overlap with any event in events_b."""
    matched = 0
    for (s_a, e_a) in events_a:
        for (s_b, e_b) in events_b:
            if s_a <= e_b and s_b <= e_a:
                matched += 1
                break
    return matched

overlap_from_cen   = event_overlap(events_cen_t,   events_trail_t)
overlap_from_trail = event_overlap(events_trail_t, events_cen_t)
overlap_pct_cen    = overlap_from_cen   / max(n_events_cen_t,   1) * 100
overlap_pct_trail  = overlap_from_trail / max(n_events_trail_t, 1) * 100

delta_sigma_pct = (sigma_trail_t - sigma_cen_t) / sigma_cen_t * 100

print('\nDetection-rule parameters:')
print(f'  Threshold multiplier  k = {K_THRESH_T:.1f}')
print(f'  Window size             = {WIN_SIZE_T:,} samples  ({WIN_SIZE_T*5/3600:.0f} hours)')
print(f'  Merge gap               = {MIN_GAP_T} sample(s)')

print(f'\n{"":40s}  {"Centered":>10}  {"Trailing":>10}')
print(f'  {"-"*62}')
print(f'  {"Median rolling σ (ppb)":<40}  {sigma_cen_t:>10.2f}  {sigma_trail_t:>10.2f}')
print(f'  {"σ difference (trailing vs centered)":<40}  '
      f'{"":>10}  {delta_sigma_pct:>+9.1f}%')
print(f'  {"Flagged samples":<40}  {n_flagged_cen_t:>10,}  {n_flagged_trail_t:>10,}')
print(f'  {"Candidate excursion events":<40}  {n_events_cen_t:>10,}  {n_events_trail_t:>10,}')
print(f'  {"Events also in other window (overlap)":<40}  '
      f'{overlap_from_cen:>10,}  {overlap_from_trail:>10,}')
print(f'  {"Overlap %":<40}  '
      f'{overlap_pct_cen:>9.1f}%  {overlap_pct_trail:>9.1f}%')

print('\nINTERPRETATION:')
print(f'  Centered window   σ = {sigma_cen_t:.2f} ppb  → {n_events_cen_t:,} events')
print(f'  Trailing window   σ = {sigma_trail_t:.2f} ppb  → {n_events_trail_t:,} events')
print(f'  σ difference: {delta_sigma_pct:+.1f}%  — the noise-scale estimates are close, but the EVENT sets are not (see counts above).')
print(f'  Event-level overlap: {overlap_from_cen}/{n_events_cen_t} = '
      f'{overlap_pct_cen:.1f}% of centered events detected by trailing window.')

# Consistency check: S18 and S21 use the same data and rule
print('\nConsistency check (S18 vs S21, same data and rule):')
_ok_flags  = int(excursion_flag.sum()) == n_flagged_cen_t
_ok_events = len(events_df) == n_events_cen_t
print(f'  flagged samples : S18 = {int(excursion_flag.sum()):,}   S21 = {n_flagged_cen_t:,}   '
      f'{"MATCH" if _ok_flags else "MISMATCH"}')
print(f'  events          : S18 = {len(events_df):,}   S21 = {n_events_cen_t:,}   '
      f'{"MATCH" if _ok_events else "MISMATCH"}')

both_cen   = overlap_from_cen
both_trail = overlap_from_trail
only_cen   = n_events_cen_t - both_cen
only_trail = n_events_trail_t - both_trail
print('\nEvents detected by both rules')
print(f'  centered events                    : {n_events_cen_t:,}')
print(f'  trailing events                    : {n_events_trail_t:,}')
print(f'  centered events also found trailing: {both_cen:,}  ({overlap_pct_cen:.1f}%)')
print(f'  trailing events also found centered: {both_trail:,}  ({overlap_pct_trail:.1f}%)')
print(f'  centered-only / trailing-only      : {only_cen:,} / {only_trail:,}')
print(f'  Flagged-sample overlap (Jaccard)   : '
      f'{(flags_cen_t & flags_trail_t).sum() / max((flags_cen_t | flags_trail_t).sum(), 1):.3f}')
RESULTS.update(dict(n_flagged_centered=n_flagged_cen_t, n_events_centered=n_events_cen_t,
                    n_flagged_trailing=n_flagged_trail_t, n_events_trailing=n_events_trail_t,
                    centered_found_by_trailing=both_cen, trailing_found_by_centered=both_trail,
                    sigma_centered=float(sigma_cen_t), sigma_trailing=float(sigma_trail_t)))


# ── S22. Sampling interval: 50-s vs 5-s tuning  [Sec. 4.5, 5.1] ────────────────
#
# A (Q, R) pair tuned at one sampling interval does not give the same smoothing
# time constant at another. (Q, R) tuned on a 1-in-10 subsample (50 s) and
# applied at 5 s is compared with (Q*, R*) tuned at 5 s.
print('\n' + '=' * 70)
print('S22. Sampling-interval consistency')
print('=' * 70)

BOUNDS_50S = [[-2.0, 2.0], [0.0, 3.5]]   # log10 bounds for the 50-s tuning
Q50, R50, _, _, _ = gp_optimize(tvoc_train, trend_train, n_init=15, n_iter=45, seed=SEED,
                                subsample=10, log_bounds=BOUNDS_50S, verbose=False)
K50, _ = steady_state_gain(Q50, R50)

h  = tvoc_holdout
f_50_at5   = kalman_rw(h, Q50, R50, P0=R50)               # 50-s-tuned (Q, R) applied at 5 s
f_5_at5    = kalman_rw(h, Q_opt, R_opt, P0=R_opt)         # tuned at 5 s
f_50_at50  = kalman_rw(h[::10], Q50, R50, P0=R50)         # 50-s-tuned (Q, R) at 50 s
obj_50_at5   = bal_obj(f_50_at5, h, TREND_H)
obj_5_at5    = bal_obj(f_5_at5, h, TREND_H)
obj_50_at50  = bal_obj(f_50_at50, h[::10], TREND_H[::10])

print(f'  {"":38s} {"Q*":>9} {"R*":>9} {"K_ss":>7} {"tau (s)":>9} {"held-out J":>11}')
print(f'  {"Tuned at 50 s, evaluated at 50 s":38s} {Q50:9.3f} {R50:9.2f} {K50:7.4f} '
      f'{time_const_s(K50, 50):9.1f} {obj_50_at50:11.4f}')
print(f'  {"Tuned at 50 s, DEPLOYED at 5 s":38s} {Q50:9.3f} {R50:9.2f} {K50:7.4f} '
      f'{time_const_s(K50, 5):9.1f} {obj_50_at5:11.4f}')
print(f'  {"Tuned at 5 s, deployed at 5 s":38s} {Q_opt:9.4f} {R_opt:9.2f} {_K_ss:7.4f} '
      f'{time_const_s(_K_ss, 5):9.1f} {obj_5_at5:11.4f}')
print(f'\n  Smoothing time constant changes by x{time_const_s(K50, 50)/time_const_s(K50, 5):.1f} '
      f'when the 50-s-tuned (Q*,R*) is applied at 5 s.')
print(f'  Held-out objective (5 s): {obj_50_at5:.4f} (tuned at 50 s) -> {obj_5_at5:.4f} (tuned at 5 s), '
      f'{(obj_50_at5 - obj_5_at5) / obj_50_at5 * 100:.1f}% lower.')
print('  Tuning (Days 1-3) and testing (Days 4-16 + 10-fold CV) use separate periods and the')
print(f'  same {DEPLOY_DT_S}-s interval as deployment.')
RESULTS.update(dict(Q_opt=float(Q_opt), R_opt=float(R_opt), K_ss=float(_K_ss),
                    sigma_post=float((_K_ss * R_opt) ** 0.5),
                    tau_5s_tuned_s=float(time_const_s(_K_ss, 5)),
                    tuned_50s=dict(Q=float(Q50), R=float(R50), K=float(K50),
                               tau_at_50s=float(time_const_s(K50, 50)),
                               tau_when_used_at_5s=float(time_const_s(K50, 5)),
                               J_heldout_at5s=float(obj_50_at5), J_heldout_at50s=float(obj_50_at50)),
                    J_heldout_gpo_5s=float(obj_5_at5)))


# ── S23. Held-out performance and tuning cost  [Sec. 5.1, Table 2] ─────────────
print('\n' + '=' * 70)
print('S23. Test performance and tuning cost')
print('=' * 70)

t0 = time.perf_counter()
Qc, _, _, yc, _ = gp_optimize(tvoc_train, trend_train, n_init=15, n_iter=45, seed=SEED, verbose=False)
t_gpo = time.perf_counter() - t0
print(f'  GPO re-run (same seed) reproduces Q* : {np.isclose(Qc, Q_opt)}')

candidates = {
    'KF, GPO (5-s tuned)'         : kalman_rw(h, Q_opt, R_opt, P0=R_opt),
    f'ES, alpha*={alpha_ref:.4f} (1-D, 5-s)': exp_smooth(h, alpha_ref),
    f'ES, alpha*={alpha_star:.4f} (grid)'   : exp_smooth(h, alpha_star),
    f'ES, alpha=K_ss(50-s)={K50:.4f}'       : exp_smooth(h, K50),
    'ES, alpha=0.05 (default)'     : exp_smooth(h, 0.05),
    'Moving average, w=60'         : moving_average(h, 60),
}
day_h = df.loc[holdout_mask, 'day_n'].values
rr_all = np.mean(np.diff(h) ** 2) + 1e-9
rf_all = np.mean((h - TREND_H) ** 2) + 1e-9
rows = []
print(f'\n  {"Method":<34} {"J":>8} {"rough":>8} {"fidel":>8}')
for name, f in candidates.items():
    rough = np.mean(np.diff(f) ** 2) / rr_all
    fid = np.mean((f - TREND_H) ** 2) / rf_all
    J = 0.5 * rough + 0.5 * fid
    rows.append((name, J, rough, fid))
    print(f'  {name:<34} {J:8.5f} {rough:8.5f} {fid:8.5f}')

f_g = candidates['KF, GPO (5-s tuned)']
f_a = candidates[f'ES, alpha*={alpha_ref:.4f} (1-D, 5-s)']
daily_diff = []
for d in np.unique(day_h):
    m = day_h == d
    daily_diff.append(bal_obj(f_g[m], h[m], TREND_H[m]) - bal_obj(f_a[m], h[m], TREND_H[m]))
daily_diff = np.array(daily_diff)
print(f'\n  Per-day J(GPO) - J(ES alpha*): median {np.median(daily_diff):+.5f}, '
      f'range [{daily_diff.min():+.5f}, {daily_diff.max():+.5f}], '
      f'{(daily_diff < 0).sum()}/{len(daily_diff)} days GPO lower')

print(f'\n  Tuning cost (same machine, Days 1-{TRAIN_DAYS}, {len(tvoc_train):,} samples):')
print(f'    GPO          : {len(yc):3d} objective evaluations, {t_gpo:6.1f} s wall-clock')
print(f'    1-D grid     : {len(GRID_ALPHAS):3d} objective evaluations, {t_grid:6.1f} s wall-clock')
print(f'    1-D refined  : {len(GRID_ALPHAS) + _n_ref[0]:3d} objective evaluations, '
      f'{t_grid + t_refine:6.1f} s wall-clock (grid + bounded refinement)')
print('  (An objective evaluation costs about the same for both: one pass of the recursion.)')
print('\nINTERPRETATION: test performance of GPO and the 1-D search is practically')
print('  identical; the 1-D search needs one parameter, whereas GPO needs two and returns a')
print('  (Q,R) pair of which only the ratio is identified. The advantage of GPO is therefore')
print('  convenience and extensibility, not accuracy.')
RESULTS['test_perf'] = {r[0]: dict(J=float(r[1]), rough=float(r[2]), fid=float(r[3])) for r in rows}
RESULTS['daily_diff_gpo_minus_alpha'] = dict(median=float(np.median(daily_diff)),
                                            min=float(daily_diff.min()), max=float(daily_diff.max()),
                                            n_days=int(len(daily_diff)), n_gpo_lower=int((daily_diff < 0).sum()))
RESULTS['tuning_cost'] = dict(gpo_evals=int(len(yc)), gpo_s=float(t_gpo),
                              grid_evals=int(len(GRID_ALPHAS)), grid_s=float(t_grid),
                              refine_evals=int(_n_ref[0]), refine_s=float(t_refine))


# ── S24. Covariance-scale dependence of sqrt(K_ss R)  [Sec. 6, Table S4] ───────
print('\n' + '=' * 70)
print('S24. Covariance-scale dependence of sqrt(K_ss * R)')
print('=' * 70)

seg = tvoc_holdout[:20000]
f_ref = kalman_rw(seg, Q_opt, R_opt, P0=R_opt)
print(f'  Reference (Q*,R*) = ({Q_opt:.5f}, {R_opt:.4f}), K_ss = {_K_ss:.4f}')
print(f'  {"scale c":>8} {"Q=cQ*":>11} {"R=cR*":>11} {"K_ss":>8} {"sqrt(K_ss R)":>13} {"max|dx| vs ref":>15}')
scale_rows = []
for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
    Qc_, Rc_ = c * Q_opt, c * R_opt
    Kc, _ = steady_state_gain(Qc_, Rc_)
    fc = kalman_rw(seg, Qc_, Rc_, P0=Rc_)
    s = (Kc * Rc_) ** 0.5
    scale_rows.append((c, Qc_, Rc_, Kc, s, float(np.max(np.abs(fc - f_ref)))))
    print(f'  {c:8.2f} {Qc_:11.5f} {Rc_:11.4f} {Kc:8.4f} {s:13.3f} {np.max(np.abs(fc - f_ref)):15.2e}')
print('\n  -> K_ss and the filtered output are unchanged; sqrt(K_ss R) scales with sqrt(c).')
print('     It is a model-scale quantity, NOT an empirical uncertainty of the TVOC estimate.')

inn_h_emp = tvoc_holdout - kf_opt_h
print(f'\n  Empirical residual std (held-out)        : {np.std(inn_h_emp):.2f} ppb')
print(f'  Robust (MAD-based) residual std          : {1.4826 * np.median(np.abs(inn_h_emp - np.median(inn_h_emp))):.2f} ppb')
print(f'  Median centered rolling sigma (detection): {np.nanmedian(roll_sigma_offline):.2f} ppb')
print(f'  Model value sqrt(K_ss R*)                : {(_K_ss * R_opt) ** 0.5:.2f} ppb')
print('  The detection rule uses the EMPIRICAL rolling sigma, not sqrt(K_ss R*).')

print('\n  Parameters to put in the edge-deployment script (5-s cadence):')
print(f'    Q_OPT = {Q_opt:.6g}')
print(f'    R_OPT = {R_opt:.6g}')
print('    P0    = R_OPT')
RESULTS['sigma_scale_demo'] = [dict(c=r[0], Q=r[1], R=r[2], K=r[3], sigma=r[4], max_dx=r[5]) for r in scale_rows]
RESULTS['innovation_std_empirical_heldout'] = float(np.std(inn_h_emp))
RESULTS['edge_constants'] = dict(Q_OPT=float(Q_opt), R_OPT=float(R_opt))


# ── S25. Fold-level paired differences  [Sec. 5.2, Table 3] ────────────────────
print('\n' + '=' * 70)
print('S25. Fold-level paired differences')
print('=' * 70)

fold_sizes = [(len(a), len(b)) for a, b in tscv.split(tvoc)]
d_g = np.array(cv_obj['KF_gpo']) - np.array(cv_obj['MA'])        # > 0: MA lower (better)
nf = len(d_g)
print(f'  {"Fold":>4} {"n_train":>8} {"n_val":>7} {"J_MA":>8} {"J_GPO":>8} {"GPO-MA":>9}')
for i in range(nf):
    print(f'  {i + 1:4d} {fold_sizes[i][0]:8,} {fold_sizes[i][1]:7,} {cv_obj["MA"][i]:8.4f} '
          f'{cv_obj["KF_gpo"][i]:8.4f} {d_g[i]:+9.4f}')
W_stat, p_exact = stats.wilcoxon(d_g, method='exact')
p_sign = stats.binomtest(int((d_g > 0).sum()), nf, 0.5).pvalue
signs = np.array(list(product([-1, 1], repeat=nf)))
perm_means = (signs * d_g).mean(axis=1)
p_perm = float(np.mean(np.abs(perm_means) >= abs(d_g.mean()) - 1e-12))
walsh = [(d_g[i] + d_g[j]) / 2 for i in range(nf) for j in range(i, nf)]
hl = float(np.median(walsh))
rng_b = np.random.RandomState(SEED)
def _mbb(x, block=3, B=5000):
    """Moving-block bootstrap 95% CI of the mean (uses rng_b)."""
    k = int(np.ceil(len(x) / block)); out = []
    for _ in range(B):
        st = rng_b.randint(0, len(x) - block + 1, k)
        out.append(np.concatenate([x[s:s + block] for s in st])[:len(x)].mean())
    return np.percentile(out, [2.5, 97.5])
ci_mbb = _mbb(d_g)
ac1 = float(pd.Series(d_g).autocorr(1))
print(f'\n  mean diff {d_g.mean():+.4f}, median {np.median(d_g):+.4f}, HL estimate {hl:+.4f}, '
      f'range [{d_g.min():+.4f}, {d_g.max():+.4f}]')
print(f'  exact Wilcoxon: W = {W_stat:.0f}, two-sided p = {p_exact:.5f}  '
      f'(smallest attainable for n={nf}: {2 / 2 ** nf:.5f})')
print(f'  sign test p = {p_sign:.5f};   sign-flip permutation (mean) p = {p_perm:.5f}')
print(f'  moving-block bootstrap (block 3) 95% CI of mean diff: [{ci_mbb[0]:+.4f}, {ci_mbb[1]:+.4f}]')
print(f'  lag-1 autocorrelation of the fold differences: {ac1:+.2f}  (n = {nf}, very imprecise)')
print('\nINDEPENDENCE: validation windows of TimeSeriesSplit are disjoint, but the TRAINING')
print('  sets are nested (expanding) and adjacent windows are serially correlated, so fold scores')
print('  are not independent. The Wilcoxon / permutation p-values are therefore descriptive; the')
print('  consistent sign in all folds and the block-bootstrap interval are the evidence relied on.')
pd.DataFrame({'fold': np.arange(1, nf + 1), 'n_train': [a for a, _ in fold_sizes],
              'n_val': [b for _, b in fold_sizes],
              **{f'J_{k}': cv_obj[k] for k in CV_NAMES},
              'GPO_minus_MA': d_g}).to_csv(OUT_PATH + 'Table3_fold_level_differences.csv', index=False)
print('  saved Table3_fold_level_differences.csv')
print('  Median CV objective: ' + ', '.join(f'{k} {np.median(v):.4f}' for k, v in cv_obj.items()) + '   (fold 1 dominates the means)')
RESULTS['fold_diffs_gpo_minus_ma'] = d_g.tolist()
RESULTS['wilcoxon_exact'] = dict(W=float(W_stat), p=float(p_exact), p_sign=float(p_sign), p_perm=p_perm,
                                 HL=hl, block_boot_ci=[float(ci_mbb[0]), float(ci_mbb[1])], lag1=ac1)
RESULTS['cv_mean'] = {k: float(np.mean(v)) for k, v in cv_obj.items()}
RESULTS['cv_median'] = {k: float(np.median(v)) for k, v in cv_obj.items()}


# ── S26. Ceiling readings and forward fill  [Sec. 3.2] ─────────────────────────
print('\n' + '=' * 70)
print('S26. Forward-fill transparency')
print('=' * 70)
raw_all = df['TVOC_raw'].values.astype(float)
ceil = raw_all >= SAT_THRESHOLD
edges = np.diff(np.concatenate([[0], ceil.astype(int), [0]]))
run_starts = np.where(edges == 1)[0]
run_ends = np.where(edges == -1)[0] - 1
run_len = run_ends - run_starts + 1
dts = np.diff(df['Timestamp'].values).astype('timedelta64[s]').astype(int)
print(f'  Readings at the 60,000-ppb firmware ceiling : {ceil.sum():,} ({ceil.mean() * 100:.3f}% of {n:,})')
print(f'  Number of ceiling runs / longest run        : {len(run_len):,} / {run_len.max() if len(run_len) else 0} samples')
print(f'  First sample at ceiling (would stay NaN)    : {bool(ceil[0])}')
print('  Method: single forward fill (carry the last valid earlier reading), done ONCE on the')
print('          full record BEFORE any train/test or fold split. No interpolation is used,')
print('          so no future reading ever enters a filled value (causal).')
print(f'  Timestamp gaps != 5 s                       : {(dts != 5).sum():,} (max gap {dts.max()} s)')
by_day = pd.Series(ceil).groupby(df['day_n'].values).sum()
print('  Ceiling readings per day-group: ' + ', '.join(f'D{int(k)}:{int(v)}' for k, v in by_day.items() if v > 0))

print('\n  Where do filled values sit relative to the evaluation splits?')
print(f'    train (Days 1-{TRAIN_DAYS}) : {int(ceil[train_mask.values].sum()):,}   '
      f'holdout : {int(ceil[holdout_mask.values].sum()):,}')
carry = []
for i, (_, va_i) in enumerate(tscv.split(tvoc)):
    v0 = va_i[0]
    n_val = int(ceil[va_i].sum())
    crosses = bool(ceil[v0] and v0 > 0 and ceil[v0 - 1])      # run continues across the fold boundary
    carry.append((i + 1, n_val, crosses))
print('    10-fold validation windows (n filled, run crosses boundary): ' +
      ', '.join(f'F{a}:{b}{"*" if c else ""}' for a, b, c in carry))
print('    (* = a filled run starts in the previous fold; its value is carried causally forward)')

alt = pd.Series(np.where(ceil, np.nan, raw_all)).interpolate(limit_direction='both').values
alt_h = alt[holdout_mask.values]
trend_alt = local_trend(alt_h, 360)
Jf = bal_obj(kalman_rw(tvoc_holdout, Q_opt, R_opt, P0=R_opt), tvoc_holdout, TREND_H)
Ja = bal_obj(kalman_rw(alt_h, Q_opt, R_opt, P0=R_opt), alt_h, trend_alt)
print(f'\n  Sensitivity: held-out J with forward fill = {Jf:.5f}; with (non-causal) linear interpolation = {Ja:.5f} '
      f'({(Ja - Jf) / Jf * 100:+.2f}%)')
RESULTS['ffill'] = dict(n_ceiling=int(ceil.sum()), n_runs=int(len(run_len)), longest_run=int(run_len.max()) if len(run_len) else 0,
                        in_train=int(ceil[train_mask.values].sum()), in_holdout=int(ceil[holdout_mask.values].sum()),
                        gaps_not_5s=int((dts != 5).sum()), J_ffill=float(Jf), J_interp=float(Ja))


# ── S27. Study duration and Table 1  [Sec. 3.2, Table 1] ───────────────────────
print('\n' + '=' * 70)
print('S27. Duration facts and Table 1')
print('=' * 70)
t_first, t_last = pd.Timestamp(ts.min()), pd.Timestamp(ts.max())
elapsed_d = n * 5 / 86400
n_cal = df['Timestamp'].dt.date.nunique()
n_dg = int(df['day_n'].max())
print(f'  First / last timestamp : {t_first:%d %b %Y %H:%M:%S}  /  {t_last:%d %b %Y %H:%M:%S}')
print(f'  Samples x 5 s          : {n:,} x 5 s = {elapsed_d:.2f} days')
print(f'  Calendar dates touched : {n_cal};   24-h day-groups (D1..D{n_dg}), D1 starts {t_first:%H:%M}')
print(f'  Summary                : "The deployment lasted {elapsed_d:.1f} days ({n:,} samples at 5 s), '
      f'spanning {n_cal} calendar dates and analysed as {n_dg} consecutive 24-h day-groups."')
print('  Number format: comma = thousands separator, dot = decimal point.')

def fmt(x, d=1):
    return f'{x:,.{d}f}'

rows = []
for d_, g in df.groupby('day_n'):
    idx = g.index.values
    rows.append(dict(
        Day=f'D{int(d_)}', Start=f'{pd.Timestamp(g["Timestamp"].iloc[0]):%d %b %H:%M}',
        N=int(len(g)), TVOC_mean=g['TVOC (ppb)'].mean(), TVOC_filt_mean=kf_opt[idx].mean(),
        TVOC_SD=g['TVOC (ppb)'].std(), TVOC_P95=np.percentile(g['TVOC (ppb)'], 95),
        eCO2_mean=g['eCO2 (ppm)'].mean(), T_mean=g['Temperature (C)'].mean(), RH_mean=g['Humidity (%)'].mean()))
t1 = pd.DataFrame(rows)
t1.to_csv(OUT_PATH + 'Table1_daily_summary_numeric.csv', index=False)
t1f = pd.DataFrame({
    'Day': t1.Day, 'Start': t1.Start, 'N': t1.N.map(lambda v: f'{v:,}'),
    'TVOC mean (ppb)': t1.TVOC_mean.map(fmt), 'TVOC filtered mean (ppb)': t1.TVOC_filt_mean.map(fmt),
    'TVOC SD (ppb)': t1.TVOC_SD.map(fmt), 'TVOC P95 (ppb)': t1.TVOC_P95.map(fmt),
    'eCO2 mean (ppm)': t1.eCO2_mean.map(fmt), 'T mean (C)': t1.T_mean.map(fmt),
    'RH mean (%)': t1.RH_mean.map(fmt)})
t1f.to_csv(OUT_PATH + 'Table1_daily_summary.csv', index=False)
print('\n' + t1f.to_string(index=False))
print(f'\n  Overall TVOC mean (ppb): {fmt(tvoc.mean())}   (after forward-filling ceiling readings)')
RESULTS['duration'] = dict(elapsed_days=float(elapsed_d), n_samples=int(n), calendar_dates=int(n_cal),
                           day_groups=n_dg, first=str(t_first), last=str(t_last),
                           overall_mean_tvoc=float(tvoc.mean()))


# ── S28. Calendar-date statistics and weekend comparison  [Sec. 5.5, Table S7] ────
print('\n' + '=' * 70)
print('S28. Samples per day and weekend analysis')
print('=' * 70)
print('  A full 24-h day holds 17,280 samples. Day-group sizes: ' +
      ', '.join(f'D{int(k)}:{int(v):,}' for k, v in df.groupby('day_n').size().items()))
dd = pd.DataFrame({'date': df['Timestamp'].dt.date.values, 'dow': df['Timestamp'].dt.dayofweek.values,
                   'tv': tvoc, 'inn': tvoc - kf_opt})
cal = dd.groupby('date').agg(N=('tv', 'size'), dow=('dow', 'first'), med=('tv', 'median'),
                             mean=('tv', 'mean'), sd=('tv', 'std'), inn_sd=('inn', 'std'),
                             p95=('tv', lambda x: np.percentile(x, 95))).reset_index()
cal['weekend'] = cal.dow >= 5
full = cal[cal.N >= 15000]
print(f'\n  {"date":<12}{"dow":>4}{"N":>8}{"median":>9}{"mean":>9}{"SD":>9}{"resSD":>9}{"P95":>9}')
for _, r in cal.iterrows():
    print(f'  {str(r.date):<12}{["Mo","Tu","We","Th","Fr","Sa","Su"][int(r.dow)]:>4}{int(r.N):>8,}'
          f'{r["med"]:>9.1f}{r["mean"]:>9.1f}{r.sd:>9.1f}{r.inn_sd:>9.2f}{r.p95:>9.1f}'
          f'{"  weekend" if r.weekend else ""}{"  (partial)" if r.N < 15000 else ""}')
we, wd = full[full.weekend], full[~full.weekend]
if len(we) and len(wd):
    _, p_u = stats.mannwhitneyu(we['inn_sd'], wd['inn_sd'], alternative='two-sided')
    _, p_u2 = stats.mannwhitneyu(we['med'], wd['med'], alternative='two-sided')
    print(f'\n  Full days: {len(we)} weekend vs {len(wd)} weekday')
    print(f'  Residual SD     weekend median {we.inn_sd.median():.2f} vs weekday {wd.inn_sd.median():.2f}  '
          f'(Mann-Whitney p = {p_u:.3f})')
    print(f'  TVOC median     weekend median {we["med"].median():.1f} vs weekday {wd["med"].median():.1f}  '
          f'(Mann-Whitney p = {p_u2:.3f})')
    rank = full.inn_sd.rank(method='min')
    for _, r in we.iterrows():
        print(f'    {r.date}: residual SD {r.inn_sd:.2f} -> rank {int(rank[r.name])} of {len(full)} (1 = quietest)')
print('  With five weekend dates the comparison is descriptive.')
RESULTS['weekend'] = dict(n_weekend_days=int(len(we)), n_weekday=int(len(wd)),
                          inn_sd_weekend_median=float(we.inn_sd.median()) if len(we) else None,
                          inn_sd_weekday_median=float(wd.inn_sd.median()) if len(wd) else None)


# ── S29. Dropout gain recovery and stuck-sensor screening  [Sec. 4.3, Table S2, Fig. S2] ────
print('\n' + '=' * 70)
print('S29. Sensor fault and gain recovery')
print('=' * 70)

def kalman_trace(z, Q, R, miss=None, P0=None):
    """Random-walk KF; miss[i]=True -> prediction only (no update). Returns x, K_t, P_prior."""
    x, P = float(z[0]), (R if P0 is None else float(P0))
    N_ = len(z)
    out, Kt, Pp = np.empty(N_), np.full(N_, np.nan), np.empty(N_)
    for i in range(N_):
        P += Q
        Pp[i] = P
        if miss is not None and miss[i]:
            out[i] = x
            continue
        K = P / (P + R)
        x += K * (z[i] - x)
        P = (1 - K) * P
        out[i], Kt[i] = x, K
    return out, Kt, Pp

seg = tvoc_holdout[:30000]
t_gap0 = 5000
print(f'  K_ss = {_K_ss:.4f}.  After a dropout the filter predicts only (P grows by Q per missed sample),')
print('  so the first gain after the gap is larger and returns to K_ss by the Riccati recursion.')
print(f'  {"gap":>8} {"samples":>8} {"K first":>8} {"P_prior/R":>10} {"steps to |K-Kss|<1%":>20} {"time (s)":>9}')
gap_rows = []
for label, m in [('10 s', 2), ('1 min', 12), ('10 min', 120), ('1 h', 720), ('6 h', 4320)]:
    miss = np.zeros(len(seg), bool)
    miss[t_gap0:t_gap0 + m] = True
    _, Kt, Pp = kalman_trace(seg, Q_opt, R_opt, miss)
    k_after = Kt[t_gap0 + m:]
    steps = int(np.argmax(np.abs(k_after - _K_ss) / _K_ss < 0.01))
    gap_rows.append(dict(gap=label, samples=m, K_first=float(k_after[0]), P_over_R=float(Pp[t_gap0 + m] / R_opt),
                         steps_to_1pct=steps, seconds=steps * 5))
    print(f'  {label:>8} {m:8d} {k_after[0]:8.4f} {Pp[t_gap0 + m] / R_opt:10.2f} {steps:20d} {steps * 5:9d}')
print('  For long gaps K_first -> 1: the filter re-anchors to the first valid reading (desired).')

# Stuck-sensor screening: runs of identical consecutive raw readings in the record
chg = np.concatenate([[True], np.diff(raw_all) != 0])
grp = np.cumsum(chg)
run_id_len = np.bincount(grp)[1:]                       # length of each constant run
run_val = raw_all[np.where(chg)[0]]                      # value of each constant run
print('\n  Stuck-sensor screening (identical consecutive raw readings, ceiling excluded):')
for L in (12, 60, 120, 720):
    cnt = int(((run_id_len >= L) & (run_val < SAT_THRESHOLD)).sum())
    print(f'    runs >= {L:4d} samples ({L * 5 / 60:6.1f} min): {cnt}')
print('  A KF alone cannot see a stuck sensor (innovation -> 0, estimate -> stuck value); a run-length')
print('  rule on the raw readings (above) can serve as a supervisory check.')
RESULTS['sensor_gap_recovery'] = gap_rows

_rc_main = dict(plt.rcParams); plt.rcParams.update(SUPP_RC)
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.4))
miss = np.zeros(len(seg), bool); miss[t_gap0:t_gap0 + 120] = True
_, Kt, Pp = kalman_trace(seg, Q_opt, R_opt, miss)
w0, w1 = t_gap0 - 50, t_gap0 + 400
ax[0].plot(np.arange(w0, w1) * 5 / 60, Kt[w0:w1], color='#2C3E50')
ax[0].axvspan(t_gap0 * 5 / 60, (t_gap0 + 120) * 5 / 60, color='tomato', alpha=0.2, label='10-min dropout')
ax[0].axhline(_K_ss, color='black', ls=':', label=rf'$K_{{\mathrm{{ss}}}}$ = {_K_ss:.4f}')
ax[0].set_xlabel('Time (min)'); ax[0].set_ylabel(r'Kalman gain $K_t$'); ax[0].legend(); ax[0].set_title('(a)', loc='left')
ax[1].semilogy(np.arange(w0, w1) * 5 / 60, Pp[w0:w1] / R_opt, color='#8E44AD')
ax[1].axvspan(t_gap0 * 5 / 60, (t_gap0 + 120) * 5 / 60, color='tomato', alpha=0.2)
ax[1].set_xlabel('Time (min)'); ax[1].set_ylabel(r'$P_t^{-}/R$'); ax[1].set_title('(b)', loc='left')
plt.tight_layout()
plt.savefig(OUT_PATH + 'FigS2_dropout_gain_recovery.png', bbox_inches='tight', dpi=300)
plt.savefig(OUT_PATH + 'FigS2_dropout_gain_recovery.pdf', bbox_inches='tight')
plt.close('all')
plt.rcParams.update(_rc_main)


# ── S30. Heuristic and adaptive filter sensitivity  [Sec. 4.4, Table S3] ───────
print('\n' + '=' * 70)
print('S30. Heuristic (Q,R) and adaptive-window sensitivity')
print('=' * 70)

def kalman_adaptive_trace(z, Q, R, window=100):
    """Same recursion as kalman_adaptive but also returns K_t and R_t (running-sum window)."""
    x, P = float(z[0]), 1.0
    N_ = len(z)
    out, Kt, Rt = np.empty(N_), np.empty(N_), np.empty(N_)
    buf = np.zeros(window); s2 = 0.0
    for i in range(N_):
        P += Q
        K = P / (P + R)
        inn = z[i] - x
        x += K * inn
        P = (1 - K) * P
        j = i % window
        s2 += inn * inn - buf[j]
        buf[j] = inn * inn
        if i >= window:
            R = max(s2 / window - P, 0.01)
        out[i], Kt[i], Rt[i] = x, K, R
    return out, Kt, Rt

_chk = kalman_adaptive(tvoc_holdout[:4000], Q_opt, R_opt, window=100)
_chk2 = kalman_adaptive_trace(tvoc_holdout[:4000], Q_opt, R_opt, window=100)[0]
print(f'  Trace implementation reproduces kalman_adaptive: max|diff| = {np.max(np.abs(_chk - _chk2)):.2e}')

print('\n  (a) Heuristic KF is a FIXED-parameter filter in this study (Q, R never updated):')
print(f'      {"Q":>8} {"R":>8} {"lambda=Q/R":>11} {"K_ss":>8} {"held-out J":>11}')
heur_rows = []
for Q_, R_ in [(0.1, 2.0), (1.0, 20.0), (0.1, 20.0), (1.0, 2.0), (10.0, 2.0)]:
    K_, _ = steady_state_gain(Q_, R_)
    J_ = bal_obj(kalman_rw(tvoc_holdout, Q_, R_, P0=R_), tvoc_holdout, TREND_H)
    heur_rows.append(dict(Q=Q_, R=R_, K=float(K_), J=float(J_)))
    print(f'      {Q_:8.2f} {R_:8.2f} {Q_ / R_:11.4f} {K_:8.4f} {J_:11.5f}')
print('      Same ratio -> same gain (first two rows). Only the adaptive filter treats (Q0,R0) as an')
print('      initialisation, because its R is re-estimated online.')

print(f'\n  (b) Adaptive KF, window = number of past innovations in the R estimate '
      f'(100 samples = {100 * 5 / 60:.1f} min):')
print(f'      {"window":>7} {"min":>7} {"held-out J":>11} {"mean K_t":>9} {"median K_t":>11} {"min K_t":>8} {"max K_t":>8} {"mean R_t":>10}')
ad_rows = []
for w_ in (30, 100, 300, 1000):
    f_, Kt_, Rt_ = kalman_adaptive_trace(tvoc_holdout, Q_opt, R_opt, window=w_)
    J_ = bal_obj(f_, tvoc_holdout, TREND_H)
    ad_rows.append(dict(window=w_, J=float(J_), meanK=float(Kt_.mean()), medK=float(np.median(Kt_)),
                        minK=float(Kt_.min()), maxK=float(Kt_.max()), meanR=float(Rt_.mean())))
    print(f'      {w_:7d} {w_ * 5 / 60:7.1f} {J_:11.4f} {Kt_.mean():9.4f} {np.median(Kt_):11.4f} '
          f'{Kt_.min():8.4f} {Kt_.max():8.4f} {Rt_.mean():10.1f}')
print(f'      (GPO fixed-gain filter, K_ss = {_K_ss:.4f}, J = {obj_5_at5:.4f} for comparison)')

print('\n  (c) Adaptive KF initial (Q0,R0), window = 100:')
ad_init = []
for Q_, R_ in [(0.1, 2.0), (Q_opt, R_opt), (10.0, 10.0), (1000.0, 1000.0)]:
    f_, Kt_, Rt_ = kalman_adaptive_trace(tvoc_holdout, Q_, R_, window=100)
    J_ = bal_obj(f_, tvoc_holdout, TREND_H)
    ad_init.append(dict(Q0=float(Q_), R0=float(R_), J=float(J_), meanK=float(Kt_.mean())))
    print(f'      Q0={Q_:9.4f} R0={R_:9.3f}  J = {J_:8.4f}   mean K_t = {Kt_.mean():.4f}')
RESULTS['heuristic_rows'] = heur_rows
RESULTS['adaptive_window_rows'] = ad_rows
RESULTS['adaptive_init_rows'] = ad_init


# ── S31. Numerical safeguards  [Sec. 4.5, Table S1] ────────────────────────────
print('\n' + '=' * 70)
print('S31. Divergence / singularity safeguards')
print('=' * 70)

def kalman_rw_safe(z, Q, R, P0=None, P_max=1e12, eps=1e-12):
    """Guarded random-walk KF. Skips non-finite readings (prediction only), caps P,
    and verifies the innovation variance S = P + R is positive before dividing."""
    if not (np.isfinite(Q) and np.isfinite(R) and Q >= 0 and R > 0):
        raise ValueError('need finite Q >= 0 and R > 0')
    z = np.asarray(z, float)
    first = z[np.isfinite(z)]
    x = float(first[0]) if len(first) else 0.0
    P = R if P0 is None else float(P0)
    out = np.empty(len(z)); n_skip = n_cap = n_eps = 0
    for i, y in enumerate(z):
        P += Q
        if P > P_max:
            P, n_cap = P_max, n_cap + 1
        if not np.isfinite(y):
            out[i] = x; n_skip += 1; continue
        S = P + R
        if S < eps:
            S, n_eps = eps, n_eps + 1
        K = P / S
        x += K * (y - x)
        P = (1 - K) * P
        out[i] = x
    return out, dict(skipped=n_skip, capped=n_cap, eps_floor=n_eps)

base = tvoc_holdout[:5000].copy()
f_plain = kalman_rw(base, Q_opt, R_opt, P0=R_opt)
f_safe, _ = kalman_rw_safe(base, Q_opt, R_opt, P0=R_opt)
print(f'  Safe version equals the plain filter on clean data: max|diff| = {np.max(np.abs(f_plain - f_safe)):.2e}')
_, K_full, P_full = kalman_trace(tvoc, Q_opt, R_opt)
print(f'  Full {n:,}-sample run: K_t in [{np.nanmin(K_full):.4f}, {np.nanmax(K_full):.4f}], '
      f'P_prior in [{P_full.min():.3f}, {P_full.max():.3f}], min(P+R) = {(P_full + R_opt).min():.3f} > 0')
print('  Scalar filter: the only "inversion" is 1/(P+R). Because R > 0 and P >= 0 this denominator is')
print('  bounded below by R, so it cannot be singular; (1-K)P keeps P >= 0 because 0 <= K < 1.')

stress = []
def _case(name, z, Q, R):
    with np.errstate(all='ignore'):
        try:
            fp = kalman_rw(z, Q, R, P0=R)
            plain_ok = bool(np.all(np.isfinite(fp)))
        except Exception:
            plain_ok = False
        try:
            fs, info = kalman_rw_safe(z, Q, R, P0=R)
            safe_ok = bool(np.all(np.isfinite(fs)))
        except Exception as e:
            safe_ok, info = False, str(e)
    stress.append(dict(case=name, plain_finite=plain_ok, safe_finite=safe_ok, safeguards=str(info)))
    print(f'  {name:<42} plain finite: {str(plain_ok):<5}  safe finite: {str(safe_ok):<5}  {info}')

b = tvoc_holdout[:3000].copy()
_case('baseline (Q*, R*)', b, Q_opt, R_opt)
_case('R = 1e-9 (near-zero measurement noise)', b, Q_opt, 1e-9)
_case('Q = 0 (frozen state, K -> 0)', b, 0.0, R_opt)
_case('R = 1e12, Q = 1e-12', b, 1e-12, 1e12)
_case('Q = 1e12 (huge process noise)', b, 1e12, R_opt)
bb = b.copy(); bb[1500] = 1e9
_case('single 1e9 spike', bb, Q_opt, R_opt)
bb = b.copy(); bb[1000:1100] = np.nan
_case('100 NaN readings', bb, Q_opt, R_opt)
bb = b.copy(); bb[1000] = np.inf
_case('inf reading', bb, Q_opt, R_opt)
_case('constant input (stuck sensor)', np.full(3000, 123.0), Q_opt, R_opt)
_case('constant input, R = 1e-9', np.full(3000, 123.0), Q_opt, 1e-9)
_case('invalid R = 0 (rejected by guard)', b, Q_opt, 0.0)
pd.DataFrame(stress).to_csv(OUT_PATH + 'TableS1_numerical_safeguards.csv', index=False)
print('  saved TableS1_numerical_safeguards.csv')
RESULTS['safeguards'] = stress


# ── S32. Residual-environment association  [Sec. 5.3, Table S6] ──────────────
print('\n' + '=' * 70)
print('S32. Residual vs temperature / humidity: effect size, CI, equivalence')
print('=' * 70)
inn_h = tvoc_holdout - kf_opt_h
EQ_BOUND = 0.10

def corr_report(x, y, label):
    r = stats.pearsonr(x, y)[0]
    rs = stats.spearmanr(x, y)[0]
    a1, a2 = pd.Series(x).autocorr(1), pd.Series(y).autocorr(1)
    n_eff = max(10, len(x) * (1 - a1 * a2) / (1 + a1 * a2))
    se = 1 / np.sqrt(n_eff - 3)
    z_ = np.arctanh(r)
    lo, hi = np.tanh(z_ - 1.96 * se), np.tanh(z_ + 1.96 * se)
    zb = np.arctanh(EQ_BOUND)
    p_tost = max(1 - stats.norm.cdf((z_ + zb) / se), stats.norm.cdf((z_ - zb) / se))
    mdc = np.tanh((1.96 + 0.84) * se)
    print(f'  {label:<30} r = {r:+.4f}  (Spearman {rs:+.4f})  N = {len(x):,}  N_eff = {n_eff:,.0f}')
    print(f'  {"":<30} 95% CI [{lo:+.4f}, {hi:+.4f}]   TOST |rho| < {EQ_BOUND}: p = {p_tost:.3g}   '
          f'min. detectable |rho| (80% power) = {mdc:.3f}')
    return dict(label=label, r=float(r), spearman=float(rs), n=int(len(x)), n_eff=float(n_eff),
                ci=[float(lo), float(hi)], p_tost=float(p_tost), mdc=float(mdc))

corr_rows = []
corr_rows.append(corr_report(inn_h, temp_holdout, 'residual vs T (5 s)'))
corr_rows.append(corr_report(inn_h, humid_holdout, 'residual vs RH (5 s)'))
B5 = 60   # 5-minute block means
m5 = (len(inn_h) // B5) * B5
corr_rows.append(corr_report(inn_h[:m5].reshape(-1, B5).mean(1), temp_holdout[:m5].reshape(-1, B5).mean(1), 'residual vs T (5-min means)'))
corr_rows.append(corr_report(inn_h[:m5].reshape(-1, B5).mean(1), humid_holdout[:m5].reshape(-1, B5).mean(1), 'residual vs RH (5-min means)'))
print(f'\n  Meaning: "near zero" = estimated |r| is small AND its CI lies inside +/-{EQ_BOUND} (equivalence).')
print('  It speaks only to ONE-STEP residuals; slow drift absorbed by the state is not tested here.')
RESULTS['env_corr'] = corr_rows


# ── S33. Filter response above 4,000 ppb  [Sec. 5.6, Fig. S3] ──────────────────
print('\n' + '=' * 70)
print('S33. Filter response above 4,000 ppb')
print('=' * 70)
raw_h, f_h = tvoc_holdout, kf_opt_h
bins = [0, 500, 1000, 2000, 4000, 10000, 60001]
cat = pd.cut(raw_h, bins, right=False)
tab = pd.DataFrame({'raw': raw_h, 'f': f_h, 'ae': np.abs(raw_h - f_h), 'cat': cat}).groupby('cat', observed=True).agg(
    n=('raw', 'size'), mean_raw=('raw', 'mean'), mean_f=('f', 'mean'), mean_abs_innov=('ae', 'mean'))
tab['pct_samples'] = tab.n / tab.n.sum() * 100
print(tab.round(2).to_string())
n4k = int((raw_h >= 4000).sum())
print(f'\n  Readings >= 4,000 ppb in held-out data: {n4k:,} ({n4k / len(raw_h) * 100:.3f}% of samples)')

ev = events_df[events_df.peak_raw_tvoc >= 4000].copy()
ratios, durs = [], []
for _, r in ev.iterrows():
    a, b_ = int(r.start_idx), int(r.end_idx)
    seg_raw = tvoc[a:b_ + 60]
    ratios.append(float(kf_opt[a:b_ + 60].max() / seg_raw.max()))
    durs.append(int(b_ - a))
ev['peak_ratio'] = ratios; ev['n_samples'] = durs
print(f'  Excursions with raw peak >= 4,000 ppb: {len(ev):,}')
if len(ev):
    print(f'  Filtered peak / raw peak: median {np.median(ratios):.3f}, IQR '
          f'[{np.percentile(ratios, 25):.3f}, {np.percentile(ratios, 75):.3f}], max {np.max(ratios):.3f}')
    print(f'  Event length (samples): median {np.median(durs):.0f}, max {np.max(durs)}')
print(f'  Theory: a spike lasting m samples is passed with ratio 1-(1-K_ss)^m '
      f'(m=1: {_K_ss:.3f}; m=12: {1 - (1 - _K_ss) ** 12:.3f}; m=60: {1 - (1 - _K_ss) ** 60:.3f}).')
print('  The filter is LINEAR: it is not saturated or insensitive above 4,000 ppb. What looks like')
print('  insensitivity in a raw-vs-filtered scatter is attenuation of very short spikes by the low gain.')

from matplotlib.ticker import StrMethodFormatter
_rc_main = dict(plt.rcParams); plt.rcParams.update(SUPP_RC)
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7))
sel = raw_h > 0
hb = ax[0].hexbin(raw_h[sel], f_h[sel], gridsize=80, bins='log', mincnt=1, cmap='viridis')
plt.colorbar(hb, ax=ax[0], label='Samples per bin')
lim = max(raw_h.max(), f_h.max())
ax[0].plot([0, lim], [0, lim], 'r--', lw=1, label='1:1')
ax[0].axvline(4000, color='k', ls=':', label='4,000 ppb')
ax[0].set_xlabel('Raw TVOC (ppb)'); ax[0].set_ylabel('GPO-filtered TVOC (ppb)'); ax[0].legend(loc='upper left')
for _a in (ax[0].xaxis, ax[0].yaxis):
    _a.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
ax[0].tick_params(axis='x', labelrotation=30)
ax[0].set_title('(a)', loc='left')
if len(ev):
    sc = ax[1].scatter(ev.n_samples * 5, ev.peak_ratio, c=np.log10(ev.peak_raw_tvoc), s=8, cmap='viridis')
    xs = np.arange(1, max(durs) + 1)
    ax[1].plot(xs * 5, 1 - (1 - _K_ss) ** xs, 'r--', label=r'$1-(1-K_{\mathrm{ss}})^{m}$')
    ax[1].set_xscale('log'); ax[1].set_xlabel('Excursion duration (s)')
    ax[1].set_ylabel('Filtered peak / raw peak')
    ax[1].legend(); plt.colorbar(sc, ax=ax[1], label=r'$\log_{10}$ raw peak (ppb)')
ax[1].set_title('(b)', loc='left')
plt.tight_layout()
plt.savefig(OUT_PATH + 'FigS3_response_above_4000ppb.png', bbox_inches='tight', dpi=300)
plt.savefig(OUT_PATH + 'FigS3_response_above_4000ppb.pdf', bbox_inches='tight')
plt.close('all')
plt.rcParams.update(_rc_main)
RESULTS['above_4000'] = dict(n_samples_heldout=n4k, n_events=int(len(ev)),
                             median_peak_ratio=float(np.median(ratios)) if ratios else None,
                             bins=tab.reset_index().astype({'cat': str}).to_dict('records'))


# ── S34. Ratio-only tuning per fold  [Sec. 5.2, Table S5] ──────────────────────
#
# Only lambda = Q/R is identified, and the 2-D search can drift along the ridge of
# equivalent pairs. Here each fold tunes only log10(lambda) with R = 1 (P0 = R).
# The 'oracle' gain is tuned on the validation window itself (diagnostic only).
print('\n' + '=' * 70)
print('S34. Ratio-only (1-D lambda) tuning per fold: supplementary')
print('=' * 70)

def gp_optimize_ratio(z, trend, n_init=6, n_iter=14, seed=SEED, cap=GPO_CAP, lo=-7.0, hi=0.0):
    """1-D GP/EI search over log10(Q/R) with R = 1. Returns lambda* and J*."""
    rng = np.random.RandomState(seed)
    z_obj = np.clip(z, 0, cap)
    fobj = lambda l: filter_objective(z_obj, 10 ** l, 1.0, trend)
    X = rng.uniform(lo, hi, n_init)[:, None]
    y = np.array([fobj(x[0]) for x in X])
    gp = GaussianProcessRegressor(kernel=C(1.0, (1e-2, 1e2)) * RBF(1.0, (1e-2, 1e2)),
                                  n_restarts_optimizer=3, normalize_y=True, alpha=1e-6, random_state=seed)
    grid = np.linspace(lo, hi, 300)[:, None]
    for _ in range(n_iter):
        gp.fit(X, y)
        mu, sd = gp.predict(grid, return_std=True)
        zs = (y.min() - mu) / (sd + 1e-9)
        ei = (y.min() - mu) * stats.norm.cdf(zs) + sd * stats.norm.pdf(zs)
        xn = grid[np.argmax(ei)]
        X = np.vstack([X, xn]); y = np.append(y, fobj(xn[0]))
    lam = 10 ** X[np.argmin(y), 0]
    return lam, float(y.min())

def _val_J(f, z_val, trend_val):
    """Balanced objective of f on a validation window."""
    rr = np.mean(np.diff(z_val) ** 2) + 1e-9
    rf = np.mean((z_val - trend_val) ** 2) + 1e-9
    return 0.5 * np.mean(np.diff(f) ** 2) / rr + 0.5 * np.mean((f - trend_val) ** 2) / rf

lam_grid = 10 ** np.linspace(-7, 0, 29)
rows_s5 = []
print(f'  {"fold":>4} {"K 2-D":>8} {"K ratio":>8} {"K oracle":>9} {"J 2-D":>8} {"J ratio":>8} {"J oracle":>9} {"J MA":>8} '
      f'{"train mean":>10} {"val mean":>9}')
for fold, (tr_idx, val_idx) in enumerate(tscv.split(tvoc)):
    z_tr, z_val = tvoc[tr_idx], tvoc[val_idx]
    trend_tr, trend_val = local_trend(z_tr, 360), local_trend(z_val, 360)
    lam, _ = gp_optimize_ratio(z_tr, trend_tr)
    K_ratio, _ = steady_state_gain(lam, 1.0)
    z_all = np.concatenate([z_tr, z_val]); sp = len(z_tr)
    J_ratio = _val_J(kalman_rw(z_all, lam, 1.0, P0=1.0)[sp:], z_val, trend_val)
    # oracle: tuned on the validation window (diagnostic, not a valid estimator)
    sc = [_val_J(kalman_rw(z_val, l_, 1.0, P0=1.0), z_val, trend_val) for l_ in lam_grid]
    io = int(np.argmin(sc)); K_or, _ = steady_state_gain(lam_grid[io], 1.0)
    fp = fold_params[fold]
    rows_s5.append(dict(fold=fold + 1, K_2d=fp['K_ss'], K_ratio=float(K_ratio), K_oracle=float(K_or),
                        J_2d=cv_obj['KF_gpo'][fold], J_ratio=float(J_ratio), J_oracle=float(sc[io]),
                        J_ma=cv_obj['MA'][fold], train_mean=float(z_tr.mean()), val_mean=float(z_val.mean()),
                        R_2d=fp['R']))
    r = rows_s5[-1]
    print(f'  {fold + 1:4d} {r["K_2d"]:8.4f} {r["K_ratio"]:8.4f} {r["K_oracle"]:9.4f} {r["J_2d"]:8.4f} '
          f'{r["J_ratio"]:8.4f} {r["J_oracle"]:9.4f} {r["J_ma"]:8.4f} {r["train_mean"]:10.1f} {r["val_mean"]:9.1f}')
t_s5 = pd.DataFrame(rows_s5)
t_s5.to_csv(OUT_PATH + 'TableS5_ratio_only_cv.csv', index=False)
d_r = t_s5.J_ratio.values - t_s5.J_ma.values
Wr, pr = stats.wilcoxon(d_r, method='exact')
print(f'\n  Median J:  MA {t_s5.J_ma.median():.4f} | 2-D GPO {t_s5.J_2d.median():.4f} | ratio-only {t_s5.J_ratio.median():.4f}'
      f' | oracle {t_s5.J_oracle.median():.4f}')
print(f'  Mean J  :  MA {t_s5.J_ma.mean():.4f} | 2-D GPO {t_s5.J_2d.mean():.4f} | ratio-only {t_s5.J_ratio.mean():.4f}')
print(f'  Ratio-only vs MA: W = {Wr:.0f}, p = {pr:.4f}; MA better in {(d_r > 0).sum()}/10 folds')
print(f'  Spread of K across folds: 2-D CV = {t_s5.K_2d.std() / t_s5.K_2d.mean():.2f}, ratio-only CV = {t_s5.K_ratio.std() / t_s5.K_ratio.mean():.2f}')
print(f'  Spread of R* across folds (2-D): {t_s5.R_2d.min():.1f} .. {t_s5.R_2d.max():.1f} (ratio-only: R fixed to 1)')
print('  Reading guide: if J ratio ~ J 2-D, the ridge is not the cause; if fold-1 J stays large and K oracle')
print('  differs from K ratio, the short, quiet training window (train mean vs val mean) is the cause.')
RESULTS['ratio_only_cv'] = t_s5.to_dict('records')
RESULTS['ratio_only_summary'] = dict(median_J=dict(MA=float(t_s5.J_ma.median()), gpo2d=float(t_s5.J_2d.median()),
                                     ratio=float(t_s5.J_ratio.median()), oracle=float(t_s5.J_oracle.median())),
                                     wilcoxon_p_vs_ma=float(pr), n_ma_better=int((d_r > 0).sum()))


# ── S35. Detector threshold sensitivity  [Sec. 5.6, Table 5] ───────────────────
print('\n' + '=' * 70)
print('S35. Detector threshold sensitivity, centered and trailing window')
print('=' * 70)
print(f'  {"k":>4} {"flag cen":>9} {"events cen":>11} {"flag trail":>11} {"events trail":>13}')
ksens = []
for k_ in (2.0, 2.5, 3.0, 3.5, 4.0):
    fc = np.abs(innovations) > k_ * roll_sigma_offline
    ft = np.abs(innovations) > k_ * roll_sigma_causal
    ec, et = len(flags_to_events(fc)), len(flags_to_events(ft))
    ksens.append(dict(k=k_, flag_cen=int(fc.sum()), ev_cen=ec, flag_trail=int(ft.sum()), ev_trail=et))
    print(f'  {k_:4.1f} {int(fc.sum()):9,} {ec:11,} {int(ft.sum()):11,} {et:13,}')
RESULTS['k_sensitivity'] = ksens


# ── S36. Autocorrelation and spectrum  [Sec. 4.1, 4.5] ─────────────────────────
print('\n' + '=' * 70)
print('S36. ACF / PACF / spectrum claims')
print('=' * 70)
ac_ = lambda x, k: float(np.corrcoef(x[:-k], x[k:])[0, 1])
print(f'  ACF (preprocessed, ceiling forward-filled): lag1 = {ac_(tvoc, 1):.4f}, lag2 = {ac_(tvoc, 2):.4f}, '
      f'lag12 = {ac_(tvoc, 12):.4f}')
print(f'  ACF on Winsorised (10,000 ppb) series     : lag1 = {ac_(np.clip(tvoc, 0, GPO_CAP), 1):.4f}')
print(f'  ACF on Days 1-3 only / holdout only        : {ac_(tvoc_train, 1):.4f} / {ac_(tvoc_holdout, 1):.4f}')
pv = pacf(tvoc, nlags=10, method='ywm')
print('  PACF lags 1-10: ' + ' '.join(f'{v:+.3f}' for v in pv[1:]) + f'   (95% bound +/-{1.96 / np.sqrt(len(tvoc)):.4f})')
fw, pw = welch(tvoc - tvoc.mean(), fs=1 / 5, nperseg=2 ** 14)
tot = trapezoid(pw, fw)
for per in (60, 600, 3600):
    lowm = fw <= 1 / per
    print(f'  Share of spectral power at periods >= {per:>4d} s: {trapezoid(pw[lowm], fw[lowm]) / tot * 100:5.1f}%')
RESULTS['eda_claims'] = dict(acf1=ac_(tvoc, 1), acf2=ac_(tvoc, 2), acf12=ac_(tvoc, 12),
                             pacf=[float(v) for v in pv[1:]])


# ── S37. Fig. 4 (cross-validation) and Fig. 8 (excursions)  [Sec. 5.2, 5.6] ────
print('\n' + '=' * 70)
print('S37. Fig. 4 and Fig. 8')
print('=' * 70)
names = ['MA', 'ES', 'KF_heur', 'KF_ar1', 'KF_adap', 'KF_gpo']
labels = ['Moving avg\n(non-causal)', 'Exp. smooth', 'Kalman\nheuristic', 'Kalman\nAR(1)', 'Kalman\nadaptive', 'Kalman\nGPO']
cols = ['#E67E22', '#7F8C8D', '#2980B9', '#27AE60', '#8E44AD', '#C0392B']
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
rng_j = np.random.RandomState(1)
for i, (k, c) in enumerate(zip(names, cols)):
    v = np.array(cv_obj[k])
    ax[0].bar(i, np.median(v), color=c, alpha=0.55, edgecolor='k', lw=0.6, width=0.6)
    ax[0].scatter(i + rng_j.uniform(-0.18, 0.18, len(v)), v, color='k', s=14, zorder=3)
    ax[0].text(i, np.median(v) * 1.15, f'{np.median(v):.2f}', ha='center', fontsize=9)
ax[0].set_yscale('log'); ax[0].set_xticks(range(6)); ax[0].set_xticklabels(labels, fontsize=9)
ax[0].set_ylabel('Balanced objective per fold (log scale; lower = better)')
ax[0].set_title('(a) 10-fold CV: bars = median, dots = individual folds', fontweight='bold')
ax[0].text(0.01, 0.01, 'GPO vs MA: Holm-adjusted p = %.3f; MA lower in %d of 10 folds' %
           (wilcox['MA'][2], int((np.array(cv_obj['KF_gpo']) > np.array(cv_obj['MA'])).sum())),
           transform=ax[0].transAxes, fontsize=8.5, va='bottom')
rcv = [np.mean(cv_eco2[k]) for k in names]
ax[1].bar(range(6), rcv, color=cols, alpha=0.6, edgecolor='k', lw=0.6, width=0.6)
ax[1].set_xticks(range(6)); ax[1].set_xticklabels(labels, fontsize=9)
ax[1].set_ylabel('Mean CV r(eCO$_2$)'); ax[1].set_title('(b) Auxiliary eCO$_2$ consistency (same-sensor channel)', fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_PATH + 'Fig04_cross_validation.png', bbox_inches='tight', dpi=300)
plt.savefig(OUT_PATH + 'Fig04_cross_validation.pdf', bbox_inches='tight')
plt.close('all')

S8 = 12; m8 = (n // S8) * S8
d8 = ts[:m8:S8]
raw8 = tvoc[:m8].reshape(-1, S8).max(1)
f8 = kf_opt[:m8].reshape(-1, S8).mean(1)
fig, ax = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
ax[0].plot(d8, raw8, color='#333333', lw=0.7, label='Raw TVOC (1-min peak envelope)', zorder=2)
ax[0].plot(d8, f8, color=COL['gpo'], lw=1.6, label='GPO Kalman', zorder=3)
big = events_df[events_df.peak_raw_tvoc >= 4000]
ax[0].scatter(pd.to_datetime(big['start_ts']), big['peak_raw_tvoc'], s=14, marker='v', color='#F39C12',
              edgecolor='k', lw=0.3, zorder=4, label=f'Excursion flags with raw peak >= 4,000 ppb (n = {len(big)})')
_lab = []
for _, r in events_df.sort_values('peak_raw_tvoc', ascending=False).iterrows():
    if all(abs(int(r.start_idx) - j) > 720 for j in _lab):          # distinct episodes (> 1 h apart)
        _lab.append(int(r.start_idx))
        ax[0].annotate(f'{pd.Timestamp(r.start_ts):%d %b %H:%M}\n{r.peak_raw_tvoc:,.0f} ppb',
                       xy=(r.start_ts, r.peak_raw_tvoc), xytext=(10, -14 - 6 * len(_lab)), textcoords='offset points',
                       fontsize=8, color='#7B241C')
    if len(_lab) == 4:          # label the four largest distinct episodes
        break
ax[0].set_ylabel('TVOC (ppb)'); ax[0].legend(loc='upper left', fontsize=9)
ax[0].set_title(f'(a) Full range: {len(events_df)} candidate excursions (k = 3.0, centered window); '
                f'{len(big)} have a raw peak >= 4,000 ppb', fontweight='bold')
ax[1].plot(d8, raw8, color='#333333', lw=0.7, label='Raw TVOC (1-min peak envelope)')
ax[1].plot(d8, f8, color=COL['gpo'], lw=1.4, label='GPO Kalman')
small = events_df[events_df.peak_raw_tvoc < 4000]
ax[1].scatter(pd.to_datetime(small['start_ts']), small['peak_raw_tvoc'], s=7, marker='v', color='#F39C12',
              zorder=4, label=f'Excursion flags with raw peak < 4,000 ppb (n = {len(small)})')
ax[1].set_ylim(0, 4000); ax[1].set_ylabel('TVOC (ppb)'); ax[1].legend(loc='upper left', fontsize=9)
ax[1].set_title('(b) Zoom 0-4,000 ppb, where most data and most flags lie', fontweight='bold')
for a_ in ax:
    a_.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    a_.xaxis.set_major_locator(mdates.DayLocator(interval=1))
plt.setp(ax[1].xaxis.get_majorticklabels(), rotation=45, ha='right')
ax[1].set_xlabel('Date (DD Mon 2026)')
plt.tight_layout()
plt.savefig(OUT_PATH + 'Fig08_candidate_excursions.png', bbox_inches='tight', dpi=300)
plt.savefig(OUT_PATH + 'Fig08_candidate_excursions.pdf', bbox_inches='tight')
plt.close('all')
print('  saved Fig04 and Fig08')


# ── S38. Record-level facts  [Sec. 3.1, 3.2, 5.6] ──────────────────────────────
print('\n' + '=' * 70)
print('S38. Record-level facts (eCO2 ceiling readings, largest gap, Day-1 excursions)')
print('=' * 70)
_eco2_hi = df['eCO2 (ppm)'] > 20_000
print(f'  Samples with eCO2 > 20,000 ppm: {int(_eco2_hi.sum())}  '
      f'(max eCO2 = {df["eCO2 (ppm)"].max():,.0f} ppm; '
      f'min raw TVOC among them = {df.loc[_eco2_hi, "TVOC_raw"].min():,.0f} ppb)')
_dt = df['Timestamp'].diff().dt.total_seconds()
_ig = int(_dt.idxmax())
print(f'  Largest gap between consecutive samples: {_dt.max():,.0f} s, '
      f'from {df["Timestamp"].iloc[_ig - 1]} to {df["Timestamp"].iloc[_ig]} (gap ends at this time)')
print(f'  Number of gaps > 5.5 s: {int((_dt > 5.5).sum())}')
print(f'  Excursion events by study day (full record, centered-window detector, {len(events_df)} total):')
_byday = events_df.groupby('day_n').size()
for _d, _c in _byday.items():
    print(f'    Day {int(_d):2d}: {int(_c):4d}')
print(f'  Day-1 excursions: {int(_byday.get(1, 0))}')
print(f'  Excursions with raw peak >= 4,000 ppb (full record): '
      f'{int((events_df["peak_raw_tvoc"] >= 4000).sum())}')
print('  Median raw TVOC and daily SD ranks by calendar date: see S28.')


# ── S39. Further numbers quoted in the paper  [Sec. 3.2, 4.5, 5.1, 5.2, 5.5, 5.6] ─
print('\n' + '=' * 70)
print('S39. Further numbers quoted in the paper')
print('=' * 70)
print(f'  TVOC (after ceiling fill): median = {np.median(tvoc):,.0f} ppb, '
      f'95th percentile = {np.percentile(tvoc, 95):,.0f} ppb')
_day = (df['hour'] >= 8) & (df['hour'] < 18)
print(f'  Mean TVOC, clock hours 08:00-17:59 = {tvoc[_day.values].mean():.1f} ppb; '
      f'other hours = {tvoc[~_day.values].mean():.1f} ppb')
_p1 = (df['day_n'] <= 7).values
print(f'  Temperature mean, Days 1-7 / 8-16 = {temp[_p1].mean():.2f} / {temp[~_p1].mean():.2f} C;  '
      f'RH mean = {humid[_p1].mean():.2f} / {humid[~_p1].mean():.2f} %')
print(f'  GPO evaluations: training {len(y_gpo)} (15 random + 45 guided); per CV fold 35 (10 + 25)')
_run = np.minimum.accumulate(y_gpo)
_first1 = int(np.argmax(_run <= 1.01 * y_gpo.min())) + 1
print(f'  GPO best objective at evaluation {int(np.argmin(y_gpo)) + 1} of {len(y_gpo)}; '
      f'within 1% of the optimum after {_first1} evaluations; best of the 15 random points = '
      f'{y_gpo[:15].min():.4f} ({(y_gpo[:15].min() / y_gpo.min() - 1) * 100:.1f}% above the optimum)')
print(f'  Spectral power above 0.05 Hz reduced by {hf_red:.1f}% (GPO filter vs raw, Fig. 7c)')
print('  Mean CV correlation with eCO2 (block-bootstrap 95% CI):')
for _k in CV_NAMES:
    _m, _lo, _hi = ci_eco2[_k]
    print(f'    {_k:<8}: {_m:.2f}  [{_lo:.2f}, {_hi:.2f}]')
# filtered response around the largest readings of 4 and 6 July (ceiling-filled series)
for _lab, _day0 in [('4 July', '2026-07-04'), ('6 July', '2026-07-06')]:
    _sel = (df['Timestamp'].dt.strftime('%Y-%m-%d') == _day0).values
    _ipk = np.flatnonzero(_sel)[np.argmax(tvoc[_sel])]
    _t0 = df['Timestamp'].iloc[_ipk]
    _win = ((df['Timestamp'] >= _t0 - pd.Timedelta('30min')) &
            (df['Timestamp'] <= _t0 + pd.Timedelta('30min'))).values
    _n10 = int((tvoc[_win] > 10_000).sum())
    _nceil = int((tvoc[_win] > 10_000).sum() - ((df['TVOC_raw'].values[_win] > 10_000) &
                                                 (df['TVOC_raw'].values[_win] < SAT_THRESHOLD)).sum())
    print(f'  {_lab}: highest reading {tvoc[_ipk]:,.0f} ppb at {_t0:%H:%M}; within +/-30 min '
          f'{_n10} samples above 10,000 ppb ({_nceil} of them forward-filled ceiling readings); '
          f'filtered peak {kf_opt[_win].max():,.0f} ppb ({kf_opt[_win].max() / tvoc[_ipk] * 100:.0f}%)')


# ── S40. Objective-setting sensitivity and tuned moving average  [Sec. 7, Table S8] ─
#
# (a) Gain selected by the 1-D refined search for 15-, 30- and 60-min reference
#     windows and roughness weights 0.25, 0.50, 0.75 (Table S8).
# (b) Moving-average window tuned on Days 1-3 with the same objective, scored
#     on the held-out period (Sec. 7).
print('=' * 70)
print('S40. Objective-setting sensitivity (Table S8) and tuned moving average')
print('=' * 70)


def _obj_w(f, z, trend, wr):
    """Objective with roughness weight wr and fidelity weight 1 - wr."""
    rr = np.mean(np.diff(z) ** 2) + 1e-9
    rf = np.mean((z - trend) ** 2) + 1e-9
    return wr * np.mean(np.diff(f) ** 2) / rr + (1 - wr) * np.mean((f - trend) ** 2) / rf


def _best_alpha(z, trend, wr):
    """Grid search plus bounded refinement of alpha, as in S20."""
    sc = [_obj_w(exp_smooth(z, a), z, trend, wr) for a in GRID_ALPHAS]
    i = int(np.argmin(sc))
    lo_ = np.log10(GRID_ALPHAS[max(i - 1, 0)])
    hi_ = np.log10(GRID_ALPHAS[min(i + 1, len(GRID_ALPHAS) - 1)])
    r_ = minimize_scalar(lambda la: _obj_w(exp_smooth(z, 10 ** la), z, trend, wr),
                         bounds=(lo_, hi_), method='bounded', options={'xatol': 1e-4})
    return float(10 ** r_.x)


_rows_s8 = []
for _win_min in (15, 30, 60):
    _tr_w = local_trend(tvoc_train, w=_win_min * 60 // DEPLOY_DT_S)[::SUBSAMPLE]
    _row = {'reference_window_min': _win_min}
    for _wr in (0.25, 0.50, 0.75):
        _a = _best_alpha(z_obj_tr, _tr_w, _wr)
        _row[f'w_r={_wr:.2f}'] = f'{_a:.4f} ({time_const_s(_a, TUNING_DT_S):.0f} s)'
    _rows_s8.append(_row)
tableS8 = pd.DataFrame(_rows_s8)
print(tableS8.to_string(index=False))
tableS8.to_csv(OUT_PATH + 'TableS8_objective_sensitivity.csv', index=False)

_tr_h = TREND_H
_ws = list(range(30, 121, 10))
_ma_scores = [bal_obj(moving_average(z_obj_tr, w=_w), z_obj_tr, trend_obj) for _w in _ws]
_w_best = _ws[int(np.argmin(_ma_scores))]
_f_ma = moving_average(tvoc_holdout, w=_w_best)
_rough = np.mean(np.diff(_f_ma) ** 2) / np.mean(np.diff(tvoc_holdout) ** 2)
_fid = np.mean((_f_ma - _tr_h) ** 2) / np.mean((tvoc_holdout - _tr_h) ** 2)
print(f'Moving average tuned on Days 1-3 (grid 30-120): w = {_w_best}; held-out J = '
      f'{0.5 * _rough + 0.5 * _fid:.5f} (roughness {_rough:.5f}, fidelity {_fid:.5f})')
RESULTS['tableS8'] = _rows_s8
RESULTS['ma_tuned_train'] = dict(w=_w_best, J=0.5 * _rough + 0.5 * _fid, roughness=_rough, fidelity=_fid)


# ── S41. Write results_summary.json ────────────────────────────────────────────

def _j(o):
    """JSON fallback for NumPy types and other objects."""
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

RESULTS['top5_events'] = events_df.nlargest(5, 'peak_innovation')[['day_n', 'duration_s', 'peak_innovation', 'peak_raw_tvoc']].to_dict('records')
RESULTS['excursions_centered'] = dict(n_flagged=int(excursion_flag.sum()), n_events=int(len(events_df)),
                                   n_spikes=int(n_spikes), n_episodes=int(n_episodes), occupied_pct=float(occ_pct))
RESULTS['split'] = dict(train=int(N_TRAIN), holdout=int(N_HOLDOUT), total=int(n))
RESULTS['lb_results'] = lb_results
with open(OUT_PATH + 'results_summary.json', 'w') as fh:
    json.dump(RESULTS, fh, indent=2, default=_j)
print('\nWrote results_summary.json (' + str(len(RESULTS)) + ' top-level entries)')


# ── Summary ───────────────────────────────────────────────────────────────────
print('\n' + '=' * 70)
print('ANALYSIS COMPLETE')
print('=' * 70)
print(f'Outputs written to: {OUT_PATH}')
print(f'Dataset   : {n:,} obs  |  {n*5/86400:.2f} days elapsed  |  5-second sampling')
print(f'Ceiling   : {SAT_THRESHOLD:,} ppb (firmware ceiling, forward-filled)')
print(f'GPO       : Q*={Q_opt:.5f}  R*={R_opt:.4f}  '
      f'Ratio={R_opt/Q_opt:.1f}  K*={_K_ss:.4f}')
print(f'Train/holdout: Days 1-{TRAIN_DAYS} / Days {TRAIN_DAYS+1}-16')
print(f'Candidate excursions (centered): {len(events_df):,}  '
      f'({occ_pct:.0f}% during clock hours 08:00-17:59)')
print(f'Candidate excursions (trailing): {n_events_trail_t:,}')
print('Block bootstrap CI with Holm multiplicity correction applied.')
print(f'1-D refined search α* = {alpha_ref:.4f}  '
      f'vs GPO K_ss = {_K_ss:.4f}  ({gain_mismatch_pct:.1f}% apart)')
print(f'Trailing σ = {sigma_trail_t:.2f} ppb  vs centered σ = {sigma_cen_t:.2f} ppb  '
      f'({delta_sigma_pct:+.1f}%)')
print('=' * 70)