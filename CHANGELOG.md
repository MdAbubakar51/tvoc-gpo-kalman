# Changelog

## v2.0.0 (2026-12-23)

**Analysis**
- One script (`analysis/tvoc_gpo_kalman_analysis.py`, sections S01–S41) replaces the previous
  analysis script; outputs are named after the article's figures and tables, and a reference
  console log is included. Figures are no longer stored in the repository.
- GPO tunes at the deployed 5-s interval on Days 1–3 and is evaluated on Days 4–16 and by
  ten-fold time-series cross-validation (Q* = 0.0476394, R* = 31.0117, K_ss = 0.0384).
- Only readings at the 60,000 ppb firmware ceiling are forward-filled (previously all readings
  above 10,000 ppb).
- Added: one-dimensional search over the smoothing coefficient, sampling-interval comparison,
  fold-level differences, centered vs trailing detection windows, covariance-scale
  demonstration and sensitivity analyses (Supplementary Tables S1–S8, Figs. S1–S3).

**Deployment**
- Filter parameters updated to Q* = 0.0476394 and R* = 31.0117 with P0 = R (previously
  Q = 6.021, R = 60.21, P0 = 1); the filter starts at the first valid reading (previously 0).
- Only readings at or above the 60,000 ppb firmware ceiling are treated as invalid (previously
  above 10,000 ppb); invalid and failed reads are forward-filled (failed reads were previously
  replaced by 0).
- The SGP30 is queried at 1 Hz (datasheet) and every fifth reading is filtered and logged in a
  separate thread (previously tied to the dashboard refresh).
- BME688 temperature and humidity are logged when present; optional SGP30 humidity
  compensation (off by default).
- The logged innovation is y_t − x̂_t⁻ (previously the raw reading minus the posterior estimate).
- Dashboard labels renamed: "±1σ uncertainty" → "±√P (model scale)", "Anomaly" →
  "Candidate excursion", "Filter Arithmetic Latency" → "Per-Update Computation Time".
- SGP30 baseline: first saved after 12 h on a fresh start and not restored when older than 7 days
  (Sensirion guidance); the file is written atomically.
- Excel backup removed (CSV log only); an existing log with a different header is moved aside.
- Added `deployment/kf_timing.py` and `deployment/requirements-edge.txt`.

## v1.0.1 (2026-07-27)

- Added `CITATION.cff` with author metadata. No changes to code or results.

## v1.0.0 (2026-07-26)

Initial public release.
