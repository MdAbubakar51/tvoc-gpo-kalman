"""
Real-time TVOC filtering on a Raspberry Pi 5 with a live Dash dashboard.

The script queries the Sensirion SGP30 over I2C at 1 Hz, as the datasheet
requires, and processes every fifth reading (5 s). It logs temperature and
humidity from a Bosch BME688, if present, forward-fills readings at the
60,000 ppb firmware ceiling, applies the scalar random-walk Kalman filter with
the parameters selected offline by GPO (Q* = 0.0476394, R* = 31.0117,
K_ss = 0.0384), flags candidate innovation excursions, logs every sample to CSV
and serves a dashboard.

Hardware : Raspberry Pi 5, Sensirion SGP30 breakout, Bosch BME688 breakout
Install  : pip install -r deployment/requirements-edge.txt
Run      : python deployment/tvoc_edge_deployment.py   then open http://<pi-address>:8053
"""

import csv
import json
import math
import os
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
from plotly.subplots import make_subplots


# =============================================================================
# USER SETTINGS
# =============================================================================

HOST          = "0.0.0.0"   # all interfaces (LAN access); "127.0.0.1" = this Pi only
PORT          = 8053        # dashboard port
LOG_CSV       = "tvoc_realtime_log.csv"
BASELINE_FILE = "sgp30_baseline.json"
BME688_ADDR   = 0x77        # I2C address of the BME688 (0x76 on some breakouts)
HUMIDITY_COMPENSATION = False  # pass BME688 absolute humidity to the SGP30. Off by default:
                               # the data used to select Q* and R* were collected without it,
                               # and enabling it changes the SGP30 output (re-tune if enabled).
EXCURSION_K   = 3.0         # threshold k on the standardized innovation |nu_t| / sigma_t
SITE_LABEL    = ""          # optional subtitle under the dashboard title; empty = hidden


# =============================================================================
# FILTER AND DETECTION PARAMETERS (change only after re-tuning)
# =============================================================================
# Selected offline by GPO at the deployed 5-s interval (see the analysis script).
# Only the ratio Q/R (about 1/651) is identified; it sets the steady-state gain
# K_ss = 0.0384 (time constant about 128 s). The gain depends on the sampling
# interval: re-tune if SAMPLE_INTERVAL_S changes.

SAMPLE_INTERVAL_S = 5           # filtered and logged sample interval (s)
MEASURE_INTERVAL_S = 1          # sgp30_measure_iaq every 1 s (datasheet)
Q_OPT             = 0.0476394   # process noise variance (ppb^2)
R_OPT             = 31.0117     # measurement noise variance (ppb^2)
SAT_THRESHOLD     = 60_000      # SGP30 firmware ceiling (ppb); readings >= this are invalid

EXCURSION_WINDOW      = 7200                   # trailing window for sigma_t: 10 h of samples
EXCURSION_MIN_SAMPLES = EXCURSION_WINDOW // 4  # no flags until 2.5 h of innovations exist

DISPLAY_WINDOW      = 360   # samples shown on the dashboard (30 min)
TIMING_WINDOW       = 500   # most recent updates used for the mean computation time
BASELINE_SAVE_EVERY = 12    # samples between SGP30 baseline saves (60 s)
BASELINE_FIRST_SAVE_H = 12  # without a restored baseline, first save after 12 h (Sensirion)
BASELINE_MAX_AGE_D    = 7   # a saved baseline older than this is not restored (Sensirion)
SGP30_WARMUP_S      = 15    # SGP30 returns fixed values for 15 s after iaq_init


# =============================================================================
# KALMAN FILTER AND CANDIDATE-EXCURSION RULE
# =============================================================================

x_est       = None    # posterior estimate x_t (ppb); set to the first valid reading
P_cov       = R_OPT   # posterior error covariance P_t; P_0 = R
prev_valid  = None    # last valid reading, used for forward-filling
n_sat       = 0       # readings at or above the firmware ceiling
n_excursion = 0       # samples flagged as candidate excursions

innovation_history = deque(maxlen=EXCURSION_WINDOW)


def kalman_update(z_raw):
    """
    One update of the random-walk Kalman filter and the excursion rule.

    Model:      x_t = x_{t-1} + w_t,  w_t ~ N(0, Q)
                y_t = x_t + v_t,      v_t ~ N(0, R)
    Recursion:  P^- = P + Q;  K = P^- / (P^- + R);  nu = y - x;
                x = x + K nu;  P = (1 - K) P^-

    A missing reading (None) or a reading at or above SAT_THRESHOLD is invalid
    and is replaced by the last valid reading (forward fill); the recursion then
    runs on that value. The sample is flagged as a candidate excursion when
    |nu_t| / sigma_t > EXCURSION_K, where sigma_t is the standard deviation of
    the innovations over the trailing EXCURSION_WINDOW samples.

    Returns None if no valid reading has been received yet, otherwise a dict
    with the estimate, gain, covariance, innovation, flags and the computation
    time of this update (ms).
    """
    global x_est, P_cov, prev_valid, n_sat, n_excursion

    t0 = time.perf_counter()

    sat_flag = z_raw is not None and z_raw >= SAT_THRESHOLD
    if sat_flag:
        n_sat += 1
    if z_raw is None or sat_flag:
        if prev_valid is None:
            return None
        z_used = prev_valid
    else:
        z_used = prev_valid = float(z_raw)

    if x_est is None:
        x_est = z_used

    P_prior = P_cov + Q_OPT
    K_gain  = P_prior / (P_prior + R_OPT)
    innov   = z_used - x_est
    x_est   = x_est + K_gain * innov
    P_cov   = (1 - K_gain) * P_prior

    innovation_history.append(innov)
    excursion = False
    if len(innovation_history) >= EXCURSION_MIN_SAMPLES:
        sigma_t   = float(np.std(innovation_history, ddof=1))
        excursion = abs(innov) / (sigma_t + 1e-9) > EXCURSION_K
        if excursion:
            n_excursion += 1

    compute_ms = (time.perf_counter() - t0) * 1000

    return {
        "x": x_est, "K": K_gain, "P": P_cov, "innov": innov, "z_used": z_used,
        "sat": sat_flag, "excursion": excursion, "compute_ms": compute_ms,
    }


# =============================================================================
# SENSORS
# =============================================================================

def init_sensors():
    """
    Open the I2C bus, start the SGP30 and, if available, the BME688.

    The hardware libraries are imported here so that the rest of the module can
    be imported on a machine without I2C. The filter and the detection rule use
    only the SGP30; if the BME688 is not found, the script keeps running and logs
    temperature and humidity as empty.
    """
    import board
    import busio
    import adafruit_sgp30

    i2c   = busio.I2C(board.SCL, board.SDA)
    sgp30 = adafruit_sgp30.Adafruit_SGP30(i2c)
    sgp30.iaq_init()

    try:
        import adafruit_bme680
        bme688 = adafruit_bme680.Adafruit_BME680_I2C(i2c, address=BME688_ADDR)
        print("BME688 found.")
    except Exception as exc:
        bme688 = None
        print(f"BME688 not available ({exc}): temperature and humidity not logged.")

    return sgp30, bme688


def absolute_humidity(temp_c, rh_pct):
    """Absolute humidity (g/m^3) from temperature (deg C) and relative humidity (%)."""
    e_s = 6.112 * math.exp(17.62 * temp_c / (243.12 + temp_c))   # hPa (Magnus)
    return 216.7 * (rh_pct / 100.0) * e_s / (273.15 + temp_c)


def save_baseline(sgp30):
    """Save the SGP30 baseline so it survives a restart."""
    eco2_base, tvoc_base = sgp30.get_iaq_baseline()
    tmp = BASELINE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"eCO2_baseline": eco2_base, "TVOC_baseline": tvoc_base,
                   "saved_at": datetime.now().isoformat(timespec="seconds")}, f, indent=2)
    os.replace(tmp, BASELINE_FILE)


def load_baseline(sgp30):
    """Restore the SGP30 baseline from BASELINE_FILE if it exists and is at most
    BASELINE_MAX_AGE_D days old. Returns True if a baseline was restored."""
    if not os.path.exists(BASELINE_FILE):
        print("No saved baseline: the SGP30 will self-calibrate (about 12 h).")
        return False
    try:
        with open(BASELINE_FILE) as f:
            b = json.load(f)
        age_d = (datetime.now() - datetime.fromisoformat(b["saved_at"])).total_seconds() / 86400
        if age_d > BASELINE_MAX_AGE_D:
            print(f"Saved baseline is {age_d:.1f} days old: not restored; "
                  "the SGP30 will self-calibrate (about 12 h).")
            return False
        sgp30.set_iaq_baseline(b["eCO2_baseline"], b["TVOC_baseline"])
    except (OSError, ValueError, KeyError, TypeError):
        print("Baseline file unreadable: the SGP30 will self-calibrate (about 12 h).")
        return False
    print(f"SGP30 baseline restored (saved {b['saved_at']}).")
    return True


# =============================================================================
# LOGGING AND SAMPLING
# =============================================================================

LOG_COLS = [
    "Timestamp",
    "TVOC_raw",          # SGP30 TVOC (ppb); empty if the read failed
    "TVOC_filtered",     # Kalman estimate x_t (ppb)
    "eCO2_raw",          # SGP30 eCO2 (ppm), auxiliary channel, not a reference
    "Temperature_C",     # BME688
    "Humidity_pct",      # BME688 relative humidity
    "AbsHumidity_gm3",   # absolute humidity (sent to the SGP30 only if HUMIDITY_COMPENSATION)
    "Kalman_gain",       # K_t
    "P_error",           # P_t (ppb^2), model scale, not a measurement uncertainty
    "Innovation",        # nu_t = y_t - x_t^- (ppb)
    "Sat_flag",          # reading at or above the firmware ceiling
    "Excursion_flag",    # |nu_t| / sigma_t > k
    "Compute_time_ms",   # per-update computation time (ms)
]

buffer       = {col: deque(maxlen=DISPLAY_WINDOW) for col in LOG_COLS}
compute_hist = deque(maxlen=TIMING_WINDOW)
buffer_lock  = threading.Lock()
n_samples    = 0
baseline_restored = False   # set in main()
start_time   = time.monotonic()
NAN          = float("nan")


def _csv_value(v):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else v


def read_sensors(sgp30, bme688):
    """One 1-Hz acquisition: BME688 read (humidity compensation if enabled), SGP30 measurement."""
    temperature = humidity = abs_hum = NAN
    if bme688 is not None:
        try:
            temperature = bme688.temperature
            humidity    = bme688.relative_humidity
            abs_hum     = absolute_humidity(temperature, humidity)
            if HUMIDITY_COMPENSATION:
                sgp30.set_iaq_humidity(abs_hum)
        except Exception as exc:
            print(f"[WARNING] BME688 read failed: {exc}")
            temperature = humidity = abs_hum = NAN

    try:
        eco2_raw, tvoc_raw = sgp30.iaq_measure()
    except Exception as exc:
        print(f"[WARNING] SGP30 read failed: {exc}")
        eco2_raw, tvoc_raw = None, None
    return eco2_raw, tvoc_raw, temperature, humidity, abs_hum


def take_sample(sgp30, reading):
    """Update the filter with one reading and append it to the CSV log and display buffer."""
    global n_samples
    eco2_raw, tvoc_raw, temperature, humidity, abs_hum = reading

    out = kalman_update(tvoc_raw)
    if out is not None and out["sat"]:
        print(f"[CEILING] TVOC = {tvoc_raw} ppb -> forward-filled with "
              f"{out['z_used']:.1f} ppb (total: {n_sat})")

    row = {
        "Timestamp"      : datetime.now(),
        "TVOC_raw"       : tvoc_raw,
        "TVOC_filtered"  : round(out["x"], 3) if out else NAN,
        "eCO2_raw"       : eco2_raw,
        "Temperature_C"  : round(temperature, 3),
        "Humidity_pct"   : round(humidity, 3),
        "AbsHumidity_gm3": round(abs_hum, 4),
        "Kalman_gain"    : round(out["K"], 6) if out else NAN,
        "P_error"        : round(out["P"], 6) if out else NAN,
        "Innovation"     : round(out["innov"], 3) if out else NAN,
        "Sat_flag"       : tvoc_raw is not None and tvoc_raw >= SAT_THRESHOLD,
        "Excursion_flag" : bool(out and out["excursion"]),
        "Compute_time_ms": round(out["compute_ms"], 4) if out else NAN,
    }

    with open(LOG_CSV, "a", newline="") as f:
        csv.writer(f).writerow([_csv_value(row[c]) for c in LOG_COLS])

    with buffer_lock:
        for col, val in row.items():
            buffer[col].append(val)
        if out is not None:
            compute_hist.append(out["compute_ms"])
        n_samples += 1

    baseline_ready = (baseline_restored or
                      time.monotonic() - start_time >= BASELINE_FIRST_SAVE_H * 3600)
    if baseline_ready and n_samples % BASELINE_SAVE_EVERY == 0:
        save_baseline(sgp30)


def sampling_loop(sgp30, bme688):
    """Query the SGP30 at 1 Hz; filter and log every fifth reading, independently of the dashboard.
    Readings during the first SGP30_WARMUP_S seconds are discarded."""
    per_sample = round(SAMPLE_INTERVAL_S / MEASURE_INTERVAL_S)
    next_t, tick = time.monotonic(), 0
    while True:
        try:
            reading = read_sensors(sgp30, bme688)
            tick += 1
            if tick * MEASURE_INTERVAL_S > SGP30_WARMUP_S and tick % per_sample == 0:
                take_sample(sgp30, reading)
        except Exception as exc:
            print(f"[ERROR] sample failed: {exc}")
        next_t += MEASURE_INTERVAL_S
        delay = next_t - time.monotonic()
        if delay < 0:
            next_t, delay = time.monotonic(), 0.0
        time.sleep(delay)


# =============================================================================
# DASHBOARD
# =============================================================================

PLOT_STYLE = dict(template="plotly_white", paper_bgcolor="white", plot_bgcolor="#FAFBFC")
TITLE_FONT = dict(size=12, family="Georgia, serif")

app = Dash(__name__)
app.title = "TVOC Edge Deployment - GPO Kalman"

header = [
    html.H2("Real-Time TVOC Monitoring \u2014 GPO-Tuned Kalman Filter",
            style={"textAlign": "center", "color": "#FFFFFF", "fontFamily": "Georgia, serif",
                   "fontSize": "22px", "marginBottom": "4px", "marginTop": "10px"}),
]
if SITE_LABEL:
    header.append(html.P(SITE_LABEL,
                         style={"textAlign": "center", "color": "#A8C8E8", "margin": "0px",
                                "fontFamily": "Georgia, serif", "fontSize": "13px"}))
header.append(html.P(id="status_bar",
                     style={"textAlign": "center", "color": "#27AE60", "fontFamily": "monospace",
                            "fontSize": "12px", "marginTop": "4px", "marginBottom": "8px"}))

app.layout = html.Div([
    html.Div(header, style={"backgroundColor": "#1a3a5c", "padding": "4px 12px 8px 12px",
                            "borderBottom": "3px solid #0d2035"}),

    dcc.Interval(id="interval", interval=SAMPLE_INTERVAL_S * 1000, n_intervals=0),

    html.Div(dcc.Graph(id="tvoc_panel", style={"height": "340px"},
                       config={"displayModeBar": False}),
             style={"margin": "10px 15px 0px 15px"}),

    html.Div([
        html.Div(dcc.Graph(id="eco2_panel", style={"height": "230px"},
                           config={"displayModeBar": False}),
                 style={"width": "50%", "display": "inline-block", "verticalAlign": "top"}),
        html.Div(dcc.Graph(id="compute_panel", style={"height": "230px"},
                           config={"displayModeBar": False}),
                 style={"width": "50%", "display": "inline-block", "verticalAlign": "top"}),
    ], style={"margin": "0px 15px 10px 15px"}),

    html.Div(html.P(
        f"Q* = {Q_OPT}  |  R* = {R_OPT}  |  R*/Q* = {R_OPT / Q_OPT:.1f}  |  "
        f"Ceiling = {SAT_THRESHOLD:,} ppb  |  Excursion threshold k = {EXCURSION_K}  |  "
        f"Excursion window = {EXCURSION_WINDOW * SAMPLE_INTERVAL_S / 3600:g} h "
        f"({EXCURSION_WINDOW:,} samples, trailing)  |  "
        f"Display window = {DISPLAY_WINDOW * SAMPLE_INTERVAL_S / 60:g} min "
        f"({DISPLAY_WINDOW} samples)",
        style={"textAlign": "center", "color": "#AAAAAA", "fontFamily": "monospace",
               "fontSize": "11px", "margin": "6px"}),
        style={"backgroundColor": "#1C1C1C", "borderTop": "2px solid #333333"}),
])


@app.callback(
    Output("tvoc_panel", "figure"),
    Output("eco2_panel", "figure"),
    Output("compute_panel", "figure"),
    Output("status_bar", "children"),
    Input("interval", "n_intervals"),
)
def update_dashboard(_):
    """Redraw the dashboard from the display buffer (sampling runs in its own thread)."""
    with buffer_lock:
        df = pd.DataFrame({col: list(buffer[col]) for col in LOG_COLS})
        times = list(compute_hist)
        count = n_samples
    if df.empty:
        return go.Figure(), go.Figure(), go.Figure(), "Waiting for the first sample..."

    for col in ["TVOC_raw", "eCO2_raw", "TVOC_filtered", "Kalman_gain", "P_error"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    last = df.iloc[-1]

    # Panel 1: TVOC signal and Kalman gain
    fig_tvoc = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28],
                             vertical_spacing=0.04, subplot_titles=["TVOC (ppb)", "Kalman Gain K"])

    sqrt_p = np.sqrt(df["P_error"])
    fig_tvoc.add_trace(go.Scatter(
        x=pd.concat([df["Timestamp"], df["Timestamp"][::-1]]),
        y=pd.concat([df["TVOC_filtered"] + sqrt_p, (df["TVOC_filtered"] - sqrt_p)[::-1]]),
        fill="toself", fillcolor="rgba(192, 57, 43, 0.13)", line=dict(color="rgba(0,0,0,0)"),
        name="\u00B1\u221AP (model scale)"), row=1, col=1)
    fig_tvoc.add_trace(go.Scatter(
        x=df["Timestamp"], y=df["TVOC_raw"], mode="lines", name="Raw TVOC",
        line=dict(color="#AAAAAA", width=1.2, dash="dot"), opacity=0.7), row=1, col=1)
    fig_tvoc.add_trace(go.Scatter(
        x=df["Timestamp"], y=df["TVOC_filtered"], mode="lines", name="GPO Kalman filtered",
        line=dict(color="#C0392B", width=2.5)), row=1, col=1)

    sat = df[df["Sat_flag"].astype(bool)]
    if len(sat):
        fig_tvoc.add_trace(go.Scatter(
            x=sat["Timestamp"], y=sat["TVOC_raw"], mode="markers", name="Ceiling reading",
            marker=dict(color="#E67E22", size=9, symbol="x-thin-open", line=dict(width=2))),
            row=1, col=1)
    exc = df[df["Excursion_flag"].astype(bool)]
    if len(exc):
        fig_tvoc.add_trace(go.Scatter(
            x=exc["Timestamp"], y=exc["TVOC_raw"], mode="markers",
            name=f"Candidate excursion (k={EXCURSION_K})",
            marker=dict(color="#F39C12", size=8, symbol="triangle-down",
                        line=dict(width=1, color="#E67E22"))), row=1, col=1)

    fig_tvoc.add_trace(go.Scatter(
        x=df["Timestamp"], y=df["Kalman_gain"], mode="lines", name="Kalman gain K",
        line=dict(color="#2980B9", width=2.0)), row=2, col=1)

    fig_tvoc.update_layout(
        title=dict(text=f"Panel 1.  TVOC Signal  [Q* = {Q_OPT}, R* = {R_OPT}]",
                   font=dict(size=13, family="Georgia, serif"), x=0.5, xanchor="center"),
        legend=dict(x=0.01, y=0.99, font=dict(size=11), bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="#CCCCCC", borderwidth=1),
        margin=dict(l=65, r=20, t=55, b=20), hovermode="x unified", **PLOT_STYLE)
    fig_tvoc.update_yaxes(title_text="TVOC (ppb)", title_font_size=12, row=1, col=1)
    fig_tvoc.update_yaxes(title_text="K", title_font_size=12, range=[0, 1], row=2, col=1)
    fig_tvoc.update_xaxes(title_text="Time", title_font_size=12, row=2, col=1)

    # Panel 2: eCO2, an auxiliary SGP30 output (not a reference instrument)
    fig_eco2 = go.Figure(go.Scatter(
        x=df["Timestamp"], y=df["eCO2_raw"], mode="lines", name="eCO\u2082 (ppm)",
        line=dict(color="#16A085", width=2.2)))
    fig_eco2.update_layout(
        title=dict(text="Panel 2.  eCO\u2082 Auxiliary Channel", font=TITLE_FONT,
                   x=0.5, xanchor="center"),
        xaxis_title="Time", yaxis_title="eCO\u2082 (ppm)",
        margin=dict(l=65, r=20, t=50, b=45), showlegend=False, **PLOT_STYLE)

    # Panel 3: per-update computation time
    mean_ms = sum(times) / len(times) if times else 0.0
    budget_pct = mean_ms / (SAMPLE_INTERVAL_S * 1000) * 100
    fig_cpu = go.Figure(go.Histogram(x=times, nbinsx=30, marker_color="#8E44AD", opacity=0.85))
    fig_cpu.add_vline(x=mean_ms, line_dash="dash", line_color="#E74C3C", line_width=2)
    fig_cpu.update_layout(
        title=dict(text=(f"Panel 3.  Per-Update Computation Time  \u2502  "
                         f"Mean (last {len(times)}) = {mean_ms:.4f} ms "
                         f"({budget_pct:.4f}% of the {SAMPLE_INTERVAL_S}-s interval)"),
                   font=TITLE_FONT, x=0.5, xanchor="center"),
        xaxis_title="Computation time (ms)", yaxis_title="Count",
        margin=dict(l=65, r=20, t=50, b=45), showlegend=False, **PLOT_STYLE)

    def fmt(v, spec):
        return "n/a" if pd.isna(v) else format(v, spec)

    status = (
        f"{last['Timestamp']:%Y-%m-%d  %H:%M:%S}  \u2502  "
        f"TVOC raw = {fmt(last['TVOC_raw'], '.0f')} ppb  "
        f"filtered = {fmt(last['TVOC_filtered'], '.1f')} ppb  "
        f"K = {fmt(last['Kalman_gain'], '.4f')}  "
        f"\u221AP = {fmt(sqrt_p.iloc[-1], '.3f')}  "
        f"\u2502  eCO\u2082 = {fmt(last['eCO2_raw'], '.0f')} ppm  "
        f"\u2502  Ceiling readings = {n_sat}  "
        f"\u2502  Candidate excursions = {n_excursion}  "
        f"\u2502  Samples = {count:,}"
    )
    return fig_tvoc, fig_eco2, fig_cpu, status


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("Initializing sensors on the I2C bus...")
    sgp30, bme688 = init_sensors()
    global baseline_restored, start_time
    baseline_restored = load_baseline(sgp30)
    start_time = time.monotonic()
    print(f"SGP30 warm-up: readings of the first {SGP30_WARMUP_S} s are discarded.")

    if os.path.exists(LOG_CSV):
        with open(LOG_CSV, newline="") as f:
            header = next(csv.reader(f), None)
        if header != LOG_COLS:
            old = f"{os.path.splitext(LOG_CSV)[0]}_{datetime.now():%Y%m%d_%H%M%S}.csv"
            os.replace(LOG_CSV, old)
            print(f"Log header differs; old log moved to {old}")

    if not os.path.exists(LOG_CSV):
        with open(LOG_CSV, "w", newline="") as f:
            csv.writer(f).writerow(LOG_COLS)
        print(f"Log file created: {LOG_CSV}")
    else:
        print(f"Appending to existing log: {LOG_CSV}")

    threading.Thread(target=sampling_loop, args=(sgp30, bme688), daemon=True).start()

    print("=" * 65)
    print("  TVOC Real-Time Edge Deployment")
    print(f"  Q* = {Q_OPT}   R* = {R_OPT}   R*/Q* = {R_OPT / Q_OPT:.1f}")
    print(f"  SGP30 query = {MEASURE_INTERVAL_S} s   Sample interval = {SAMPLE_INTERVAL_S} s"
          f"   Excursion k = {EXCURSION_K}")
    print(f"  Humidity compensation = {'on' if (HUMIDITY_COMPENSATION and bme688 is not None) else 'off'}")
    print(f"  Log = {LOG_CSV}   Baseline = {BASELINE_FILE}")
    print(f"  Dashboard = http://<pi-address>:{PORT}")
    print("=" * 65)

    app.run(host=HOST, port=PORT, debug=False)


if __name__ == "__main__":
    main()
