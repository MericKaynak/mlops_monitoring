# MLOps Monitoring Platform — Energy Consumption Forecasting

A production-grade ML monitoring platform that tracks a daily energy consumption
forecasting model end-to-end: live predictions, four types of drift detection,
interactive Plotly dashboards, Prometheus metrics, and Grafana visualisations.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Pipeline Commands](#pipeline-commands)
- [How It Works](#how-it-works)
- [API Reference](#api-reference)
- [Drift Detection](#drift-detection)
- [Grafana Dashboard](#grafana-dashboard)
- [Configuration](#configuration)

---

## Overview

**Use case:** A utility company (*Stadtwerk*) forecasts daily energy consumption
(MWh) one day ahead. The platform monitors whether the deployed model stays
accurate over time as real-world distributions shift (e.g. EV adoption, climate
patterns).

**What makes this demo realistic:**

- Reference data (2023–2024) is stable — used for model training
- Current data (2025–present) contains gradual, intentional distribution drift
  to trigger monitoring alerts
- Drift detection is **month-aware**: reference data is filtered to the same
  calendar months as the current window before running KS tests, avoiding false
  positives from seasonal cycles

**Model performance (validation set):**

| Metric | Value |
|--------|-------|
| Val MAE | 13.3 MWh |
| Val RMSE | 17.3 MWh |
| Val R² | 0.967 |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        run_pipeline.py  (CLI)                       │
└──────────┬──────────────────────────────────────────────────────────┘
           │
     ┌─────▼──────┐   ┌──────────────┐   ┌────────────────┐
     │ data_      │   │ model_       │   │ inference.py   │
     │ generator  │──▶│ trainer.py   │──▶│ backfill +     │
     │ .py        │   │ GBR pipeline │   │ predict_       │
     └────────────┘   └──────────────┘   │ tomorrow()     │
                                         └───────┬────────┘
                                                 │ SQLite
                                         ┌───────▼────────┐
                                         │  db/            │
                                         │  predictions.db │
                                         └───────┬────────┘
                                                 │
              ┌──────────────────────────────────▼──────────────────┐
              │                    monitor.py                        │
              │  Evidently AI: DataDrift / Regression / DataSummary  │
              │  KS drift tests (month-corrected) + snapshot JSON    │
              └──────────────────────────┬──────────────────────────┘
                                         │
           ┌─────────────────────────────┼─────────────────────────┐
           │                             │                           │
    ┌──────▼──────┐             ┌────────▼──────┐          ┌───────▼──────┐
    │ dashboard   │             │ metrics_      │          │ grafana_     │
    │ .py         │             │ exporter.py  │          │ api.py       │
    │ Litestar    │             │ Prometheus    │          │ SimpleJSON   │
    │ :8000       │             │ /metrics      │          │ /api/*       │
    └──────┬──────┘             └───────┬───────┘          └──────┬───────┘
           │                            │                         │
    ┌──────▼──────┐             ┌───────▼───────┐          ┌──────▼───────┐
    │ /charts/    │             │ Prometheus    │          │   Grafana    │
    │ {name}      │             │ :9090         │──────────▶   :3000      │
    │ Plotly HTML │             └───────────────┘          └──────────────┘
    └─────────────┘
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML model | scikit-learn 1.8 — `GradientBoostingRegressor` in a `Pipeline` |
| ML monitoring | Evidently AI 0.7.21 — Dataset / DataDefinition / Report API |
| Database | SQLite (built-in `sqlite3`) |
| Web dashboard | Litestar 2.21.1 + Uvicorn |
| Charts | Plotly 5.24.1 (11 interactive charts) |
| Metrics | Prometheus client — 22 Gauges scraped every 30 s |
| Visualisation | Grafana 10.4.2 + SimpleJSON datasource + Prometheus datasource |
| Infrastructure | Docker Compose (Prometheus + Grafana) |
| Language | Python 3.12 |
| Data | pandas 3.0.1, NumPy 2.4.3 |

---

## Project Structure

```
mlops_monitoring/
├── config/
│   └── monitoring_config.yaml      # thresholds, feature lists, paths
│
├── data/
│   ├── reference/reference.csv     # 730 rows: 2023-01-08 – 2024-12-31
│   └── current/current.csv         # 447+ rows: 2025-01-01 – today (with drift)
│
├── db/
│   └── predictions.db              # SQLite: predictions + monitoring_runs
│
├── models/
│   ├── energy_model.pkl            # trained GBR pipeline (joblib)
│   └── training_metrics.json       # MAE, RMSE, R², feature list
│
├── monitoring/
│   ├── reports/                    # Evidently HTML reports (per run)
│   ├── snapshots/                  # JSON snapshots for trend tracking
│   └── plot_cache.json             # pre-rendered Plotly charts (10-min cache)
│
├── grafana/
│   ├── dashboards/mlops_monitoring.json   # 39-panel Grafana dashboard
│   └── provisioning/               # auto-provisioned datasources + dashboard
│
├── prometheus/
│   └── prometheus.yml              # scrape config (30-second interval)
│
├── src/
│   ├── data_generator.py           # synthetic daily energy data with drift
│   ├── model_trainer.py            # GBR training + load_model()
│   ├── inference.py                # backfill + predict_tomorrow() → SQLite
│   ├── monitor.py                  # Evidently reports + drift snapshot
│   ├── residuals_plotter.py        # 11 Plotly chart functions
│   ├── metrics_exporter.py         # Prometheus: 22 gauges
│   ├── grafana_api.py              # SimpleJSON API: 24 targets
│   └── dashboard.py                # Litestar SPA + /charts/{name} endpoints
│
├── docker-compose.yml              # Prometheus :9090 + Grafana :3000
├── run_pipeline.py                 # main CLI entrypoint
└── requirements.txt
```

---

## Quick Start

### Prerequisites

- Python 3.12+
- Docker + Docker Compose
- Git

### 1. Clone and install

```bash
git clone <repo-url>
cd mlops_monitoring

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
PYTHONPATH=. python run_pipeline.py all
```

This runs in order: **generate → train → backfill → monitor**

Expected output:
```
[generate] Generating data...  reference=730 rows  current=447 rows
[train]    Training model...   val_r2=0.967  val_rmse=17.3 MWh
[backfill] Stored 446 predictions in DB
[monitor]  RMSE=24.1  MAE=18.4  MAPE=8.55%  drift=True (5/6 features)
```

### 3. Start the dashboard

```bash
PYTHONPATH=. python -m uvicorn src.dashboard:app --host 0.0.0.0 --port 8000 --no-access-log
```

Open: `http://localhost:8000`

### 4. Start Prometheus + Grafana

```bash
docker compose up -d
```

| Service | URL |
|---------|-----|
| Litestar dashboard | http://localhost:8000 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| Prometheus metrics | http://localhost:8000/metrics |

> **No login required.** Grafana anonymous access is enabled for local development.

---

## Pipeline Commands

```bash
# Full setup (generate data + train model + backfill DB + run monitoring)
PYTHONPATH=. python run_pipeline.py all

# Daily operations
PYTHONPATH=. python run_pipeline.py predict     # predict tomorrow + back-fill today
PYTHONPATH=. python run_pipeline.py monitor     # run Evidently reports + drift snapshot

# Utilities
PYTHONPATH=. python run_pipeline.py generate    # regenerate synthetic data
PYTHONPATH=. python run_pipeline.py train       # retrain the model
PYTHONPATH=. python run_pipeline.py backfill    # repopulate predictions DB
PYTHONPATH=. python run_pipeline.py history     # print prediction table
PYTHONPATH=. python run_pipeline.py status      # quick status summary
PYTHONPATH=. python run_pipeline.py serve       # start dashboard server

# Custom config path
PYTHONPATH=. python run_pipeline.py all --config path/to/config.yaml
```

---

## How It Works

### Data generation (`data_generator.py`)

Generates synthetic daily energy consumption data with realistic features:

- **Temperature, humidity, wind speed** — seasonal patterns with Gaussian noise
- **Calendar features** — day of week, month, weekend flag, holiday flag
- **Lag features** — lag_1 (yesterday), lag_7 (same day last week)
- **Rolling average** — 7-day rolling mean
- **Drift after 2025-01-01** — mean temperature shift (+1.5°C trend), EV adoption
  increasing baseline load, humidity variance increase

### Model training (`model_trainer.py`)

Trains a `sklearn.pipeline.Pipeline`:
```
StandardScaler → GradientBoostingRegressor(n_estimators=200, max_depth=4, lr=0.05)
```

- Training data: reference.csv (2023–2024), 80/20 temporal split
- Model saved to `models/energy_model.pkl` (joblib)
- Metrics saved to `models/training_metrics.json`

### Inference (`inference.py`)

Two modes:
- **backfill** — runs the model over all of `current.csv` and stores predictions
  + actuals in SQLite
- **predict** — generates tomorrow's features from the latest known data, makes
  one forecast, stores it, and tries to back-fill today's actual from current.csv

After every prediction, the plot cache is automatically refreshed.

### Monitoring (`monitor.py`)

Generates three Evidently HTML reports per run:

| Report | Evidently preset | Saved as |
|--------|-----------------|----------|
| Data drift | `DataDriftPreset` | `drift_report_<date>.html` |
| Model performance | `RegressionPreset` | `performance_report_<date>.html` |
| Data quality | `DataSummaryPreset` | `quality_report_<date>.html` |

Also runs custom drift analysis (see [Drift Detection](#drift-detection)) and
saves a compact JSON snapshot for trend tracking.

---

## API Reference

All endpoints are served by the Litestar app at `http://localhost:8000`.

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Main interactive dashboard (SPA) |
| `GET` | `/api/status` | System status JSON |
| `GET` | `/api/predictions` | Recent prediction history |
| `GET` | `/api/drift` | Latest drift summary |
| `GET` | `/api/drift/detail` | Full drift breakdown per snapshot |
| `GET` | `/api/charts` | All 11 Plotly charts as JSON (from cache) |
| `GET` | `/charts/{name}` | Standalone HTML page for one chart (Grafana iframe) |
| `GET` | `/metrics` | Prometheus metrics endpoint (22 gauges) |

**Chart names for `/charts/{name}`:**

| Name | Description |
|------|-------------|
| `predictions_vs_actuals` | Time series: predicted vs actual energy |
| `residuals_over_time` | Residuals with trend line |
| `residuals_yesterday` | Residual bar chart (last 30 days) |
| `rolling_metrics` | 30-day rolling RMSE / MAE / MAPE (dual y-axis) |
| `error_histogram` | Residual distribution histogram |
| `weekly_forecast_accuracy` | Good / under / over forecast stacked bars |
| `drift_overview` | Drift types over time + p-values |
| `feature_pvalues_chart` | KS p-values / statistics / mean shifts per feature |
| `feature_distributions` | Violin plots: reference vs current per feature |
| `actual_vs_predicted_scatter` | Scatter with ±RMSE bands, coloured by error |
| `residual_stats` | Q-Q plot (normality) + lag-1 autocorrelation |

### SimpleJSON API (for Grafana)

The `/api/*` paths implement the Grafana SimpleJSON datasource protocol.

```
GET  /api/simplejson/             → health check
POST /api/simplejson/search       → list available targets
POST /api/simplejson/query        → time series data
POST /api/simplejson/annotations  → (not used)
```

**Available targets (24 total):**

Snapshot-based (per monitoring run):
`snap_mse`, `snap_rmse`, `snap_mae`, `snap_mape`, `snap_r2`,
`snap_feature_drift`, `snap_target_drift`, `snap_prediction_drift`,
`snap_residual_slope`,
`snap_drift_temperature`, `snap_drift_humidity`, `snap_drift_wind_speed`,
`snap_drift_lag_1`, `snap_drift_lag_7`, `snap_drift_rolling_mean_7`

Time series from DB:
`actual`, `predicted`, `residual`,
`rmse_rolling`, `mae_rolling`,
`weekly_good`, `weekly_under`, `weekly_over`, `weekly_accuracy`

---

## Drift Detection

The platform detects four independent types of drift:

### 1. Feature drift
Kolmogorov-Smirnov test for each of 6 numerical features comparing reference vs
current distributions. Threshold: p < 0.05.

Features: `temperature`, `humidity`, `wind_speed`, `lag_1`, `lag_7`, `rolling_mean_7`

### 2. Target drift
KS test on `energy_consumption` (actual values). Detects if the real-world
energy demand distribution has shifted.

### 3. Prediction drift
KS test on model predictions. Detects if the model's output distribution has
changed (even if target hasn't).

### 4. Residual trend
Linear regression of residuals over time. A significant positive/negative slope
(p < 0.05) indicates systematic model degradation.

### Month-aware comparison

Because energy consumption is seasonal, comparing January current data against
the full year of reference data would produce false positives. The platform
filters the reference DataFrame to the **same calendar months** as the current
window before running any KS test:

```python
cur_months = set(cur_df["month"].astype(int).unique())
ref_for_ks = ref_df[ref_df["month"].astype(int).isin(cur_months)]
```

This is also reflected in Grafana panel titles and snapshot metadata
(`drift_months: [2, 3]`).

### Snapshot schema

Each monitoring run saves a JSON snapshot to `monitoring/snapshots/snapshot_<date>.json`:

```json
{
  "run_date": "2026-03-23",
  "rmse": 24.1,
  "mae": 18.4,
  "r2": 0.83,
  "mape": 8.55,
  "n_samples": 52,
  "drift_detected": true,
  "num_drifted_columns": 5,
  "target_drift_detected": true,
  "prediction_drift_detected": true,
  "residual_trend_detected": false,
  "residual_slope_per_day": 0.04,
  "drift_months": [2, 3],
  "feature_drift_detail": {
    "temperature": { "ks_stat": 0.12, "p_value": 0.20, "drifted": false, "mean_shift": 0.3 },
    "humidity":    { "ks_stat": 0.31, "p_value": 0.001, "drifted": true, "mean_shift": 4.1 }
  }
}
```

---

## Grafana Dashboard

39 panels organised in rows:

| Row | Panels | Content |
|-----|--------|---------|
| Top stats | 1–8, 20 | Forecast, residual, RMSE, MAPE, MAE, drift status |
| Live time series | 11–14, 19 | Actual vs predicted, rolling RMSE/MAE, residuals, drift trend |
| Drift stats | 15–18 | Target / prediction / residual drift |
| Feature Drift by Column | 21–27 | Per-column drift status (month-corrected) |
| Metrics over runs | 28 | MAPE + RMSE + MAE time series per monitoring run |
| Analytics Charts | 29–34 | Embedded Plotly iframes (predictions, rolling, residuals, drift, histogram) |
| Statistical Analysis | 35–39 | p-values/KS stats, distributions, scatter, Q-Q + autocorrelation |

Feature drift panels (22–27) read directly from snapshot JSON via the SimpleJSON
API — no Prometheus dependency, data available immediately after `run_pipeline.py monitor`.

---

## Configuration

`config/monitoring_config.yaml`:

```yaml
data:
  reference_path: data/reference/reference.csv   # training distribution
  current_path:   data/current/current.csv        # production window
  target_column:  energy_consumption
  numerical_features: [temperature, humidity, wind_speed, lag_1, lag_7, rolling_mean_7]
  categorical_features: [day_of_week, month, is_weekend, is_holiday]

monitoring:
  reference_window_days: 365   # days of reference data used for KS tests
  current_window_days: 30      # rolling window compared against reference
  drift_threshold: 0.05        # KS test p-value threshold
  forecast_delta_mwh: 30.0     # ±MWh tolerance for "good" forecast label

database:
  path: db/predictions.db
```

**Prometheus scrape interval:** 30 seconds (configurable in `prometheus/prometheus.yml`)

**Plot cache TTL:** 10 minutes — refreshed automatically after each `predict` run,
or manually by calling `save_plot_cache()`.
