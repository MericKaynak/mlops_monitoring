"""
metrics_exporter.py
===================
Prometheus metrics exposition for the energy-forecasting MLOps platform.

Exposes a `/metrics` endpoint (Prometheus text format) that Prometheus scrapes
every 30 seconds.  Grafana reads from Prometheus to populate its time-series
panels.

Metrics exposed
---------------
  mlops_tomorrow_forecast_mwh          – tomorrow's predicted consumption
  mlops_yesterday_residual_mwh         – yesterday's residual (actual - predicted)
  mlops_rolling_rmse_mwh               – 30-day rolling RMSE
  mlops_rolling_mae_mwh                – 30-day rolling MAE
  mlops_rolling_mape_pct               – 30-day rolling MAPE [%]
  mlops_drift_detected                 – 1 if ANY drift type detected, 0 otherwise
  mlops_drifted_columns_total          – number of drifted feature columns
  mlops_target_drift_detected          – 1 if target distribution has drifted
  mlops_prediction_drift_detected      – 1 if prediction distribution has drifted
  mlops_residual_trend_detected        – 1 if residuals show a significant time trend
  mlops_residual_trend_slope           – residual slope in MWh/day
  mlops_drift_col_temperature          – drift detected for temperature (0/1)
  mlops_drift_col_humidity             – drift detected for humidity (0/1)
  mlops_drift_col_wind_speed           – drift detected for wind_speed (0/1)
  mlops_drift_col_lag_1                – drift detected for lag_1 (0/1)
  mlops_drift_col_lag_7                – drift detected for lag_7 (0/1)
  mlops_drift_col_rolling_mean_7       – drift detected for rolling_mean_7 (0/1)
  mlops_predictions_total              – total prediction rows in DB
  mlops_predictions_with_actuals_total – rows that also have an actual value
  mlops_weekly_good_days               – current-week good-forecast count
  mlops_weekly_under_days              – current-week under-forecast count
  mlops_weekly_over_days               – current-week over-forecast count
  mlops_weekly_accuracy_pct            – current-week accuracy percentage
"""

from __future__ import annotations

import yaml
import numpy as np
import pandas as pd
from datetime import date, timedelta
from pathlib import Path

from prometheus_client import (
    CollectorRegistry,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

from src.inference import get_db_path, load_predictions_df
from src.monitor import load_snapshots, load_latest_drift_detail
from src.residuals_plotter import weekly_forecast_table


CONFIG_PATH = "config/monitoring_config.yaml"


def _load_cfg() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def build_metrics_text() -> bytes:
    """
    Collect current KPIs from the DB + snapshot files and return
    Prometheus-formatted text ready to serve at /metrics.

    A fresh CollectorRegistry is created on each call so that metrics
    don't accumulate stale labels between scrapes.
    """
    registry = CollectorRegistry()

    # ── gauge definitions ──────────────────────────────────────────────────
    g_tomorrow   = Gauge("mlops_tomorrow_forecast_mwh",          "Tomorrow forecast [MWh]",                registry=registry)
    g_yesterday  = Gauge("mlops_yesterday_residual_mwh",         "Yesterday residual [MWh]",               registry=registry)
    g_rmse       = Gauge("mlops_rolling_rmse_mwh",               "30d rolling RMSE [MWh]",                 registry=registry)
    g_mae        = Gauge("mlops_rolling_mae_mwh",                "30d rolling MAE [MWh]",                  registry=registry)
    g_mape       = Gauge("mlops_rolling_mape_pct",               "30d rolling MAPE [%]",                   registry=registry)
    g_drift      = Gauge("mlops_drift_detected",                 "Any drift detected (1=yes)",              registry=registry)
    g_dcols      = Gauge("mlops_drifted_columns_total",          "Drifted feature columns",                 registry=registry)
    g_tdrift     = Gauge("mlops_target_drift_detected",          "Target distribution drift (1=yes)",       registry=registry)
    g_pdrift     = Gauge("mlops_prediction_drift_detected",      "Prediction distribution drift (1=yes)",   registry=registry)
    g_rtdetect   = Gauge("mlops_residual_trend_detected",        "Residual time trend detected (1=yes)",    registry=registry)
    g_rtslope    = Gauge("mlops_residual_trend_slope",           "Residual slope [MWh/day]",                registry=registry)
    g_col_temp   = Gauge("mlops_drift_col_temperature",          "temperature drift (0/1)",                 registry=registry)
    g_col_hum    = Gauge("mlops_drift_col_humidity",             "humidity drift (0/1)",                    registry=registry)
    g_col_wind   = Gauge("mlops_drift_col_wind_speed",           "wind_speed drift (0/1)",                  registry=registry)
    g_col_lag1   = Gauge("mlops_drift_col_lag_1",                "lag_1 drift (0/1)",                       registry=registry)
    g_col_lag7   = Gauge("mlops_drift_col_lag_7",                "lag_7 drift (0/1)",                       registry=registry)
    g_col_rm7    = Gauge("mlops_drift_col_rolling_mean_7",       "rolling_mean_7 drift (0/1)",              registry=registry)
    g_preds      = Gauge("mlops_predictions_total",              "Total prediction rows in DB",             registry=registry)
    g_actuals    = Gauge("mlops_predictions_with_actuals_total", "Rows with known actuals",                 registry=registry)
    g_wk_good    = Gauge("mlops_weekly_good_days",               "Good forecasts this week",                registry=registry)
    g_wk_under   = Gauge("mlops_weekly_under_days",              "Under-forecasts this week",               registry=registry)
    g_wk_over    = Gauge("mlops_weekly_over_days",               "Over-forecasts this week",                registry=registry)
    g_wk_acc     = Gauge("mlops_weekly_accuracy_pct",            "Good forecast % this week",               registry=registry)

    # ── read DB ────────────────────────────────────────────────────────────
    try:
        db = get_db_path(CONFIG_PATH)
        df = load_predictions_df(db, days=30).sort_values("date")

        g_preds.set(float(len(df)))
        g_actuals.set(float(df["actual_value"].notna().sum()))

        # Tomorrow forecast
        tomorrow_str = (date.today() + timedelta(days=1)).isoformat()
        t_row = df[df["date"].astype(str).str.startswith(tomorrow_str)]
        if not t_row.empty and pd.notna(t_row.iloc[0]["predicted_value"]):
            g_tomorrow.set(float(t_row.iloc[0]["predicted_value"]))

        # Yesterday residual
        yesterday_str = (date.today() - timedelta(days=1)).isoformat()
        y_row = df[df["date"].astype(str).str.startswith(yesterday_str)]
        if not y_row.empty and pd.notna(y_row.iloc[0]["residual"]):
            g_yesterday.set(float(y_row.iloc[0]["residual"]))

        # Rolling RMSE / MAE / MAPE  (last 30 days with actuals)
        with_act = df.dropna(subset=["residual"])
        if not with_act.empty:
            g_rmse.set(float(np.sqrt((with_act["residual"] ** 2).mean())))
            g_mae.set(float(with_act["residual"].abs().mean()))
            actual_vals = with_act["actual_value"].values
            pred_vals   = with_act["predicted_value"].values
            nonzero = actual_vals != 0
            if nonzero.any():
                g_mape.set(float(np.mean(np.abs(
                    (actual_vals[nonzero] - pred_vals[nonzero]) / actual_vals[nonzero]
                )) * 100))

    except Exception:
        pass  # DB not yet initialised — metrics stay at default 0

    # ── drift status from last snapshot ───────────────────────────────────
    try:
        snap = load_latest_drift_detail(CONFIG_PATH)
        if snap:
            g_drift.set(1.0 if snap.get("drift_detected") else 0.0)
            g_dcols.set(float(snap.get("num_drifted_columns") or 0))
            g_tdrift.set(1.0 if snap.get("target_drift_detected") else 0.0)
            g_pdrift.set(1.0 if snap.get("prediction_drift_detected") else 0.0)
            g_rtdetect.set(1.0 if snap.get("residual_trend_detected") else 0.0)
            slope = snap.get("residual_slope_per_day")
            if slope is not None:
                g_rtslope.set(float(slope))
            # Per-column drift flags
            detail = snap.get("feature_drift_detail", {})
            _COL_GAUGES = {
                "temperature":    g_col_temp,
                "humidity":       g_col_hum,
                "wind_speed":     g_col_wind,
                "lag_1":          g_col_lag1,
                "lag_7":          g_col_lag7,
                "rolling_mean_7": g_col_rm7,
            }
            for col_name, gauge in _COL_GAUGES.items():
                gauge.set(1.0 if detail.get(col_name, {}).get("drifted") else 0.0)
    except Exception:
        pass

    # ── current-week forecast quality ─────────────────────────────────────
    try:
        table = weekly_forecast_table(CONFIG_PATH, weeks=4)
        if table:
            current = table[-1]  # most recent week
            g_wk_good.set(float(current["good"]))
            g_wk_under.set(float(current["under_forecast"]))
            g_wk_over.set(float(current["over_forecast"]))
            g_wk_acc.set(float(current["accuracy_pct"]))
    except Exception:
        pass

    return generate_latest(registry)
