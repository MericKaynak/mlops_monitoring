"""
grafana_api.py
==============
Grafana Simple JSON Datasource protocol implementation.

Endpoints (mounted under /grafana/* in dashboard.py)
-----------------------------------------------------
  GET  /grafana/           health check
  POST /grafana/search     list available metric names
  POST /grafana/query      return time-series datapoints
  POST /grafana/annotations return [] (not used)

Supported metric targets
------------------------
  actual                – daily actual consumption [MWh]
  predicted             – daily predicted consumption [MWh]
  residual              – daily residual  (actual - predicted)
  abs_error             – |residual| per day
  rmse_rolling          – 7-day rolling RMSE
  mae_rolling           – 7-day rolling MAE
  weekly_good           – days per week with |residual| <= delta
  weekly_under          – days per week with residual > +delta
  weekly_over           – days per week with residual < -delta
  weekly_accuracy       – % of good forecasts per week
  snap_rmse             – RMSE per monitoring run (from snapshots)
  snap_mae              – MAE per monitoring run
  snap_r2               – R² per monitoring run
  snap_feature_drift    – number of drifted feature columns per run
  snap_target_drift     – target drift detected (0/1) per run
  snap_prediction_drift – prediction drift detected (0/1) per run
  snap_residual_slope   – residual trend slope (MWh/day) per run

Each timeserie returns: [[value, unix_ms], ...]  (Grafana format)
"""

from __future__ import annotations

import yaml
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path

from litestar import Request, get, post
from litestar.response import Response

from src.inference import get_db_path, load_predictions_df
from src.residuals_plotter import weekly_forecast_table
from src.monitor import load_snapshots


CONFIG_PATH = "config/monitoring_config.yaml"

AVAILABLE_TARGETS = [
    # Daily DB targets
    "actual", "predicted", "residual", "abs_error",
    "rmse_rolling", "mae_rolling",
    # Weekly quality
    "weekly_good", "weekly_under", "weekly_over", "weekly_accuracy",
    # Snapshot / monitoring run targets
    "snap_rmse", "snap_mae", "snap_mape", "snap_r2",
    "snap_feature_drift", "snap_target_drift",
    "snap_prediction_drift", "snap_residual_slope",
    # Per-feature drift (0/1) per monitoring run
    "snap_drift_temperature", "snap_drift_humidity", "snap_drift_wind_speed",
    "snap_drift_lag_1", "snap_drift_lag_7", "snap_drift_rolling_mean_7",
]


# ── helpers ────────────────────────────────────────────────────────────────────

def _iso_to_ts(iso: str) -> pd.Timestamp:
    """Parse an ISO-8601 string (possibly with Z suffix) to a pandas Timestamp."""
    return pd.Timestamp(iso).tz_localize(None) if iso.endswith("Z") else pd.Timestamp(iso)


def _to_ms(dt) -> int:
    """Convert datetime-like to Unix milliseconds."""
    return int(pd.Timestamp(dt).timestamp() * 1000)


def _load_delta() -> float:
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    return float(cfg.get("monitoring", {}).get("forecast_delta_mwh", 30.0))


# ── time-series builder ────────────────────────────────────────────────────────

def _build_timeseries(df: pd.DataFrame, target: str, delta: float) -> list[dict]:
    """
    Build one or more Grafana time-series dicts for the given target.
    Returns a list because some targets produce multiple series (e.g. weekly_*).
    """
    df = df.sort_values("date").copy()
    df["ts_ms"] = df["date"].apply(_to_ms)

    if target == "actual":
        rows = df.dropna(subset=["actual_value"])
        return [{"target": "Actual [MWh]",
                 "datapoints": [[round(float(v), 2), int(t)]
                                for v, t in zip(rows["actual_value"], rows["ts_ms"])]}]

    if target == "predicted":
        rows = df.dropna(subset=["predicted_value"])
        return [{"target": "Predicted [MWh]",
                 "datapoints": [[round(float(v), 2), int(t)]
                                for v, t in zip(rows["predicted_value"], rows["ts_ms"])]}]

    if target == "residual":
        rows = df.dropna(subset=["residual"])
        return [{"target": "Residual [MWh]",
                 "datapoints": [[round(float(v), 2), int(t)]
                                for v, t in zip(rows["residual"], rows["ts_ms"])]}]

    if target == "abs_error":
        rows = df.dropna(subset=["residual"])
        return [{"target": "|Error| [MWh]",
                 "datapoints": [[round(abs(float(v)), 2), int(t)]
                                for v, t in zip(rows["residual"], rows["ts_ms"])]}]

    if target in ("rmse_rolling", "mae_rolling"):
        rows = df.dropna(subset=["residual"]).copy()
        rows["sq"]  = rows["residual"] ** 2
        rows["abs"] = rows["residual"].abs()
        rows["rmse_r"] = np.sqrt(rows["sq"].rolling(7).mean())
        rows["mae_r"]  = rows["abs"].rolling(7).mean()
        col  = "rmse_r" if target == "rmse_rolling" else "mae_r"
        name = "RMSE 7d [MWh]" if target == "rmse_rolling" else "MAE 7d [MWh]"
        rows = rows.dropna(subset=[col])
        return [{"target": name,
                 "datapoints": [[round(float(v), 2), int(t)]
                                for v, t in zip(rows[col], rows["ts_ms"])]}]

    if target in ("weekly_good", "weekly_under", "weekly_over", "weekly_accuracy"):
        table = weekly_forecast_table(CONFIG_PATH, delta=delta)
        key_map = {
            "weekly_good":     ("good",           "Good forecasts"),
            "weekly_under":    ("under_forecast",  "Under-forecasts"),
            "weekly_over":     ("over_forecast",   "Over-forecasts"),
            "weekly_accuracy": ("accuracy_pct",    "Accuracy [%]"),
        }
        col, name = key_map[target]
        return [{"target": name,
                 "datapoints": [[row[col], row["week_start_ts"]] for row in table]}]

    # ── Snapshot-based targets (one point per monitoring run) ─────────────
    SNAP_MAP = {
        "snap_rmse":             ("rmse",                    "RMSE [MWh]"),
        "snap_mae":              ("mae",                     "MAE [MWh]"),
        "snap_mape":             ("mape",                    "MAPE [%]"),
        "snap_r2":               ("r2",                      "R²"),
        "snap_feature_drift":    ("num_drifted_columns",     "Drifted feature cols"),
        "snap_target_drift":     ("target_drift_detected",   "Target drift (0/1)"),
        "snap_prediction_drift": ("prediction_drift_detected","Prediction drift (0/1)"),
        "snap_residual_slope":   ("residual_slope_per_day",  "Residual slope [MWh/day]"),
    }
    if target in SNAP_MAP:
        col, name = SNAP_MAP[target]
        snaps = load_snapshots(CONFIG_PATH)
        if snaps.empty or col not in snaps.columns:
            return [{"target": name, "datapoints": []}]
        snaps = snaps.sort_values("run_date").dropna(subset=[col])
        datapoints = []
        for _, row in snaps.iterrows():
            try:
                ts_ms = int(pd.Timestamp(row["run_date"]).timestamp() * 1000)
                val   = float(row[col])
                datapoints.append([val, ts_ms])
            except Exception:
                continue
        return [{"target": name, "datapoints": datapoints}]

    # ── Per-column drift targets (0/1 per monitoring run) ─────────────────
    _COL_DRIFT_MAP = {
        "snap_drift_temperature":    "temperature",
        "snap_drift_humidity":       "humidity",
        "snap_drift_wind_speed":     "wind_speed",
        "snap_drift_lag_1":          "lag_1",
        "snap_drift_lag_7":          "lag_7",
        "snap_drift_rolling_mean_7": "rolling_mean_7",
    }
    if target in _COL_DRIFT_MAP:
        feat_col = _COL_DRIFT_MAP[target]
        name = f"{feat_col} drift (0/1)"
        snaps = load_snapshots(CONFIG_PATH)
        if snaps.empty or "feature_drift_detail" not in snaps.columns:
            return [{"target": name, "datapoints": []}]
        snaps = snaps.sort_values("run_date")
        datapoints = []
        for _, row in snaps.iterrows():
            try:
                ts_ms  = int(pd.Timestamp(row["run_date"]).timestamp() * 1000)
                detail = row["feature_drift_detail"]
                if isinstance(detail, str):
                    import json as _json
                    detail = _json.loads(detail)
                val = 1.0 if detail.get(feat_col, {}).get("drifted") else 0.0
                datapoints.append([val, ts_ms])
            except Exception:
                continue
        return [{"target": name, "datapoints": datapoints}]

    return []


# ── Grafana endpoint handlers ──────────────────────────────────────────────────

@get("/grafana/")
async def grafana_health() -> Response:
    return Response(content=b"ok", media_type="text/plain")


@post("/grafana/search")
async def grafana_search() -> list[str]:
    return AVAILABLE_TARGETS


@post("/grafana/query")
async def grafana_query(request: Request) -> list[dict]:
    try:
        body    = await request.json()
        targets = [t.get("target", "") for t in body.get("targets", [])]
        rng     = body.get("range", {})
        from_ts = _iso_to_ts(rng.get("from", "2020-01-01T00:00:00Z"))
        to_ts   = _iso_to_ts(rng.get("to",   "2099-12-31T00:00:00Z"))
        delta   = _load_delta()

        # Load data covering the requested range
        db  = get_db_path(CONFIG_PATH)
        df  = load_predictions_df(db)
        df["date_dt"] = pd.to_datetime(df["date"])
        df = df[(df["date_dt"] >= from_ts) & (df["date_dt"] <= to_ts)]

        result = []
        for target in targets:
            if target in AVAILABLE_TARGETS:
                result.extend(_build_timeseries(df, target, delta))
        return result
    except Exception as exc:
        return [{"target": "error", "datapoints": [], "meta": str(exc)}]


@post("/grafana/annotations")
async def grafana_annotations() -> list:
    return []
