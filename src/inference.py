"""
inference.py
============
Handles all prediction logic for the energy-consumption MLOps pipeline.

Modes
-----
  backfill  – Run the model over the full current.csv and store predictions
               + actuals in the SQLite database.
  predict   – Generate tomorrow's features, make one prediction, and store it.
               Also attempts to back-fill today's actual from current.csv.

Database schema (SQLite, db/predictions.db)
-------------------------------------------
  predictions   – one row per forecasted day
  monitoring_runs – summary row per Evidently run (populated by monitor.py)
"""

from __future__ import annotations

import json
import sqlite3
import yaml
import numpy as np
import pandas as pd
from datetime import date, datetime, timedelta
from pathlib import Path

from src.model_trainer import FEATURE_COLS, TARGET_COL, load_model


# ── DB helpers ─────────────────────────────────────────────────────────────────

def get_db_path(config_path: str = "config/monitoring_config.yaml") -> Path:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    p = Path(cfg["database"]["path"])
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def init_db(db_path: Path) -> None:
    """Create tables if they don't exist yet."""
    with sqlite3.connect(db_path) as con:
        con.executescript("""
            CREATE TABLE IF NOT EXISTS predictions (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                date                TEXT    NOT NULL UNIQUE,
                temperature         REAL,
                humidity            REAL,
                wind_speed          REAL,
                day_of_week         INTEGER,
                month               INTEGER,
                is_weekend          INTEGER,
                is_holiday          INTEGER,
                lag_1               REAL,
                lag_7               REAL,
                rolling_mean_7      REAL,
                predicted_value     REAL    NOT NULL,
                actual_value        REAL,
                residual            REAL,
                prediction_made_at  TEXT    NOT NULL,
                model_version       TEXT
            );

            CREATE TABLE IF NOT EXISTS monitoring_runs (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                run_date            TEXT    NOT NULL,
                report_type         TEXT    NOT NULL,
                report_path         TEXT,
                drift_detected      INTEGER,
                num_drifted_columns INTEGER,
                rmse                REAL,
                mae                 REAL,
                r2                  REAL,
                created_at          TEXT    NOT NULL
            );
        """)


def _row_to_dict(row, cursor: sqlite3.Cursor) -> dict:
    cols = [d[0] for d in cursor.description]
    return dict(zip(cols, row))


def load_predictions_df(db_path: Path, days: int | None = None) -> pd.DataFrame:
    """Return predictions table as a DataFrame, newest first."""
    query = "SELECT * FROM predictions"
    if days:
        cutoff = (date.today() - timedelta(days=days)).isoformat()
        query += f" WHERE date >= '{cutoff}'"
    query += " ORDER BY date DESC"
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query(query, con, parse_dates=["date", "prediction_made_at"])


# ── feature helpers ────────────────────────────────────────────────────────────

def _holiday(d: date) -> int:
    return int((d.month == 12 and d.day == 25) or
               (d.month == 1  and d.day == 1)  or
               (d.month == 5  and d.day == 1)  or
               (d.month == 10 and d.day == 3))


def _build_features_for_date(
    target_date: date,
    recent_energy: list[float],   # last 7 days of actual consumption [oldest … newest]
    weather_overrides: dict | None = None,
) -> dict:
    """
    Build the feature dict for a date that we want to forecast.
    `recent_energy` must contain at least 7 values ending on target_date - 1.
    Weather is extrapolated from a seasonal model if no overrides given.
    """
    dow = target_date.weekday()
    mon = target_date.month
    doy = target_date.timetuple().tm_yday

    # Seasonal weather estimate (same formula as data_generator.py)
    if weather_overrides:
        temp = weather_overrides.get("temperature",
               15 + 12 * np.sin(2 * np.pi * (doy - 80) / 365))
        hum  = weather_overrides.get("humidity",
               60 + 20 * np.sin(2 * np.pi * (doy + 90) / 365))
        wind = weather_overrides.get("wind_speed",
               abs(5 + 3 * np.sin(2 * np.pi * doy / 365)))
    else:
        temp = 15 + 12 * np.sin(2 * np.pi * (doy - 80) / 365)
        hum  = float(np.clip(60 + 20 * np.sin(2 * np.pi * (doy + 90) / 365), 10, 100))
        wind = float(abs(5 + 3 * np.sin(2 * np.pi * doy / 365)))

    lag1 = recent_energy[-1]  if len(recent_energy) >= 1 else 500.0
    lag7 = recent_energy[-7]  if len(recent_energy) >= 7 else 500.0
    roll = float(np.mean(recent_energy[-7:])) if len(recent_energy) >= 7 else 500.0

    return {
        "temperature":    round(temp, 2),
        "humidity":       round(hum, 2),
        "wind_speed":     round(wind, 2),
        "day_of_week":    dow,
        "month":          mon,
        "is_weekend":     int(dow >= 5),
        "is_holiday":     _holiday(target_date),
        "lag_1":          round(lag1, 2),
        "lag_7":          round(lag7, 2),
        "rolling_mean_7": round(roll, 2),
    }


# ── core inference ─────────────────────────────────────────────────────────────

def _upsert_prediction(
    db_path:      Path,
    date_str:     str,
    features:     dict,
    predicted:    float,
    actual:       float | None,
    model_version: str,
) -> None:
    """Insert or replace a prediction row.  Computes residual if actual known."""
    residual = round(actual - predicted, 4) if actual is not None else None
    with sqlite3.connect(db_path) as con:
        con.execute("""
            INSERT INTO predictions
                (date, temperature, humidity, wind_speed,
                 day_of_week, month, is_weekend, is_holiday,
                 lag_1, lag_7, rolling_mean_7,
                 predicted_value, actual_value, residual,
                 prediction_made_at, model_version)
            VALUES
                (:date, :temperature, :humidity, :wind_speed,
                 :day_of_week, :month, :is_weekend, :is_holiday,
                 :lag_1, :lag_7, :rolling_mean_7,
                 :predicted_value, :actual_value, :residual,
                 :prediction_made_at, :model_version)
            ON CONFLICT(date) DO UPDATE SET
                predicted_value    = excluded.predicted_value,
                actual_value       = COALESCE(excluded.actual_value, predictions.actual_value),
                residual           = COALESCE(excluded.residual,     predictions.residual),
                prediction_made_at = excluded.prediction_made_at,
                model_version      = excluded.model_version
        """, {
            **features,
            "date":               date_str,
            "predicted_value":    round(predicted, 4),
            "actual_value":       actual,
            "residual":           residual,
            "prediction_made_at": datetime.now().isoformat(),
            "model_version":      model_version,
        })


def _update_actual(db_path: Path, date_str: str, actual: float) -> None:
    """Set the actual_value and residual for an existing prediction row."""
    with sqlite3.connect(db_path) as con:
        con.execute("""
            UPDATE predictions
            SET actual_value = ?,
                residual     = ROUND(? - predicted_value, 4)
            WHERE date = ? AND actual_value IS NULL
        """, (actual, actual, date_str))


# ── public API ─────────────────────────────────────────────────────────────────

def backfill(config_path: str = "config/monitoring_config.yaml") -> None:
    """
    Iterate over current.csv and store model predictions + known actuals
    for every date in the file.
    """
    pipeline, meta = load_model(config_path)
    db_path         = get_db_path(config_path)
    init_db(db_path)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cur_df = pd.read_csv(cfg["data"]["current_path"], parse_dates=["date"])
    cur_df = cur_df.sort_values("date").reset_index(drop=True)

    inserted = updated = 0
    for _, row in cur_df.iterrows():
        feat = {c: row[c] for c in FEATURE_COLS}
        X    = pd.DataFrame([feat])
        pred = float(pipeline.predict(X)[0])
        act  = float(row[TARGET_COL])

        _upsert_prediction(
            db_path,
            date_str=str(row["date"].date()),
            features=feat,
            predicted=pred,
            actual=act,
            model_version=meta.get("model_version", "?"),
        )
        inserted += 1

    print(f"[Inference] Backfill complete: {inserted} rows stored in {db_path}")


def predict_tomorrow(
    config_path:      str = "config/monitoring_config.yaml",
    weather_override: dict | None = None,
) -> dict:
    """
    Make a prediction for tomorrow and persist it.
    Also tries to back-fill today's actual from current.csv.

    Returns the prediction record as a dict.
    """
    pipeline, meta = load_model(config_path)
    db_path         = get_db_path(config_path)
    init_db(db_path)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    today    = date.today()
    tomorrow = today + timedelta(days=1)

    # ── 1. Try to back-fill today's actual from current.csv ───────────────
    cur_path = Path(cfg["data"]["current_path"])
    if cur_path.exists():
        cur_df = pd.read_csv(cur_path, parse_dates=["date"])
        today_row = cur_df[cur_df["date"].dt.date == today]
        if not today_row.empty:
            _update_actual(
                db_path,
                date_str=str(today),
                actual=float(today_row.iloc[0][TARGET_COL]),
            )
            print(f"[Inference] Actual for {today} updated from current.csv")

    # ── 2. Build recent history for lag features ───────────────────────────
    pred_df = load_predictions_df(db_path, days=14)
    pred_df = pred_df.sort_values("date")

    if len(pred_df) >= 7:
        # Prefer actuals when available, fall back to predicted
        recent = [
            float(r["actual_value"] if pd.notna(r["actual_value"]) else r["predicted_value"])
            for _, r in pred_df.tail(7).iterrows()
        ]
    else:
        # Not enough history — use seasonal average
        recent = [500.0] * 7

    # ── 3. Build features for tomorrow ────────────────────────────────────
    features = _build_features_for_date(tomorrow, recent, weather_override)

    # ── 4. Predict ────────────────────────────────────────────────────────
    X    = pd.DataFrame([features])
    pred = float(pipeline.predict(X)[0])

    _upsert_prediction(
        db_path,
        date_str=str(tomorrow),
        features=features,
        predicted=pred,
        actual=None,       # unknown until tomorrow
        model_version=meta.get("model_version", "?"),
    )

    record = {
        "date":             str(tomorrow),
        "predicted_value":  round(pred, 2),
        "features":         features,
        "model_version":    meta.get("model_version", "?"),
        "predicted_at":     datetime.now().isoformat(),
    }
    print(f"[Inference] Tomorrow ({tomorrow}) predicted: {pred:.2f} MWh")

    # ── Auto-refresh evaluation plot cache ─────────────────────────────────
    try:
        from src.residuals_plotter import save_plot_cache
        cache_path = save_plot_cache(config_path)
        print(f"[Inference] Eval plots updated -> {cache_path}")
    except Exception as exc:
        print(f"[Inference] Warning: plot cache update failed: {exc}")

    return record


def print_history(
    config_path: str = "config/monitoring_config.yaml",
    days: int = 30,
) -> None:
    """Print a compact performance table from the DB."""
    db_path = get_db_path(config_path)
    df = load_predictions_df(db_path, days=days)
    df_with_actual = df.dropna(subset=["actual_value"]).copy()

    if df_with_actual.empty:
        print("[History] No actuals in DB yet. Run backfill first.")
        return

    df_with_actual = df_with_actual.sort_values("date")
    df_with_actual["abs_err"] = (df_with_actual["actual_value"] - df_with_actual["predicted_value"]).abs()

    print(f"\n{'Date':<12} {'Actual':>10} {'Predicted':>10} {'Residual':>10} {'|Error|':>10}")
    print("-" * 57)
    for _, r in df_with_actual.tail(30).iterrows():
        d = str(r["date"].date()) if hasattr(r["date"], "date") else str(r["date"])[:10]
        print(f"{d:<12} {r['actual_value']:>10.2f} {r['predicted_value']:>10.2f} "
              f"{r['residual']:>+10.2f} {r['abs_err']:>10.2f}")

    overall_mae  = df_with_actual["abs_err"].mean()
    overall_rmse = np.sqrt((df_with_actual["residual"] ** 2).mean())
    print(f"\n[Summary] MAE={overall_mae:.2f}  RMSE={overall_rmse:.2f}  "
          f"n={len(df_with_actual)} days with actuals")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "predict"
    if mode == "backfill":
        backfill()
    elif mode == "history":
        print_history()
    else:
        predict_tomorrow()
