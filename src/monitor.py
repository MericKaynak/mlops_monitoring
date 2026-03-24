"""
monitor.py
==========
Runs Evidently AI monitoring reports on the energy-consumption MLOps pipeline.

Reports generated (saved to monitoring/reports/)
------------------------------------------------
  drift_report_<date>.html      – DataDriftPreset (all feature columns + target)
  performance_report_<date>.html – RegressionPreset (RMSE, MAE, R², error plots)
  quality_report_<date>.html    – DataSummaryPreset (statistics, missing values)

Snapshots (lightweight JSON saved to monitoring/snapshots/)
----------------------------------------------------------
  snapshot_<date>.json          – key numbers for trend tracking

Drift types tracked
-------------------
  feature_drift     – KS test per numerical feature vs reference distribution
  target_drift      – KS test on energy_consumption (actual values)
  prediction_drift  – KS test on model predictions
  residual_trend    – Linear regression slope on residuals over time
  overall           – True if ANY of the above is detected

Evidently v0.7 API used
-----------------------
  from evidently import Dataset, DataDefinition, Report
  from evidently.core.datasets import Regression
  from evidently.presets import DataDriftPreset, RegressionPreset, DataSummaryPreset
"""

from __future__ import annotations

import json
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import date, datetime

from evidently import Dataset, DataDefinition, Report
from evidently.core.datasets import Regression
from evidently.presets import DataDriftPreset, RegressionPreset, DataSummaryPreset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats

from src.model_trainer import FEATURE_COLS, TARGET_COL, load_model
from src.inference import get_db_path, load_predictions_df


# ── config helpers ─────────────────────────────────────────────────────────────

def load_config(config_path: str = "config/monitoring_config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ── data preparation ───────────────────────────────────────────────────────────

PRED_COL = "prediction"          # column name expected by Evidently Regression

NUMERICAL_FEATURES = [
    "temperature", "humidity", "wind_speed",
    "lag_1", "lag_7", "rolling_mean_7",
]
CATEGORICAL_FEATURES = [
    "day_of_week", "month", "is_weekend", "is_holiday",
]
ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def _build_definition() -> DataDefinition:
    """Create the Evidently DataDefinition for our regression task."""
    return DataDefinition(
        numerical_columns=NUMERICAL_FEATURES + [TARGET_COL, PRED_COL],
        categorical_columns=CATEGORICAL_FEATURES,
        regression=[Regression(
            name="default",
            target=TARGET_COL,
            prediction=PRED_COL,
        )],
    )


def _add_predictions_to_df(
    df: pd.DataFrame,
    pipeline,
    meta: dict,
) -> pd.DataFrame:
    """Run the model on df and add a 'prediction' column."""
    df = df.copy()
    df[PRED_COL] = pipeline.predict(df[FEATURE_COLS]).round(2)
    return df


def _prepare_current_from_db(
    db_path: Path,
    current_window_days: int,
) -> pd.DataFrame | None:
    """
    Load the last `current_window_days` predictions that have BOTH
    a predicted value AND an actual value from the database.
    """
    df = load_predictions_df(db_path, days=current_window_days)
    df = df.dropna(subset=["actual_value", "predicted_value"])

    if df.empty:
        return None

    df = df.rename(columns={
        "predicted_value": PRED_COL,
        "actual_value":    TARGET_COL,
    })
    return df


# ── report runners ─────────────────────────────────────────────────────────────

def _run_drift_report(
    ref_ds: Dataset,
    cur_ds: Dataset,
    out_dir: Path,
    run_date: str,
) -> tuple[Path, dict]:
    report  = Report([DataDriftPreset()])
    result  = report.run(reference_data=ref_ds, current_data=cur_ds)

    html_path = out_dir / f"drift_report_{run_date}.html"
    result.save_html(str(html_path))

    # Extract summary metrics from the result dict
    raw     = result.dict()
    metrics = raw.get("metrics", [])
    summary: dict = {"report_type": "drift", "run_date": run_date}
    for m in metrics:
        if isinstance(m, dict):
            name = m.get("metric", "")
            val  = m.get("value", {})
            if "dataset_drift" in name.lower() or "datasetdrift" in name.lower():
                summary["drift_detected"]      = bool(val.get("dataset_drift", False))
                summary["num_drifted_columns"] = int(val.get("number_of_drifted_columns", 0))
                summary["drift_share"]         = float(val.get("share_drifted_columns", 0))

    # Fallback: check if keys appear anywhere
    raw_str = json.dumps(raw)
    if "drift_detected" not in summary:
        summary["drift_detected"]      = "drift" in raw_str.lower()
        summary["num_drifted_columns"] = None
        summary["drift_share"]         = None

    return html_path, summary


def _run_performance_report(
    ref_ds: Dataset,
    cur_ds: Dataset,
    out_dir: Path,
    run_date: str,
) -> tuple[Path, dict]:
    report  = Report([RegressionPreset()])
    result  = report.run(reference_data=ref_ds, current_data=cur_ds)

    html_path = out_dir / f"performance_report_{run_date}.html"
    result.save_html(str(html_path))

    # Metrics are computed directly from data in run_monitoring() for reliability
    summary: dict = {"report_type": "performance", "run_date": run_date}
    return html_path, summary


def _run_quality_report(
    ref_ds: Dataset,
    cur_ds: Dataset,
    out_dir: Path,
    run_date: str,
) -> tuple[Path, dict]:
    report  = Report([DataSummaryPreset()])
    result  = report.run(reference_data=ref_ds, current_data=cur_ds)

    html_path = out_dir / f"quality_report_{run_date}.html"
    result.save_html(str(html_path))

    return html_path, {"report_type": "quality", "run_date": run_date}


# ── comprehensive drift computation ────────────────────────────────────────────

def _compute_all_drifts(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict:
    """
    Compute ALL drift types between reference and current datasets.

    Reference data is filtered to the same calendar months as the current
    window before KS tests are applied.  This prevents the year's natural
    seasonal cycle from being reported as distribution drift.

    Returns a dict with keys:
      feature_drift   – per-numerical-feature KS test results (month-corrected)
      target_drift    – KS test on energy_consumption distribution
      prediction_drift– KS test on model prediction distribution
      residual_trend  – linear regression slope on residuals over time
      overall_detected– True if ANY drift type is detected
    """
    result: dict = {}

    # ── Month-aware reference filtering ─────────────────────────────────────
    # The year is periodic: comparing winter data against the full year would
    # always flag drift.  Filter the reference to the same months as the
    # current window so we compare apples to apples.
    if "month" in ref_df.columns and "month" in cur_df.columns:
        cur_months = set(cur_df["month"].astype(int).unique())
        ref_monthly = ref_df[ref_df["month"].astype(int).isin(cur_months)]
        ref_for_ks = ref_monthly if len(ref_monthly) >= 20 else ref_df
    else:
        ref_for_ks = ref_df

    result["drift_months"] = sorted(
        [int(m) for m in (cur_df["month"].astype(int).unique()
                          if "month" in cur_df.columns else [])]
    )

    # ── 1. Feature drift (KS per numerical column) ──────────────────────────
    feature_cols: dict = {}
    drifted_features: list[str] = []
    for col in NUMERICAL_FEATURES:
        ref_col = ref_for_ks[col].dropna().values
        cur_col = cur_df[col].dropna().values
        if len(ref_col) > 5 and len(cur_col) > 5:
            ks_stat, p_val = stats.ks_2samp(ref_col, cur_col)
            drifted = bool(p_val < 0.05)
            feature_cols[col] = {
                "ks_stat": round(float(ks_stat), 4),
                "p_value": round(float(p_val), 4),
                "drifted": drifted,
                "ref_mean": round(float(ref_col.mean()), 3),
                "cur_mean": round(float(cur_col.mean()), 3),
                "mean_shift": round(float(cur_col.mean() - ref_col.mean()), 3),
            }
            if drifted:
                drifted_features.append(col)

    result["feature_drift"] = {
        "columns":        feature_cols,
        "drifted_columns": drifted_features,
        "num_drifted":    len(drifted_features),
        "drift_share":    round(len(drifted_features) / max(len(NUMERICAL_FEATURES), 1), 3),
        "detected":       len(drifted_features) > 0,
    }

    # ── 2. Target drift (energy_consumption distribution) ───────────────────
    ref_t = ref_for_ks[TARGET_COL].dropna().values
    cur_t = cur_df[TARGET_COL].dropna().values
    if len(ref_t) > 5 and len(cur_t) > 5:
        ks_stat, p_val = stats.ks_2samp(ref_t, cur_t)
        result["target_drift"] = {
            "ks_stat":    round(float(ks_stat), 4),
            "p_value":    round(float(p_val), 4),
            "detected":   bool(p_val < 0.05),
            "ref_mean":   round(float(ref_t.mean()), 2),
            "cur_mean":   round(float(cur_t.mean()), 2),
            "mean_shift": round(float(cur_t.mean() - ref_t.mean()), 2),
            "ref_std":    round(float(ref_t.std()), 2),
            "cur_std":    round(float(cur_t.std()), 2),
        }
    else:
        result["target_drift"] = {"detected": False, "ks_stat": None, "p_value": None}

    # ── 3. Prediction drift (model output distribution) ──────────────────────
    ref_p = ref_for_ks[PRED_COL].dropna().values
    cur_p = cur_df[PRED_COL].dropna().values
    if len(ref_p) > 5 and len(cur_p) > 5:
        ks_stat, p_val = stats.ks_2samp(ref_p, cur_p)
        result["prediction_drift"] = {
            "ks_stat":    round(float(ks_stat), 4),
            "p_value":    round(float(p_val), 4),
            "detected":   bool(p_val < 0.05),
            "ref_mean":   round(float(ref_p.mean()), 2),
            "cur_mean":   round(float(cur_p.mean()), 2),
            "mean_shift": round(float(cur_p.mean() - ref_p.mean()), 2),
        }
    else:
        result["prediction_drift"] = {"detected": False, "ks_stat": None, "p_value": None}

    # ── 4. Residual trend drift (slope of residuals over time) ───────────────
    residuals = (cur_df[TARGET_COL] - cur_df[PRED_COL]).dropna().values
    if len(residuals) >= 10:
        x = np.arange(len(residuals), dtype=float)
        slope, intercept, r_val, p_val, _ = stats.linregress(x, residuals)
        trending = bool(p_val < 0.05 and abs(slope) > 1.0)  # >1 MWh/day
        result["residual_trend"] = {
            "slope_per_day": round(float(slope), 4),
            "intercept":     round(float(intercept), 2),
            "r_squared":     round(float(r_val ** 2), 4),
            "p_value":       round(float(p_val), 4),
            "detected":      trending,
            "description":   (
                f"Residuals {'increasing' if slope > 0 else 'decreasing'} "
                f"by {abs(slope):.2f} MWh/day (p={p_val:.3f})"
            ),
        }
    else:
        result["residual_trend"] = {"detected": False, "slope_per_day": None, "p_value": None}

    # ── 5. Overall ───────────────────────────────────────────────────────────
    result["overall_detected"] = (
        result["feature_drift"]["detected"]
        or result["target_drift"]["detected"]
        or result["prediction_drift"]["detected"]
        or result["residual_trend"]["detected"]
    )

    return result


# ── snapshot ───────────────────────────────────────────────────────────────────

def _save_snapshot(
    snapshots_dir: Path,
    run_date: str,
    all_drifts: dict,
    perf_summary: dict,
) -> Path:
    snapshot = {
        "run_date":               run_date,
        "created_at":             datetime.now().isoformat(),
        # Overall
        "drift_detected":         all_drifts.get("overall_detected", False),
        "drift_months":           all_drifts.get("drift_months", []),
        # Feature drift
        "num_drifted_columns":    all_drifts["feature_drift"]["num_drifted"],
        "drift_share":            all_drifts["feature_drift"]["drift_share"],
        "drifted_columns":        all_drifts["feature_drift"]["drifted_columns"],
        # Target drift
        "target_drift_detected":  all_drifts["target_drift"]["detected"],
        "target_ks_stat":         all_drifts["target_drift"].get("ks_stat"),
        "target_p_value":         all_drifts["target_drift"].get("p_value"),
        "target_mean_shift":      all_drifts["target_drift"].get("mean_shift"),
        # Prediction drift
        "prediction_drift_detected": all_drifts["prediction_drift"]["detected"],
        "prediction_ks_stat":     all_drifts["prediction_drift"].get("ks_stat"),
        "prediction_p_value":     all_drifts["prediction_drift"].get("p_value"),
        "prediction_mean_shift":  all_drifts["prediction_drift"].get("mean_shift"),
        # Residual trend
        "residual_trend_detected": all_drifts["residual_trend"]["detected"],
        "residual_slope_per_day": all_drifts["residual_trend"].get("slope_per_day"),
        "residual_trend_p_value": all_drifts["residual_trend"].get("p_value"),
        # Performance
        "rmse": perf_summary.get("rmse"),
        "mae":  perf_summary.get("mae"),
        "mape": perf_summary.get("mape"),
        "r2":   perf_summary.get("r2"),
        # Full per-column detail
        "feature_drift_detail":   all_drifts["feature_drift"]["columns"],
    }
    path = snapshots_dir / f"snapshot_{run_date}.json"
    path.write_text(json.dumps(snapshot, indent=2))
    return path


def load_snapshots(config_path: str = "config/monitoring_config.yaml") -> pd.DataFrame:
    """Load all snapshots as a sorted DataFrame for trend analysis."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    snap_dir = Path(cfg["monitoring"]["snapshots_path"])
    if not snap_dir.exists():
        return pd.DataFrame()
    records = []
    for p in sorted(snap_dir.glob("snapshot_*.json")):
        records.append(json.loads(p.read_text()))
    return pd.DataFrame(records) if records else pd.DataFrame()


def load_latest_drift_detail(config_path: str = "config/monitoring_config.yaml") -> dict:
    """Return the full drift breakdown from the most recent snapshot."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    snap_dir = Path(cfg["monitoring"]["snapshots_path"])
    if not snap_dir.exists():
        return {}
    paths = sorted(snap_dir.glob("snapshot_*.json"))
    if not paths:
        return {}
    return json.loads(paths[-1].read_text())


# ── main entry point ───────────────────────────────────────────────────────────

def run_monitoring(config_path: str = "config/monitoring_config.yaml") -> dict:
    """
    Execute all three Evidently reports and save HTML + JSON snapshot.
    Returns a summary dict.
    """
    cfg = load_config(config_path)
    run_date = date.today().isoformat()

    reports_dir   = Path(cfg["monitoring"]["reports_path"])
    snapshots_dir = Path(cfg["monitoring"]["snapshots_path"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    # ── Load model & reference data ───────────────────────────────────────
    pipeline, meta = load_model(config_path)
    ref_df = pd.read_csv(cfg["data"]["reference_path"], parse_dates=["date"])
    ref_df = ref_df.sort_values("date").reset_index(drop=True)

    # Add model predictions to reference data
    ref_df = _add_predictions_to_df(ref_df, pipeline, meta)

    # Take most recent reference_window_days rows for the reference dataset
    window = int(cfg["monitoring"].get("reference_window_days", 365))
    ref_df = ref_df.tail(window).copy()

    print(f"[Monitor] Reference: {len(ref_df)} rows")

    # ── Load current data from DB ─────────────────────────────────────────
    db_path     = get_db_path(config_path)
    cur_window  = int(cfg["monitoring"].get("current_window_days", 30))
    cur_df      = _prepare_current_from_db(db_path, cur_window)

    if cur_df is None or len(cur_df) < 5:
        print("[Monitor] Not enough current data with actuals in DB.")
        print("          Run 'backfill' first, then re-run monitoring.")
        return {"status": "skipped", "reason": "insufficient_current_data"}

    # Ensure we have the feature columns (they come from DB columns directly)
    # Fill any missing features with seasonal estimates
    for col in FEATURE_COLS:
        if col not in cur_df.columns:
            cur_df[col] = np.nan
    cur_df = cur_df.dropna(subset=[TARGET_COL, PRED_COL])

    print(f"[Monitor] Current:   {len(cur_df)} rows (last {cur_window} days with actuals)")

    # ── Select only the columns that Evidently should analyse ────────────
    # Both datasets must have EXACTLY the same columns to avoid
    # "partially present" errors in Evidently v0.7
    evidently_cols = FEATURE_COLS + [TARGET_COL, PRED_COL]
    ref_df = ref_df[evidently_cols].copy()
    cur_df = cur_df[evidently_cols].copy()

    # ── Build Evidently datasets ──────────────────────────────────────────
    definition = _build_definition()

    ref_ds = Dataset.from_pandas(ref_df, data_definition=definition)
    cur_ds = Dataset.from_pandas(cur_df, data_definition=definition)

    # ── Run reports ───────────────────────────────────────────────────────
    print("[Monitor] Running drift report …")
    drift_path, _  = _run_drift_report(ref_ds, cur_ds, reports_dir, run_date)

    print("[Monitor] Running performance report …")
    perf_path, perf_summary = _run_performance_report(ref_ds, cur_ds, reports_dir, run_date)

    print("[Monitor] Running data-quality report …")
    quality_path, _ = _run_quality_report(ref_ds, cur_ds, reports_dir, run_date)

    # ── Compute performance metrics directly from data (reliable) ─────────
    y_true = cur_df[TARGET_COL].values
    y_pred = cur_df[PRED_COL].values
    perf_summary["rmse"] = round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4)
    perf_summary["mae"]  = round(float(mean_absolute_error(y_true, y_pred)), 4)
    perf_summary["r2"]   = round(float(r2_score(y_true, y_pred)), 4)
    # MAPE: skip rows where actual == 0 to avoid division by zero
    nonzero = y_true != 0
    if nonzero.any():
        perf_summary["mape"] = round(
            float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100), 4
        )
    else:
        perf_summary["mape"] = None

    # ── Compute all drift types ────────────────────────────────────────────
    print("[Monitor] Computing all drift metrics …")
    all_drifts = _compute_all_drifts(ref_df, cur_df)

    # ── Save snapshot ─────────────────────────────────────────────────────
    snap_path = _save_snapshot(snapshots_dir, run_date, all_drifts, perf_summary)

    fd = all_drifts["feature_drift"]
    td = all_drifts["target_drift"]
    pd_d = all_drifts["prediction_drift"]
    rt = all_drifts["residual_trend"]

    summary = {
        "status":     "ok",
        "run_date":   run_date,
        "drift":      all_drifts,
        "performance": perf_summary,
        "reports": {
            "drift":       str(drift_path),
            "performance": str(perf_path),
            "quality":     str(quality_path),
        },
        "snapshot": str(snap_path),
    }

    print(f"\n[Monitor] ── Drift Summary ─────────────────────────────────────")
    print(f"[Monitor] Drift months   : {all_drifts.get('drift_months', [])} "
          f"(reference filtered to same months)")
    print(f"[Monitor] Feature drift  : {fd['detected']}  "
          f"({fd['num_drifted']}/{len(NUMERICAL_FEATURES)} cols) "
          f"→ {fd['drifted_columns']}")
    print(f"[Monitor] Target drift   : {td['detected']}  "
          f"(KS={td.get('ks_stat')}, p={td.get('p_value')}, "
          f"shift={td.get('mean_shift')} MWh)")
    print(f"[Monitor] Predict drift  : {pd_d['detected']}  "
          f"(KS={pd_d.get('ks_stat')}, p={pd_d.get('p_value')}, "
          f"shift={pd_d.get('mean_shift')} MWh)")
    print(f"[Monitor] Residual trend : {rt['detected']}  "
          f"(slope={rt.get('slope_per_day')} MWh/day, p={rt.get('p_value')})")
    print(f"[Monitor] RMSE           : {perf_summary['rmse']:.2f} MWh")
    print(f"[Monitor] MAE            : {perf_summary['mae']:.2f} MWh")
    print(f"[Monitor] MAPE           : {perf_summary['mape']:.2f} %" if perf_summary.get('mape') is not None else "[Monitor] MAPE           : N/A")
    print(f"[Monitor] R2             : {perf_summary['r2']:.4f}")
    print(f"[Monitor] Reports saved  -> {reports_dir}")

    return summary


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_monitoring()
