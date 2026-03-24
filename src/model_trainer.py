"""
model_trainer.py
================
Trains a GradientBoosting regression pipeline on the reference (historical) data
and persists the model + training metrics for later inference and monitoring.
"""

from __future__ import annotations

import json
import yaml
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FEATURE_COLS = [
    "temperature", "humidity", "wind_speed",
    "day_of_week", "month", "is_weekend", "is_holiday",
    "lag_1", "lag_7", "rolling_mean_7",
]
TARGET_COL = "energy_consumption"


def load_config(config_path: str = "config/monitoring_config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def _metrics_dict(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> dict:
    return {
        f"{prefix}_mae":  float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        f"{prefix}_r2":   float(r2_score(y_true, y_pred)),
    }


def train_model(config_path: str = "config/monitoring_config.yaml") -> tuple[Pipeline, dict]:
    """
    Train a GradientBoosting pipeline on reference data.

    Returns:
        (fitted pipeline, metadata dict)
    """
    config = load_config(config_path)

    # ── Load reference data ────────────────────────────────────────────────
    df = pd.read_csv(config["data"]["reference_path"], parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Chronological 80 / 20 split (no shuffling for time series!)
    split_idx = int(len(df) * 0.8)
    train_df  = df.iloc[:split_idx]
    val_df    = df.iloc[split_idx:]

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].values
    X_val,   y_val   = val_df[FEATURE_COLS],   val_df[TARGET_COL].values

    print(f"[Trainer] Train rows: {len(train_df)} | Val rows: {len(val_df)}")

    # ── Build & fit pipeline ───────────────────────────────────────────────
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  GradientBoostingRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
            validation_fraction=0.1,
            n_iter_no_change=20,
        )),
    ])
    pipeline.fit(X_train, y_train)

    # ── Compute metrics ────────────────────────────────────────────────────
    train_preds = pipeline.predict(X_train)
    val_preds   = pipeline.predict(X_val)

    metrics = {
        **_metrics_dict(y_train, train_preds, "train"),
        **_metrics_dict(y_val,   val_preds,   "val"),
        "model_version": config["model"]["version"],
        "model_name":    config["model"]["name"],
        "feature_cols":  FEATURE_COLS,
        "target_col":    TARGET_COL,
        "n_train":       int(len(train_df)),
        "n_val":         int(len(val_df)),
        "trained_at":    datetime.now().isoformat(),
        "train_date_min": str(train_df["date"].min().date()),
        "train_date_max": str(train_df["date"].max().date()),
        "val_date_min":   str(val_df["date"].min().date()),
        "val_date_max":   str(val_df["date"].max().date()),
    }

    # ── Persist model ──────────────────────────────────────────────────────
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    model_path   = models_dir / "energy_model.pkl"
    metrics_path = models_dir / "training_metrics.json"

    joblib.dump({"pipeline": pipeline, "metadata": metrics}, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"[Trainer] Train → MAE: {metrics['train_mae']:.2f}  RMSE: {metrics['train_rmse']:.2f}  R²: {metrics['train_r2']:.4f}")
    print(f"[Trainer] Val   → MAE: {metrics['val_mae']:.2f}  RMSE: {metrics['val_rmse']:.2f}  R²: {metrics['val_r2']:.4f}")
    print(f"[Trainer] Model saved → {model_path}")

    return pipeline, metrics


def load_model(config_path: str = "config/monitoring_config.yaml") -> tuple[Pipeline, dict]:
    """Load the persisted model and its metadata."""
    config     = load_config(config_path)
    model_path = Path("models") / "energy_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"No model found at {model_path}. Run training first.")
    bundle = joblib.load(model_path)
    return bundle["pipeline"], bundle["metadata"]


if __name__ == "__main__":
    train_model()
