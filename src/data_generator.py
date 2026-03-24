"""
data_generator.py
=================
Generates synthetic daily energy consumption data for the MLOps monitoring demo.

Use case: Stadtwerk forecasts daily energy consumption (MWh) one day ahead.
- Reference data (2022–2024): stable, used for model training
- Current data  (2025–today): includes gradual distribution drift (EV adoption,
  climate change) to trigger Evidently alerts
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from datetime import datetime


FEATURE_COLS = [
    "temperature", "humidity", "wind_speed",
    "day_of_week", "month", "is_weekend", "is_holiday",
    "lag_1", "lag_7", "rolling_mean_7",
]
TARGET_COL = "energy_consumption"
DATE_COL   = "date"


def _holiday_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    """Simple holiday mask: Christmas, New Year, May Day."""
    return (
        ((dates.month == 12) & (dates.day == 25)) |
        ((dates.month ==  1) & (dates.day ==  1)) |
        ((dates.month ==  5) & (dates.day ==  1))
    ).astype(int)


def generate_energy_data(
    start_date: str = "2023-01-01",
    end_date:   str = "2026-03-23",
    drift_from: str = "2025-01-01",
    seed:       int = 42,
) -> pd.DataFrame:
    """
    Return a DataFrame with daily energy consumption and all features.

    Reference data (2023–2024): 2 years for model training + validation.
    Current data  (2025–today): production window, includes gradual drift.

    Drift simulation after `drift_from`:
      - Trend: +0.15 MWh/day (growing EV charging load)
      - Temperature: +0.5 °C (climate warming offset)
      - Humidity: slightly shifted distribution
    """
    rng   = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n     = len(dates)

    day_of_year = dates.day_of_year.values
    day_of_week = dates.day_of_week.values   # 0 = Monday, 6 = Sunday
    month       = dates.month.values
    is_weekend  = (day_of_week >= 5).astype(int)
    is_holiday  = _holiday_mask(dates)

    # ── Raw weather features ────────────────────────────────────────────────
    temperature = (
        15 + 12 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        + rng.normal(0, 2, n)
    )
    humidity = np.clip(
        60 + 20 * np.sin(2 * np.pi * (day_of_year + 90) / 365)
        + rng.normal(0, 5, n),
        10, 100,
    )
    wind_speed = np.abs(5 + 3 * np.sin(2 * np.pi * day_of_year / 365) + rng.normal(0, 2, n))

    # ── Energy consumption model ────────────────────────────────────────────
    heating       = np.maximum(0, 15 - temperature) * 15   # cold → heat
    cooling       = np.maximum(0, temperature - 22) * 10   # hot  → AC
    weekday_boost = np.where(is_weekend, -50, 50)
    holiday_drop  = np.where(is_holiday, -100, 0)
    wind_effect   = -0.5 * wind_speed
    humidity_eff  = 0.30 * humidity

    noise  = rng.normal(0, 15, n)
    energy = 500 + heating + cooling + weekday_boost + holiday_drop + wind_effect + humidity_eff + noise
    energy = np.maximum(energy, 200)

    # ── Apply drift after drift_from ────────────────────────────────────────
    drift_mask = dates >= pd.Timestamp(drift_from)
    if drift_mask.any():
        drift_days    = np.cumsum(drift_mask.astype(int)) - 1
        energy       += drift_mask * (0.15 * drift_days)     # trend drift
        temperature  += drift_mask * 0.5                     # temp drift
        humidity     += drift_mask * rng.uniform(0, 0.02, n) # micro drift

    # ── Assemble DataFrame ──────────────────────────────────────────────────
    df = pd.DataFrame({
        DATE_COL:           dates,
        "temperature":      np.round(temperature, 2),
        "humidity":         np.round(np.clip(humidity, 10, 100), 2),
        "wind_speed":       np.round(wind_speed, 2),
        "day_of_week":      day_of_week,
        "month":            month,
        "is_weekend":       is_weekend,
        "is_holiday":       is_holiday,
        TARGET_COL:         np.round(energy, 2),
    })

    # ── Lag / rolling features ──────────────────────────────────────────────
    df["lag_1"]           = df[TARGET_COL].shift(1)
    df["lag_7"]           = df[TARGET_COL].shift(7)
    df["rolling_mean_7"]  = df[TARGET_COL].rolling(7).mean()

    df = df.dropna().reset_index(drop=True)
    return df


def save_reference_current(
    df:          pd.DataFrame,
    config_path: str = "config/monitoring_config.yaml",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into reference (training) and current (production) sets and persist as CSV."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    ref_path = Path(config["data"]["reference_path"])
    cur_path = Path(config["data"]["current_path"])
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    cur_path.parent.mkdir(parents=True, exist_ok=True)

    reference = df[df[DATE_COL] < "2025-01-01"].copy()
    current   = df[df[DATE_COL] >= "2025-01-01"].copy()

    reference.to_csv(ref_path, index=False)
    current.to_csv(cur_path,   index=False)

    print(f"[DataGen] Reference : {len(reference):>4} rows  →  {ref_path}")
    print(f"[DataGen] Current   : {len(current):>4} rows  →  {cur_path}")
    return reference, current


if __name__ == "__main__":
    df = generate_energy_data()
    save_reference_current(df)
    print(f"[DataGen] Total rows: {len(df)} ({df[DATE_COL].min().date()} – {df[DATE_COL].max().date()})")
