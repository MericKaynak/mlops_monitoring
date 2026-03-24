"""
residuals_plotter.py
====================
Generates Plotly figures for model-performance analysis.

All functions return a dict (JSON-serialisable via plotly.io.to_json style)
so the dashboard can embed them directly without additional file I/O.

Figures available
-----------------
  predictions_vs_actuals   – time-series overlay of ŷ and y
  residuals_over_time      – residual (= y − ŷ) bar/scatter over time
  residuals_yesterday      – single-day deep-dive into yesterday's residual
  rolling_metrics          – rolling RMSE and MAE (7-day window)
  error_histogram          – distribution of residuals
  drift_overview           – all drift types (feature / target / prediction / trend)
"""

from __future__ import annotations

import json
import yaml
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats as sp_stats
from datetime import date, datetime, timedelta
from pathlib import Path

from src.inference import get_db_path, load_predictions_df


# ── palette ───────────────────────────────────────────────────────────────────

BLUE   = "#4C9BE8"
GREEN  = "#2ECC71"
RED    = "#E74C3C"
ORANGE = "#F39C12"
PURPLE = "#9B59B6"
GREY   = "#95A5A6"
BG     = "#1a1a2e"
PAPER  = "#16213e"
GRID   = "#2a2a4a"
TEXT   = "#e0e0e0"

_LAYOUT_BASE = dict(
    paper_bgcolor=PAPER,
    plot_bgcolor=BG,
    font=dict(color=TEXT, family="Inter, system-ui, sans-serif", size=13),
    xaxis=dict(gridcolor=GRID, showgrid=True, zeroline=False),
    yaxis=dict(gridcolor=GRID, showgrid=True, zeroline=False),
    margin=dict(l=50, r=20, t=50, b=50),
    legend=dict(bgcolor="rgba(0,0,0,0.3)", bordercolor=GRID, borderwidth=1),
    hovermode="x unified",
)


def _apply_layout(fig: go.Figure, title: str, **extra) -> go.Figure:
    layout = {**_LAYOUT_BASE, "title": dict(text=title, font=dict(size=16)), **extra}
    fig.update_layout(**layout)
    return fig


def _to_json(fig: go.Figure) -> str:
    return fig.to_json()


# ── figures ───────────────────────────────────────────────────────────────────

def predictions_vs_actuals(
    config_path: str = "config/monitoring_config.yaml",
    days: int = 60,
) -> str:
    """Line chart: actual vs predicted energy consumption."""
    db   = get_db_path(config_path)
    df   = load_predictions_df(db, days=days)
    df   = df.sort_values("date")
    has  = df.dropna(subset=["actual_value"])

    fig = go.Figure()

    if not has.empty:
        fig.add_trace(go.Scatter(
            x=has["date"], y=has["actual_value"],
            name="Actual", line=dict(color=GREEN, width=2),
            mode="lines+markers", marker=dict(size=4),
        ))

    fig.add_trace(go.Scatter(
        x=df["date"], y=df["predicted_value"],
        name="Predicted", line=dict(color=BLUE, width=2, dash="dot"),
        mode="lines+markers", marker=dict(size=4),
    ))

    _apply_layout(fig, "⚡ Energy Consumption – Actual vs Predicted [MWh]",
                  yaxis_title="MWh", xaxis_title="Date")
    return _to_json(fig)


def residuals_over_time(
    config_path: str = "config/monitoring_config.yaml",
    days: int = 60,
) -> str:
    """Bar chart of residuals (y − ŷ) coloured red/green by sign."""
    db  = get_db_path(config_path)
    df  = load_predictions_df(db, days=days)
    df  = df.sort_values("date").dropna(subset=["residual"])

    colors = [GREEN if r >= 0 else RED for r in df["residual"]]

    fig = go.Figure(go.Bar(
        x=df["date"],
        y=df["residual"],
        marker_color=colors,
        name="Residual (actual − predicted)",
        hovertemplate="%{x|%Y-%m-%d}<br>Residual: %{y:.2f} MWh<extra></extra>",
    ))

    fig.add_hline(y=0, line_color=GREY, line_dash="dash", line_width=1)
    _apply_layout(fig, "📊 Residuals Over Time (actual − predicted)",
                  yaxis_title="Residual [MWh]", xaxis_title="Date",
                  bargap=0.2)
    return _to_json(fig)


def residuals_yesterday(
    config_path: str = "config/monitoring_config.yaml",
) -> str:
    """
    Single-day residual deep-dive for yesterday.
    Returns a small gauge + annotation figure.
    """
    db   = get_db_path(config_path)
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    df   = load_predictions_df(db, days=3).sort_values("date")
    yest = df[df["date"].astype(str).str.startswith(yesterday)]

    if yest.empty or yest.iloc[0]["actual_value"] is None or pd.isna(yest.iloc[0]["actual_value"]):
        fig = go.Figure()
        fig.add_annotation(
            text=f"No actual value available yet for {yesterday}",
            xref="paper", yref="paper", x=0.5, y=0.5,
            font=dict(size=16, color=ORANGE), showarrow=False,
        )
        _apply_layout(fig, f"📅 Yesterday's Residual ({yesterday})")
        return _to_json(fig)

    row      = yest.iloc[0]
    actual   = float(row["actual_value"])
    pred     = float(row["predicted_value"])
    residual = float(row["residual"])
    pct_err  = abs(residual / actual * 100 if actual != 0 else 0)

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "indicator"}, {"type": "bar"}]],
        subplot_titles=["Absolute Error [MWh]", "Breakdown"],
    )

    # Gauge for absolute error
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=abs(residual),
        number={"suffix": " MWh", "font": {"color": TEXT}},
        delta={"reference": 0, "increasing": {"color": RED}, "decreasing": {"color": GREEN}},
        gauge=dict(
            axis=dict(range=[0, max(abs(residual) * 2, 100)], tickcolor=TEXT),
            bar=dict(color=RED if residual < 0 else GREEN),
            bgcolor=BG,
            bordercolor=GRID,
        ),
        title={"text": f"{yesterday}<br>Error: {pct_err:.1f}%", "font": {"color": TEXT}},
    ), row=1, col=1)

    # Bar breakdown
    fig.add_trace(go.Bar(
        x=["Predicted", "Actual"],
        y=[pred, actual],
        marker_color=[BLUE, GREEN],
        text=[f"{pred:.1f}", f"{actual:.1f}"],
        textposition="auto",
    ), row=1, col=2)

    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text=f"📅 Yesterday's Residual Deep-Dive  ({yesterday})", font=dict(size=16)),
        showlegend=False,
    )
    return _to_json(fig)


def rolling_metrics(
    config_path: str = "config/monitoring_config.yaml",
    days: int = 90,
    window: int = 7,
) -> str:
    """Line chart of rolling RMSE, MAE and MAPE (MAPE on right y-axis in %)."""
    db  = get_db_path(config_path)
    df  = load_predictions_df(db, days=days)
    df  = df.sort_values("date").dropna(subset=["residual"])

    df["sq_err"]  = df["residual"] ** 2
    df["abs_err"] = df["residual"].abs()
    # MAPE: skip rows where actual == 0 to avoid division by zero
    df["abs_pct_err"] = np.where(
        df["actual_value"].notna() & (df["actual_value"].abs() > 0),
        df["abs_err"] / df["actual_value"].abs() * 100,
        np.nan,
    )

    df["rolling_rmse"] = np.sqrt(df["sq_err"].rolling(window).mean())
    df["rolling_mae"]  = df["abs_err"].rolling(window).mean()
    df["rolling_mape"] = df["abs_pct_err"].rolling(window).mean()

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Scatter(
        x=df["date"], y=df["rolling_rmse"],
        name=f"RMSE ({window}d rolling)", line=dict(color=ORANGE, width=2),
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["rolling_mae"],
        name=f"MAE ({window}d rolling)", line=dict(color=PURPLE, width=2),
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["rolling_mape"],
        name=f"MAPE ({window}d rolling) [%]",
        line=dict(color=GREEN, width=2, dash="dot"),
    ), secondary_y=True)

    _apply_layout(fig, f"📈 Rolling Performance Metrics ({window}-day window)",
                  xaxis_title="Date", yaxis_title="Error [MWh]")
    # Style secondary y-axis (MAPE %)
    fig.update_yaxes(
        title_text="MAPE [%]",
        gridcolor=GRID, showgrid=False, zeroline=False,
        tickfont=dict(color=GREEN), title_font=dict(color=GREEN),
        secondary_y=True,
    )
    return _to_json(fig)


def error_histogram(
    config_path: str = "config/monitoring_config.yaml",
    days: int = 90,
) -> str:
    """Histogram of residuals with a μ=0 reference line."""
    db  = get_db_path(config_path)
    df  = load_predictions_df(db, days=days).dropna(subset=["residual"])

    if df.empty:
        fig = go.Figure()
        _apply_layout(fig, "Residual Distribution – no data yet")
        return _to_json(fig)

    fig = go.Figure(go.Histogram(
        x=df["residual"],
        nbinsx=30,
        marker_color=BLUE,
        opacity=0.8,
        name="Residual",
        hovertemplate="Range: %{x}<br>Count: %{y}<extra></extra>",
    ))
    mean_r = df["residual"].mean()
    fig.add_vline(x=0,      line_color=GREY,   line_dash="dash", line_width=1, annotation_text="0")
    fig.add_vline(x=mean_r,  line_color=ORANGE, line_dash="dot",  line_width=2,
                  annotation_text=f"μ={mean_r:.1f}")

    _apply_layout(fig, "Residual Distribution (actual - predicted)",
                  xaxis_title="Residual [MWh]", yaxis_title="Count")
    return _to_json(fig)


# ── weekly over / under forecast ───────────────────────────────────────────────

def weekly_forecast_accuracy(
    config_path: str = "config/monitoring_config.yaml",
    weeks: int = 16,
    delta: float | None = None,
) -> str:
    """
    Stacked bar chart showing per-calendar-week forecast quality.

    Each bar represents one ISO week and is split into three coloured segments:
      - Good        (green)  : |residual| <= delta   (accurate forecast)
      - Under-cast  (orange) : residual >  +delta    (model predicted too low)
      - Over-cast   (red)    : residual <  -delta    (model predicted too high)

    A horizontal dashed annotation marks the delta boundary.
    Bars can be toggled individually in the legend.

    Parameters
    ----------
    delta : MWh threshold loaded from config if None (monitoring.forecast_delta_mwh)
    weeks : how many calendar weeks to show (newest first, then reversed for display)
    """
    import yaml
    if delta is None:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        delta = float(cfg.get("monitoring", {}).get("forecast_delta_mwh", 30.0))

    db  = get_db_path(config_path)
    df  = load_predictions_df(db, days=weeks * 7 + 7)
    df  = df.sort_values("date").dropna(subset=["residual"])

    if df.empty:
        fig = go.Figure()
        _apply_layout(fig, "Weekly Forecast Accuracy – no data yet")
        return _to_json(fig)

    # ── Assign ISO week label ──────────────────────────────────────────────
    df["week_dt"]  = pd.to_datetime(df["date"]).dt.to_period("W").dt.start_time
    df["week_label"] = pd.to_datetime(df["date"]).dt.strftime("W%V %G")

    # ── Classify each day ──────────────────────────────────────────────────
    df["category"] = "Good"
    df.loc[df["residual"] >  delta, "category"] = "Under-forecast"
    df.loc[df["residual"] < -delta, "category"] = "Over-forecast"

    # ── Aggregate per week ─────────────────────────────────────────────────
    weekly = (
        df.groupby(["week_dt", "week_label", "category"])
        .size()
        .reset_index(name="count")
    )

    # Keep only the last `weeks` calendar weeks
    last_weeks = sorted(weekly["week_dt"].unique())[-weeks:]
    weekly = weekly[weekly["week_dt"].isin(last_weeks)]
    x_order = [
        row["week_label"]
        for row in weekly.drop_duplicates("week_dt").sort_values("week_dt").to_dict("records")
    ]

    # Pivot to separate series
    pivot = weekly.pivot_table(
        index="week_label", columns="category", values="count", fill_value=0
    ).reindex(x_order).fillna(0)

    fig = go.Figure()

    # Order: Good at bottom, then Under, then Over on top
    for cat, color, pattern in [
        ("Good",           GREEN,  ""),
        ("Under-forecast", ORANGE, "/"),
        ("Over-forecast",  RED,    "x"),
    ]:
        y = pivot[cat].values if cat in pivot.columns else [0] * len(x_order)
        fig.add_trace(go.Bar(
            x=x_order,
            y=y,
            name=cat,
            marker=dict(
                color=color,
                opacity=0.85,
                pattern_shape=pattern,
                pattern_fgcolor="rgba(255,255,255,0.25)",
            ),
            hovertemplate=f"<b>{cat}</b><br>Week: %{{x}}<br>Days: %{{y}}<extra></extra>",
        ))

    # Annotation: delta threshold info
    fig.add_annotation(
        text=f"Good = |residual| <= {delta:.0f} MWh",
        xref="paper", yref="paper", x=1.0, y=1.05,
        font=dict(size=11, color=GREY), showarrow=False,
        xanchor="right",
    )

    _apply_layout(
        fig,
        f"Weekly Forecast Quality (delta = +/- {delta:.0f} MWh)",
        yaxis_title="Days per Week", xaxis_title="ISO Week",
        barmode="stack",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            bgcolor="rgba(0,0,0,0.3)", bordercolor=GRID, borderwidth=1,
        ),
    )
    return _to_json(fig)


def weekly_forecast_table(
    config_path: str = "config/monitoring_config.yaml",
    weeks: int = 16,
    delta: float | None = None,
) -> list[dict]:
    """
    Return weekly forecast-accuracy data as a list of dicts (for Grafana / API).

    Each row: {"week": "W12 2026", "good": 5, "under": 1, "over": 1,
               "total": 7,  "accuracy_pct": 71.4,
               "week_start_ts": <unix_ms>}
    """
    import yaml
    if delta is None:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        delta = float(cfg.get("monitoring", {}).get("forecast_delta_mwh", 30.0))

    db  = get_db_path(config_path)
    df  = load_predictions_df(db, days=weeks * 7 + 7)
    df  = df.sort_values("date").dropna(subset=["residual"])

    if df.empty:
        return []

    df["week_start"] = pd.to_datetime(df["date"]).dt.to_period("W").dt.start_time
    df["week_label"] = pd.to_datetime(df["date"]).dt.strftime("W%V %G")

    df["category"] = "good"
    df.loc[df["residual"] >  delta, "category"] = "under"
    df.loc[df["residual"] < -delta, "category"] = "over"

    rows = []
    for (week_start, label), grp in df.groupby(["week_start", "week_label"]):
        counts = grp["category"].value_counts().to_dict()
        good   = int(counts.get("good",  0))
        under  = int(counts.get("under", 0))
        over   = int(counts.get("over",  0))
        total  = good + under + over
        rows.append({
            "week":            label,
            "week_start_ts":   int(pd.Timestamp(week_start).timestamp() * 1000),
            "good":            good,
            "under_forecast":  under,
            "over_forecast":   over,
            "total":           total,
            "accuracy_pct":    round(good / total * 100, 1) if total > 0 else 0.0,
        })

    return sorted(rows, key=lambda r: r["week_start_ts"])


# ── drift overview chart ──────────────────────────────────────────────────────

def drift_overview_chart(
    config_path: str = "config/monitoring_config.yaml",
) -> str:
    """
    Multi-panel chart showing all drift types from the latest monitoring snapshot.

    Panel 1 (bar): Per-feature KS p-values (red = drifted, green = ok)
    Panel 2 (bar): Target / Prediction / Residual-trend drift summary
    Panel 3 (line): Snapshot trend — RMSE over time
    """
    from src.monitor import load_latest_drift_detail, load_snapshots

    snap = load_latest_drift_detail(config_path)
    if not snap:
        fig = go.Figure()
        fig.add_annotation(
            text="No monitoring snapshot found — run 'python run_pipeline.py monitor' first",
            xref="paper", yref="paper", x=0.5, y=0.5,
            font=dict(size=14, color=ORANGE), showarrow=False,
        )
        _apply_layout(fig, "Drift Overview – no snapshot yet")
        return _to_json(fig)

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Feature p-values (KS test)  — threshold: 0.05",
            "Drift type summary",
            "RMSE & MAPE trend over monitoring runs",
            "Mean shift vs reference",
        ],
        vertical_spacing=0.18,
        horizontal_spacing=0.12,
    )

    # ── Panel 1: per-feature p-values ────────────────────────────────────
    detail = snap.get("feature_drift_detail", {})
    if detail:
        cols_sorted = sorted(detail.keys())
        pvals  = [detail[c]["p_value"] for c in cols_sorted]
        colors = [RED if detail[c]["drifted"] else GREEN for c in cols_sorted]
        fig.add_trace(go.Bar(
            x=cols_sorted, y=pvals,
            marker_color=colors,
            name="p-value",
            text=[f"{p:.3f}" for p in pvals],
            textposition="auto",
            hovertemplate="<b>%{x}</b><br>p-value: %{y:.4f}<extra></extra>",
        ), row=1, col=1)
        fig.add_hline(y=0.05, line_color=ORANGE, line_dash="dash", line_width=1,
                      annotation_text="α=0.05", row=1, col=1)

    # ── Panel 2: drift type summary (bar) ─────────────────────────────────
    drift_types = ["Feature", "Target", "Prediction", "Residual Trend"]
    drift_vals  = [
        int(detail and any(v["drifted"] for v in detail.values())),
        int(snap.get("target_drift_detected", False)),
        int(snap.get("prediction_drift_detected", False)),
        int(snap.get("residual_trend_detected", False)),
    ]
    drift_colors = [RED if v else GREEN for v in drift_vals]
    drift_labels = ["DRIFT" if v else "OK" for v in drift_vals]
    fig.add_trace(go.Bar(
        x=drift_types, y=drift_vals,
        marker_color=drift_colors,
        name="Drift detected",
        text=drift_labels,
        textposition="auto",
        hovertemplate="<b>%{x}</b><br>%{text}<extra></extra>",
    ), row=1, col=2)

    # ── Panel 3: RMSE + MAPE trend ────────────────────────────────────────
    snaps_df = load_snapshots(config_path)
    if not snaps_df.empty and "rmse" in snaps_df.columns:
        snaps_df = snaps_df.sort_values("run_date").dropna(subset=["rmse"])
        fig.add_trace(go.Scatter(
            x=snaps_df["run_date"], y=snaps_df["rmse"].astype(float),
            mode="lines+markers",
            line=dict(color=ORANGE, width=2),
            marker=dict(size=6),
            name="RMSE",
            hovertemplate="%{x}<br>RMSE: %{y:.2f} MWh<extra></extra>",
        ), row=2, col=1)
        if "mape" in snaps_df.columns:
            snaps_mape = snaps_df.dropna(subset=["mape"])
            if not snaps_mape.empty:
                fig.add_trace(go.Scatter(
                    x=snaps_mape["run_date"], y=snaps_mape["mape"].astype(float),
                    mode="lines+markers",
                    line=dict(color=GREEN, width=2, dash="dot"),
                    marker=dict(size=6, symbol="diamond"),
                    name="MAPE [%]",
                    hovertemplate="%{x}<br>MAPE: %{y:.2f}%<extra></extra>",
                ), row=2, col=1)

    # ── Panel 4: mean shift bar ───────────────────────────────────────────
    shift_items = []
    if detail:
        for col, v in detail.items():
            shift_items.append({"name": col, "shift": v.get("mean_shift", 0)})
    td_shift = snap.get("target_mean_shift")
    if td_shift is not None:
        shift_items.append({"name": "target", "shift": td_shift})
    pd_shift = snap.get("prediction_mean_shift")
    if pd_shift is not None:
        shift_items.append({"name": "prediction", "shift": pd_shift})

    if shift_items:
        s_names  = [s["name"] for s in shift_items]
        s_values = [s["shift"] for s in shift_items]
        s_colors = [RED if abs(v) > 5 else GREEN for v in s_values]
        fig.add_trace(go.Bar(
            x=s_names, y=s_values,
            marker_color=s_colors,
            name="Mean shift",
            text=[f"{v:+.1f}" for v in s_values],
            textposition="auto",
            hovertemplate="<b>%{x}</b><br>Mean shift: %{y:+.2f}<extra></extra>",
        ), row=2, col=2)
        fig.add_hline(y=0, line_color=GREY, line_dash="dash", line_width=1, row=2, col=2)

    run_date = snap.get("run_date", "?")
    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(
            text=f"Drift Overview — last run: {run_date}  "
                 f"({'⚠ DRIFT' if snap.get('drift_detected') else '✓ OK'})",
            font=dict(size=16),
        ),
        showlegend=False,
        height=620,
    )
    return _to_json(fig)


# ── new statistical / analytical charts ───────────────────────────────────────

def feature_pvalues_chart(
    config_path: str = "config/monitoring_config.yaml",
) -> str:
    """
    3-panel chart showing per-feature KS drift analysis:
      1. KS p-values (with α=0.05 threshold + drift months label)
      2. KS statistics (effect size)
      3. Mean shift: current mean − reference mean per feature
    """
    from src.monitor import load_latest_drift_detail

    snap = load_latest_drift_detail(config_path)
    if not snap:
        fig = go.Figure()
        fig.add_annotation(text="No snapshot — run monitoring first",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           font=dict(size=14, color=ORANGE), showarrow=False)
        _apply_layout(fig, "Feature Drift — KS Test Analysis")
        return _to_json(fig)

    detail    = snap.get("feature_drift_detail", {})
    months    = snap.get("drift_months", [])
    run_date  = snap.get("run_date", "?")

    if not detail:
        fig = go.Figure()
        fig.add_annotation(text="No feature drift detail in snapshot",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           font=dict(size=14, color=ORANGE), showarrow=False)
        _apply_layout(fig, "Feature Drift — KS Test Analysis")
        return _to_json(fig)

    cols     = sorted(detail.keys())
    pvals    = [detail[c]["p_value"]   for c in cols]
    ksstats  = [detail[c]["ks_stat"]   for c in cols]
    drifted  = [detail[c]["drifted"]   for c in cols]
    shifts   = [detail[c].get("mean_shift", 0) for c in cols]
    ref_m    = [detail[c].get("ref_mean", 0)   for c in cols]
    cur_m    = [detail[c].get("cur_mean", 0)   for c in cols]

    colors   = [RED if d else GREEN for d in drifted]
    labels   = ["DRIFT" if d else "OK" for d in drifted]

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=[
            f"KS p-values  (α = 0.05 | months: {months})",
            "KS Statistic  (0 = identical, 1 = completely different)",
            "Mean shift  (current − reference)",
        ],
        horizontal_spacing=0.09,
    )

    # ── p-values ──────────────────────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=cols, y=pvals, marker_color=colors, name="p-value",
        text=[f"p={p:.4f}<br>{l}" for p, l in zip(pvals, labels)],
        textposition="auto",
        hovertemplate="<b>%{x}</b><br>p-value: %{y:.4f}<extra></extra>",
    ), row=1, col=1)
    fig.add_hline(y=0.05, line_color=ORANGE, line_dash="dash", line_width=2,
                  annotation_text="α=0.05", row=1, col=1)

    # ── KS statistics ─────────────────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=cols, y=ksstats, marker_color=colors, name="KS stat",
        text=[f"{k:.3f}" for k in ksstats], textposition="auto",
        hovertemplate="<b>%{x}</b><br>KS stat: %{y:.4f}<extra></extra>",
    ), row=1, col=2)

    # ── mean shifts ───────────────────────────────────────────────────────
    shift_colors = [RED if abs(s) > (s_ref * 0.05 if (s_ref := abs(r)) > 0 else 1)
                    else GREEN for s, r in zip(shifts, ref_m)]
    fig.add_trace(go.Bar(
        x=cols, y=shifts, marker_color=shift_colors, name="Mean shift",
        text=[f"{s:+.2f}" for s in shifts], textposition="auto",
        hovertemplate="<b>%{x}</b><br>Ref mean: %{customdata[0]:.2f}"
                      "<br>Cur mean: %{customdata[1]:.2f}"
                      "<br>Shift: %{y:+.2f}<extra></extra>",
        customdata=list(zip(ref_m, cur_m)),
    ), row=1, col=2)
    fig.add_hline(y=0, line_color=GREY, line_dash="dash", line_width=1, row=1, col=3)

    # ── mean shift trace (col 3) ──────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=cols, y=shifts, marker_color=shift_colors, name="Shift",
        text=[f"{s:+.2f}" for s in shifts], textposition="auto",
        hovertemplate="<b>%{x}</b><br>Shift: %{y:+.2f}<extra></extra>",
    ), row=1, col=3)
    fig.add_hline(y=0, line_color=GREY, line_dash="dash", line_width=1, row=1, col=3)

    fig.update_layout(
        **{**_LAYOUT_BASE, "showlegend": False, "height": 480,
           "title": dict(
               text=f"Feature Drift — KS Analysis  |  Run: {run_date}  |  "
                    f"Months compared: {months}  |  "
                    f"{sum(drifted)}/{len(drifted)} features drifted",
               font=dict(size=14))},
    )
    return _to_json(fig)


def feature_distributions(
    config_path: str = "config/monitoring_config.yaml",
) -> str:
    """
    Violin plots comparing reference vs current distributions for each numerical
    feature.  Reference is month-filtered to the same months as current data
    to ensure a fair seasonal comparison.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    ref_path = cfg["data"]["reference_path"]
    cur_path = cfg["data"]["current_path"]

    try:
        ref_df = pd.read_csv(ref_path)
        cur_df = pd.read_csv(cur_path)
    except FileNotFoundError as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Data file not found: {e}",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           font=dict(size=13, color=ORANGE), showarrow=False)
        _apply_layout(fig, "Feature Distributions")
        return _to_json(fig)

    # Month-filter reference for fair seasonal comparison
    if "month" in ref_df.columns and "month" in cur_df.columns:
        cur_months = set(cur_df["month"].astype(int).unique())
        ref_plot = ref_df[ref_df["month"].astype(int).isin(cur_months)]
    else:
        ref_plot = ref_df

    NUMERICAL = ["temperature", "humidity", "wind_speed", "lag_1", "lag_7", "rolling_mean_7"]
    available = [c for c in NUMERICAL if c in ref_df.columns and c in cur_df.columns]

    n_cols = 3
    n_rows = (len(available) + n_cols - 1) // n_cols

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=available,
        vertical_spacing=0.14,
        horizontal_spacing=0.06,
    )

    first_ref = True
    first_cur = True
    for i, col in enumerate(available):
        row = i // n_cols + 1
        col_pos = i % n_cols + 1

        ref_vals = ref_plot[col].dropna().values
        cur_vals = cur_df[col].dropna().values

        # KS test for annotation
        ks_stat, p_val = sp_stats.ks_2samp(ref_vals, cur_vals)
        is_drifted = p_val < 0.05

        fig.add_trace(go.Violin(
            y=ref_vals, name="Reference" if first_ref else "Reference",
            side="negative",
            line_color=BLUE, fillcolor="rgba(76,155,232,0.35)",
            box_visible=True, meanline_visible=True, showlegend=first_ref,
            hovertemplate=f"<b>{col} — Reference</b><br>Value: %{{y:.2f}}<extra></extra>",
        ), row=row, col=col_pos)
        first_ref = False

        fig.add_trace(go.Violin(
            y=cur_vals, name="Current" if first_cur else "Current",
            side="positive",
            line_color=ORANGE, fillcolor="rgba(243,156,18,0.35)",
            box_visible=True, meanline_visible=True, showlegend=first_cur,
            hovertemplate=f"<b>{col} — Current</b><br>Value: %{{y:.2f}}<extra></extra>",
        ), row=row, col=col_pos)
        first_cur = False

        # Add drift status as subplot annotation
        drift_symbol = "⚠ DRIFT" if is_drifted else "✓ OK"
        drift_color  = "red" if is_drifted else "green"
        fig.add_annotation(
            text=f"p={p_val:.3f}  {drift_symbol}",
            xref=f"x{i+1 if i > 0 else ''} domain",
            yref=f"y{i+1 if i > 0 else ''} domain",
            x=0.99, y=1.0, xanchor="right", yanchor="top",
            showarrow=False, font=dict(size=10, color=drift_color),
        )

    months = sorted(cur_df["month"].astype(int).unique().tolist()) if "month" in cur_df.columns else []
    fig.update_layout(
        **{**_LAYOUT_BASE,
           "title": dict(
               text=f"Feature Distributions: Reference (months {months}) vs Current  "
                    f"— Blue=Reference  Orange=Current",
               font=dict(size=13)),
           "violinmode": "overlay",
           "height": 540 if n_rows == 2 else 320,
           "legend": dict(orientation="h", yanchor="bottom", y=1.01,
                          xanchor="right", x=1)},
    )
    return _to_json(fig)


def actual_vs_predicted_scatter(
    config_path: str = "config/monitoring_config.yaml",
    days: int = 90,
) -> str:
    """
    Scatter plot of actual vs predicted values.
    - Diagonal = perfect prediction line
    - Coloured by absolute error magnitude
    - Annotated with R², RMSE, MAE, MAPE
    """
    db  = get_db_path(config_path)
    df  = load_predictions_df(db, days=days).dropna(subset=["actual_value", "predicted_value"])

    if df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data with actuals yet",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           font=dict(size=14, color=ORANGE), showarrow=False)
        _apply_layout(fig, "Actual vs Predicted — Scatter")
        return _to_json(fig)

    actual    = df["actual_value"].values
    pred      = df["predicted_value"].values
    residuals = actual - pred
    abs_err   = np.abs(residuals)

    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae  = float(np.mean(abs_err))
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    r2   = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    nonzero = actual != 0
    mape = float(np.mean(abs_err[nonzero] / np.abs(actual[nonzero])) * 100) if nonzero.any() else None

    min_v = float(min(actual.min(), pred.min()))
    max_v = float(max(actual.max(), pred.max()))

    fig = go.Figure()

    # Perfect prediction line
    fig.add_trace(go.Scatter(
        x=[min_v, max_v], y=[min_v, max_v],
        mode="lines", name="Perfect prediction",
        line=dict(color=GREY, dash="dash", width=2),
    ))
    # ±RMSE bands
    fig.add_trace(go.Scatter(
        x=[min_v, max_v], y=[min_v + rmse, max_v + rmse],
        mode="lines", name=f"+RMSE ({rmse:.1f})",
        line=dict(color=GREEN, dash="dot", width=1), showlegend=True,
    ))
    fig.add_trace(go.Scatter(
        x=[min_v, max_v], y=[min_v - rmse, max_v - rmse],
        mode="lines", name=f"−RMSE ({rmse:.1f})",
        line=dict(color=RED, dash="dot", width=1), showlegend=True,
    ))

    dates_str = df["date"].astype(str).str[:10].values
    fig.add_trace(go.Scatter(
        x=actual, y=pred, mode="markers", name="Predictions",
        marker=dict(
            color=abs_err, colorscale="RdYlGn_r",
            cmin=0, cmax=float(np.percentile(abs_err, 95)),
            size=7, opacity=0.75,
            colorbar=dict(title="Abs Error [MWh]", thickness=12),
        ),
        text=[f"{d}<br>Actual: {a:.1f}<br>Pred: {p:.1f}<br>Error: {e:+.1f} MWh"
              for d, a, p, e in zip(dates_str, actual, pred, residuals)],
        hovertemplate="%{text}<extra></extra>",
    ))

    mape_str = f"  MAPE={mape:.1f}%" if mape is not None else ""
    fig.add_annotation(
        text=f"R²={r2:.3f}   RMSE={rmse:.1f} MWh   MAE={mae:.1f} MWh{mape_str}",
        xref="paper", yref="paper", x=0.01, y=0.99,
        xanchor="left", yanchor="top", showarrow=False,
        font=dict(size=12, color=TEXT),
        bgcolor="rgba(0,0,0,0.4)", borderpad=6,
    )
    _apply_layout(fig, f"Actual vs Predicted — Scatter Analysis ({days}d)",
                  xaxis_title="Actual Energy Consumption [MWh]",
                  yaxis_title="Predicted Energy Consumption [MWh]")
    return _to_json(fig)


def residual_stats(
    config_path: str = "config/monitoring_config.yaml",
    days: int = 90,
) -> str:
    """
    Statistical residual diagnostics:
      Left  — Q-Q plot vs standard normal (tests normality assumption)
      Right — Lag-1 autocorrelation scatter (detects temporal error patterns)
    Annotated with Shapiro-Wilk p-value and lag-1 Pearson r.
    """
    db  = get_db_path(config_path)
    df  = load_predictions_df(db, days=days).sort_values("date").dropna(subset=["residual"])

    if df.empty or len(df) < 5:
        fig = go.Figure()
        fig.add_annotation(text="Not enough residual data for diagnostics",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           font=dict(size=14, color=ORANGE), showarrow=False)
        _apply_layout(fig, "Residual Diagnostics")
        return _to_json(fig)

    residuals = df["residual"].values

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            "Q-Q Plot  (residuals vs Standard Normal)",
            "Lag-1 Autocorrelation  (ε(t) vs ε(t+1))",
        ],
        horizontal_spacing=0.12,
    )

    # ── Q-Q plot ──────────────────────────────────────────────────────────
    (theoretical_q, sample_q), (slope, intercept, _r) = sp_stats.probplot(residuals)
    theoretical_q = np.array(theoretical_q)
    sample_q      = np.array(sample_q)
    ref_line      = slope * theoretical_q + intercept

    fig.add_trace(go.Scatter(
        x=theoretical_q, y=sample_q-1, mode="markers", name="Sample quantiles",
        marker=dict(color=BLUE, size=5, opacity=0.7),
        hovertemplate="Theoretical: %{x:.2f}<br>Sample: %{y:.2f}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=theoretical_q, y=ref_line-1, mode="lines", name="Normal reference",
        line=dict(color=ORANGE, dash="dash", width=2),
    ), row=1, col=1)

    # Shapiro-Wilk normality test (max 5000 samples)
    test_res = residuals[:5000] if len(residuals) > 5000 else residuals
    sw_stat, sw_p = sp_stats.shapiro(test_res)
    normal_label = f"Shapiro-Wilk p={sw_p:.3f}  ({'Normal ✓' if sw_p > 0.05 else 'Non-normal ✗'})"

    # ── Lag-1 autocorrelation ─────────────────────────────────────────────
    lag_x = residuals[:-1]
    lag_y = residuals[1:]
    lag_r = float(np.corrcoef(lag_x, lag_y)[0, 1])

    color_scale = ORANGE if abs(lag_r) > 0.3 else GREEN
    fig.add_trace(go.Scatter(
        x=lag_x, y=lag_y, mode="markers",
        name=f"Lag-1  r={lag_r:.3f}",
        marker=dict(color=PURPLE, size=5, opacity=0.6),
        hovertemplate="ε(t): %{x:.2f} MWh<br>ε(t+1): %{y:.2f} MWh<extra></extra>",
    ), row=1, col=2)
    # Fit line for autocorrelation
    if len(lag_x) > 1:
        slope_ac = lag_r * (lag_y.std() / lag_x.std()) if lag_x.std() > 0 else 0
        intercept_ac = lag_y.mean() - slope_ac * lag_x.mean()
        x_range = np.linspace(lag_x.min(), lag_x.max(), 50)
        fig.add_trace(go.Scatter(
            x=x_range, y=slope_ac * x_range + intercept_ac,
            mode="lines", name="Best-fit line",
            line=dict(color=color_scale, dash="dash", width=2),
        ), row=1, col=2)

    fig.add_hline(y=0, line_color=GREY, line_dash="dash", line_width=1, row=1, col=2)
    fig.add_vline(x=0, line_color=GREY, line_dash="dash", line_width=1, row=1, col=2)

    autocorr_label = f"Lag-1 r={lag_r:.3f}  ({'Correlated ⚠' if abs(lag_r) > 0.3 else 'Uncorrelated ✓'})"

    fig.update_layout(
        **{**_LAYOUT_BASE,
           "title": dict(
               text=f"Residual Diagnostics ({days}d)  |  {normal_label}  |  {autocorr_label}",
               font=dict(size=13)),
           "showlegend": False, "height": 480},
    )
    return _to_json(fig)


# ── plot cache ────────────────────────────────────────────────────────────────

def save_plot_cache(
    config_path: str = "config/monitoring_config.yaml",
) -> str:
    """
    Compute all figures and write them to monitoring/plot_cache.json.
    Called automatically by inference after each prediction so the dashboard
    always serves pre-computed charts.

    Returns the path of the cache file.
    """
    import yaml
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cache_path = Path(cfg["monitoring"].get(
        "plot_cache_path", "monitoring/plot_cache.json"
    ))
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    figs = {
        "predictions_vs_actuals":      predictions_vs_actuals(config_path),
        "residuals_over_time":         residuals_over_time(config_path),
        "residuals_yesterday":         residuals_yesterday(config_path),
        "rolling_metrics":             rolling_metrics(config_path),
        "error_histogram":             error_histogram(config_path),
        "weekly_forecast_accuracy":    weekly_forecast_accuracy(config_path),
        "drift_overview":              drift_overview_chart(config_path),
        # statistical / analytical charts
        "feature_pvalues_chart":       feature_pvalues_chart(config_path),
        "feature_distributions":       feature_distributions(config_path),
        "actual_vs_predicted_scatter": actual_vs_predicted_scatter(config_path),
        "residual_stats":              residual_stats(config_path),
    }
    payload = {
        "generated_at": datetime.now().isoformat(),
        "figures": figs,
    }
    cache_path.write_text(json.dumps(payload))
    return str(cache_path)


# ── convenience bundle ────────────────────────────────────────────────────────

def all_figures(config_path: str = "config/monitoring_config.yaml") -> dict[str, str]:
    """Return all figures as a dict of JSON strings (for the dashboard API)."""
    return {
        "predictions_vs_actuals":      predictions_vs_actuals(config_path),
        "residuals_over_time":         residuals_over_time(config_path),
        "residuals_yesterday":         residuals_yesterday(config_path),
        "rolling_metrics":             rolling_metrics(config_path),
        "error_histogram":             error_histogram(config_path),
        "weekly_forecast_accuracy":    weekly_forecast_accuracy(config_path),
        "drift_overview":              drift_overview_chart(config_path),
        "feature_pvalues_chart":       feature_pvalues_chart(config_path),
        "feature_distributions":       feature_distributions(config_path),
        "actual_vs_predicted_scatter": actual_vs_predicted_scatter(config_path),
        "residual_stats":              residual_stats(config_path),
    }


if __name__ == "__main__":
    figs = all_figures()
    for name, json_str in figs.items():
        print(f"[Plotter] {name} → {len(json_str):,} bytes")
