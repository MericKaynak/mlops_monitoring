"""
dashboard.py
============
Live monitoring dashboard built with Litestar.

Start with:
    python src/dashboard.py
    # or
    python run_pipeline.py serve

Then open: http://localhost:8000

Routes
------
  GET /                    – Main dashboard (single-page app)
  GET /api/status          – Quick KPI summary JSON
  GET /api/predictions     – Recent predictions from DB
  GET /api/charts          – All Plotly chart JSON
  GET /api/snapshots       – Monitoring snapshot history
  GET /reports             – Report index (links to HTML files)
  GET /reports/{filename}  – Serve an Evidently HTML report
"""

from __future__ import annotations

import json
import sqlite3
import yaml
import numpy as np
import pandas as pd
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from litestar import Litestar, get, post
from litestar.config.cors import CORSConfig
from litestar.response import Response

from src.inference import get_db_path, load_predictions_df
from src.monitor import load_snapshots, load_latest_drift_detail
from src.residuals_plotter import (
    predictions_vs_actuals,
    residuals_over_time,
    residuals_yesterday,
    rolling_metrics,
    error_histogram,
    weekly_forecast_accuracy,
    weekly_forecast_table,
    drift_overview_chart,
    save_plot_cache,
    feature_pvalues_chart,
    feature_distributions,
    actual_vs_predicted_scatter,
    residual_stats,
)
from src.grafana_api import (
    grafana_health,
    grafana_search,
    grafana_query,
    grafana_annotations,
)
from src.metrics_exporter import build_metrics_text, CONTENT_TYPE_LATEST


CONFIG_PATH = "config/monitoring_config.yaml"


def _load_cfg() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _native(obj):
    """Recursively convert numpy / pandas scalars to native Python types."""
    if isinstance(obj, dict):
        return {k: _native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


# ── helpers ────────────────────────────────────────────────────────────────────

def _quick_stats(db_path: Path) -> dict:
    """Return KPI numbers from the last 30 days of DB data."""
    df = load_predictions_df(db_path, days=30).sort_values("date")

    tomorrow_row = df[df["date"].astype(str).str.startswith(
        (date.today() + timedelta(days=1)).isoformat()
    )]
    tomorrow_pred = (
        round(float(tomorrow_row.iloc[0]["predicted_value"]), 2)
        if not tomorrow_row.empty else None
    )

    yesterday_row = df[df["date"].astype(str).str.startswith(
        (date.today() - timedelta(days=1)).isoformat()
    )]
    yesterday_residual = (
        round(float(yesterday_row.iloc[0]["residual"]), 2)
        if not yesterday_row.empty and pd.notna(yesterday_row.iloc[0]["residual"])
        else None
    )

    with_actuals = df.dropna(subset=["residual"])
    if not with_actuals.empty:
        rolling_rmse = round(float(np.sqrt((with_actuals["residual"] ** 2).mean())), 2)
        rolling_mae  = round(float(with_actuals["residual"].abs().mean()), 2)
        n_actuals    = len(with_actuals)
    else:
        rolling_rmse = rolling_mae = n_actuals = None

    return {
        "tomorrow_forecast_mwh": tomorrow_pred,
        "yesterday_residual_mwh": yesterday_residual,
        "rolling_rmse_mwh": rolling_rmse,
        "rolling_mae_mwh": rolling_mae,
        "n_days_with_actuals": n_actuals,
        "total_predictions": len(df),
        "as_of": date.today().isoformat(),
    }


def _latest_drift_status() -> dict:
    """Read the most recent snapshot to get drift info."""
    snaps = load_snapshots(CONFIG_PATH)
    if snaps.empty:
        return {"drift_detected": None, "num_drifted_columns": None, "run_date": None}
    latest = snaps.sort_values("run_date").iloc[-1]
    return {
        "drift_detected":      bool(latest.get("drift_detected", False)),
        "num_drifted_columns": latest.get("num_drifted_columns"),
        "rmse":                latest.get("rmse"),
        "mae":                 latest.get("mae"),
        "run_date":            latest.get("run_date"),
    }


def _list_reports() -> list[dict]:
    cfg      = _load_cfg()
    rep_dir  = Path(cfg["monitoring"]["reports_path"])
    if not rep_dir.exists():
        return []
    reports = []
    for p in sorted(rep_dir.glob("*.html"), reverse=True):
        reports.append({
            "filename": p.name,
            "url":      f"/reports/{p.name}",
            "size_kb":  round(p.stat().st_size / 1024, 1),
        })
    return reports


# ── HTML template ──────────────────────────────────────────────────────────────

def _dashboard_html() -> str:
    return """<!DOCTYPE html>
<html lang="de" data-bs-theme="dark">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>⚡ Energy MLOps Monitor</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet"/>
  <script src="https://cdn.plot.ly/plotly-2.30.1.min.js"></script>
  <style>
    :root {
      --bg:     #0d1117;
      --card:   #161b22;
      --border: #30363d;
      --accent: #4C9BE8;
      --green:  #2ECC71;
      --red:    #E74C3C;
      --orange: #F39C12;
      --muted:  #8b949e;
    }
    body          { background: var(--bg); color: #e6edf3; font-family: 'Segoe UI', system-ui, sans-serif; }
    .card         { background: var(--card); border: 1px solid var(--border); border-radius: 12px; }
    .kpi-card     { text-align: center; padding: 1.5rem 1rem; }
    .kpi-value    { font-size: 2rem; font-weight: 700; }
    .kpi-label    { font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; }
    .kpi-sub      { font-size: 0.75rem; color: var(--muted); margin-top: .2rem; }
    .drift-ok     { color: var(--green); }
    .drift-alert  { color: var(--red); }
    .drift-unknown{ color: var(--muted); }
    .chart-card   { padding: 1rem; }
    .section-title{ font-size: 1rem; font-weight: 600; color: var(--muted);
                    text-transform: uppercase; letter-spacing: .1em;
                    padding: .5rem 0 1rem; border-bottom: 1px solid var(--border); margin-bottom: 1rem; }
    .report-link  { color: var(--accent); text-decoration: none; }
    .report-link:hover { text-decoration: underline; }
    .badge-drift  { background: rgba(231,76,60,.2); color: var(--red); border: 1px solid var(--red); border-radius:4px; padding: 2px 8px; font-size:.75rem;}
    .badge-ok     { background: rgba(46,204,113,.2); color: var(--green); border: 1px solid var(--green); border-radius:4px; padding: 2px 8px; font-size:.75rem;}
    #refresh-timer{ color: var(--muted); font-size:.8rem; }
    .navbar       { background: var(--card) !important; border-bottom: 1px solid var(--border); }
    .plotly-chart { min-height: 350px; }
    @media(max-width:768px){ .kpi-value { font-size:1.4rem; } }
  </style>
</head>
<body>

<!-- ── Navbar ─────────────────────────────────────────────────────────── -->
<nav class="navbar navbar-expand-lg px-4 py-2 mb-4">
  <span class="navbar-brand fw-bold">Energy Forecasting – MLOps Monitor</span>
  <span class="ms-auto d-flex align-items-center gap-3">
    <a href="http://localhost:3000" target="_blank"
       style="color:var(--orange);font-size:.85rem;text-decoration:none;border:1px solid var(--orange);border-radius:4px;padding:2px 10px;">
      Grafana
    </a>
    <span id="drift-badge" class="badge-ok">Checking drift…</span>
    <span id="refresh-timer">Auto-refresh in <b id="countdown">60</b>s</span>
  </span>
</nav>

<div class="container-fluid px-4">

  <!-- ── KPI Cards ──────────────────────────────────────────────────── -->
  <div class="row g-3 mb-4">
    <div class="col-6 col-md-3">
      <div class="card kpi-card h-100">
        <div class="kpi-label">Tomorrow's Forecast</div>
        <div class="kpi-value" id="kpi-tomorrow" style="color:var(--accent)">—</div>
        <div class="kpi-sub">MWh predicted</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="card kpi-card h-100">
        <div class="kpi-label">Yesterday's Residual</div>
        <div class="kpi-value" id="kpi-residual">—</div>
        <div class="kpi-sub">actual − predicted [MWh]</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="card kpi-card h-100">
        <div class="kpi-label">Rolling RMSE (30d)</div>
        <div class="kpi-value" id="kpi-rmse" style="color:var(--orange)">—</div>
        <div class="kpi-sub">root mean squared error</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="card kpi-card h-100">
        <div class="kpi-label">Rolling MAE (30d)</div>
        <div class="kpi-value" id="kpi-mae" style="color:var(--orange)">—</div>
        <div class="kpi-sub">mean absolute error</div>
      </div>
    </div>
  </div>

  <!-- ── Yesterday residual deep-dive ──────────────────────────────── -->
  <div class="row g-3 mb-4">
    <div class="col-12">
      <div class="card chart-card">
        <div class="section-title">📅 Yesterday's Residual Deep-Dive</div>
        <div id="chart-yesterday" class="plotly-chart"></div>
      </div>
    </div>
  </div>

  <!-- ── Main charts row ────────────────────────────────────────────── -->
  <div class="row g-3 mb-4">
    <div class="col-12 col-xl-8">
      <div class="card chart-card h-100">
        <div class="section-title">📈 Actual vs Predicted (last 60 days)</div>
        <div id="chart-pva" class="plotly-chart"></div>
      </div>
    </div>
    <div class="col-12 col-xl-4">
      <div class="card chart-card h-100">
        <div class="section-title">🔔 Residual Distribution</div>
        <div id="chart-hist" class="plotly-chart"></div>
      </div>
    </div>
  </div>

  <div class="row g-3 mb-4">
    <div class="col-12 col-xl-6">
      <div class="card chart-card h-100">
        <div class="section-title">Residuals Over Time</div>
        <div id="chart-residuals" class="plotly-chart"></div>
      </div>
    </div>
    <div class="col-12 col-xl-6">
      <div class="card chart-card h-100">
        <div class="section-title">Rolling RMSE &amp; MAE (7-day window)</div>
        <div id="chart-rolling" class="plotly-chart"></div>
      </div>
    </div>
  </div>

  <!-- ── Weekly Over / Under Forecast ──────────────────────────────── -->
  <div class="row g-3 mb-4">
    <div class="col-12 col-xl-8">
      <div class="card chart-card h-100">
        <div class="section-title">Weekly Forecast Quality – Good / Under / Over per Calendar Week</div>
        <div id="chart-weekly" class="plotly-chart"></div>
      </div>
    </div>
    <div class="col-12 col-xl-4">
      <div class="card chart-card h-100">
        <div class="section-title">Weekly Accuracy Table</div>
        <div class="table-responsive">
          <table class="table table-sm table-hover" style="font-size:.8rem">
            <thead>
              <tr>
                <th>Week</th><th>Good</th><th>Under</th><th>Over</th><th>Accuracy</th>
              </tr>
            </thead>
            <tbody id="weekly-table-body">
              <tr><td colspan="5" class="text-center text-muted">Loading…</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <!-- ── Drift Detail Section ──────────────────────────────────────── -->
  <div class="row g-3 mb-4">
    <div class="col-12">
      <div class="card chart-card">
        <div class="section-title">🔬 Drift Analysis — All Types</div>
        <!-- Drift type status cards -->
        <div class="row g-2 mb-3" id="drift-type-cards">
          <div class="col-6 col-md-3">
            <div class="card kpi-card h-100" id="drift-card-feature">
              <div class="kpi-label">Feature Drift</div>
              <div class="kpi-value" id="drift-feature-val" style="font-size:1.1rem">—</div>
              <div class="kpi-sub" id="drift-feature-sub">KS test on inputs</div>
            </div>
          </div>
          <div class="col-6 col-md-3">
            <div class="card kpi-card h-100" id="drift-card-target">
              <div class="kpi-label">Target Drift</div>
              <div class="kpi-value" id="drift-target-val" style="font-size:1.1rem">—</div>
              <div class="kpi-sub" id="drift-target-sub">energy_consumption dist.</div>
            </div>
          </div>
          <div class="col-6 col-md-3">
            <div class="card kpi-card h-100" id="drift-card-pred">
              <div class="kpi-label">Prediction Drift</div>
              <div class="kpi-value" id="drift-pred-val" style="font-size:1.1rem">—</div>
              <div class="kpi-sub" id="drift-pred-sub">model output dist.</div>
            </div>
          </div>
          <div class="col-6 col-md-3">
            <div class="card kpi-card h-100" id="drift-card-trend">
              <div class="kpi-label">Residual Trend</div>
              <div class="kpi-value" id="drift-trend-val" style="font-size:1.1rem">—</div>
              <div class="kpi-sub" id="drift-trend-sub">slope over time</div>
            </div>
          </div>
        </div>
        <!-- Per-feature drift table -->
        <div class="table-responsive mb-3">
          <table class="table table-sm table-hover" style="font-size:.8rem">
            <thead>
              <tr>
                <th>Feature</th><th>KS Stat</th><th>p-value</th>
                <th>Ref Mean</th><th>Cur Mean</th><th>Shift</th><th>Status</th>
              </tr>
            </thead>
            <tbody id="drift-feature-table-body">
              <tr><td colspan="7" class="text-center text-muted">Loading…</td></tr>
            </tbody>
          </table>
        </div>
        <!-- Drift overview chart -->
        <div id="chart-drift-overview" class="plotly-chart"></div>
      </div>
    </div>
  </div>

  <!-- ── Recent predictions table ──────────────────────────────────── -->
  <div class="row g-3 mb-4">
    <div class="col-12">
      <div class="card chart-card">
        <div class="section-title">🗄 Recent Predictions (last 14 days)</div>
        <div class="table-responsive">
          <table class="table table-sm table-hover" style="font-size:.875rem">
            <thead>
              <tr>
                <th>Date</th><th>Predicted [MWh]</th><th>Actual [MWh]</th>
                <th>Residual</th><th>|Error|</th><th>Status</th>
              </tr>
            </thead>
            <tbody id="pred-table-body">
              <tr><td colspan="6" class="text-center text-muted">Loading…</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <!-- ── Evidently reports ──────────────────────────────────────────── -->
  <div class="row g-3 mb-4">
    <div class="col-12">
      <div class="card chart-card">
        <div class="section-title">📋 Evidently Reports</div>
        <div id="reports-list" class="row g-2"></div>
      </div>
    </div>
  </div>

</div><!-- /container -->

<script>
// ── Fetch helpers ────────────────────────────────────────────────────────────
async function fetchJSON(url) {
  const r = await fetch(url);
  return r.json();
}

function renderPlotly(divId, jsonStr) {
  if (!jsonStr) return;
  const fig = JSON.parse(jsonStr);
  const cfg = { responsive: true, displayModeBar: false };
  Plotly.newPlot(divId, fig.data, fig.layout, cfg);
}

// ── KPI update ───────────────────────────────────────────────────────────────
async function loadStatus() {
  const s = await fetchJSON('/api/status');

  document.getElementById('kpi-tomorrow').textContent =
    s.tomorrow_forecast_mwh !== null ? s.tomorrow_forecast_mwh.toLocaleString('de-DE', {maximumFractionDigits:1}) : '—';

  const r = s.yesterday_residual_mwh;
  const rEl = document.getElementById('kpi-residual');
  rEl.textContent = r !== null ? (r >= 0 ? '+' : '') + r.toLocaleString('de-DE', {maximumFractionDigits:2}) : '—';
  rEl.style.color = r === null ? 'var(--muted)' : r >= 0 ? 'var(--green)' : 'var(--red)';

  document.getElementById('kpi-rmse').textContent =
    s.rolling_rmse_mwh !== null ? s.rolling_rmse_mwh.toLocaleString('de-DE', {maximumFractionDigits:2}) : '—';
  document.getElementById('kpi-mae').textContent =
    s.rolling_mae_mwh !== null ? s.rolling_mae_mwh.toLocaleString('de-DE', {maximumFractionDigits:2}) : '—';

  // Drift badge from snapshots
  const d = await fetchJSON('/api/drift');
  const badge = document.getElementById('drift-badge');
  if (d.drift_detected === null) {
    badge.className = 'badge-ok'; badge.textContent = 'No drift data';
  } else if (d.drift_detected) {
    badge.className = 'badge-drift';
    badge.textContent = `⚠ Drift detected (${d.num_drifted_columns ?? '?'} cols) — ${d.run_date}`;
  } else {
    badge.className = 'badge-ok';
    badge.textContent = `✓ No drift — ${d.run_date}`;
  }
}

// ── Charts ───────────────────────────────────────────────────────────────────
async function loadCharts() {
  const charts = await fetchJSON('/api/charts');
  renderPlotly('chart-pva',            charts.predictions_vs_actuals);
  renderPlotly('chart-residuals',      charts.residuals_over_time);
  renderPlotly('chart-yesterday',      charts.residuals_yesterday);
  renderPlotly('chart-rolling',        charts.rolling_metrics);
  renderPlotly('chart-hist',           charts.error_histogram);
  renderPlotly('chart-weekly',         charts.weekly_forecast_accuracy);
  renderPlotly('chart-drift-overview', charts.drift_overview);
}

// ── Drift detail ─────────────────────────────────────────────────────────────
function _driftStatus(detected, label) {
  if (detected === null || detected === undefined) return { text: '—', color: 'var(--muted)' };
  return detected
    ? { text: '⚠ DRIFT',  color: 'var(--red)' }
    : { text: '✓ OK',     color: 'var(--green)' };
}

async function loadDriftDetail() {
  let d;
  try { d = await fetchJSON('/api/drift/detail'); } catch { return; }
  if (!d || d.error) return;

  // Feature drift card
  const fd = d.feature_drift_detail || {};
  const ndrifted = Object.values(fd).filter(v => v.drifted).length;
  const ftotal   = Object.keys(fd).length;
  const fs = _driftStatus(ndrifted > 0);
  document.getElementById('drift-feature-val').textContent = fs.text;
  document.getElementById('drift-feature-val').style.color = fs.color;
  document.getElementById('drift-feature-sub').textContent = `${ndrifted}/${ftotal} features drifted`;

  // Target drift card
  const ts = _driftStatus(d.target_drift_detected);
  document.getElementById('drift-target-val').textContent = ts.text;
  document.getElementById('drift-target-val').style.color = ts.color;
  const tShift = d.target_mean_shift != null ? `shift ${d.target_mean_shift > 0 ? '+' : ''}${(+d.target_mean_shift).toFixed(1)} MWh` : 'KS test on actual values';
  document.getElementById('drift-target-sub').textContent = tShift;

  // Prediction drift card
  const ps = _driftStatus(d.prediction_drift_detected);
  document.getElementById('drift-pred-val').textContent = ps.text;
  document.getElementById('drift-pred-val').style.color = ps.color;
  const pShift = d.prediction_mean_shift != null ? `shift ${d.prediction_mean_shift > 0 ? '+' : ''}${(+d.prediction_mean_shift).toFixed(1)} MWh` : 'model output dist.';
  document.getElementById('drift-pred-sub').textContent = pShift;

  // Residual trend card
  const rs = _driftStatus(d.residual_trend_detected);
  document.getElementById('drift-trend-val').textContent = rs.text;
  document.getElementById('drift-trend-val').style.color = rs.color;
  const slope = d.residual_slope_per_day != null ? `slope ${d.residual_slope_per_day > 0 ? '+' : ''}${(+d.residual_slope_per_day).toFixed(2)} MWh/day` : 'linear trend';
  document.getElementById('drift-trend-sub').textContent = slope;

  // Per-feature table
  const tbody = document.getElementById('drift-feature-table-body');
  if (!ftotal) {
    tbody.innerHTML = '<tr><td colspan="7" class="text-center text-muted">No monitoring snapshot — run monitor first.</td></tr>';
    return;
  }
  tbody.innerHTML = Object.entries(fd).map(([col, v]) => {
    const st = v.drifted
      ? '<span style="color:var(--red)">⚠ Drift</span>'
      : '<span style="color:var(--green)">✓ OK</span>';
    const shiftColor = Math.abs(v.mean_shift) > 5 ? 'color:var(--red)' : 'color:var(--green)';
    return `<tr>
      <td><b>${col}</b></td>
      <td>${(+v.ks_stat).toFixed(4)}</td>
      <td style="${v.p_value < 0.05 ? 'color:var(--red)' : ''}">${(+v.p_value).toFixed(4)}</td>
      <td>${(+v.ref_mean).toFixed(2)}</td>
      <td>${(+v.cur_mean).toFixed(2)}</td>
      <td style="${shiftColor}">${v.mean_shift > 0 ? '+' : ''}${(+v.mean_shift).toFixed(3)}</td>
      <td>${st}</td>
    </tr>`;
  }).join('');
}

// ── Weekly accuracy table ─────────────────────────────────────────────────────
async function loadWeeklyTable() {
  const rows = await fetchJSON('/api/weekly');
  const tbody = document.getElementById('weekly-table-body');
  if (!rows || !rows.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="text-center text-muted">No data yet.</td></tr>';
    return;
  }
  // Show last 8 weeks, newest first
  tbody.innerHTML = rows.slice().reverse().slice(0, 8).map(r => {
    const accColor = r.accuracy_pct >= 70 ? 'color:var(--green)'
                   : r.accuracy_pct >= 40 ? 'color:var(--orange)'
                   : 'color:var(--red)';
    return `<tr>
      <td>${r.week}</td>
      <td style="color:var(--green)">${r.good}</td>
      <td style="color:var(--orange)">${r.under_forecast}</td>
      <td style="color:var(--red)">${r.over_forecast}</td>
      <td style="${accColor}"><b>${r.accuracy_pct}%</b></td>
    </tr>`;
  }).join('');
}

// ── Predictions table ────────────────────────────────────────────────────────
async function loadTable() {
  const rows = await fetchJSON('/api/predictions');
  const tbody = document.getElementById('pred-table-body');
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="text-center text-muted">No data yet – run backfill first.</td></tr>';
    return;
  }
  tbody.innerHTML = rows.slice(0, 14).map(r => {
    const hasAct = r.actual_value !== null && r.actual_value !== undefined;
    const res    = r.residual;
    const resStr = res !== null ? (res >= 0 ? '+' : '') + res.toFixed(2) : '—';
    const resColor = res === null ? '' : res >= 0 ? 'color:var(--green)' : 'color:var(--red)';
    const errStr = hasAct ? Math.abs(res ?? 0).toFixed(2) : '—';
    const status = !hasAct ? '<span class="text-muted">Pending</span>'
                 : '<span style="color:var(--green)">✓ Done</span>';
    return `<tr>
      <td>${r.date}</td>
      <td>${(+r.predicted_value).toFixed(2)}</td>
      <td>${hasAct ? (+r.actual_value).toFixed(2) : '<span class="text-muted">—</span>'}</td>
      <td style="${resColor}">${resStr}</td>
      <td>${errStr}</td>
      <td>${status}</td>
    </tr>`;
  }).join('');
}

// ── Reports list ─────────────────────────────────────────────────────────────
async function loadReports() {
  const reps = await fetchJSON('/api/reports');
  const el   = document.getElementById('reports-list');
  if (!reps.length) {
    el.innerHTML = '<p class="text-muted">No reports yet — run <code>python run_pipeline.py monitor</code></p>';
    return;
  }
  const icons = { drift: '🌊', performance: '📈', quality: '🔍' };
  el.innerHTML = reps.map(rep => {
    const key = Object.keys(icons).find(k => rep.filename.includes(k)) ?? '';
    return `<div class="col-12 col-md-4">
      <a class="report-link d-block card p-3" href="${rep.url}" target="_blank">
        <span>${icons[key] ?? '📋'} ${rep.filename}</span>
        <small class="d-block text-muted mt-1">${rep.size_kb} KB</small>
      </a>
    </div>`;
  }).join('');
}

// ── Countdown & auto-refresh ─────────────────────────────────────────────────
function startCountdown(seconds, onZero) {
  const el = document.getElementById('countdown');
  let n = seconds;
  el.textContent = n;
  const iv = setInterval(() => {
    n--;
    el.textContent = n;
    if (n <= 0) { clearInterval(iv); onZero(); }
  }, 1000);
}

async function refreshAll() {
  await Promise.all([loadStatus(), loadCharts(), loadTable(), loadReports(), loadWeeklyTable(), loadDriftDetail()]);
  startCountdown(60, refreshAll);
}

// ── Boot ─────────────────────────────────────────────────────────────────────
refreshAll();
</script>
</body>
</html>"""


# ── API handlers ───────────────────────────────────────────────────────────────

@get("/")
async def index() -> Response:
    return Response(content=_dashboard_html().encode(), media_type="text/html")


@get("/api/status")
async def api_status() -> dict:
    try:
        db = get_db_path(CONFIG_PATH)
        return _native(_quick_stats(db))
    except Exception as exc:
        return {"error": str(exc)}


@get("/api/drift")
async def api_drift() -> dict:
    try:
        return _native(_latest_drift_status())
    except Exception as exc:
        return {"error": str(exc)}


@get("/api/drift/detail")
async def api_drift_detail() -> dict:
    """Full drift breakdown from the latest monitoring snapshot."""
    try:
        return _native(load_latest_drift_detail(CONFIG_PATH))
    except Exception as exc:
        return {"error": str(exc)}


@get("/api/predictions")
async def api_predictions() -> list[dict]:
    try:
        db  = get_db_path(CONFIG_PATH)
        df  = load_predictions_df(db, days=30).sort_values("date", ascending=False)
        records = []
        for _, row in df.iterrows():
            records.append({
                "date":            str(row["date"])[:10],
                "predicted_value": None if pd.isna(row["predicted_value"]) else round(float(row["predicted_value"]), 2),
                "actual_value":    None if pd.isna(row["actual_value"])    else round(float(row["actual_value"]), 2),
                "residual":        None if pd.isna(row["residual"])        else round(float(row["residual"]), 2),
                "model_version":   str(row.get("model_version", "?")),
            })
        return records
    except Exception as exc:
        return [{"error": str(exc)}]


@get("/api/charts")
async def api_charts() -> dict:
    """
    Return all Plotly chart JSONs.
    Reads from plot_cache.json (written by inference after each prediction)
    when it is fresh (< 10 min old).  Recomputes on-demand otherwise.
    """
    import time
    try:
        cfg = _load_cfg()
        cache_path = Path(cfg["monitoring"].get("plot_cache_path", "monitoring/plot_cache.json"))
        use_cache = False
        if cache_path.exists():
            age_secs = time.time() - cache_path.stat().st_mtime
            use_cache = age_secs < 600  # 10-minute freshness window
        if use_cache:
            import json as _json
            payload = _json.loads(cache_path.read_text())
            return payload["figures"]
        # Recompute
        return {
            "predictions_vs_actuals":   predictions_vs_actuals(CONFIG_PATH),
            "residuals_over_time":      residuals_over_time(CONFIG_PATH),
            "residuals_yesterday":      residuals_yesterday(CONFIG_PATH),
            "rolling_metrics":          rolling_metrics(CONFIG_PATH),
            "error_histogram":          error_histogram(CONFIG_PATH),
            "weekly_forecast_accuracy": weekly_forecast_accuracy(CONFIG_PATH),
            "drift_overview":           drift_overview_chart(CONFIG_PATH),
        }
    except Exception as exc:
        return {"error": str(exc)}
@get("/charts/{name:str}")
async def serve_chart_page(name: str) -> Response:
    """
    Return a standalone HTML page with a single Plotly chart.
    Used to embed charts as <iframe> in Grafana Text panels.

    Available names:
      predictions_vs_actuals | residuals_over_time | residuals_yesterday
      rolling_metrics | error_histogram | weekly_forecast_accuracy | drift_overview
    """
    import time as _time

    _CHART_FN = {
        "predictions_vs_actuals":      predictions_vs_actuals,
        "residuals_over_time":         residuals_over_time,
        "residuals_yesterday":         residuals_yesterday,
        "rolling_metrics":             rolling_metrics,
        "error_histogram":             error_histogram,
        "weekly_forecast_accuracy":    weekly_forecast_accuracy,
        "drift_overview":              drift_overview_chart,
        "feature_pvalues_chart":       feature_pvalues_chart,
        "feature_distributions":       feature_distributions,
        "actual_vs_predicted_scatter": actual_vs_predicted_scatter,
        "residual_stats":              residual_stats,
    }
    if name not in _CHART_FN:
        return Response(content=b"Chart not found", status_code=404, media_type="text/plain")

    # Try the plot cache first (fast, pre-computed by inference)
    chart_json: str | None = None
    try:
        cfg        = _load_cfg()
        cache_path = Path(cfg["monitoring"].get("plot_cache_path", "monitoring/plot_cache.json"))
        if cache_path.exists() and (_time.time() - cache_path.stat().st_mtime) < 600:
            payload    = json.loads(cache_path.read_text())
            chart_json = payload["figures"].get(name)
    except Exception:
        pass

    if chart_json is None:
        try:
            chart_json = _CHART_FN[name](CONFIG_PATH)
        except Exception as exc:
            chart_json = '{}'  # empty figure on error

    html = (
        "<!DOCTYPE html><html><head>"
        '<meta charset="UTF-8"/>'
        '<script src="https://cdn.plot.ly/plotly-2.30.1.min.js"></script>'
        "<style>*{margin:0;padding:0;box-sizing:border-box}"
        "body,html{width:100%;height:100%;background:#16213e}"
        "#chart{width:100%;height:100vh}</style></head><body>"
        '<div id="chart"></div><script>'
        f"const fig={chart_json};"
        "Plotly.newPlot('chart',fig.data,fig.layout,{responsive:true,displayModeBar:false});"
        "</script></body></html>"
    )
    return Response(content=html.encode(), media_type="text/html")


@get("/api/snapshots")
async def api_snapshots() -> list[dict]:
    try:
        df = load_snapshots(CONFIG_PATH)
        if df.empty:
            return []
        return [_native(r) for r in df.fillna(0).to_dict(orient="records")]
    except Exception as exc:
        return [{"error": str(exc)}]


@get("/api/reports")
async def api_reports() -> list[dict]:
    try:
        return _list_reports()
    except Exception as exc:
        return [{"error": str(exc)}]


@get("/api/weekly")
async def api_weekly() -> list[dict]:
    """Weekly forecast accuracy table (for dashboard + Grafana)."""
    try:
        return [_native(r) for r in weekly_forecast_table(CONFIG_PATH)]
    except Exception as exc:
        return [{"error": str(exc)}]


@get("/metrics")
async def prometheus_metrics() -> Response:
    """Prometheus scrape endpoint — returns text/plain in Prometheus format."""
    try:
        content = build_metrics_text()
    except Exception as exc:
        content = f"# ERROR: {exc}\n".encode()
    return Response(content=content, media_type=CONTENT_TYPE_LATEST)


@get("/reports/{filename:str}")
async def serve_report(filename: str) -> Response:
    cfg       = _load_cfg()
    rep_dir   = Path(cfg["monitoring"]["reports_path"])
    file_path = rep_dir / filename

    # Basic path-traversal guard
    try:
        file_path.resolve().relative_to(rep_dir.resolve())
    except ValueError:
        return Response(content=b"Forbidden", status_code=403, media_type="text/plain")

    if not file_path.exists() or not file_path.is_file():
        return Response(content=b"Report not found", status_code=404, media_type="text/plain")

    return Response(content=file_path.read_bytes(), media_type="text/html")


# ── Litestar app ───────────────────────────────────────────────────────────────

app = Litestar(
    route_handlers=[
        # ── Main dashboard ─────────────────────────────────────────────
        index,
        # ── REST API ───────────────────────────────────────────────────
        api_status,
        api_drift,
        api_drift_detail,
        api_predictions,
        api_charts,
        serve_chart_page,
        api_snapshots,
        api_reports,
        api_weekly,
        # ── Prometheus metrics ─────────────────────────────────────────
        prometheus_metrics,
        # ── Grafana Simple JSON Datasource ─────────────────────────────
        grafana_health,
        grafana_search,
        grafana_query,
        grafana_annotations,
        # ── Static: serve Evidently HTML reports ───────────────────────
        serve_report,
    ],
    cors_config=CORSConfig(allow_origins=["*"]),
)


# ── Dev runner ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    cfg = _load_cfg()
    host = cfg["dashboard"].get("host", "0.0.0.0")
    port = int(cfg["dashboard"].get("port", 8000))
    print(f"[Dashboard] Starting at http://localhost:{port}")
    uvicorn.run("src.dashboard:app", host=host, port=port, reload=True)
