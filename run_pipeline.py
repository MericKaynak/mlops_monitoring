"""
run_pipeline.py
===============
Main CLI for the Energy Forecasting MLOps Monitoring Platform.

Commands
--------
  generate    Generate synthetic reference + current data
  train       Train the GradientBoosting regression model
  backfill    Store model predictions + actuals for all dates in current.csv
  predict     Predict tomorrow's consumption (and back-fill today's actual)
  monitor     Run Evidently drift / performance / quality reports
  serve       Start the live Litestar dashboard
  all         Run the full pipeline: generate → train → backfill → monitor
  history     Print the prediction history table from the DB
  status      Print a quick status summary to the terminal

Usage
-----
    python run_pipeline.py <command> [--config path/to/config.yaml]

Examples
--------
    python run_pipeline.py all
    python run_pipeline.py predict
    python run_pipeline.py monitor
    python run_pipeline.py serve
    python run_pipeline.py history
"""

from __future__ import annotations

import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

# Force UTF-8 output on Windows so emojis / box-drawing chars don't crash
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


COMMANDS = ["generate", "train", "backfill", "predict", "monitor",
            "serve", "all", "history", "status"]


def _banner() -> None:
    print("""
+--------------------------------------------------------------+
|  Energy Forecasting - MLOps Monitoring Platform              |
|  Powered by Evidently AI | sklearn | Litestar                |
+--------------------------------------------------------------+
""")


# ── command handlers ───────────────────────────────────────────────────────────

def cmd_generate(config: str) -> None:
    print("=" * 60)
    print("  STEP 1 – Generating synthetic energy data")
    print("=" * 60)
    from src.data_generator import generate_energy_data, save_reference_current
    df = generate_energy_data()
    save_reference_current(df, config_path=config)
    print(f"  Total rows: {len(df)}  ({df['date'].min().date()} → {df['date'].max().date()})")


def cmd_train(config: str) -> None:
    print("=" * 60)
    print("  STEP 2 – Training the regression model")
    print("=" * 60)
    from src.model_trainer import train_model
    _, metrics = train_model(config_path=config)
    print(f"  Validation RMSE : {metrics['val_rmse']:.2f} MWh")
    print(f"  Validation MAE  : {metrics['val_mae']:.2f} MWh")
    print(f"  Validation R²   : {metrics['val_r2']:.4f}")


def cmd_backfill(config: str) -> None:
    print("=" * 60)
    print("  STEP 3 – Back-filling predictions into DB")
    print("=" * 60)
    from src.inference import backfill
    backfill(config_path=config)


def cmd_predict(config: str) -> None:
    print("=" * 60)
    print("  STEP 4 – Making tomorrow's prediction")
    print("=" * 60)
    from src.inference import predict_tomorrow
    record = predict_tomorrow(config_path=config)
    print(f"\n  Date      : {record['date']}")
    print(f"  Forecast  : {record['predicted_value']:.2f} MWh")
    print(f"  Features  :")
    for k, v in record["features"].items():
        print(f"    {k:<20}: {v}")


def cmd_monitor(config: str) -> None:
    print("=" * 60)
    print("  STEP 5 – Running Evidently monitoring reports")
    print("=" * 60)
    from src.monitor import run_monitoring
    summary = run_monitoring(config_path=config)

    if summary.get("status") == "skipped":
        print(f"  ⚠ Skipped: {summary.get('reason')}")
        return

    drift = summary.get("drift", {})
    perf  = summary.get("performance", {})
    print(f"\n  Drift detected        : {drift.get('drift_detected')}")
    print(f"  Drifted columns       : {drift.get('num_drifted_columns')}")
    print(f"  RMSE (current window) : {perf.get('rmse')}")
    print(f"  MAE  (current window) : {perf.get('mae')}")
    print(f"\n  Reports:")
    for name, path in summary.get("reports", {}).items():
        print(f"    {name:<12} → {path}")


def cmd_serve(config: str) -> None:
    print("=" * 60)
    print("  DASHBOARD – Starting live monitoring dashboard")
    print("=" * 60)
    import yaml, uvicorn
    with open(config) as f:
        cfg = yaml.safe_load(f)
    host = cfg["dashboard"].get("host", "0.0.0.0")
    port = int(cfg["dashboard"].get("port", 8000))
    print(f"  Open http://localhost:{port} in your browser")
    print("  Press Ctrl+C to stop\n")
    uvicorn.run("src.dashboard:app", host=host, port=port, reload=False)


def cmd_all(config: str) -> None:
    print("=" * 60)
    print("  FULL PIPELINE – Running all steps")
    print("=" * 60)
    cmd_generate(config)
    cmd_train(config)
    cmd_backfill(config)
    cmd_monitor(config)
    print("\n  ✓ Full pipeline complete!")
    print(f"  Start the dashboard with:  python run_pipeline.py serve")


def cmd_history(config: str) -> None:
    print("=" * 60)
    print("  HISTORY – Prediction log from the database")
    print("=" * 60)
    from src.inference import print_history
    print_history(config_path=config)


def cmd_status(config: str) -> None:
    print("=" * 60)
    print("  STATUS – Quick summary")
    print("=" * 60)
    from src.inference import get_db_path, load_predictions_df
    from src.monitor import load_snapshots
    import numpy as np

    db = get_db_path(config)
    if not db.exists():
        print("  No database found. Run 'all' or 'backfill' first.")
        return

    df = load_predictions_df(db, days=30).dropna(subset=["residual"])
    snaps = load_snapshots(config)

    print(f"  Records with actuals  : {len(df)}")
    if not df.empty:
        print(f"  Rolling RMSE (30d)    : {np.sqrt((df['residual']**2).mean()):.2f} MWh")
        print(f"  Rolling MAE  (30d)    : {df['residual'].abs().mean():.2f} MWh")
        print(f"  Mean residual (bias)  : {df['residual'].mean():+.2f} MWh")

    if not snaps.empty:
        latest = snaps.sort_values("run_date").iloc[-1]
        print(f"\n  Last monitoring run   : {latest.get('run_date', '—')}")
        print(f"  Drift detected        : {latest.get('drift_detected', '—')}")
        print(f"  Drifted columns       : {latest.get('num_drifted_columns', '—')}")

    print(f"\n  DB path : {db}")

    model_path = Path("models/training_metrics.json")
    if model_path.exists():
        m = json.loads(model_path.read_text())
        print(f"\n  Model trained at      : {m.get('trained_at', '—')[:19]}")
        print(f"  Val RMSE              : {m.get('val_rmse', '—'):.2f} MWh")
        print(f"  Val R²                : {m.get('val_r2', '—'):.4f}")


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    _banner()

    parser = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description="Energy Forecasting MLOps Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {c}" for c in COMMANDS),
    )
    parser.add_argument(
        "command",
        choices=COMMANDS,
        help="Pipeline command to run",
    )
    parser.add_argument(
        "--config",
        default="config/monitoring_config.yaml",
        help="Path to monitoring config YAML (default: config/monitoring_config.yaml)",
    )

    args = parser.parse_args()

    handlers = {
        "generate": cmd_generate,
        "train":    cmd_train,
        "backfill": cmd_backfill,
        "predict":  cmd_predict,
        "monitor":  cmd_monitor,
        "serve":    cmd_serve,
        "all":      cmd_all,
        "history":  cmd_history,
        "status":   cmd_status,
    }

    start = datetime.now()
    try:
        handlers[args.command](args.config)
    except KeyboardInterrupt:
        print("\n  Interrupted by user.")
        sys.exit(0)
    except FileNotFoundError as exc:
        print(f"\n  ERROR: {exc}")
        print("  Tip: Run 'python run_pipeline.py all' to initialise the full pipeline first.")
        sys.exit(1)
    except Exception as exc:
        import traceback
        print(f"\n  ERROR: {exc}")
        traceback.print_exc()
        sys.exit(1)

    elapsed = (datetime.now() - start).total_seconds()
    if args.command != "serve":
        print(f"\n  Finished in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
