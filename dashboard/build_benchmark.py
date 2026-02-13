from __future__ import annotations

from pathlib import Path

import pandas as pd

# Project root is the parent of the dashboard directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Inputs.
METRICS_PATH = PROJECT_ROOT / "data" / "processed" / "metrics.csv"
BASELINE_RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "baseline_results.csv"

# Output.
BENCHMARK_PATH = PROJECT_ROOT / "data" / "processed" / "benchmark_summary.csv"
BENCHMARK_REGIME_PATH = PROJECT_ROOT / "data" / "processed" / "benchmark_regime_summary.csv"


def main() -> None:
    """Build a clean benchmark table for Chapter 5."""
    rows = []

    # Use windowed metrics for Hybrid/LSTM/XGBoost if available.
    metrics = None
    if METRICS_PATH.exists():
        metrics = pd.read_csv(METRICS_PATH)
        if not metrics.empty:
            def _summarize(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
                agg = (
                    df.groupby(group_cols, as_index=False)
                    .agg(
                        MAE=("MAE", "mean"),
                        RMSE=("RMSE", "mean"),
                        abs_error_sum=("abs_error_sum", "sum"),
                        abs_actual_sum=("abs_actual_sum", "sum"),
                        mape_sum=("mape_sum", "sum"),
                        nonzero_count=("nonzero_count", "sum"),
                    )
                )

                agg["WAPE"] = (agg["abs_error_sum"] / agg["abs_actual_sum"].clip(lower=1e-9)) * 100.0
                agg["MAPE_nonzero"] = (agg["mape_sum"] / agg["nonzero_count"].clip(lower=1)) * 100.0
                return agg

            summary = _summarize(metrics, ["model_name"])
            summary["metric_type"] = "WAPE"
            summary["source"] = "metrics.csv (windowed)"
            rows.extend(summary.to_dict("records"))

    # Add ARIMA (and baselines) from baseline_results.csv.
    if BASELINE_RESULTS_PATH.exists():
        baselines = pd.read_csv(BASELINE_RESULTS_PATH)
        for _, row in baselines.iterrows():
            rows.append(
                {
                    "model_name": row.get("Model", "Unknown"),
                    "MAE": float(row.get("MAE")),
                    "RMSE": float(row.get("RMSE")),
                    "WAPE": float(row.get("WAPE")),
                    "MAPE_nonzero": float("nan"),
                    "metric_type": "WAPE",
                    "source": "baseline_results.csv",
                }
            )

    if not rows:
        return

    benchmark = pd.DataFrame(rows)
    benchmark.to_csv(BENCHMARK_PATH, index=False)

    # Regime-split summary (stable vs volatile).
    if metrics is not None and not metrics.empty and "regime" in metrics.columns:
        regime_summary = _summarize(metrics, ["regime", "model_name"])
        regime_summary[["regime", "model_name", "MAE", "RMSE", "WAPE", "MAPE_nonzero"]].to_csv(
            BENCHMARK_REGIME_PATH,
            index=False,
        )


if __name__ == "__main__":
    main()
