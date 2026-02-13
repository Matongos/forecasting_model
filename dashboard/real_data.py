from __future__ import annotations

import csv
import datetime as dt
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

# Project root is the parent of the dashboard directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Paths to the real pipeline outputs we want to surface in the UI.
PROCESSED_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "processed_dataset.csv"
BASELINE_RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "baseline_results.csv"
EVALUATION_RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "evaluation_results.csv"
DRIFT_POINTS_PATH = PROJECT_ROOT / "data" / "processed" / "drift_points.csv"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "predictions.csv"
FORECAST_RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "forecast_results.csv"
DRIFT_EVENTS_PATH = PROJECT_ROOT / "data" / "processed" / "drift_events.csv"
METRICS_PATH = PROJECT_ROOT / "data" / "processed" / "metrics.csv"

# UI defaults that must match the frontend selectors.
HISTORY_WINDOW_DAYS = 90
HORIZON_OPTIONS = ["7 Days", "14 Days", "30 Days", "60 Days"]
MODEL_OPTIONS = ["Hybrid Model", "XGBoost", "LSTM Network"]
BASELINE_MODELS = ["Baseline (Naive)", "Baseline (Seasonal)"]


def build_dashboard_data() -> dict[str, Any]:
    """Build dashboard payloads from real pipeline outputs (no demo data)."""
    series_by_drug = _load_consumption_series(PROCESSED_DATASET_PATH)
    predictions_by_drug = _load_predictions(PREDICTIONS_PATH)
    drift_dates = _load_drift_dates(DRIFT_POINTS_PATH)

    # Use the first available drug as the default selection.
    drug_options = sorted(series_by_drug.keys()) or ["Unknown"]
    selected_drug = drug_options[0]
    selected_horizon = "30 Days"

    scenarios: dict[str, dict[str, dict[str, Any]]] = {}
    for drug in drug_options:
        scenarios[drug] = {}
        for horizon_label in HORIZON_OPTIONS:
            horizon_days = int(horizon_label.split()[0])
            scenarios[drug][horizon_label] = _build_scenario(
                drug,
                series_by_drug.get(drug, []),
                predictions_by_drug.get(drug, {}),
                horizon_days,
                drift_dates,
            )

    chart = {
        "scenarios": scenarios,
        "default_drug": selected_drug,
        "default_horizon": selected_horizon,
        "baseline_models": BASELINE_MODELS,
    }

    metrics = _build_metrics_summary()
    meta = _build_meta(series_by_drug.get(selected_drug, []))

    # Export CSV rows for the current selection (may be empty if no forecast rows exist).
    default_series = scenarios[selected_drug][selected_horizon]

    return {
        "chart": chart,
        "metrics": metrics,
        "selections": {
            "drug_options": drug_options,
            "selected_drug": selected_drug,
            "horizon_options": HORIZON_OPTIONS,
            "selected_horizon": selected_horizon,
            "model_options": MODEL_OPTIONS,
            "selected_model": "Hybrid Model",
        },
        "meta": meta,
        "predictions_csv": default_series["predictions_csv"],
        "metrics_csv": _build_metrics_csv_rows(metrics),
    }


def build_drift_data() -> dict[str, Any]:
    """Build drift page payloads from real drift points."""
    drift_rows = _load_csv_rows(DRIFT_POINTS_PATH)
    drift_events = _load_csv_rows(DRIFT_EVENTS_PATH)
    chart_labels: list[str] = []
    chart_values: list[float] = []
    marker_indexes: list[int] = []
    drift_table: list[dict[str, str]] = []

    for idx, row in enumerate(_sorted_by_date(drift_rows)):
        date_value = row.get("date") or row.get("timestamp") or ""
        error_value = _to_float(row.get("error")) or 0.0
        delta_value = row.get("delta") or "N/A"
        drug_value = row.get("drug_class") or row.get("drug") or "All"

        chart_labels.append(date_value)
        chart_values.append(error_value)
        marker_indexes.append(idx)
        drift_table.append(
            {
                "date": date_value,
                "error": _format_number(error_value),
                "delta": delta_value,
                "drug": drug_value,
            }
        )

    has_drift = bool(drift_events) or bool(drift_rows)
    summary = {
        "drug": drift_table[0]["drug"] if drift_table else "All",
        "horizon": "30 days",
        "delta": drift_table[0]["delta"] if drift_table else "N/A",
        "window": f"last {HISTORY_WINDOW_DAYS} days",
    }

    recommendation = (
        {
            "title": "Recommendation: Drift detected",
            "detail": "Recent ADWIN signals indicate a shift in demand patterns. Review model weights.",
        }
        if has_drift
        else {
            "title": "Recommendation: Demand pattern stable",
            "detail": "No recent ADWIN drift points found in the monitoring window.",
        }
    )

    return {
        "chart": {
            "labels": chart_labels,
            "values": chart_values,
            "marker_indexes": marker_indexes,
        },
        "summary": summary,
        "model": {
            "name": "Hybrid (deployed)",
            "drug_class": summary["drug"],
            "horizon": summary["horizon"],
        },
        "drift_table": _build_drift_table(drift_table, drift_events),
        "recommendation": recommendation,
    }


def build_reports_data() -> dict[str, Any]:
    """Build report summaries from evaluation results."""
    evaluation_rows = _load_csv_rows(EVALUATION_RESULTS_PATH)
    metrics_rows = _load_csv_rows(METRICS_PATH)
    default_date = _latest_date_from_dataset(PROCESSED_DATASET_PATH) or "N/A"

    summary_cards = _build_summary_cards(evaluation_rows, metrics_rows)
    run_table = []
    source_rows = metrics_rows or evaluation_rows
    for row in source_rows:
        model_name = row.get("model_name") or row.get("Model") or row.get("model") or "Unknown"
        wape_value = _format_percent(_to_float(row.get("WAPE(%)")) or _to_float(row.get("WAPE")))
        if metrics_rows:
            wape_value = _format_percent(_to_float(row.get("WAPE")))
        run_table.append(
            {
                "date": default_date,
                "model": model_name,
                "horizon": "30 days",
                "wape": wape_value,
                "status": "Complete",
            }
        )

    return {
        "summary_cards": summary_cards,
        "run_table": run_table,
    }


def _load_consumption_series(path: Path) -> dict[str, list[tuple[dt.date, float]]]:
    """Aggregate the processed dataset into (date, quantity) series per drug class."""
    rows = _load_csv_rows(path)
    aggregated: dict[str, dict[dt.date, float]] = defaultdict(lambda: defaultdict(float))

    for row in rows:
        date_value = _parse_date(row.get("date"))
        if not date_value:
            continue

        drug_value = row.get("drug_class") or row.get("medicine_code") or "Unknown"
        quantity_value = _to_float(row.get("quantity")) or _to_float(row.get("quantity_used"))
        if quantity_value is None:
            continue

        aggregated[drug_value][date_value] += quantity_value

    series_by_drug: dict[str, list[tuple[dt.date, float]]] = {}
    for drug, date_map in aggregated.items():
        series_by_drug[drug] = sorted(date_map.items(), key=lambda item: item[0])

    return series_by_drug


def _build_scenario(
    drug: str,
    series: list[tuple[dt.date, float]],
    predictions: dict[dt.date, dict[str, float]],
    horizon_days: int,
    drift_dates: set[dt.date],
) -> dict[str, Any]:
    """Convert a historical series and predictions into the JS chart contract."""
    # Limit to a recent history window so charts stay readable.
    history_series = series[-HISTORY_WINDOW_DAYS:] if series else []
    history_dates = [item[0] for item in history_series]
    history_values = [round(item[1], 2) for item in history_series]

    # Extend the timeline into the forecast horizon using empty placeholders.
    last_date = history_dates[-1] if history_dates else dt.date.today()
    future_dates = [last_date + dt.timedelta(days=i + 1) for i in range(horizon_days)]

    labels = [_format_label(d) for d in history_dates + future_dates]
    actual = history_values + [None] * horizon_days

    total_len = len(labels)
    empty_series = [None] * total_len

    # Start with empty prediction series and fill when predictions are available.
    hybrid_series = empty_series[:]
    xgb_series = empty_series[:]
    lstm_series = empty_series[:]
    ci_lower = empty_series[:]
    ci_upper = empty_series[:]

    for idx, date_value in enumerate(history_dates + future_dates):
        pred_row = predictions.get(date_value)
        if not pred_row:
            continue

        hybrid_series[idx] = pred_row.get("predicted")
        xgb_series[idx] = pred_row.get("model_component_xgboost")
        lstm_series[idx] = pred_row.get("model_component_lstm")
        ci_lower[idx] = pred_row.get("lower")
        ci_upper[idx] = pred_row.get("upper")

    drift_markers = [
        idx
        for idx, date_value in enumerate(history_dates + future_dates)
        if date_value in drift_dates
    ]

    return {
        "labels": labels,
        "actual": actual,
        # Keep model keys so the UI can toggle them, even if no forecasts are available yet.
        "models": {
            "Hybrid Model": hybrid_series,
            "XGBoost": xgb_series,
            "LSTM Network": lstm_series,
            BASELINE_MODELS[0]: empty_series,
            BASELINE_MODELS[1]: empty_series,
        },
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "history_index": len(history_dates) - 1 if history_dates else 0,
        "drift_markers": drift_markers,
        "predictions_csv": _build_predictions_csv_rows(history_dates + future_dates, predictions),
    }


def _load_predictions(path: Path) -> dict[str, dict[dt.date, dict[str, float]]]:
    """Load predictions keyed by drug class and date."""
    rows = _load_csv_rows(path)
    predictions: dict[str, dict[dt.date, dict[str, float]]] = defaultdict(dict)
    for row in rows:
        date_value = _parse_date(row.get("date"))
        drug_value = row.get("drug_class") or "Unknown"
        if not date_value:
            continue

        predictions[drug_value][date_value] = {
            "predicted": _to_float(row.get("predicted")),
            "lower": _to_float(row.get("lower")),
            "upper": _to_float(row.get("upper")),
            "model_component_lstm": _to_float(row.get("model_component_lstm")),
            "model_component_xgboost": _to_float(row.get("model_component_xgboost")),
            "ensemble_weight_lstm": _to_float(row.get("ensemble_weight_lstm")),
            "ensemble_weight_xgboost": _to_float(row.get("ensemble_weight_xgboost")),
        }
    return predictions


def _build_predictions_csv_rows(
    dates: list[dt.date],
    predictions: dict[dt.date, dict[str, float]],
) -> list[dict[str, float | str]]:
    """Build downloadable CSV rows for the active scenario."""
    rows: list[dict[str, float | str]] = []
    for date_value in dates:
        pred_row = predictions.get(date_value)
        if not pred_row:
            continue
        rows.append(
            {
                "date": date_value.isoformat(),
                "predicted": pred_row.get("predicted") or 0.0,
                "lower": pred_row.get("lower") or 0.0,
                "upper": pred_row.get("upper") or 0.0,
            }
        )
    return rows


def _build_metrics_summary() -> dict[str, str]:
    """Pick the hybrid metrics (or best available) for the KPI cards."""
    evaluation_rows = _load_csv_rows(EVALUATION_RESULTS_PATH)
    baseline_rows = _load_csv_rows(BASELINE_RESULTS_PATH)
    metrics_rows = _load_csv_rows(METRICS_PATH)

    # Prefer hybrid metrics from evaluation results if present.
    metrics_summary = _aggregate_metrics(metrics_rows, "hybrid")
    if metrics_summary:
        mae_value = metrics_summary["MAE"]
        rmse_value = metrics_summary["RMSE"]
        wape_value = metrics_summary["WAPE"]
    else:
        preferred_row = _select_model_row(evaluation_rows, "hybrid")
        if preferred_row is None:
            preferred_row = _select_model_row(baseline_rows, "xgboost")

        mae_value = _to_float(preferred_row.get("MAE")) if preferred_row else None
        rmse_value = _to_float(preferred_row.get("RMSE")) if preferred_row else None
        wape_value = None
        if preferred_row:
            wape_value = (
                _to_float(preferred_row.get("WAPE(%)"))
                or _to_float(preferred_row.get("WAPE"))
            )

    drift_rows = _load_csv_rows(DRIFT_POINTS_PATH)
    drift_events = _load_csv_rows(DRIFT_EVENTS_PATH)
    drift_status = "Drift Detected" if (drift_rows or drift_events) else "Stable"
    drift_detail = (
        f"ADWIN (delta={drift_rows[0].get('delta')})" if drift_rows else "ADWIN (no recent drift)"
    )

    return {
        "wape": _format_percent(wape_value),
        "mae": _format_number(mae_value),
        "rmse": _format_number(rmse_value),
        "drift_status": drift_status,
        "drift_detail": drift_detail,
    }


def _build_meta(series: list[tuple[dt.date, float]]) -> dict[str, str]:
    """Set the header metadata using the most recent observed date."""
    last_date = series[-1][0] if series else dt.date.today()
    return {
        "history_window": f"last {HISTORY_WINDOW_DAYS} days",
        "forecast_window": "30 Days",
        "updated_date": last_date.isoformat(),
    }


def _build_summary_cards(
    evaluation_rows: list[dict[str, str]],
    metrics_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Create report KPI cards from the evaluation or windowed metrics."""
    row = _select_model_row(metrics_rows, "hybrid") or _select_model_row(evaluation_rows, "hybrid") or {}
    return [
        {
            "title": "Latest WAPE",
            "value": _format_percent(
                _to_float(row.get("WAPE(%)"))
                or _to_float(row.get("WAPE"))
            ),
            "note": "Most recent evaluation",
        },
        {
            "title": "Latest MAE",
            "value": _format_number(_to_float(row.get("MAE"))),
            "note": "Most recent evaluation",
        },
        {
            "title": "Latest RMSE",
            "value": _format_number(_to_float(row.get("RMSE"))),
            "note": "Most recent evaluation",
        },
    ]


def _load_drift_dates(path: Path) -> set[dt.date]:
    """Return a set of dates where drift was detected."""
    rows = _load_csv_rows(path)
    dates = set()
    for row in rows:
        date_value = _parse_date(row.get("date") or row.get("timestamp"))
        if date_value:
            dates.add(date_value)
    return dates


def _latest_date_from_dataset(path: Path) -> str | None:
    """Get the most recent date from the processed dataset for report tables."""
    rows = _load_csv_rows(path)
    dates = [_parse_date(row.get("date")) for row in rows]
    dates = [date_value for date_value in dates if date_value]
    if not dates:
        return None
    return max(dates).isoformat()


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    """Load CSV rows safely (returns empty list when file missing)."""
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _select_model_row(rows: Iterable[dict[str, str]], name_fragment: str) -> dict[str, str] | None:
    """Find the first row whose model name contains the fragment (case-insensitive)."""
    for row in rows:
        model_name = (row.get("model_name") or row.get("Model") or row.get("model") or "").lower()
        if name_fragment in model_name:
            return row
    return None


def _sorted_by_date(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Sort rows by date or timestamp fields, keeping original order if missing."""
    def sort_key(row: dict[str, str]) -> dt.date:
        return _parse_date(row.get("date") or row.get("timestamp")) or dt.date.min

    return sorted(rows, key=sort_key)


def _parse_date(value: str | None) -> dt.date | None:
    """Parse YYYY-MM-DD strings into date objects."""
    if not value:
        return None
    try:
        return dt.date.fromisoformat(value.strip())
    except ValueError:
        return None


def _to_float(value: str | None) -> float | None:
    """Convert numeric strings to floats, returning None on failure."""
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _format_label(date_value: dt.date) -> str:
    """Format dates to match the existing chart label format."""
    return date_value.strftime("%b %d")


def _format_percent(value: float | None) -> str:
    """Format a percentage for display in KPI cards."""
    if value is None:
        return "N/A"
    return f"{value:.2f}%"


def _format_number(value: float | None) -> str:
    """Format a numeric KPI for display."""
    if value is None:
        return "N/A"
    return f"{value:.2f}"


def _build_drift_table(
    drift_table: list[dict[str, str]],
    drift_events: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Prefer drift_events if available, otherwise fall back to drift_points."""
    if not drift_events:
        return drift_table

    mapped = []
    for row in drift_events:
        mapped.append(
            {
                "date": row.get("timestamp", ""),
                "error": "N/A",
                "delta": "N/A",
                "drug": row.get("medicine_code", "All"),
            }
        )
    return mapped


def _build_metrics_csv_rows(metrics: dict[str, str]) -> list[dict[str, str]]:
    """Build CSV rows for the metrics download."""
    return [
        {"metric": "WAPE", "value": metrics["wape"]},
        {"metric": "MAE", "value": metrics["mae"]},
        {"metric": "RMSE", "value": metrics["rmse"]},
        {"metric": "Drift Status", "value": metrics["drift_status"]},
    ]


def _aggregate_metrics(rows: list[dict[str, str]], model_name: str) -> dict[str, float] | None:
    """Compute average MAE/RMSE/WAPE for a model from windowed metrics."""
    if not rows:
        return None

    filtered = [
        row
        for row in rows
        if (row.get("model_name") or row.get("Model") or row.get("model") or "").lower()
        == model_name.lower()
    ]
    if not filtered:
        return None

    mae_vals = [_to_float(row.get("MAE")) for row in filtered]
    rmse_vals = [_to_float(row.get("RMSE")) for row in filtered]
    wape_vals = [_to_float(row.get("WAPE")) for row in filtered]
    abs_error_sums = [_to_float(row.get("abs_error_sum")) for row in filtered]
    abs_actual_sums = [_to_float(row.get("abs_actual_sum")) for row in filtered]
    mape_sums = [_to_float(row.get("mape_sum")) for row in filtered]
    nonzero_counts = [_to_float(row.get("nonzero_count")) for row in filtered]

    mae_vals = [val for val in mae_vals if val is not None]
    rmse_vals = [val for val in rmse_vals if val is not None]
    wape_vals = [val for val in wape_vals if val is not None]
    abs_error_sums = [val for val in abs_error_sums if val is not None]
    abs_actual_sums = [val for val in abs_actual_sums if val is not None]
    mape_sums = [val for val in mape_sums if val is not None]
    nonzero_counts = [val for val in nonzero_counts if val is not None]

    if not mae_vals or not rmse_vals:
        return None

    if abs_error_sums and abs_actual_sums:
        wape = (sum(abs_error_sums) / max(sum(abs_actual_sums), 1e-9)) * 100.0
    else:
        wape = sum(wape_vals) / len(wape_vals) if wape_vals else None

    if mape_sums and nonzero_counts and sum(nonzero_counts) > 0:
        mape_nonzero = (sum(mape_sums) / max(sum(nonzero_counts), 1.0)) * 100.0
    else:
        mape_nonzero = None

    return {
        "MAE": sum(mae_vals) / len(mae_vals),
        "RMSE": sum(rmse_vals) / len(rmse_vals),
        "WAPE": wape,
        "MAPE_nonzero": mape_nonzero,
    }
