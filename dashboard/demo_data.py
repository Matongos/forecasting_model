from __future__ import annotations

import datetime as dt
import math
import random

HISTORY_DAYS = 21
MODEL_OPTIONS = ["Hybrid Model", "XGBoost", "LSTM Network"]
BASELINE_MODELS = ["Baseline (Naive)", "Baseline (Seasonal)"]


def build_dashboard_data() -> dict:
    """Return demo data for the dashboard page.

    Replace this function with real backend data when the API is ready.
    """
    selections = {
        "drug_options": [
            "M01AB (Anti-inflammatory)",
            "N02BE (Analgesic)",
            "A10BA (Diabetes)",
            "J01CA (Antibiotic)",
        ],
        "selected_drug": "M01AB (Anti-inflammatory)",
        "horizon_options": ["7 Days", "14 Days", "30 Days", "60 Days"],
        "selected_horizon": "30 Days",
        "model_options": MODEL_OPTIONS,
        "selected_model": "Hybrid Model",
    }

    scenarios: dict[str, dict[str, dict]] = {}
    for drug in selections["drug_options"]:
        scenarios[drug] = {}
        for horizon_label in selections["horizon_options"]:
            horizon_days = int(horizon_label.split()[0])
            seed = _stable_seed(drug, horizon_days)
            scenarios[drug][horizon_label] = _build_forecast_series(seed, horizon_days)

    chart = {
        "scenarios": scenarios,
        "default_drug": selections["selected_drug"],
        "default_horizon": selections["selected_horizon"],
        "baseline_models": BASELINE_MODELS,
    }

    default_series = scenarios[selections["selected_drug"]][selections["selected_horizon"]]

    metrics = {
        "wape": "45.98%",
        "mae": "2.35",
        "rmse": "3.04",
        "drift_status": "Stable",
        "drift_detail": "ADWIN (delta=0.002)",
    }

    meta = {
        "history_window": "last 90 days",
        "forecast_window": "7 days",
        "updated_date": "2025-12-12",
    }

    return {
        "chart": chart,
        "metrics": metrics,
        "selections": selections,
        "meta": meta,
        "predictions_csv": default_series["predictions_csv"],
        "metrics_csv": [
            {"metric": "WAPE", "value": metrics["wape"]},
            {"metric": "MAE", "value": metrics["mae"]},
            {"metric": "RMSE", "value": metrics["rmse"]},
            {"metric": "Drift Status", "value": metrics["drift_status"]},
        ],
    }


def build_drift_data() -> dict:
    """Return demo data for the drift monitoring page."""
    labels = ["Day -90", "Day -75", "Day -60", "Day -45", "Day -30", "Day -15", "Today"]
    values = [0.11, 0.10, 0.095, 0.108, 0.124, 0.092, 0.106]

    drift_table = [
        {"date": "2023-10-15", "error": "0.122", "delta": "0.002", "drug": "M01AB"},
        {"date": "2023-09-02", "error": "0.084", "delta": "0.002", "drug": "M01AB"},
    ]

    return {
        "chart": {
            "labels": labels,
            "values": values,
            "marker_indexes": [2, 4],
        },
        "summary": {
            "drug": "M01AB",
            "horizon": "30 days",
            "delta": "0.002",
            "window": "last 90 days",
        },
        "model": {
            "name": "Hybrid (deployed)",
            "drug_class": "M01AB (Anti-inflammatory)",
            "horizon": "30 Days",
        },
        "drift_table": drift_table,
        "recommendation": {
            "title": "Recommendation: Demand pattern stable",
            "detail": (
                "The current ADWIN detection window shows no statistically significant drift "
                "in the last 72 hours. The Hybrid Model weights are optimal for current "
                "demand volatility. No retraining or manual intervention required at this time."
            ),
        },
    }


def build_reports_data() -> dict:
    """Return demo data for the reports page."""
    return {
        "summary_cards": [
            {"title": "Forecast Coverage", "value": "98%", "note": "Last 30 days"},
            {"title": "Avg Lead Time", "value": "4.2 days", "note": "Rolling quarter"},
            {"title": "Stockouts", "value": "2", "note": "Last 90 days"},
        ],
        "run_table": [
            {
                "date": "2025-12-12",
                "model": "Hybrid",
                "horizon": "7 days",
                "wape": "45.98%",
                "status": "Complete",
            },
            {
                "date": "2025-12-05",
                "model": "LSTM",
                "horizon": "14 days",
                "wape": "51.02%",
                "status": "Complete",
            },
            {
                "date": "2025-11-28",
                "model": "XGBoost",
                "horizon": "30 days",
                "wape": "49.31%",
                "status": "Complete",
            },
        ],
    }


def _build_forecast_series(seed: int, forecast_days: int) -> dict:
    """Build a demo time series for a specific drug + horizon pair."""
    rng = random.Random(seed)
    start = dt.date(2025, 10, 1)
    total_days = HISTORY_DAYS + forecast_days

    labels = []
    actual = []
    base_values = []

    seed_offset = (seed % 7) - 3

    for i in range(total_days):
        current_date = start + dt.timedelta(days=i)
        labels.append(current_date.strftime("%b %d"))

        seasonal = 18 * math.sin(i / 2.3) + 10 * math.cos(i / 1.8)
        trend = 0.12 * i
        base = 120 + seasonal + trend + seed_offset
        base_values.append(base)

        if i < HISTORY_DAYS:
            value = base + rng.uniform(-4, 4)
            actual.append(round(value, 1))
        else:
            actual.append(None)

    models: dict[str, list] = {}
    model_specs = {
        "Hybrid Model": {"bias": 1.8, "jitter": 2.2, "wave": 0.6},
        "XGBoost": {"bias": 0.6, "jitter": 3.2, "wave": 0.2},
        "LSTM Network": {"bias": -0.4, "jitter": 3.4, "wave": 1.2},
    }

    for idx, (model_name, spec) in enumerate(model_specs.items()):
        model_rng = random.Random(seed + (idx + 1) * 37)
        series = []
        for i in range(total_days):
            value = (
                base_values[i]
                + spec["bias"]
                + spec["wave"] * math.sin(i / 1.9)
                + model_rng.uniform(-spec["jitter"], spec["jitter"])
            )
            # Keep predictions across the full timeline so we can toggle backtesting.
            series.append(round(value, 1))
        models[model_name] = series

    last_actual = actual[HISTORY_DAYS - 1] or base_values[HISTORY_DAYS - 1]
    naive_series = [None] * total_days
    seasonal_series = [None] * total_days

    for i in range(total_days):
        if i == 0:
            naive_series[i] = actual[0] if actual[0] is not None else round(base_values[0], 1)
        elif i < HISTORY_DAYS:
            naive_series[i] = (
                actual[i - 1] if actual[i - 1] is not None else round(base_values[i - 1], 1)
            )
        else:
            naive_series[i] = round(last_actual, 1)

        ref_index = i - 7
        if ref_index >= 0 and actual[ref_index] is not None:
            seasonal_series[i] = actual[ref_index]
        elif i < HISTORY_DAYS and actual[i] is not None:
            seasonal_series[i] = actual[i]
        else:
            seasonal_series[i] = round(last_actual, 1)

    models[BASELINE_MODELS[0]] = naive_series
    models[BASELINE_MODELS[1]] = seasonal_series

    hybrid_series = models["Hybrid Model"]
    ci_lower = [None] * total_days
    ci_upper = [None] * total_days
    predictions_csv = []

    for i in range(HISTORY_DAYS, total_days):
        spread = 6 + 2 * math.sin(i / 2.1)
        ci_lower[i] = round(hybrid_series[i] - spread, 1)
        ci_upper[i] = round(hybrid_series[i] + spread, 1)
        predictions_csv.append(
            {
                "date": (start + dt.timedelta(days=i)).isoformat(),
                "predicted": hybrid_series[i],
                "lower": ci_lower[i],
                "upper": ci_upper[i],
            }
        )

    drift_markers = [
        HISTORY_DAYS + max(1, forecast_days // 3),
        HISTORY_DAYS + max(2, forecast_days // 2),
    ]
    drift_markers = [idx for idx in drift_markers if idx < total_days]

    return {
        "labels": labels,
        "actual": actual,
        "models": models,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "history_index": HISTORY_DAYS - 1,
        "drift_markers": drift_markers,
        "predictions_csv": predictions_csv,
    }


def _stable_seed(drug: str, horizon_days: int) -> int:
    """Generate a stable seed based on the selection values."""
    total = sum(ord(ch) for ch in drug)
    return total + horizon_days * 13
