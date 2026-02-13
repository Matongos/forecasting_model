from __future__ import annotations

import argparse
import datetime as dt
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

# Project root is the parent of the dashboard directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Real pipeline artifacts and data.
PROCESSED_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "processed_dataset.csv"
XGB_MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "hybrid_xgb.json"
LSTM_MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "hybrid_lstm.keras"
EVALUATION_RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "evaluation_results.csv"
DRIFT_POINTS_PATH = PROJECT_ROOT / "data" / "processed" / "drift_points.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "predictions.csv"
FORECAST_RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "forecast_results.csv"
DRIFT_EVENTS_PATH = PROJECT_ROOT / "data" / "processed" / "drift_events.csv"
METRICS_PATH = PROJECT_ROOT / "data" / "processed" / "metrics.csv"
METRICS_LSTM_SMOOTH_PATH = PROJECT_ROOT / "data" / "processed" / "metrics_lstm_smooth.csv"
CLASS_WEIGHTS_PATH = PROJECT_ROOT / "data" / "processed" / "class_weights.csv"


def main() -> None:
    """Generate real (offline) predictions and write them to predictions.csv."""
    args = _parse_args()

    data = pd.read_csv(PROCESSED_DATASET_PATH, parse_dates=["date"])
    data = data.sort_values(["drug_class", "date"]).reset_index(drop=True)
    data = _ensure_feature_columns(data)
    regime_map = _build_regime_map(
        data,
        DRIFT_POINTS_PATH,
        args.volatility_window,
        args.volatility_quantile,
        args.drift_window,
    )

    # Load trained models once to avoid repeated disk reads.
    xgb_model = XGBRegressor()
    xgb_model.load_model(str(XGB_MODEL_PATH))
    lstm_model = tf.keras.models.load_model(str(LSTM_MODEL_PATH))
    expected_features = xgb_model.get_booster().feature_names

    rmse = _load_rmse(EVALUATION_RESULTS_PATH)
    rmse = rmse if rmse is not None else 0.0

    # Optionally optimize hybrid weights using the most recent validation window.
    class_weights: dict[str, dict[str, tuple[float, float]]] = {}
    global_weights = {
        "overall": (args.w_lstm, args.w_xgb),
        "stable": (args.w_lstm, args.w_xgb),
        "volatile": (args.w_lstm, args.w_xgb),
    }
    if args.optimize_weights:
        global_weights, class_weights = _optimize_weights(
            data,
            xgb_model,
            lstm_model,
            args.lookback,
            args.validation_frac,
            args.weight_step,
            expected_features,
            args.lstm_smoothing_window,
            args.min_history,
            args.optimize_metric,
            args.guardrail_tol,
            regime_map,
        )
        args.w_lstm, args.w_xgb = global_weights["overall"]
        print(
            f"Optimized weights ({args.optimize_metric}) -> "
            f"LSTM: {args.w_lstm:.2f}, XGBoost: {args.w_xgb:.2f}"
        )
        _write_class_weights(class_weights, global_weights)

    rows: list[dict] = []
    for drug_class, group in data.groupby("drug_class", sort=False):
        group = group.reset_index(drop=True)
        feature_cols = _feature_columns(group.columns, expected_features)
        xgb_features = group[feature_cols].to_numpy()
        xgb_preds = xgb_model.predict(xgb_features)

        # Determine the last known regime for future forecasts.
        last_date = group["date"].max().date()
        last_regime = regime_map.get((drug_class, last_date), "stable")
        w_lstm_future, w_xgb_future = _resolve_weights(
            drug_class,
            last_regime,
            class_weights,
            global_weights,
            (args.w_lstm, args.w_xgb),
        )

        # LSTM uses only the target series with a lookback window.
        target_values = group["quantity"].to_numpy(dtype=float)
        smooth_values = _smooth_series(target_values, args.lstm_smoothing_window)
        scaler = MinMaxScaler()
        scaler.fit(smooth_values.reshape(-1, 1))
        lstm_preds = _predict_lstm(lstm_model, smooth_values, args.lookback, scaler)

        for idx, row in group.iterrows():
            # LSTM prediction is only available after the lookback window.
            lstm_pred = lstm_preds[idx] if idx < len(lstm_preds) else None
            xgb_pred = float(xgb_preds[idx])

            if lstm_pred is None:
                # Skip early rows where LSTM cannot produce a prediction.
                continue

            regime = regime_map.get((drug_class, row["date"].date()), "stable")
            w_lstm, w_xgb = _resolve_weights(
                drug_class,
                regime,
                class_weights,
                global_weights,
                (args.w_lstm, args.w_xgb),
            )
            hybrid_pred = (w_lstm * lstm_pred) + (w_xgb * xgb_pred)
            rows.append(
                {
                    "date": row["date"].date().isoformat(),
                    "drug_class": drug_class,
                    "regime": regime,
                    "predicted": float(hybrid_pred),
                    "lower": float(hybrid_pred - rmse),
                    "upper": float(hybrid_pred + rmse),
                    "model_component_lstm": float(lstm_pred),
                    "model_component_xgboost": float(xgb_pred),
                    "ensemble_weight_lstm": w_lstm,
                    "ensemble_weight_xgboost": w_xgb,
                }
            )

        # Build future predictions using rolling averages for clinical indicators.
        rows.extend(
            _build_future_predictions(
                group,
                feature_cols,
                xgb_model,
                lstm_model,
                scaler,
                args.lookback,
                args.horizon_days,
                args.clinical_window,
                args.lstm_smoothing_window,
                w_lstm_future,
                w_xgb_future,
                rmse,
                last_regime,
            )
        )

    output = pd.DataFrame(rows)
    output.to_csv(OUTPUT_PATH, index=False)

    # Build standardized outputs expected by the dissertation.
    _write_forecast_results(output, data, args.horizon_days)
    _write_drift_events()
    _write_metrics(output, data, args.lstm_smoothing_window, regime_map)


def _parse_args() -> argparse.Namespace:
    """Parse CLI options to make runs explicit and repeatable."""
    parser = argparse.ArgumentParser(description="Generate offline predictions for the dashboard.")
    parser.add_argument("--lookback", type=int, default=7, help="LSTM lookback window length.")
    parser.add_argument(
        "--horizon-days",
        type=int,
        default=60,
        help="Number of future days to forecast (covers 7/14/30/60 charts).",
    )
    parser.add_argument(
        "--clinical-window",
        type=int,
        default=14,
        help="Rolling window for clinical feature averages.",
    )
    parser.add_argument(
        "--lstm-smoothing-window",
        type=int,
        default=7,
        help="Rolling mean window for LSTM input smoothing.",
    )
    parser.add_argument(
        "--optimize-weights",
        action="store_true",
        help="Optimize hybrid weights on the validation window before forecasting.",
    )
    parser.add_argument(
        "--validation-frac",
        type=float,
        default=0.15,
        help="Fraction of most recent data per drug used for weight optimization.",
    )
    parser.add_argument(
        "--weight-step",
        type=float,
        default=0.05,
        help="Step size for grid-searching hybrid weights.",
    )
    parser.add_argument(
        "--min-history",
        type=int,
        default=60,
        help="Minimum history length per class to tune a class-specific weight.",
    )
    parser.add_argument(
        "--volatility-window",
        type=int,
        default=14,
        help="Rolling window (days) for volatility regime detection.",
    )
    parser.add_argument(
        "--volatility-quantile",
        type=float,
        default=0.8,
        help="Quantile threshold for marking a window as volatile.",
    )
    parser.add_argument(
        "--drift-window",
        type=int,
        default=7,
        help="Days around drift points to label as volatile.",
    )
    parser.add_argument(
        "--optimize-metric",
        choices=["mae", "rmse", "wape"],
        default="wape",
        help="Metric to optimize during weight search (guardrails use MAE/RMSE).",
    )
    parser.add_argument(
        "--guardrail-tol",
        type=float,
        default=0.05,
        help="Allowed relative degradation for MAE/RMSE during MAPE optimization.",
    )
    parser.add_argument("--w-lstm", type=float, default=0.15, help="Hybrid LSTM weight.")
    parser.add_argument(
        "--w-xgb",
        type=float,
        default=0.85,
        help="Hybrid XGBoost weight (should sum to 1 with w-lstm).",
    )
    return parser.parse_args()


def _feature_columns(
    columns: list[str] | pd.Index,
    expected_features: list[str] | None = None,
) -> list[str]:
    """Return the feature columns used by XGBoost."""
    if expected_features:
        return [col for col in expected_features if col in columns]
    drop_cols = {"date", "drug_class", "quantity"}
    return [col for col in columns if col not in drop_cols]


def _ensure_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add missing engineered features required by the latest XGBoost model."""
    df = df.copy()

    if "lag_30" not in df.columns:
        df["lag_30"] = df.groupby("drug_class")["quantity"].shift(30)
    if "roll_var_7" not in df.columns:
        df["roll_var_7"] = df.groupby("drug_class")["quantity"].transform(lambda x: x.rolling(7).var())
    if "roll_var_30" not in df.columns:
        df["roll_var_30"] = df.groupby("drug_class")["quantity"].transform(lambda x: x.rolling(30).var())

    return df


def _build_regime_map(
    df: pd.DataFrame,
    drift_path: Path,
    window: int,
    quantile: float,
    drift_window: int,
) -> dict[tuple[str, dt.date], str]:
    """Label each (drug_class, date) as stable or volatile."""
    regime_map: dict[tuple[str, dt.date], str] = {}

    drift_by_class: dict[str, set[dt.date]] = {}
    drift_global: set[dt.date] = set()
    if drift_path.exists():
        drift_df = pd.read_csv(drift_path)
        if not drift_df.empty and "date" in drift_df.columns:
            drift_df["date"] = pd.to_datetime(drift_df["date"]).dt.date
            if "drug_class" in drift_df.columns:
                for drug_class, group in drift_df.groupby("drug_class"):
                    drift_by_class[drug_class] = set(group["date"].tolist())
            else:
                drift_global = set(drift_df["date"].tolist())

    for drug_class, group in df.groupby("drug_class", sort=False):
        group = group.sort_values("date").reset_index(drop=True)
        rolling_std = (
            group["quantity"].rolling(window=window, min_periods=1).std().fillna(0.0)
        )
        threshold = rolling_std.quantile(quantile) if len(rolling_std) else 0.0
        drift_dates = drift_by_class.get(drug_class, set()) or drift_global

        for date_value, std_value in zip(group["date"].dt.date, rolling_std):
            volatile = std_value >= threshold
            if drift_dates:
                for drift_date in drift_dates:
                    if abs((date_value - drift_date).days) <= drift_window:
                        volatile = True
                        break
            regime_map[(drug_class, date_value)] = "volatile" if volatile else "stable"

    return regime_map


def _resolve_weights(
    drug_class: str,
    regime: str,
    class_weights: dict[str, dict[str, tuple[float, float]]],
    global_weights: dict[str, tuple[float, float]],
    fallback: tuple[float, float],
) -> tuple[float, float]:
    """Resolve weights with per-class and per-regime fallback."""
    if drug_class in class_weights and regime in class_weights[drug_class]:
        return class_weights[drug_class][regime]
    if regime in global_weights:
        return global_weights[regime]
    return fallback


def _predict_lstm(
    model: tf.keras.Model,
    series: np.ndarray,
    lookback: int,
    scaler: MinMaxScaler,
) -> list[float | None]:
    """Create sequential windows and return LSTM predictions aligned to the input series."""
    if len(series) <= lookback:
        return [None] * len(series)

    # Scale to match the training setup used in the notebook.
    series_scaled = scaler.transform(series.reshape(-1, 1)).reshape(-1)

    windows = []
    for idx in range(len(series_scaled) - lookback):
        window = series_scaled[idx : idx + lookback]
        windows.append(window.reshape(lookback, 1))

    windows_arr = np.array(windows, dtype=float)
    preds_scaled = model.predict(windows_arr, verbose=0).flatten()
    preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).reshape(-1)

    # Pad the first lookback entries with None so indexes align with the original series.
    padded = [None] * lookback + [float(value) for value in preds]
    return padded


def _load_rmse(path: Path) -> float | None:
    """Load RMSE from evaluation results to build a simple confidence band."""
    if not path.exists():
        return None

    df = pd.read_csv(path)
    if "Model" in df.columns:
        hybrid = df[df["Model"].str.contains("Hybrid", case=False, na=False)]
        if not hybrid.empty and "RMSE" in hybrid.columns:
            return float(hybrid.iloc[0]["RMSE"])
    if "RMSE" in df.columns:
        return float(df.iloc[0]["RMSE"])
    return None


def _optimize_weights(
    data: pd.DataFrame,
    xgb_model: XGBRegressor,
    lstm_model: tf.keras.Model,
    lookback: int,
    validation_frac: float,
    weight_step: float,
    expected_features: list[str] | None,
    smoothing_window: int,
    min_history: int,
    optimize_metric: str,
    guardrail_tol: float,
    regime_map: dict[tuple[str, dt.date], str],
) -> tuple[dict[str, tuple[float, float]], dict[str, dict[str, tuple[float, float]]]]:
    """Grid-search hybrid weights using the most recent validation window."""
    if data.empty:
        return 0.15, 0.85, {}

    weight_step = max(0.01, min(weight_step, 0.5))
    candidate_weights = np.arange(0.0, 1.0 + 1e-9, weight_step)

    # Precompute validation arrays per class and regime.
    class_validation: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    regime_values: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {"stable": [], "volatile": []}
    all_values: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for drug_class, group in data.groupby("drug_class", sort=False):
        group = group.sort_values("date").reset_index(drop=True)
        if len(group) < max(min_history, lookback + 5):
            continue

        val_size = max(1, int(len(group) * validation_frac))
        val = group.iloc[-val_size:]

        feature_cols = _feature_columns(group.columns, expected_features)
        xgb_val = val[feature_cols].to_numpy()
        xgb_pred = xgb_model.predict(xgb_val)

        series = group["quantity"].to_numpy(dtype=float)
        smooth_series = _smooth_series(series, smoothing_window)
        scaler = MinMaxScaler()
        scaler.fit(smooth_series.reshape(-1, 1))
        lstm_preds = _predict_lstm(lstm_model, smooth_series, lookback, scaler)
        lstm_val = np.array([p for p in lstm_preds[-val_size:] if p is not None], dtype=float)

        min_len = min(len(xgb_pred), len(lstm_val), len(val))
        if min_len == 0:
            continue

        actual = val["quantity"].to_numpy(dtype=float)[-min_len:]
        xgb_pred = xgb_pred[-min_len:]
        lstm_val = lstm_val[-min_len:]
        dates = val["date"].dt.date.to_numpy()[-min_len:]
        regimes = [regime_map.get((drug_class, date_val), "stable") for date_val in dates]

        class_validation[drug_class] = {}
        for regime_name in ("stable", "volatile"):
            idx = [i for i, r in enumerate(regimes) if r == regime_name]
            if not idx:
                continue
            actual_r = actual[idx]
            xgb_r = xgb_pred[idx]
            lstm_r = lstm_val[idx]
            values = (actual_r, xgb_r, lstm_r)
            class_validation[drug_class][regime_name] = values
            regime_values[regime_name].append(values)
            all_values.append(values)

    if not all_values:
        return {
            "overall": (0.15, 0.85),
            "stable": (0.15, 0.85),
            "volatile": (0.15, 0.85),
        }, {}

    # Helper to score candidate weights.
    def build_scores(values: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list[tuple[float, float, float, float, float]]:
        scores: list[tuple[float, float, float, float, float]] = []
        for w in candidate_weights:
            mae, rmse, wape, mape_nonzero = _aggregate_metrics(values, w)
            scores.append((w, mae, rmse, wape, mape_nonzero))
        return scores

    # Global overall weights.
    global_scores = build_scores(all_values)
    best_mae = min(score[1] for score in global_scores)
    best_rmse = min(score[2] for score in global_scores)
    best_w_lstm = _select_weight_with_guardrails(
        global_scores,
        optimize_metric,
        best_mae,
        best_rmse,
        guardrail_tol,
    )
    global_weights: dict[str, tuple[float, float]] = {
        "overall": (best_w_lstm, 1.0 - best_w_lstm),
    }

    # Global per-regime weights.
    for regime_name in ("stable", "volatile"):
        values = regime_values.get(regime_name, [])
        if not values:
            global_weights[regime_name] = global_weights["overall"]
            continue

        scores = build_scores(values)
        regime_best_mae = min(score[1] for score in scores)
        regime_best_rmse = min(score[2] for score in scores)
        regime_w = _select_weight_with_guardrails(
            scores,
            optimize_metric,
            regime_best_mae,
            regime_best_rmse,
            guardrail_tol,
            fallback=best_w_lstm,
        )
        global_weights[regime_name] = (regime_w, 1.0 - regime_w)

    # Per-class weights per regime.
    class_weights: dict[str, dict[str, tuple[float, float]]] = {}
    for drug_class, regimes_dict in class_validation.items():
        class_weights[drug_class] = {}
        for regime_name in ("stable", "volatile"):
            values = regimes_dict.get(regime_name)
            if not values:
                class_weights[drug_class][regime_name] = global_weights[regime_name]
                continue

            scores = build_scores([values])
            class_best_mae = min(score[1] for score in scores)
            class_best_rmse = min(score[2] for score in scores)
            class_w = _select_weight_with_guardrails(
                scores,
                optimize_metric,
                class_best_mae,
                class_best_rmse,
                guardrail_tol,
                fallback=global_weights[regime_name][0],
            )
            class_weights[drug_class][regime_name] = (class_w, 1.0 - class_w)

    return global_weights, class_weights


def _write_forecast_results(
    predictions: pd.DataFrame,
    history: pd.DataFrame,
    horizon_days: int,
) -> None:
    """Write the formal forecast_results.csv output for future horizons."""
    if predictions.empty:
        return

    last_history_date = history["date"].max().date()
    run_date = last_history_date.isoformat()

    future_only = predictions[predictions["date"] > run_date].copy()
    if future_only.empty:
        return

    future_only["forecast_date"] = future_only["date"]
    future_only["run_date"] = run_date
    future_only["horizon_day"] = (
        pd.to_datetime(future_only["forecast_date"])
        .dt.date.map(lambda d: (d - last_history_date).days)
    )
    future_only = future_only[future_only["horizon_day"].between(1, horizon_days)]

    drift_flags = _load_drift_dates()
    future_only["drift_flag"] = future_only["forecast_date"].map(
        lambda d: 1 if d in drift_flags else 0
    )

    forecast_results = future_only[
        [
            "run_date",
            "forecast_date",
            "horizon_day",
            "drug_class",
            "regime",
            "model_component_lstm",
            "model_component_xgboost",
            "ensemble_weight_lstm",
            "ensemble_weight_xgboost",
            "predicted",
            "drift_flag",
        ]
    ].rename(
        columns={
            "drug_class": "medicine_code",
            "model_component_lstm": "lstm_pred",
            "model_component_xgboost": "xgb_pred",
            "ensemble_weight_lstm": "w_lstm",
            "ensemble_weight_xgboost": "w_xgb",
            "predicted": "predicted_demand",
        }
    )

    forecast_results.to_csv(FORECAST_RESULTS_PATH, index=False)


def _write_class_weights(
    class_weights: dict[str, dict[str, tuple[float, float]]],
    global_weights: dict[str, tuple[float, float]],
) -> None:
    """Persist per-class weights with regime awareness and global fallback rows."""
    rows = []
    for regime_name, (w_lstm, w_xgb) in global_weights.items():
        rows.append(
            {
                "drug_class": "GLOBAL",
                "regime": regime_name,
                "w_lstm": w_lstm,
                "w_xgb": w_xgb,
                "source": "global",
            }
        )

    for drug_class, regime_weights in class_weights.items():
        for regime_name, (w_lstm, w_xgb) in regime_weights.items():
            rows.append(
                {
                    "drug_class": drug_class,
                    "regime": regime_name,
                    "w_lstm": w_lstm,
                    "w_xgb": w_xgb,
                    "source": "per_class",
                }
            )

    pd.DataFrame(rows).to_csv(CLASS_WEIGHTS_PATH, index=False)


def _write_drift_events() -> None:
    """Convert drift_points.csv into the required drift_events.csv schema."""
    if not DRIFT_POINTS_PATH.exists():
        return

    drift_points = pd.read_csv(DRIFT_POINTS_PATH)
    if drift_points.empty:
        return

    drift_events = pd.DataFrame(
        {
            "timestamp": drift_points["date"],
            "medicine_code": drift_points.get("drug_class", "All"),
            "drift_detected": 1,
            "action_taken": "Weight update pending (offline run)",
        }
    )
    drift_events.to_csv(DRIFT_EVENTS_PATH, index=False)


def _write_metrics(
    predictions: pd.DataFrame,
    history: pd.DataFrame,
    smoothing_window: int,
    regime_map: dict[tuple[str, dt.date], str],
) -> None:
    """Write windowed MAE/RMSE/MAPE metrics for each model (raw target)."""
    if predictions.empty or history.empty:
        return

    history = history.copy()
    history["date"] = history["date"].dt.date
    preds = predictions.copy()
    preds["date"] = pd.to_datetime(preds["date"]).dt.date

    merged = history.merge(preds, on=["date", "drug_class"], how="inner")
    if merged.empty:
        return

    window_size = 7
    metrics_rows: list[dict] = []
    smooth_rows: list[dict] = []
    for drug_class, group in merged.groupby("drug_class", sort=False):
        group = group.sort_values("date").reset_index(drop=True)

        # Build a smoothed target for LSTM diagnostic metrics only.
        smooth_target = _smooth_series(group["quantity"].to_numpy(dtype=float), smoothing_window)
        for start_idx in range(0, len(group), window_size):
            window = group.iloc[start_idx : start_idx + window_size]
            if window.empty:
                continue

            window_start = window["date"].iloc[0].isoformat()
            window_end = window["date"].iloc[-1].isoformat()
            regimes = [
                regime_map.get((drug_class, date_value), "stable")
                for date_value in window["date"].tolist()
            ]
            volatile_count = sum(1 for r in regimes if r == "volatile")
            window_regime = "volatile" if volatile_count >= (len(regimes) / 2) else "stable"

            for model_name, col in [
                ("Hybrid", "predicted"),
                ("LSTM", "model_component_lstm"),
                ("XGBoost", "model_component_xgboost"),
            ]:
                (
                    mae,
                    rmse,
                    wape,
                    mape_nonzero,
                    abs_error_sum,
                    abs_actual_sum,
                    mape_sum,
                    nonzero_count,
                    total_count,
                ) = _calc_metrics(
                    window["quantity"], window[col]
                )
                metrics_rows.append(
                    {
                        "window_start": window_start,
                        "window_end": window_end,
                        "MAE": mae,
                        "RMSE": rmse,
                        "WAPE": wape,
                        "MAPE_nonzero": mape_nonzero,
                        "nonzero_count": nonzero_count,
                        "total_count": total_count,
                        "abs_error_sum": abs_error_sum,
                        "abs_actual_sum": abs_actual_sum,
                        "mape_sum": mape_sum,
                        "model_name": model_name,
                        "medicine_code": drug_class,
                        "target_type": "raw",
                        "regime": window_regime,
                    }
                )

            # Diagnostic: LSTM vs smoothed target (not used for final scoring).
            smooth_window = smooth_target[start_idx : start_idx + window_size]
            if len(smooth_window) == len(window):
                (
                    mae,
                    rmse,
                    wape,
                    mape_nonzero,
                    abs_error_sum,
                    abs_actual_sum,
                    mape_sum,
                    nonzero_count,
                    total_count,
                ) = _calc_metrics(
                    pd.Series(smooth_window), window["model_component_lstm"]
                )
                smooth_rows.append(
                    {
                        "window_start": window_start,
                        "window_end": window_end,
                        "MAE": mae,
                        "RMSE": rmse,
                        "WAPE": wape,
                        "MAPE_nonzero": mape_nonzero,
                        "nonzero_count": nonzero_count,
                        "total_count": total_count,
                        "abs_error_sum": abs_error_sum,
                        "abs_actual_sum": abs_actual_sum,
                        "mape_sum": mape_sum,
                        "model_name": "LSTM",
                        "medicine_code": drug_class,
                        "target_type": "smooth",
                        "regime": window_regime,
                    }
                )

    pd.DataFrame(metrics_rows).to_csv(METRICS_PATH, index=False)
    if smooth_rows:
        pd.DataFrame(smooth_rows).to_csv(METRICS_LSTM_SMOOTH_PATH, index=False)


def _calc_metrics(actual, pred):
    actual = pd.Series(actual, dtype="float64")
    pred = pd.Series(pred, dtype="float64")

    # Align indexes so masks match
    actual, pred = actual.align(pred, join="inner")

    err = actual - pred
    abs_err = err.abs()

    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean(err ** 2)))

    abs_error_sum = float(abs_err.sum())
    abs_actual_sum = float(actual.abs().sum())

    if abs_actual_sum > 0:
        wape = float((abs_error_sum / abs_actual_sum) * 100.0)
    else:
        wape = np.nan

    non_zero = actual != 0
    nonzero_count = int(non_zero.sum())
    total_count = int(len(actual))

    if nonzero_count > 0:
        mape_sum = float((abs_err[non_zero] / actual[non_zero].abs()).sum())
        mape_nonzero = float((mape_sum / nonzero_count) * 100.0)
    else:
        mape_sum = 0.0
        mape_nonzero = np.nan

    return (
        mae,
        rmse,
        wape,
        mape_nonzero,
        abs_error_sum,
        abs_actual_sum,
        mape_sum,
        nonzero_count,
        total_count,
    )


def _aggregate_metrics(
    values: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...],
    w_lstm: float,
) -> tuple[float, float, float, float]:
    """Aggregate MAE/RMSE/WAPE/MAPE_nonzero for a given weight across multiple series."""
    actual_all: list[np.ndarray] = []
    pred_all: list[np.ndarray] = []

    for actual, xgb_pred, lstm_pred in values:
        hybrid = (w_lstm * lstm_pred) + ((1.0 - w_lstm) * xgb_pred)
        actual_all.append(actual)
        pred_all.append(hybrid)

    if not actual_all:
        return float("inf"), float("inf"), float("inf"), float("inf")

    actual_concat = np.concatenate(actual_all).astype(float)
    pred_concat = np.concatenate(pred_all).astype(float)

    mae = float(np.mean(np.abs(actual_concat - pred_concat)))
    rmse = float(np.sqrt(np.mean((actual_concat - pred_concat) ** 2)))

    denom = float(np.sum(np.abs(actual_concat)))
    wape = float(np.sum(np.abs(actual_concat - pred_concat)) / max(denom, 1e-9) * 100)
    non_zero = actual_concat != 0
    if non_zero.any():
        mape_nonzero = float(
            np.mean(np.abs((actual_concat[non_zero] - pred_concat[non_zero]) / actual_concat[non_zero])) * 100
        )
    else:
        mape_nonzero = float("inf")

    return mae, rmse, wape, mape_nonzero


def _select_weight_with_guardrails(
    scores: list[tuple[float, float, float, float, float]],
    optimize_metric: str,
    best_mae: float,
    best_rmse: float,
    guardrail_tol: float,
    fallback: float | None = None,
) -> float:
    """Pick a weight optimizing a metric while keeping MAE/RMSE within tolerance."""
    if not scores:
        return fallback if fallback is not None else 0.15

    metric_index = {"mae": 1, "rmse": 2, "wape": 3}[optimize_metric]
    mae_limit = best_mae * (1.0 + guardrail_tol)
    rmse_limit = best_rmse * (1.0 + guardrail_tol)

    guarded = [
        score for score in scores
        if score[1] <= mae_limit and score[2] <= rmse_limit
    ]

    candidates = guarded or scores
    best = min(candidates, key=lambda row: row[metric_index])
    return float(best[0])


def _load_drift_dates() -> set:
    """Return a set of dates where drift was detected."""
    if not DRIFT_POINTS_PATH.exists():
        return set()
    drift_points = pd.read_csv(DRIFT_POINTS_PATH)
    if drift_points.empty or "date" not in drift_points.columns:
        return set()
    return set(pd.to_datetime(drift_points["date"]).dt.date)


def _build_future_predictions(
    group: pd.DataFrame,
    feature_cols: list[str],
    xgb_model: XGBRegressor,
    lstm_model: tf.keras.Model,
    scaler: MinMaxScaler,
    lookback: int,
    horizon_days: int,
    clinical_window: int,
    lstm_smoothing_window: int,
    w_lstm: float,
    w_xgb: float,
    rmse: float,
    regime: str,
) -> list[dict]:
    """Generate forward forecasts using rolling averages for clinical signals."""
    if group.empty:
        return []

    last_date = group["date"].max().date()

    # Initialize rolling buffers for quantities and clinical indicators.
    quantities = deque(group["quantity"].to_list(), maxlen=max(lookback, 30))
    smooth_history = _smooth_series(np.array(group["quantity"].to_list(), dtype=float), lstm_smoothing_window)
    smooth_values = deque(smooth_history.tolist(), maxlen=max(lookback, 30))
    admissions = deque(group.get("admissions_count", pd.Series(dtype=float)).to_list(), maxlen=clinical_window)
    bed_pressure = deque(group.get("bed_pressure", pd.Series(dtype=float)).to_list(), maxlen=clinical_window)
    emergency = deque(group.get("emergency_intensity", pd.Series(dtype=float)).to_list(), maxlen=clinical_window)

    results: list[dict] = []

    for step in range(horizon_days):
        future_date = last_date + pd.Timedelta(days=step + 1)

        # Rolling averages for clinical indicators with fallback to last known value.
        admissions_val = _rolling_average(admissions)
        bed_val = _rolling_average(bed_pressure)
        emergency_val = _rolling_average(emergency)

        if admissions_val is None:
            admissions_val = admissions[-1] if admissions else 0.0
        if bed_val is None:
            bed_val = bed_pressure[-1] if bed_pressure else 0.0
        if emergency_val is None:
            emergency_val = emergency[-1] if emergency else 0.0

        # Temporal and lag features.
        lag_1 = quantities[-1] if quantities else 0.0
        lag_7 = quantities[-7] if len(quantities) >= 7 else lag_1
        lag_30 = quantities[-30] if len(quantities) >= 30 else lag_7
        roll_mean_7 = float(np.mean(list(quantities)[-7:])) if quantities else 0.0
        roll_mean_30 = float(np.mean(list(quantities)[-30:])) if quantities else roll_mean_7
        roll_var_7 = float(np.var(list(quantities)[-7:])) if quantities else 0.0
        roll_var_30 = float(np.var(list(quantities)[-30:])) if quantities else roll_var_7

        feature_row = {
            "dow": future_date.weekday(),
            "month": future_date.month,
            "day": future_date.day,
            "admissions_count": admissions_val,
            "bed_pressure": bed_val,
            "emergency_intensity": emergency_val,
            "lag_1": lag_1,
            "lag_7": lag_7,
            "lag_30": lag_30,
            "roll_mean_7": roll_mean_7,
            "roll_mean_30": roll_mean_30,
            "roll_var_7": roll_var_7,
            "roll_var_30": roll_var_30,
        }

        # Ensure feature ordering matches training.
        xgb_input = np.array([[feature_row.get(col, 0.0) for col in feature_cols]], dtype=float)
        xgb_pred = float(xgb_model.predict(xgb_input)[0])

        if len(smooth_values) >= lookback:
            lstm_window = np.array(list(smooth_values)[-lookback:], dtype=float).reshape(-1, 1)
            lstm_window_scaled = scaler.transform(lstm_window).reshape(1, lookback, 1)
            lstm_pred_scaled = lstm_model.predict(lstm_window_scaled, verbose=0).flatten()[0]
            lstm_pred = float(scaler.inverse_transform([[lstm_pred_scaled]])[0][0])
        else:
            lstm_pred = xgb_pred

        hybrid_pred = (w_lstm * lstm_pred) + (w_xgb * xgb_pred)

        results.append(
            {
                "date": future_date.isoformat(),
                "drug_class": group["drug_class"].iloc[0],
                "regime": regime,
                "predicted": float(hybrid_pred),
                "lower": float(hybrid_pred - rmse),
                "upper": float(hybrid_pred + rmse),
                "model_component_lstm": float(lstm_pred),
                "model_component_xgboost": float(xgb_pred),
                "ensemble_weight_lstm": w_lstm,
                "ensemble_weight_xgboost": w_xgb,
            }
        )

        # Update rolling buffers with generated values.
        quantities.append(hybrid_pred)
        smooth_values.append(float(np.mean(list(quantities)[-lstm_smoothing_window:])))
        admissions.append(admissions_val)
        bed_pressure.append(bed_val)
        emergency.append(emergency_val)

    return results


def _rolling_average(values: deque) -> float | None:
    """Compute a rolling mean for a deque of values."""
    if not values:
        return None
    return float(np.mean(list(values)))


def _smooth_series(values: np.ndarray, window: int) -> np.ndarray:
    """Return a rolling-mean smoothed series (min_periods=1)."""
    if window <= 1:
        return values.astype(float)
    return pd.Series(values).rolling(window=window, min_periods=1).mean().to_numpy(dtype=float)


if __name__ == "__main__":
    main()
