from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential
from xgboost import XGBRegressor

# Project root is the parent of the src directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Paths.
PROCESSED_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "processed_dataset.csv"
XGB_MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "hybrid_xgb.json"
LSTM_MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "hybrid_lstm.keras"


def main() -> None:
    """Train XGBoost + LSTM with enhanced features and save updated artifacts."""
    args = _parse_args()

    df = pd.read_csv(PROCESSED_DATASET_PATH, parse_dates=["date"])
    df = df.sort_values(["drug_class", "date"]).reset_index(drop=True)

    df = _add_enhanced_features(df)

    # Time-based split (global).
    split_train = int(len(df) * 0.7)
    split_val = int(len(df) * 0.85)

    train = df.iloc[:split_train]
    val = df.iloc[split_train:split_val]
    test = df.iloc[split_val:]

    # Train XGBoost on tabular features.
    feature_cols = _feature_columns(df.columns)
    xgb = XGBRegressor(
        n_estimators=args.xgb_estimators,
        learning_rate=args.xgb_lr,
        max_depth=args.xgb_max_depth,
        objective="reg:squarederror",
        random_state=42,
    )
    xgb.fit(train[feature_cols], train["quantity"])
    xgb.save_model(str(XGB_MODEL_PATH))

    # Train LSTM on smoothed target sequences to reduce noise.
    df["quantity_smooth"] = df.groupby("drug_class")["quantity"].transform(
        lambda x: x.rolling(args.lstm_smoothing_window, min_periods=1).mean()
    )
    series = df["quantity_smooth"].to_numpy(dtype=float)
    scaler = MinMaxScaler()
    series_scaled = scaler.fit_transform(series.reshape(-1, 1)).reshape(-1)

    X_seq, y_seq = _make_sequences(series_scaled, args.lookback)
    X_seq = X_seq.reshape(X_seq.shape[0], X_seq.shape[1], 1)

    seq_train = int(len(X_seq) * 0.7)
    seq_val = int(len(X_seq) * 0.85)
    X_train, y_train = X_seq[:seq_train], y_seq[:seq_train]
    X_val, y_val = X_seq[seq_train:seq_val], y_seq[seq_train:seq_val]

    lstm = Sequential(
        [
            LSTM(args.lstm_units, return_sequences=False, input_shape=(args.lookback, 1)),
            Dropout(args.dropout),
            Dense(1),
        ]
    )
    lstm.compile(optimizer="adam", loss="mse")
    lstm.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
        verbose=1,
    )
    lstm.save(str(LSTM_MODEL_PATH))

    # Quick sanity check on validation performance.
    val_pred_scaled = lstm.predict(X_val, verbose=0).reshape(-1, 1)
    val_pred = scaler.inverse_transform(val_pred_scaled).reshape(-1)
    y_val_inv = scaler.inverse_transform(y_val.reshape(-1, 1)).reshape(-1)
    mae = mean_absolute_error(y_val_inv, val_pred)
    print(f"LSTM validation MAE: {mae:.3f}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrain XGBoost + LSTM models.")
    parser.add_argument("--lookback", type=int, default=14, help="LSTM lookback window.")
    parser.add_argument(
        "--lstm-smoothing-window",
        type=int,
        default=7,
        help="Rolling mean window for LSTM input smoothing.",
    )
    parser.add_argument("--lstm-units", type=int, default=64, help="LSTM hidden units.")
    parser.add_argument("--dropout", type=float, default=0.2, help="LSTM dropout.")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--xgb-estimators", type=int, default=200, help="XGBoost estimators.")
    parser.add_argument("--xgb-lr", type=float, default=0.05, help="XGBoost learning rate.")
    parser.add_argument("--xgb-max-depth", type=int, default=6, help="XGBoost max depth.")
    return parser.parse_args()


def _add_enhanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag_30 and rolling variance features for accuracy improvements."""
    df = df.copy()

    # Ensure required base columns exist.
    if "lag_30" not in df.columns:
        df["lag_30"] = df.groupby("drug_class")["quantity"].shift(30)
    if "roll_var_7" not in df.columns:
        df["roll_var_7"] = df.groupby("drug_class")["quantity"].transform(lambda x: x.rolling(7).var())
    if "roll_var_30" not in df.columns:
        df["roll_var_30"] = df.groupby("drug_class")["quantity"].transform(lambda x: x.rolling(30).var())

    return df.dropna().reset_index(drop=True)


def _feature_columns(columns: list[str] | pd.Index) -> list[str]:
    drop_cols = {"date", "drug_class", "quantity"}
    return [col for col in columns if col not in drop_cols]


def _make_sequences(series: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for idx in range(len(series) - lookback):
        X.append(series[idx : idx + lookback])
        y.append(series[idx + lookback])
    return np.array(X, dtype=float), np.array(y, dtype=float)


if __name__ == "__main__":
    main()
