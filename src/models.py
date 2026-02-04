import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import joblib
import matplotlib.pyplot as plt

# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================
class ModelConfig:
    LSTM_UNITS = 50
    DROPOUT_RATE = 0.2
    EPOCHS = 20
    BATCH_SIZE = 32
    XGB_ESTIMATORS = 100
    XGB_LEARNING_RATE = 0.1
    
# ==========================================
# 2. BASELINE MODELS
# ==========================================

class BaselineXGBoost:
    def __init__(self):
        self.model = XGBRegressor(
            n_estimators=ModelConfig.XGB_ESTIMATORS,
            learning_rate=ModelConfig.XGB_LEARNING_RATE,
            objective='reg:squarederror'
        )
        
    def train(self, X_train, y_train):
        print("Training Baseline XGBoost...")
        self.model.fit(X_train, y_train)
        
    def predict(self, X_test):
        return self.model.predict(X_test)

class BaselineLSTM:
    def __init__(self, input_shape):
        self.model = Sequential([
            LSTM(ModelConfig.LSTM_UNITS, return_sequences=False, input_shape=input_shape),
            Dropout(ModelConfig.DROPOUT_RATE),
            Dense(1)
        ])
        self.model.compile(optimizer='adam', loss='mse')
        
    def train(self, X_train, y_train, X_val, y_val):
        print("Training Baseline LSTM...")
        early_stop = EarlyStopping(monitor='val_loss', patience=5)
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=ModelConfig.EPOCHS,
            batch_size=ModelConfig.BATCH_SIZE,
            callbacks=[early_stop],
            verbose=1
        )
        return history

    def predict(self, X_test):
        return self.model.predict(X_test)

# ==========================================
# 3. HYBRID ENSEMBLE MODEL (Your Core Contribution)
# ==========================================

class HybridEnsemble:
    """
    Weighted Ensemble of LSTM (Temporal) + XGBoost (Tabular/Context)
    Prediction = w1 * LSTM_Pred + w2 * XGB_Pred
    """
    def __init__(self, lstm_model, xgb_model, w1=0.5, w2=0.5):
        self.lstm = lstm_model
        self.xgb = xgb_model
        self.w1 = w1 # Weight for LSTM
        self.w2 = w2 # Weight for XGBoost
        
    def predict(self, X_lstm, X_xgb):
        pred_lstm = self.lstm.predict(X_lstm).flatten()
        pred_xgb = self.xgb.predict(X_xgb)
        
        # Weighted Combination
        final_pred = (self.w1 * pred_lstm) + (self.w2 * pred_xgb)
        return final_pred
    
    def optimize_weights(self, X_val_lstm, X_val_xgb, y_val):
        """
        Simple grid search to find best weights [0.1...0.9]
        """
        print("Optimizing Ensemble Weights...")
        best_mae = float('inf')
        best_w1 = 0.5
        
        pred_lstm = self.lstm.predict(X_val_lstm).flatten()
        pred_xgb = self.xgb.predict(X_val_xgb)
        
        for w in np.arange(0, 1.1, 0.1):
            combined = (w * pred_lstm) + ((1-w) * pred_xgb)
            mae = mean_absolute_error(y_val, combined)
            if mae < best_mae:
                best_mae = mae
                best_w1 = w
                
        self.w1 = best_w1
        self.w2 = 1.0 - best_w1
        print(f"Optimal Weights: LSTM={self.w1:.2f}, XGB={self.w2:.2f}")

# ==========================================
# 4. DATA PREPARATION FOR MODELS
# ==========================================

def prepare_data_for_lstm(df, target_col, lookback=7):
    """
    Converts DataFrame to 3D array for LSTM [Samples, TimeSteps, Features]
    """
    data = df[target_col].values
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback])
    
    X = np.array(X)
    y = np.array(y)
    
    # Reshape for LSTM [Samples, TimeSteps, 1]
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y

if __name__ == "__main__":
    print("Models module ready.")
