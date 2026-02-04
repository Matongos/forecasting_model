import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

# ==========================================
# 1. METRICS CALCULATION
# ==========================================

def calculate_metrics(y_true, y_pred, model_name="Model"):
    """
    Calculates MAE, RMSE, MAPE
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred)
    
    metrics = {
        "Model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 4)
    }
    
    print(f"[{model_name}] MAE: {mae:.4f} | RMSE: {rmse:.4f} | MAPE: {mape:.4f}")
    return metrics

# ==========================================
# 2. VISUALIZATION FUNCTIONS
# ==========================================

def plot_forecast_vs_actual(y_true, y_pred, title="Forecast vs Actual"):
    """
    Line plot of Actual vs Predicted
    """
    plt.figure(figsize=(12, 6))
    plt.plot(y_true, label='Actual Demand', color='black', alpha=0.7)
    plt.plot(y_pred, label='Predicted Demand', color='blue', linestyle='--')
    plt.title(title)
    plt.xlabel("Time Step")
    plt.ylabel("Demand Quantity")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_error_distribution(y_true, y_pred):
    """
    Histogram of errors
    """
    errors = y_true - y_pred
    plt.figure(figsize=(10, 5))
    sns.histplot(errors, kde=True, color='purple')
    plt.title("Prediction Error Distribution")
    plt.xlabel("Error (Actual - Predicted)")
    plt.show()

def compare_models_plot(metrics_list):
    """
    Bar chart comparing models
    """
    df = pd.DataFrame(metrics_list)
    df_melt = df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_melt, x='Metric', y='Score', hue='Model')
    plt.title("Model Performance Comparison")
    plt.show()
