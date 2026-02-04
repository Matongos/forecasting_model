# Data Processing Pipeline
import pandas as pd
import numpy as np
import os
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================
class Config:
    RAW_DIR = Path("data/raw")
    PROCESSED_DIR = Path("data/processed")
    
    # Dataset Paths
    PHARMA_SALES_PATH = RAW_DIR / "pharama sales data"  # Folder
    HOSPITAL_SC_PATH = RAW_DIR / "hospital Supply Chain"
    BANGLADESH_MEDS_PATH = RAW_DIR / "assorted medicine dataset for bangladesh"
    MEDS_250K_PATH = RAW_DIR / "250k medicine usage"

    # Forecasting Params
    TARGET_COL = 'quantity'
    DATE_COL = 'date'
    FORECAST_HORIZON = 7
    LAG_FEATURES = [1, 7, 30]
    WINDOW_SIZES = [7, 30]

# Ensure directories exist
os.makedirs(Config.PROCESSED_DIR, exist_ok=True)

# ==========================================
# 2. DATA LOADING FUNCTIONS
# ==========================================

def load_pharma_sales():
    """
    Loads and standardizes the Pharma Sales Data (Time Series)
    """
    print("Loading Pharma Sales Data...")
    
    # Identify the correct CSV file inside the folder
    # Assuming standard Kaggle download structure, usually 'salesdaily.csv' or similar
    # We will search for any CSV in the folder
    files = list(Config.PHARMA_SALES_PATH.glob("*.csv"))
    if not files:
        # Fallback if file structure is different or renamed
        raise FileNotFoundError("No CSV found in Pharma Sales folder. Please check extraction.")
    
    df = pd.read_csv(files[0])
    
    # Standardize Column Names
    # Expected columns: datum, M01AB, M01AE, N02BA, N02BE, N05B, N05C, R03, R06
    df.columns = [c.lower() for c in df.columns]
    df.rename(columns={'datum': 'date'}, inplace=True)
    
    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Melt from Wide to Long format (Best for ML)
    # Current: Date | Drug A | Drug B
    # Goal: Date | Drug | Quantity
    df_long = df.melt(id_vars=['date'], var_name='drug_class', value_name='quantity')
    
    print(f"Sales Data Loaded: {df_long.shape[0]} records")
    return df_long

def load_medicine_attributes():
    """
    Loads and merges the Bangladesh & 250k datasets for enrichment
    """
    print("Loading Medicine Attributes...")
    
    # Load Bangladesh Data (Context: Prices, Generics)
    bd_files = list(Config.BANGLADESH_MEDS_PATH.glob("*.csv"))
    if bd_files:
        df_bd = pd.read_csv(bd_files[0])
        # Keep relevant cols: name, price, generic
        df_bd = df_bd[['brand name', 'price', 'generic']].rename(
            columns={'brand name': 'drug_name', 'price': 'avg_price', 'generic': 'generic_name'}
        )
    else:
        df_bd = pd.DataFrame() # Empty fallback
        
    # Load 250k Data (Context: Classes, Side Effects)
    k250_files = list(Config.MEDS_250K_PATH.glob("*.csv"))
    if k250_files:
        df_250k = pd.read_csv(k250_files[0])
        # Keep relevant cols
        df_250k = df_250k[['Drug_Name', 'Side_Effects', 'Therapeutic_Class']].rename(
            columns={'Drug_Name': 'drug_name', 'Side_Effects': 'side_effects', 'Therapeutic_Class': 'therapeutic_class'}
        )
    else:
        df_250k = pd.DataFrame()

    return df_bd, df_250k

def load_hospital_context():
    """
    Loads Hospital Supply Chain data for operational context
    """
    print("Loading Hospital Supply Chain Data...")
    hsc_files = list(Config.HOSPITAL_SC_PATH.glob("*.csv"))
    if not hsc_files:
        return None
    
    df_hsc = pd.read_csv(hsc_files[0])
    # We use this to derive simple demand coefficients if needed
    # Or just merge directly if there's a common key
    return df_hsc

# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

def engineer_features(df):
    """
    Creates temporal, lag, and rolling features for forecasting
    """
    print("Engineering Features...")
    
    df = df.sort_values(by=['drug_class', 'date'])
    
    # 1. Temporal Features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # 2. Lag Features (Past values)
    for lag in Config.LAG_FEATURES:
        df[f'lag_{lag}'] = df.groupby('drug_class')[Config.TARGET_COL].shift(lag)
        
    # 3. Rolling Statistics (Trends)
    for window in Config.WINDOW_SIZES:
        df[f'rolling_mean_{window}'] = df.groupby('drug_class')[Config.TARGET_COL].transform(
            lambda x: x.rolling(window=window).mean()
        )
        df[f'rolling_std_{window}'] = df.groupby('drug_class')[Config.TARGET_COL].transform(
            lambda x: x.rolling(window=window).std()
        )
        
    # 4. Clinical Context Injection (As per Guide)
    # Since we don't have direct daily admissions in the Sales data,
    # we create a proxy based on 'high demand days' = 'high admission days'
    # This aligns the synthetic clinical signal with observed reality
    
    # Define High Demand Threshold (e.g., 80th percentile)
    threshold = df['quantity'].quantile(0.80)
    
    # Create 'admissions_proxy' (correlated with demand)
    # Add some random noise to make it realistic
    noise = np.random.normal(0, 5, len(df))
    df['admissions_count'] = (df['quantity'] * 1.2 + noise).clip(lower=0).astype(int)
    
    # Create 'outbreak_flag' (sudden spikes)
    df['is_outbreak'] = (df['quantity'] > threshold * 1.5).astype(int)
    
    # Fill NaN from lags
    df = df.dropna()
    
    print(f"Features Created. Final Shape: {df.shape}")
    return df

# ==========================================
# 4. MAIN PIPELINE EXECUTION
# ==========================================

def run_pipeline():
    # 1. Load Data
    sales_df = load_pharma_sales()
    
    # 2. Engineer Features
    processed_df = engineer_features(sales_df)
    
    # 3. Save Final Dataset
    output_path = Config.PROCESSED_DIR / "processed_dataset.csv"
    processed_df.to_csv(output_path, index=False)
    print(f"SUCCESS: Processed dataset saved to {output_path}")

if __name__ == "__main__":
    run_pipeline()
