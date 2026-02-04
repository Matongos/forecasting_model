# Hospital Medicine Demand Forecasting - Project Guide

## 1. Project Setup
1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Data Placement:**
   Ensure your downloaded datasets are in:
   - `data/raw/pharama sales data/`
   - `data/raw/hospital Supply Chain/` (Optional enrichment)
   - `data/raw/assorted medicine dataset for bangladesh/`

## 2. Execution Order
Run the Jupyter notebooks in order:

1. **`01_data_preparation.ipynb`**
   - Loads raw data
   - Generates synthetic clinical signals (admissions proxy)
   - Creates features (lags, rolling stats)
   - output: `data/processed/processed_dataset.csv`

2. **`02_baseline_models.ipynb`**
   - Trains XGBoost (Static)
   - Trains LSTM (Static)
   - Evaluates baseline performance

3. **`03_hybrid_model.ipynb`**
   - Combines LSTM + XGBoost predictions
   - Demonstrates improved accuracy

4. **`04_drift_detection.ipynb`**
   - Simulates streaming data
   - Detects concept drift using ADWIN
   - Visualizes error spikes

5. **`05_evaluation.ipynb`**
   - Final comparison charts
   - Metrics table (MAE, RMSE)

## 3. Key Python Modules (in `src/`)
- `dataprocessing.py`: Heavy lifting for data cleaning
- `models.py`: Class definitions for LSTM, XGBoost, Hybrid
- `drift.py`: ADWIN implementation
- `evaluation.py`: Plotting and metric functions
