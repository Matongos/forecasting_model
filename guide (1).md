[[]p# Project Guide: Context-Aware Hospital Medicine Demand Forecasting

This guide is the **single source of truth** for completing the capstone project titled:

**Context-Aware Hospital Medicine Demand Forecasting**

It provides a clear, step-by-step roadmap from project setup to final dissertation submission. If you follow this guide **from start to finish**, you will complete **the entire project successfully**.

---

## 1. Project Definition (Read Once)

### What You Are Building
A **prototype (proof-of-concept)** adaptive forecasting system that:
- Predicts hospital medicine demand
- Uses **context-aware data** (clinical + temporal)
- Applies a **hybrid LSTM + XGBoost model**
- Detects demand changes using **ADWIN (concept drift detection)**
- Adapts predictions when demand patterns change

> ⚠️ This is **not** a production hospital system. It is an academic prototype that demonstrates feasibility, accuracy, and adaptiveness.

---

## 2. Mandatory Project Rules (Do Not Break These)

1. Every technical component must support a **research objective**
2. Always compare results against **baseline models**
3. Preserve **time-series order** (no data leakage)
4. Simplicity > complexity (marks come from correctness, not size)
5. If it cannot be explained in **Chapters 4–6**, do not build it

---

## 3. Project Folder Structure (Phase 0)

Create the following structure at the beginning:

```
hospital_medicine_forecasting/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_baseline_models.ipynb
│   ├── 03_hybrid_model.ipynb
│   ├── 04_drift_detection.ipynb
│   └── 05_evaluation.ipynb
│
├── src/
│   ├── data_processing.py
│   ├── models.py
│   ├── drift.py
│   └── evaluation.py
│
├── dashboard/
│   └── app.py
│
└── README.md
```

This structure directly supports **Chapter 4 (Implementation)**.

---

## 4. Phase 1: Data Preparation

### Goal
Produce a **clean, merged, time-ordered dataset** for forecasting.

### Tasks
- Load pharmaceutical sales data
- Load medicine attributes data
- Generate **synthetic clinical indicators**:
  - Admission rate
  - Bed occupancy
  - Emergency intensity flag
- Merge all datasets
- Clean data (missing values, duplicates)
- Feature engineering:
  - Temporal features (day, month, week)
  - Lag features (1, 7, 30)
  - Rolling statistics (7, 14, 30 days)
  - Clinical indicators
- Chronological split:
  - 70% training
  - 15% validation
  - 15% testing

### Outputs
- `processed_dataset.csv`
- Feature list table
- Sample dataset preview

---

## 5. Phase 2: Baseline Models

### Goal
Establish **comparison benchmarks**.

### Models
- ARIMA
- Single LSTM
- Single XGBoost

### Evaluation
- Walk-forward (rolling window) validation
- Metrics:
  - MAE
  - RMSE
  - MAPE

### Outputs
- Baseline performance comparison table

---

## 6. Phase 3: Hybrid Forecasting Model (Core Contribution)

### Goal
Improve forecasting accuracy using a **context-aware hybrid approach**.

### Tasks
- Train LSTM on sequential demand data
- Train XGBoost on tabular + clinical features
- Combine predictions using weighted ensemble:

```
Final Prediction = w1 × LSTM + w2 × XGBoost
```

### Outputs
- Hybrid model performance table
- Forecast plots
- Evidence that hybrid model outperforms baselines

---

## 7. Phase 4: Concept Drift Detection

### Goal
Demonstrate **intelligent adaptation**.

### Tasks
- Monitor forecasting errors
- Apply **ADWIN** drift detection
- Inject synthetic drift scenarios:
  - Sudden admission surge
  - Outbreak period

### Outputs
- Drift detection timeline
- Error spike visualisations

---

## 8. Phase 5: Adaptive Learning

### Goal
Show difference between **static vs adaptive models**.

### Tasks
- Maintain a static (non-updating) model
- Enable adaptive updates when drift is detected
- Compare performance during drift periods

### Outputs
- Static vs adaptive error comparison
- Performance tables during drift

---

## 9. Phase 6: Prototype Visualisation

### Goal
Make model behaviour **visible and interpretable**.

### Required Visuals
- Actual vs predicted demand
- Error over time
- Drift event markers
- Metrics table

### Tools
- Streamlit **or** matplotlib (either is acceptable)

---

## 10. Phase 7: Evaluation & Analysis

### Goal
Answer all research objectives clearly.

### Tasks
- Compare all models (baselines + hybrid)
- Discuss why hybrid and adaptive models perform better
- Conduct statistical significance testing (paired t-test, α = 0.05)

---

## 11. Phase 8: Dissertation Completion

### Chapter Mapping

**Chapter 4 – Implementation**
- System architecture
- Data pipeline
- Model implementation
- Drift detection
- Prototype interface

**Chapter 5 – Results & Discussion**
- Performance tables
- Graphs
- Adaptive vs static comparison

**Chapter 6 – Conclusion**
- Objectives achieved
- Contributions
- Limitations
- Future work

---

## 12. Project Completion Checklist

You are finished when all are true:

- [ ] Data pipeline works
- [ ] Baseline models implemented
- [ ] Hybrid model outperforms baselines
- [ ] Drift is detected correctly
- [ ] Model adapts during drift
- [ ] Results are visualised
- [ ] Chapters 4–6 are written

---

## 13. Final Assurance

✅ **Yes — following this guide is sufficient to complete the entire project**, both technically and academically.

If every phase in this guide is completed, your capstone will:
- Meet all stated objectives
- Be defensible to examiners
- Clearly demonstrate originality and technical competence

---

*End of GUIDE.md*

