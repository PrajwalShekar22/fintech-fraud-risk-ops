# Architecture Overview

## System Design

The FinTech Fraud Risk Operations Intelligence Platform is structured as a linear, auditable pipeline that transforms raw synthetic transaction data into an operational analyst dashboard. Each stage produces committed artifacts that feed the next, and all dashboard-facing data is stored as static CSV files to enable credential-free deployment.

---

## Pipeline Stages

### Stage 1 — Raw Data Ingestion (`src/01_bigquery_upload.py`)

**Input:** PaySim synthetic CSV (6,362,620 rows, 11 columns)  
**Output:** BigQuery table `paysim_raw`

The raw CSV is uploaded to Google BigQuery using the Python BigQuery client library with PyArrow as the serialization layer. The table schema is inferred from the CSV and validated for correct column types before upload.

---

### Stage 2 — Data Quality Audit (`src/02_data_quality_audit.py`)

**Input:** BigQuery `paysim_raw`  
**Output:** `reports/sql_outputs/step6_verification_report.txt`

Checks for null values, data type consistency, fraud rate by transaction type, and range validation on amount and balance fields. The PaySim dataset is clean — no imputation or null handling is required.

Key findings documented:
- Fraud occurs exclusively in TRANSFER and CASH_OUT transaction types
- `isFlaggedFraud` fires on only 16 of 8,213 fraud cases (0.19% recall)
- Balance fields have exact-zero edge cases that become leakage risk signals

---

### Stage 3 — SQL Monitoring Views (`src/03_bigquery_sql_views.py`)

**Input:** BigQuery `paysim_raw`  
**Output:** 11 BigQuery views (materialized results in `reports/sql_outputs/`)

The SQL layer creates operational monitoring views for fraud analysis:

| View | Purpose |
|------|---------|
| `00_bigquery_validation.sql` | Raw table row count and type distribution |
| `01_executive_fraud_kpis.sql` | Aggregate KPIs by simulation step |
| `02_transaction_type_fraud_summary.sql` | TRANSFER / CASH_OUT / CASH_IN breakdown |
| `03_rule_performance_isflagged.sql` | Existing rule recall and precision |
| `04_fraud_loss_by_step.sql` | Fraud amount aggregated by time step |
| `05_high_value_transaction_risk.sql` | Risk profile for high-value transactions |
| `06_balance_drain_patterns.sql` | Origin balance depletion signal |
| `07_origin_account_risk_summary.sql` | Per-origin-account risk summary |
| `08_destination_account_risk_summary.sql` | Per-destination-account risk summary |
| `09_fraud_monitoring_step_view.sql` | Step-level monitoring aggregation |
| `10_investigation_seed_queue.sql` | SQL-rule seed score for prioritization |

The investigation seed queue (view 10) assigns a score 0–100 based on transaction type, high-value flag, and balance drain pattern. Score ≥ 80 recovers 48.4% recall at a 4.9% review rate.

---

### Stage 4 — Class Imbalance Analysis (`src/04_class_imbalance_analysis.py`)

**Input:** BigQuery `paysim_raw`  
**Output:** `reports/figures/class_imbalance_overall.png`, summary CSV

Documents the 0.1291% fraud rate and the type-conditional fraud rates (TRANSFER: 0.76%, CASH_OUT: 0.18%). Establishes the baseline for model class weighting decisions.

---

### Stage 5 — Rule Baseline Evaluation (`src/05_rule_baseline_evaluation.py`)

**Input:** BigQuery `paysim_raw`  
**Output:** `reports/sql_outputs/rule_baseline_metrics.csv`, threshold sensitivity CSV, figures

Evaluates the existing `isFlaggedFraud` binary rule:
- Recall: 0.19% (catches 16 of 8,213 fraud cases)
- Precision: 100% (no false positives)
- Useless for operational prioritization at 5% review budget

Establishes that any ML model must substantially improve on this baseline to be operationally useful.

---

### Stage 6 — Feature Engineering (`src/06_feature_engineering.py`)

**Input:** BigQuery `paysim_raw` → local parquet (not committed)  
**Output:** `data/processed/fraud_model_features.parquet` (not committed), feature list

Constructs the modeling feature set:

**Time features:** step, step_mod_24 (hour-of-day proxy), step_div_24 (day-of-simulation)

**Amount features:** amount (log1p-transformed downstream), amount_round_flag

**Balance features (pre-transaction only):** oldbalanceOrg, oldbalanceDest

**Transaction type indicators:** is_transfer, is_cash_out, is_payment, is_cash_in, is_debit

**Balance-derived flags (pre-transaction):** orig_has_sufficient_balance, orig_zero_balance_flag, dest_zero_balance_flag

**Train/test split:** Temporal split at step ≤ 355 (train) / step > 355 (test). Test set: 1,248,736 rows, 4,250 fraud cases.

---

### Stage 7 — Initial ML Baseline (`src/07_baseline_ml_models.py`)

**Input:** `data/processed/fraud_model_features.parquet` (not committed)  
**Output:** `reports/sql_outputs/baseline_ml_metrics.csv`, figures, `models/` (not committed)

Initial LightGBM and logistic regression models produce near-perfect AUC (>0.999), triggering leakage investigation.

---

### Stage 8 — Leakage Audit (`src/08_ml_leakage_audit.py`)

**Input:** Feature set from Stage 6  
**Output:** `reports/sql_outputs/ml_leakage_audit_*.csv`, leakage audit report

**Leakage identified:**  
Post-transaction balance fields (`newbalanceOrig`, `newbalanceDest`) encode fraud outcomes — fraudulent transactions frequently drain the origin account to zero, making `newbalanceOrig == 0` a near-perfect label. Any model trained with these fields learns the outcome rather than the signal.

Balance error terms (`balance_error_orig`, `balance_error_dest`) derived as `oldbalance - amount - newbalance` are similarly leaking.

The `sql_rule_seed_score` and `sql_rule_seed_tier` fields use post-transaction patterns and are excluded.

**Conservative feature set (30 features):** All post-transaction balance fields, balance error terms, and seed score fields removed. Verified by comparing AUC drop between leaky and conservative sets (0.999 → 0.983).

---

### Stage 9 — Conservative Model Training + MLflow (`src/09_mlflow_conservative_models.py`)

**Input:** Conservative feature set (30 features)  
**Output:** MLflow experiment runs, `models/sgd_logistic_conservative.joblib` (not committed), metrics CSVs

Multiple model configurations tracked via MLflow:
- SGD logistic regression (log_loss, class_weight=balanced, alpha=0.0001, max_iter=1000)
- LightGBM on conservative features
- Calibrated SGD variants

**Selected model:** SGD logistic regression pipeline (StandardScaler + SGDClassifier) based on:
- AP = 0.345, AUC = 0.983
- Consistent ranking behavior across threshold range
- Computationally efficient inference
- Interpretable coefficients for explainability

---

### Stage 10 — Threshold and Cost Simulation (`src/10_threshold_cost_simulation.py`)

**Input:** Saved SGD model, test feature set  
**Output:** `reports/sql_outputs/threshold_cost_simulation.csv`, operating points CSV, figures

103-point threshold grid from 0.0 to 1.0. For each threshold:
- Review count, review rate, recall, precision, F1
- Analyst review cost (simplified: $5/transaction)
- FP friction cost (simplified: $1/FP)
- Net savings vs. no-review baseline

**Operating threshold selected: 0.610**
- Review rate: 4.92% (within ≤5% budget constraint)
- Recall: 87.25% (highest achievable recall within budget)
- Precision: 6.04%
- Review queue: 61,384 transactions

---

### Stage 11 — Explainability (`src/11_model_explainability.py`)

**Input:** Saved SGD model, test feature set  
**Output:** Coefficient importance CSV, permutation importance CSV, SHAP summary (20k-row sample), segment analysis

Top risk-increasing features (by coefficient magnitude):
1. `is_transfer` — TRANSFER type is the dominant fraud signal
2. `is_cash_out` — CASH_OUT is the secondary fraud channel
3. `orig_zero_balance_flag` — origin account starts at zero
4. `amount` — transaction amount (log1p)
5. `step_mod_24` — intra-day timing

Top risk-decreasing features: `is_payment`, `is_cash_in`, `is_debit` (non-fraud transaction types with very low fraud rates).

SHAP summary confirms coefficient importance ordering on a 20,000-row stratified test sample.

---

### Stage 12 — Calibration Audit (`src/12_calibration_audit.py`)

**Input:** Saved SGD model, test feature set  
**Output:** Calibration curves, ECE/Brier comparison, calibrated model artifact

**Finding:**
- Raw SGD scores: ECE = 0.072, AP = 0.345
- Sigmoid-calibrated scores: ECE = 0.003, AP = 0.283

Calibration improves reliability of probability estimates but degrades ranking performance by 18% in AP. Since the dashboard uses scores for ranking and threshold prioritization (not probability estimation), raw scores are used operationally. The calibration analysis is documented as a model audit artifact.

---

### Stage 13 — Dashboard Asset Generation (`src/13_dashboard_data_assets.py`)

**Input:** Model artifacts, threshold simulation outputs, feature importance  
**Output:** 12 committed CSVs in `reports/dashboard_assets/`

Denormalizes all pipeline outputs into flat CSV files optimized for dashboard loading:

| File | Contents |
|------|---------|
| `executive_kpis.csv` | 10-metric KPI row at operating threshold |
| `model_operating_point.csv` | Operating point comparison (rule baseline, SQL seed, ML model) |
| `risk_score_distribution.csv` | Score histogram bins (fraud vs. legitimate) |
| `threshold_tradeoff_curve.csv` | Recall/precision/review_rate at 103 thresholds |
| `review_queue_summary.csv` | Queue volume and rate at operating threshold |
| `fraud_capture_summary.csv` | Fraud caught/missed counts and values |
| `transaction_type_risk_summary.csv` | Risk breakdown by transaction type |
| `feature_importance_top.csv` | Top 15 coefficient + permutation importance features |
| `threshold_segment_summary.csv` | Score band segment metrics |
| `investigation_queue_sample.csv` | 500-row analyst case sample (anonymized) |
| `model_caveats.csv` | Model caveat text for dashboard display |
| `dashboard_data_dictionary.csv` | Column-level data dictionary |

**No BigQuery queries are issued at dashboard runtime.** All data is static CSV.

---

### Stage 14 — Dashboard Validation (`src/14_dashboard_validation.py`)

**Input:** `app.py`, `reports/dashboard_assets/*.csv`  
**Output:** 105-check validation report

Automated validation covering:
- Score wording (confirms "fraud risk score" labeling is used, not calibrated probability language, in app.py and asset CSVs)
- No nameOrig/nameDest in investigation queue CSV
- No references to raw data paths or model artifact paths in app.py
- No attribution to external tools in source files
- py_compile syntax check on app.py
- Review count consistency across all CSV assets
- Operating point label consistency

Result: 105/105 PASS

---

### Stage 15 — Full Metrics Recalculation Audit (`src/15d_full_metrics_recalculation_audit.py`)

Reloads the saved model artifact and test data, recomputes all threshold metrics from scratch via `predict_proba()`, and compares results against every dashboard asset CSV. Confirms:
- `review_count = 61,384` (authoritative)
- All 24 metric comparisons: PASS

---

### Stage 16 — Screenshot QA (`src/16_capture_dashboard_screenshots.py`)

Playwright headless Chromium captures 9 full-page screenshots at 1440×900px. Visual QA checklist confirms label accuracy, metric consistency, and layout correctness across all 7 tabs.

---

## Data Flow Summary

```
BigQuery (raw)
    │
    ├─ SQL views (11 monitoring queries)
    │
    └─ Python pipeline
          │
          ├─ Feature engineering (parquet, not committed)
          ├─ Model training (joblib, not committed)
          ├─ Threshold simulation (source CSVs committed)
          └─ Dashboard asset CSVs (12 files committed)
                    │
                    └─ Dash app.py (reads CSVs only)
                              │
                              └─ Browser (localhost:8050)
```

---

## Design Decisions

**Static CSV deployment:** The dashboard reads pre-generated CSVs rather than querying BigQuery at runtime. This eliminates credential requirements for portfolio viewing and makes the dashboard deterministic and fast.

**Temporal train/test split:** Using step ≤ 355 as the train boundary prevents any form of future-data leakage. A random split would allow test transactions from earlier simulation steps to appear in training, which does not reflect operational deployment.

**Conservative feature set:** Excluding post-transaction balance fields reduces model performance (AUC 0.999 → 0.983) but produces an operationally valid model. A model trained on leaked features would appear high-performing on historical data but would fail in production where post-transaction balances are not yet known at scoring time.

**Review budget constraint:** The 5% review rate constraint is operationally motivated — it approximates a realistic analyst team capacity for a mid-size payment operation. The threshold is selected to maximize recall within this constraint, not to optimize a combined F1 or accuracy metric.
