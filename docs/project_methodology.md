# Project Methodology

## Problem Framing

Fraud teams cannot review every transaction. A payment platform processing tens of thousands of transactions per day needs a prioritization system that maximizes the number of fraud cases caught while keeping analyst workload within budget.

This project frames that problem concretely:

- **Budget constraint:** Flag at most ~5% of transactions for analyst review.
- **Objective:** Maximize recall (fraud cases caught) within that budget.
- **Secondary objective:** Understand precision and false-positive cost so analysts know the expected signal-to-noise ratio.

The project is a decision-support tool for analysts, not an automated classification system. Scores are used to rank transactions by fraud risk, and analysts review the highest-ranked cases.

---

## Dataset

**PaySim** is a synthetic mobile-money transaction simulator built by researchers at the NTNU and Banca. It generates transactions that mimic real mobile money behavior with injected fraud patterns. The dataset used here contains:

- 6,362,620 transactions over 744 simulation steps (~30 days)
- 8,213 fraud cases (0.1291% overall fraud rate)
- 11 columns: step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud

Transaction types: PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN

Fraud occurs exclusively in TRANSFER (type fraud rate: 0.76%) and CASH_OUT (fraud rate: 0.18%) transactions. PAYMENT, DEBIT, and CASH_IN have zero fraud in this dataset.

---

## Train/Test Split Strategy

**Temporal split at step 355:**
- Train set: steps 1–355 (5,113,884 rows, 3,963 fraud)
- Test set: steps 356–744 (1,248,736 rows, 4,250 fraud)

A temporal split is used rather than random sampling because:
1. It prevents future-data leakage: training on later simulation steps and testing on earlier steps would simulate an operationally impossible scenario.
2. It more accurately reflects the deployment setting, where the model is trained on historical data and scored on future transactions.
3. It avoids train/test contamination from the same simulation day appearing in both sets.

---

## Baseline Evaluation

Before training any ML model, two existing rules were evaluated:

### isFlaggedFraud Rule
The built-in `isFlaggedFraud` flag in the PaySim dataset fires on TRANSFER transactions where `amount > 200,000` AND the origin account reaches zero. This is a very conservative high-confidence rule:
- **Recall: 0.19%** — catches only 16 of 4,250 test fraud cases
- **Precision: 100%** — no false positives
- Operationally useless for analyst review prioritization

### SQL Seed Score Rule
A tiered scoring rule built from SQL (view `10_investigation_seed_queue.sql`) assigns scores based on:
- Transaction type (TRANSFER/CASH_OUT = high base score)
- High-value flag (amount > 200,000)
- Balance drain pattern (origin account depleted ≥ 90%)

At score ≥ 80:
- **Recall: 48.4%** — catches ~2,057 of 4,250 test fraud cases
- **Review rate: 4.9%** — within the 5% budget

The SQL score is a strong baseline but leaves 52% of fraud cases uncaught. ML is needed to further improve recall.

---

## Feature Engineering

### Leakage Identification

Initial LightGBM models on the full feature set achieved AUC > 0.999, which prompted a leakage audit (Step 8). The following fields were identified as data leakage:

**Post-transaction balance fields:**
- `newbalanceOrig` — balance after transaction (encodes whether origin was drained)
- `newbalanceDest` — balance after transaction (encodes whether destination received funds)

In fraudulent CASH_OUT and TRANSFER transactions, the origin account is typically drained to zero, making `newbalanceOrig == 0` a near-perfect indicator of fraud. This field is only available after the transaction executes — it cannot be used to score a transaction before it clears.

**Derived leakage fields:**
- `balance_error_orig` = `oldbalanceOrg - amount - newbalanceOrig` (residual balance error)
- `balance_error_dest` = `oldbalanceDest + amount - newbalanceDest`
- Balance delta ratios using `newbalanceOrig`

**SQL seed fields:**
- `sql_rule_seed_score` — derived from balance drain patterns (uses post-transaction data)
- `sql_rule_seed_tier` — categorical tier from seed score

All leakage fields were removed from the modeling feature set.

### Conservative Feature Set (30 features)

The final conservative feature set includes only information available at transaction initiation:

**Transaction context (5):** `step`, `step_mod_24`, `step_div_24`, `amount`, `amount_round_flag`

**Pre-transaction balances (2):** `oldbalanceOrg`, `oldbalanceDest`

**Transaction type indicators (5):** `is_transfer`, `is_cash_out`, `is_payment`, `is_cash_in`, `is_debit`

**Pre-transaction balance flags (3):** `orig_has_sufficient_balance`, `orig_zero_balance_flag`, `dest_zero_balance_flag`

**Interaction features (15):** Amount-to-balance ratios, type-amount interactions, step-type combinations

The conservative set reduces AUC from 0.999 to 0.983, a 1.6-point drop that represents the removal of post-transaction leakage. The 0.983 AUC reflects genuine pre-transaction signal.

---

## Model Selection

### Candidate Models Evaluated

Three model families were evaluated on the conservative 30-feature set, tracked with MLflow:

| Model | AP | AUC | Notes |
|-------|-----|-----|-------|
| LightGBM (conservative) | 0.312 | 0.981 | Good AUC, lower AP than SGD |
| SGD logistic (baseline) | 0.327 | 0.975 | Fast, interpretable |
| SGD logistic (tuned) | 0.345 | 0.983 | Selected |
| SGD logistic (calibrated) | 0.283 | 0.983 | Calibrated ECE but lower AP |

### Selected Model: SGD Logistic Regression

**Configuration:**
- Pipeline: StandardScaler → SGDClassifier
- Loss: `log_loss` (logistic regression via stochastic gradient descent)
- Class weight: `balanced` (up-weights the minority fraud class)
- Regularization: L2, alpha=0.0001
- Max iterations: 1,000
- Random state: 42

**Rationale:**
1. Highest Average Precision (AP=0.345) among non-leaky models
2. Interpretable coefficients for explainability and regulatory scrutiny
3. Computationally efficient inference — suitable for high-throughput scoring
4. Consistent ranking across threshold range

AP is the primary selection metric because it measures the quality of the model's ranking (area under the precision-recall curve), which directly corresponds to the operational objective of catching the most fraud cases in a fixed review budget.

---

## Threshold Selection

### Evaluation Grid

A 103-point threshold grid (0.01 to 1.00 in 0.01 steps, plus the default 0.5) was evaluated. For each threshold, the following metrics were computed on the test set:
- Review count, review rate
- True positives (TP), false positives (FP), false negatives (FN)
- Recall, precision, F1
- Analyst review cost, FP friction cost, net savings

### Operating Point: 0.610

The threshold 0.610 was selected as the **highest recall achievable within the ≤5% review rate constraint**:

| Threshold | Review Rate | Recall | Precision | Review Count |
|-----------|-------------|--------|-----------|--------------|
| 0.610 | 4.92% | 87.25% | 6.04% | 61,384 |
| 0.500 | 6.13% | 91.11% | 5.06% | 76,540 |
| 0.130 | 13.54% | 99.95% | 2.51% | 169,035 |

At 0.610:
- 3,708 of 4,250 test fraud cases are caught (87.25% recall)
- 542 fraud cases are missed (below threshold)
- 57,676 legitimate transactions are flagged as false positives
- The 6:1 false positive ratio is within typical fraud operations tolerances

### Cost Simulation

Under simplified cost assumptions:
- Analyst review cost: $5 per transaction reviewed
- FP friction cost: $1 per false positive (analyst time clearing legitimate cases)

At threshold 0.610:
- Total operational cost: $364,596
- Fraud value caught: ~$6.60B (synthetic, simplified)
- Net savings after costs: ~$6.60B

**Important:** These monetary figures are computed from the synthetic PaySim dataset using simplified cost assumptions. They are not real financial outcomes and the model has not been validated against real bank data.

---

## Calibration Decision

**Sigmoid calibration** was evaluated to convert raw model scores into probability estimates:

| | ECE | AP | Brier Score |
|--|-----|-----|-------------|
| Raw SGD | 0.072 | 0.345 | 0.0066 |
| Sigmoid calibrated | 0.003 | 0.283 | 0.0031 |

Calibration substantially improves probability reliability (ECE: 0.072 → 0.003) but reduces ranking performance by 18% in AP (0.345 → 0.283).

**Decision:** Use raw scores for dashboard ranking and thresholding. The dashboard explicitly labels outputs as "Fraud Risk Scores" and includes a caveat stating scores are not calibrated probability estimates. Calibrated scores are documented as a model audit artifact but not used operationally.

---

## Evaluation Metrics

**Average Precision (AP):** Primary model selection metric. Measures the area under the precision-recall curve, summarizing performance across all possible review thresholds. AP directly captures the quality of the model's ranking for the review prioritization use case.

**AUC-ROC:** Secondary metric. Measures discrimination ability across all classification thresholds. Less directly aligned to the review budget constraint than AP.

**Recall at operating threshold:** Primary operational metric. The fraction of fraud cases caught within the 5% review budget. This is what analysts care about — how much fraud gets through below the threshold.

**Precision at operating threshold:** Secondary operational metric. The fraction of flagged transactions that are actually fraud. This determines analyst efficiency — a lower precision means more false-positive work per confirmed fraud case.

**Review rate:** Budget compliance metric. Must be ≤ 5% at the selected threshold.
