# Model Limitations and Caveats

This document describes the known limitations of the fraud risk scoring model, the dashboard, and the broader project. These limitations must be understood before drawing any conclusions from the metrics or using this work as a template for real-world fraud systems.

---

## 1. Synthetic Dataset

**The most important limitation:** All data is from the **PaySim synthetic mobile-money simulator**. PaySim generates transaction patterns that mimic real mobile money behavior with artificially injected fraud, but it is not real bank or payment system data.

Implications:
- Fraud patterns in PaySim may not reflect actual fraud strategies used against real payment systems.
- The fraud rate (0.13%) and transaction mix may not match real-world distributions.
- Model performance metrics (AP=0.345, AUC=0.983, Recall=87.25%) are specific to the PaySim test split and cannot be extrapolated to any real system.
- The "$6.60B fraud value caught" figure is computed from synthetic transaction amounts under simplified cost assumptions. It does not represent a real financial outcome.

---

## 2. Not Production-Validated

This model has not been:
- Validated against real transaction data from any bank, payment processor, or financial institution
- Tested under real-world data distribution shifts (concept drift, seasonal patterns, attacker adaptation)
- Evaluated against regulatory requirements for fraud scoring models (e.g., SR 11-7 model risk management guidelines, EBA fraud reporting requirements)
- Reviewed by compliance, legal, or risk management teams

It is a portfolio demonstration of analytical methodology, not a deployable production system.

---

## 3. Score Interpretation

**Raw model outputs are fraud risk scores used for ranking, not calibrated probability estimates.**

The SGD logistic regression's `predict_proba()` output is monotonically related to the log-odds of fraud, but:
- The scores are not well-calibrated to true probability estimates (ECE = 0.072)
- A score of 0.8 does not mean "80% probability of fraud"
- Scores should be interpreted as relative ranks: a transaction with score 0.9 is ranked higher risk than one with score 0.5, but the absolute values are not directly interpretable as probabilities

If probability estimates are needed, sigmoid calibration is available (see `src/12_calibration_audit.py`) but reduces ranking performance from AP=0.345 to AP=0.283.

---

## 4. Simplified Cost Model

The cost and savings figures use the following simplified assumptions:
- Analyst review cost: $5 per transaction reviewed (constant)
- FP friction cost: $1 per false positive (constant)
- Fraud value recovery: 100% (all flagged fraud is recovered)

These assumptions do not reflect real operational costs, which vary by:
- Analyst seniority and labor market
- Transaction complexity and required investigation depth
- Recovery rates (many fraud cases result in partial or zero recovery)
- Chargebacks, regulatory costs, and reputational costs not modeled here

The simplified model is suitable for illustrating operational tradeoffs at different review thresholds, but actual ROI calculations would require organization-specific cost inputs.

---

## 5. Temporal Scope and Drift

The PaySim simulation covers 744 steps (~30 days). The temporal train/test split mirrors a real deployment scenario (train on history, score on future), but:
- The 30-day window is too short to capture seasonal fraud patterns
- PaySim fraud patterns are fixed by the simulation design — a real model would face adaptive fraud strategies that change in response to detection
- No drift monitoring was implemented: feature distribution shifts and score distribution shifts between the training and deployment periods were not modeled

---

## 6. Conservative Feature Set Tradeoffs

The 30-feature conservative set excludes all post-transaction balance fields to prevent data leakage. This is operationally correct but introduces limitations:

- **Information loss:** Post-transaction balances are available in transaction records after settlement. A real fraud system might incorporate velocity features, account history, and network features that are pre-transaction and non-leaky. This model uses only single-transaction features.
- **No velocity features:** Transaction frequency, account-level fraud history, and network graph features (e.g., shared destination accounts) are not included. These are among the strongest real-world fraud signals.
- **No device/channel features:** IP address, device fingerprint, geolocation, and channel (mobile vs. web) are not present in PaySim and are excluded.

A more complete feature set would likely improve recall substantially, but those features are not available in the PaySim dataset.

---

## 7. Class Imbalance Handling

The SGD model uses `class_weight='balanced'`, which applies inverse-frequency weights during training. This improves recall at the cost of precision (more false positives). The resulting 6:1 FP ratio (57,676 FP vs 3,708 TP at threshold 0.610) is operationally acceptable in many fraud contexts but:

- Requires an analyst team capable of handling a 6:1 noise-to-signal ratio
- May generate unnecessary friction for legitimate customers whose transactions are flagged
- Has not been evaluated for disparate impact on specific customer segments

---

## 8. No Fairness or Regulatory Validation

No analysis of disparate impact has been performed. Specifically:
- No demographic, geographic, or account-type subgroup analysis was conducted
- The model was not tested for differential false positive rates across customer segments
- No regulatory fairness metrics (e.g., equal opportunity, demographic parity) were computed

In a real deployment, fairness analysis would be required before use. Customer segments with systematically higher false positive rates could face unjustified friction, which has both regulatory (Equal Credit Opportunity Act, fair lending regulations) and reputational implications.

---

## 9. BigQuery Dependency for Full Pipeline

The full pipeline (Steps 1–13) requires Google BigQuery access. The dashboard itself runs from static CSV files and does not require credentials, but:
- Re-running the pipeline requires a GCP project with BigQuery enabled
- The service account key file is not committed and must be separately configured
- SQL views must be re-created in the target BigQuery project

---

## 10. Dashboard is Static

The deployed dashboard reads pre-generated CSV snapshots from `reports/dashboard_assets/`. These files are fixed at the time of the last pipeline run. The dashboard does not:
- Reflect new transactions or updated fraud labels
- Update model scores when the underlying data changes
- Detect or alert on feature drift or score drift

A production system would require automated pipeline refresh, drift monitoring, and model revalidation on a scheduled basis.

---

## Summary

| Limitation | Severity | Mitigation Needed |
|------------|----------|-------------------|
| Synthetic data only | Critical | Real data validation before any deployment |
| No production validation | Critical | Model risk management review, champion/challenger testing |
| Scores not calibrated probabilities | Moderate | Sigmoid calibration available but reduces AP |
| Simplified cost model | Moderate | Organization-specific cost inputs required |
| No velocity/network features | Moderate | Feature expansion on real transaction history |
| No fairness analysis | Moderate | Subgroup analysis required for regulated use |
| Static dashboard | Low | Scheduled pipeline refresh for operational use |
| No drift monitoring | Low | Score distribution monitoring required |

This project is a **portfolio demonstration** of fraud risk analytics methodology. The limitations documented here are intentional disclosures, not defects — they reflect the honest scope of a synthetic-data research project.
