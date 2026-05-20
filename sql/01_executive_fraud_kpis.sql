-- Executive-level fraud operations KPIs.
-- Single-row summary of portfolio-wide fraud exposure, existing rule effectiveness,
-- missed fraud losses, and key volume metrics for leadership reporting.
CREATE OR REPLACE VIEW `fintech-fraud-risk-ops.fraud_ops.vw_executive_fraud_kpis` AS
SELECT
  COUNT(*)                                                                                AS total_transactions,
  ROUND(SUM(amount), 2)                                                                  AS total_amount,
  SUM(isFraud)                                                                           AS total_fraud_transactions,
  ROUND(SAFE_DIVIDE(SUM(isFraud), COUNT(*)) * 100, 4)                                   AS fraud_rate_pct,
  ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), 2)                           AS total_fraud_amount,
  ROUND(SAFE_DIVIDE(
    SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), SUM(amount)) * 100, 4)           AS fraud_amount_pct,
  SUM(isFlaggedFraud)                                                                    AS total_flagged_transactions,
  ROUND(SAFE_DIVIDE(SUM(isFlaggedFraud), COUNT(*)) * 100, 6)                            AS flagged_rate_pct,
  SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END)                  AS flagged_fraud_transactions,
  ROUND(SAFE_DIVIDE(
    SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END),
    SUM(isFraud)) * 100, 4)                                                              AS existing_rule_recall_pct,
  SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 0 THEN 1 ELSE 0 END)                  AS missed_fraud_transactions,
  ROUND(SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 0 THEN amount ELSE 0 END), 2)   AS missed_fraud_amount,
  SUM(CASE WHEN isFraud = 0 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END)                  AS false_positive_flags,
  SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END)                  AS true_positive_flags,
  ROUND(AVG(amount), 2)                                                                  AS avg_transaction_amount,
  ROUND(AVG(CASE WHEN isFraud = 1 THEN amount END), 2)                                  AS avg_fraud_amount,
  ROUND(MAX(amount), 2)                                                                  AS max_transaction_amount,
  COUNT(DISTINCT nameOrig)                                                               AS unique_origin_accounts,
  COUNT(DISTINCT nameDest)                                                               AS unique_destination_accounts
FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`;
