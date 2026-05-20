-- Confusion matrix and performance metrics for the existing isFlaggedFraud rule engine.
-- Quantifies precision, recall, false negative rate, and monetary impact of rule gaps.
CREATE OR REPLACE VIEW `fintech-fraud-risk-ops.fraud_ops.vw_rule_performance_isflagged` AS
SELECT
  COUNT(*)                                                                                AS total_transactions,
  SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END)                  AS true_positives,
  SUM(CASE WHEN isFraud = 0 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END)                  AS false_positives,
  SUM(CASE WHEN isFraud = 0 AND isFlaggedFraud = 0 THEN 1 ELSE 0 END)                  AS true_negatives,
  SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 0 THEN 1 ELSE 0 END)                  AS false_negatives,
  ROUND(SAFE_DIVIDE(
    SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END),
    SUM(isFlaggedFraud)) * 100, 4)                                                       AS precision_pct,
  ROUND(SAFE_DIVIDE(
    SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END),
    SUM(isFraud)) * 100, 4)                                                              AS recall_pct,
  ROUND(SAFE_DIVIDE(
    SUM(CASE WHEN isFraud = 0 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END),
    SUM(CASE WHEN isFraud = 0 THEN 1 ELSE 0 END)) * 100, 6)                            AS false_positive_rate_pct,
  ROUND(SAFE_DIVIDE(
    SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 0 THEN 1 ELSE 0 END),
    SUM(isFraud)) * 100, 4)                                                              AS false_negative_rate_pct,
  SUM(isFlaggedFraud)                                                                    AS flagged_transactions,
  SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 0 THEN 1 ELSE 0 END)                  AS missed_fraud_transactions,
  ROUND(SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 1 THEN amount ELSE 0 END), 2)   AS caught_fraud_amount,
  ROUND(SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 0 THEN amount ELSE 0 END), 2)   AS missed_fraud_amount
FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`;
