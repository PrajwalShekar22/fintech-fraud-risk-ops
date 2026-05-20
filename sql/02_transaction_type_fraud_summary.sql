-- Fraud performance and monetary loss broken down by transaction type.
-- Identifies which transaction channels carry the highest fraud risk and volume.
CREATE OR REPLACE VIEW `fintech-fraud-risk-ops.fraud_ops.vw_transaction_type_fraud_summary` AS
WITH base AS (
  SELECT
    type,
    amount,
    isFraud,
    isFlaggedFraud
  FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`
),
agg AS (
  SELECT
    type                                                                              AS transaction_type,
    COUNT(*)                                                                          AS transaction_count,
    SUM(amount)                                                                       AS total_amount,
    SUM(isFraud)                                                                      AS fraud_count,
    SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END)                                AS fraud_amount,
    AVG(amount)                                                                       AS avg_amount,
    AVG(CASE WHEN isFraud = 1 THEN amount END)                                       AS avg_fraud_amount,
    SUM(isFlaggedFraud)                                                               AS flagged_count,
    SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END)             AS flagged_fraud_count
  FROM base
  GROUP BY type
)
SELECT
  transaction_type,
  transaction_count,
  ROUND(SAFE_DIVIDE(transaction_count, SUM(transaction_count) OVER()) * 100, 4)     AS transaction_pct,
  ROUND(total_amount, 2)                                                              AS total_amount,
  ROUND(SAFE_DIVIDE(total_amount, SUM(total_amount) OVER()) * 100, 4)               AS amount_pct,
  fraud_count,
  ROUND(SAFE_DIVIDE(fraud_count, transaction_count) * 100, 4)                       AS fraud_rate_pct,
  ROUND(fraud_amount, 2)                                                              AS fraud_amount,
  ROUND(SAFE_DIVIDE(fraud_amount, total_amount) * 100, 4)                           AS fraud_amount_pct_within_type,
  ROUND(avg_amount, 2)                                                                AS avg_amount,
  ROUND(avg_fraud_amount, 2)                                                          AS avg_fraud_amount,
  flagged_count,
  flagged_fraud_count,
  ROUND(SAFE_DIVIDE(flagged_fraud_count, NULLIF(fraud_count, 0)) * 100, 4)          AS rule_recall_pct
FROM agg
ORDER BY fraud_count DESC, transaction_count DESC;
