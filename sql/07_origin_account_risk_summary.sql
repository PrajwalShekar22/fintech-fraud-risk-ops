-- Origin account-level fraud risk summary for detecting repeat offender accounts.
-- Surfaces accounts with elevated fraud activity, high transaction volumes, or balance drain patterns.
CREATE OR REPLACE VIEW `fintech-fraud-risk-ops.fraud_ops.vw_origin_account_risk_summary` AS
WITH account_stats AS (
  SELECT
    nameOrig                                                                            AS origin_account,
    COUNT(*)                                                                            AS total_transactions,
    ROUND(SUM(amount), 2)                                                               AS total_amount,
    SUM(isFraud)                                                                        AS fraud_transactions,
    ROUND(SAFE_DIVIDE(SUM(isFraud), COUNT(*)) * 100, 4)                                AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), 2)                        AS fraud_amount,
    SUM(isFlaggedFraud)                                                                 AS flagged_transactions,
    COUNT(DISTINCT nameDest)                                                            AS unique_destination_accounts,
    SUM(CASE WHEN type = 'TRANSFER' THEN 1 ELSE 0 END)                                 AS transfer_count,
    SUM(CASE WHEN type = 'CASH_OUT' THEN 1 ELSE 0 END)                                 AS cashout_count,
    ROUND(MAX(amount), 2)                                                               AS max_transaction_amount,
    ROUND(AVG(amount), 2)                                                               AS avg_transaction_amount,
    SUM(CASE WHEN oldbalanceOrg > 0 AND newbalanceOrig = 0 THEN 1 ELSE 0 END)          AS balance_drained_count
  FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`
  GROUP BY nameOrig
)
SELECT
  origin_account,
  total_transactions,
  total_amount,
  fraud_transactions,
  fraud_rate_pct,
  fraud_amount,
  flagged_transactions,
  unique_destination_accounts,
  transfer_count,
  cashout_count,
  max_transaction_amount,
  avg_transaction_amount,
  balance_drained_count,
  CASE
    WHEN fraud_transactions >= 2 OR fraud_amount >= 1000000  THEN 'Critical'
    WHEN fraud_transactions = 1  OR total_amount >= 500000   THEN 'High'
    WHEN total_transactions >= 5 OR total_amount >= 100000   THEN 'Medium'
    ELSE 'Low'
  END AS account_risk_tier
FROM account_stats
WHERE
  fraud_transactions > 0
  OR total_amount >= 100000
  OR total_transactions >= 5;
