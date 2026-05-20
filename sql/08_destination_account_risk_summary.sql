-- Destination account fraud concentration and receiving account risk summary.
-- Identifies accounts that repeatedly receive fraudulent transactions or high-value transfers.
CREATE OR REPLACE VIEW `fintech-fraud-risk-ops.fraud_ops.vw_destination_account_risk_summary` AS
WITH dest_stats AS (
  SELECT
    nameDest                                                                             AS destination_account,
    COUNT(*)                                                                             AS total_received_transactions,
    ROUND(SUM(amount), 2)                                                                AS total_received_amount,
    SUM(isFraud)                                                                         AS fraud_received_transactions,
    ROUND(SAFE_DIVIDE(SUM(isFraud), COUNT(*)) * 100, 4)                                 AS fraud_received_rate_pct,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), 2)                         AS fraud_received_amount,
    COUNT(DISTINCT nameOrig)                                                             AS unique_origin_accounts,
    SUM(isFlaggedFraud)                                                                  AS flagged_received_transactions,
    SUM(CASE WHEN type = 'TRANSFER' THEN 1 ELSE 0 END)                                  AS transfer_received_count,
    SUM(CASE WHEN type = 'CASH_OUT' THEN 1 ELSE 0 END)                                  AS cashout_received_count,
    ROUND(MAX(amount), 2)                                                                AS max_received_amount,
    ROUND(AVG(amount), 2)                                                                AS avg_received_amount
  FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`
  GROUP BY nameDest
)
SELECT
  destination_account,
  total_received_transactions,
  total_received_amount,
  fraud_received_transactions,
  fraud_received_rate_pct,
  fraud_received_amount,
  unique_origin_accounts,
  flagged_received_transactions,
  transfer_received_count,
  cashout_received_count,
  max_received_amount,
  avg_received_amount,
  CASE
    WHEN fraud_received_transactions >= 2 OR fraud_received_amount >= 1000000  THEN 'Critical'
    WHEN fraud_received_transactions = 1  OR total_received_amount >= 500000   THEN 'High'
    WHEN total_received_transactions >= 5 OR total_received_amount >= 100000   THEN 'Medium'
    ELSE 'Low'
  END AS destination_risk_tier
FROM dest_stats
WHERE
  fraud_received_transactions > 0
  OR total_received_amount >= 100000
  OR total_received_transactions >= 5;
