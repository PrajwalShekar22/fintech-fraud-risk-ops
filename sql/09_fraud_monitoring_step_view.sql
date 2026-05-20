-- Dashboard-ready step-level fraud monitoring trend view.
-- Provides per-step transaction volumes, fraud rates, channel breakdown,
-- and detection gaps for operational monitoring dashboards.
CREATE OR REPLACE VIEW `fintech-fraud-risk-ops.fraud_ops.vw_fraud_monitoring_step` AS
SELECT
  step,
  COUNT(*)                                                                               AS transaction_count,
  ROUND(SUM(amount), 2)                                                                 AS total_amount,
  SUM(isFraud)                                                                          AS fraud_count,
  ROUND(SAFE_DIVIDE(SUM(isFraud), COUNT(*)) * 100, 4)                                  AS fraud_rate_pct,
  ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), 2)                          AS fraud_amount,
  SUM(isFlaggedFraud)                                                                   AS flagged_count,
  SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END)                 AS flagged_fraud_count,
  SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 0 THEN 1 ELSE 0 END)                 AS missed_fraud_count,
  ROUND(AVG(amount), 2)                                                                 AS avg_transaction_amount,
  ROUND(AVG(CASE WHEN isFraud = 1 THEN amount END), 2)                                 AS avg_fraud_amount,
  SUM(CASE WHEN type = 'TRANSFER' THEN 1 ELSE 0 END)                                   AS transfer_count,
  SUM(CASE WHEN type = 'CASH_OUT' THEN 1 ELSE 0 END)                                   AS cashout_count,
  SUM(CASE WHEN type = 'PAYMENT'  THEN 1 ELSE 0 END)                                   AS payment_count,
  SUM(CASE WHEN type = 'CASH_IN'  THEN 1 ELSE 0 END)                                   AS cashin_count,
  SUM(CASE WHEN type = 'DEBIT'    THEN 1 ELSE 0 END)                                   AS debit_count
FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`
GROUP BY step
ORDER BY step;
