-- Fraud trend and cumulative loss monitoring by simulation step (time proxy).
-- Enables time-series analysis of fraud volume, missed detections, and loss exposure.
CREATE OR REPLACE VIEW `fintech-fraud-risk-ops.fraud_ops.vw_fraud_loss_by_step` AS
SELECT
  step,
  COUNT(*)                                                                                AS transaction_count,
  ROUND(SUM(amount), 2)                                                                  AS total_amount,
  SUM(isFraud)                                                                           AS fraud_count,
  ROUND(SAFE_DIVIDE(SUM(isFraud), COUNT(*)) * 100, 4)                                   AS fraud_rate_pct,
  ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), 2)                           AS fraud_amount,
  ROUND(AVG(CASE WHEN isFraud = 1 THEN amount END), 2)                                  AS avg_fraud_amount,
  SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 1 THEN 1 ELSE 0 END)                  AS flagged_fraud_count,
  SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 0 THEN 1 ELSE 0 END)                  AS missed_fraud_count,
  ROUND(SUM(CASE WHEN isFraud = 1 AND isFlaggedFraud = 0 THEN amount ELSE 0 END), 2)   AS missed_fraud_amount,
  SUM(CASE WHEN type = 'TRANSFER' AND isFraud = 1 THEN 1 ELSE 0 END)                   AS transfer_fraud_count,
  SUM(CASE WHEN type = 'CASH_OUT' AND isFraud = 1 THEN 1 ELSE 0 END)                   AS cashout_fraud_count
FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`
GROUP BY step
ORDER BY step;
