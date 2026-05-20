-- Account balance drain behavior and balance inconsistency detection.
-- Balance anomalies are strong fraud signals in mobile money fraud operations.
CREATE OR REPLACE VIEW `fintech-fraud-risk-ops.fraud_ops.vw_balance_drain_patterns` AS
WITH base AS (
  SELECT
    type,
    amount,
    nameOrig,
    nameDest,
    oldbalanceOrg,
    newbalanceOrig,
    oldbalanceDest,
    newbalanceDest,
    isFraud,
    isFlaggedFraud,
    CASE
      WHEN oldbalanceOrg > 0 AND newbalanceOrig = 0
      THEN 1 ELSE 0
    END AS origin_balance_drained_flag,
    CASE
      WHEN type IN ('TRANSFER', 'CASH_OUT', 'PAYMENT', 'DEBIT')
        AND ABS((oldbalanceOrg - amount) - newbalanceOrig) > 0.01
      THEN 1 ELSE 0
    END AS origin_balance_error_flag,
    CASE
      WHEN type IN ('TRANSFER', 'CASH_OUT')
        AND STARTS_WITH(nameDest, 'C')
        AND ABS((oldbalanceDest + amount) - newbalanceDest) > 0.01
      THEN 1 ELSE 0
    END AS destination_balance_error_flag
  FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`
)
SELECT
  type                                                                                    AS transaction_type,
  origin_balance_drained_flag,
  COUNT(*)                                                                               AS transaction_count,
  SUM(isFraud)                                                                           AS fraud_count,
  ROUND(SAFE_DIVIDE(SUM(isFraud), COUNT(*)) * 100, 4)                                   AS fraud_rate_pct,
  ROUND(SUM(amount), 2)                                                                  AS total_amount,
  ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), 2)                           AS fraud_amount,
  ROUND(AVG(amount), 2)                                                                  AS avg_amount,
  SUM(origin_balance_error_flag)                                                         AS origin_balance_error_count,
  SUM(destination_balance_error_flag)                                                    AS destination_balance_error_count
FROM base
GROUP BY type, origin_balance_drained_flag
ORDER BY fraud_count DESC, transaction_count DESC;
