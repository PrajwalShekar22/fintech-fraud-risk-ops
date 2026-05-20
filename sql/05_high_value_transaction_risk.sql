-- High-value transaction risk bands for monitoring and analyst triage.
-- Segments the transaction portfolio by amount tier to reveal where fraud concentrates.
CREATE OR REPLACE VIEW `fintech-fraud-risk-ops.fraud_ops.vw_high_value_transaction_risk` AS
WITH banded AS (
  SELECT
    CASE
      WHEN amount < 10000    THEN '1_0-10K'
      WHEN amount < 50000    THEN '2_10K-50K'
      WHEN amount < 100000   THEN '3_50K-100K'
      WHEN amount < 500000   THEN '4_100K-500K'
      WHEN amount < 1000000  THEN '5_500K-1M'
      ELSE                        '6_1M+'
    END AS band_key,
    CASE
      WHEN amount < 10000    THEN '0 - 10K'
      WHEN amount < 50000    THEN '10K - 50K'
      WHEN amount < 100000   THEN '50K - 100K'
      WHEN amount < 500000   THEN '100K - 500K'
      WHEN amount < 1000000  THEN '500K - 1M'
      ELSE                        '1M+'
    END AS amount_risk_band,
    amount,
    isFraud,
    isFlaggedFraud
  FROM `fintech-fraud-risk-ops.fraud_ops.paysim_transactions_raw`
),
agg AS (
  SELECT
    band_key,
    amount_risk_band,
    COUNT(*)                                              AS transaction_count,
    SUM(isFraud)                                          AS fraud_count,
    SUM(amount)                                           AS total_amount,
    SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END)    AS fraud_amount,
    AVG(amount)                                           AS avg_amount,
    AVG(CASE WHEN isFraud = 1 THEN amount END)           AS avg_fraud_amount,
    SUM(isFlaggedFraud)                                   AS flagged_count
  FROM banded
  GROUP BY band_key, amount_risk_band
)
SELECT
  amount_risk_band,
  transaction_count,
  ROUND(SAFE_DIVIDE(transaction_count, SUM(transaction_count) OVER()) * 100, 4)  AS transaction_pct,
  fraud_count,
  ROUND(SAFE_DIVIDE(fraud_count, transaction_count) * 100, 4)                    AS fraud_rate_pct,
  ROUND(total_amount, 2)                                                           AS total_amount,
  ROUND(fraud_amount, 2)                                                           AS fraud_amount,
  ROUND(avg_amount, 2)                                                             AS avg_amount,
  ROUND(avg_fraud_amount, 2)                                                       AS avg_fraud_amount,
  flagged_count
FROM agg
ORDER BY band_key;
